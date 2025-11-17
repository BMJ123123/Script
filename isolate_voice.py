# file: isolate_voice.py
import argparse, subprocess, pathlib, sys, shutil, os
import soundfile as sf
import numpy as np
import noisereduce as nr

# 선택적: 밴드패스 필터
try:
    from scipy.signal import butter, filtfilt
    _HAS_SCIPY = True
except Exception:
    _HAS_SCIPY = False


# ------------------ 유틸 ------------------
def run(cmd):
    print(">", " ".join(map(str, cmd)))
    subprocess.run(cmd, check=True)

def tool_exists(name: str) -> bool:
    return shutil.which(name) is not None

def ffprobe_duration_sec(path):
    try:
        out = subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=nw=1:nk=1", str(path)],
            text=True
        ).strip()
        return float(out)
    except Exception:
        return None


# ------------------ 디코드/분할 ------------------
def decode_to_wav(in_media, wav_out, sr=44100, mono=True):
    """
    임의 포맷(MP3/MP4/WAV 등) -> WAV 디코드
    """
    cmd = ["ffmpeg", "-y", "-i", str(in_media), "-vn"]
    if mono:
        cmd += ["-ac", "1"]
    cmd += ["-ar", str(sr), "-sample_fmt", "s16", str(wav_out)]
    run(cmd)

def split_wav(wav_in, chunk_sec, out_dir):
    """
    WAV을 chunk_sec(초) 단위로 무손실 분할.
    반환: 분할 파일 목록(자연 정렬)
    """
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pattern = out_dir / "chunk_%06d.wav"
    cmd = [
        "ffmpeg", "-y", "-i", str(wav_in),
        "-f", "segment", "-segment_time", str(chunk_sec),
        "-c", "copy", str(pattern)
    ]
    run(cmd)
    parts = sorted(out_dir.glob("chunk_*.wav"))
    return parts


# ------------------ 분리 엔진 ------------------
def _spleeter_separate(wav_in, out_root, offset=0.0, duration=None, sep_instance=None):
    """
    Spleeter: 한 번 만든 Separator 인스턴스를 재사용(sep_instance)하여 메모리/시간 절약.
    filename_format으로 중첩 폴더 방지: out_root/<stem>/vocals.wav
    """
    from spleeter.separator import Separator
    out_root = pathlib.Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    sep = sep_instance or Separator("spleeter:2stems")
    sep.separate_to_file(
        str(wav_in), str(out_root),
        offset=offset, duration=duration,
        filename_format="{filename}/{instrument}.wav"
    )
    stem = pathlib.Path(wav_in).stem
    vocals_wav = out_root / stem / "vocals.wav"
    if not vocals_wav.exists():
        candidates = list((out_root / stem).rglob("vocals.wav")) or list(out_root.rglob("vocals.wav"))
        if not candidates:
            raise FileNotFoundError("Spleeter 결과에서 vocals.wav를 찾지 못했습니다.")
        return candidates[0]
    return vocals_wav

def _demucs_separate(wav_in, out_root, segment=30, overlap=0.25):
    """
    Demucs CLI: --segment 옵션으로 메모리 부담을 낮춤.
    """
    out_root = pathlib.Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    cmd = [
        "demucs",
        "-n", "mdx_extra",
        "--two-stems=vocals",
        "--segment", str(segment),
        "--overlap", str(overlap),
        "-d", "cpu",
        "--jobs", "1",
        str(wav_in),
        "-o", str(out_root)
    ]
    run(cmd)
    stem = pathlib.Path(wav_in).stem
    candidates = list(out_root.rglob(f"{stem}/vocals.wav"))
    if not candidates:
        candidates = [p for p in out_root.rglob("vocals.wav") if stem in str(p.parent)]
    if not candidates:
        candidates = list(out_root.rglob("vocals.wav"))
    if not candidates:
        raise FileNotFoundError("Demucs 출력에서 vocals.wav를 찾지 못했습니다.")
    return candidates[0]

def separate_vocals(wav_in, out_dir, engine="auto", demucs_segment=30, demucs_overlap=0.25):
    engine = engine.lower()
    if engine == "auto":
        engine = "demucs" if tool_exists("demucs") else "spleeter"
    if engine == "demucs":
        return _demucs_separate(wav_in, out_dir, segment=demucs_segment, overlap=demucs_overlap)
    elif engine == "spleeter":
        return _spleeter_separate(wav_in, out_dir, offset=0.0, duration=None)
    else:
        raise ValueError(f"알 수 없는 engine: {engine}")


# ------------------ 오디오 처리 ------------------
def _butter_filter(y, sr, low=None, high=None, order=4):
    if not _HAS_SCIPY:
        return y
    nyq = 0.5 * sr
    if low is not None and high is not None:
        btype, Wn = "bandpass", [max(1e-6, low/nyq), min(0.999999, high/nyq)]
    elif low is not None:
        btype, Wn = "highpass", max(1e-6, low/nyq)
    elif high is not None:
        btype, Wn = "lowpass", min(0.999999, high/nyq)
    else:
        return y
    b, a = butter(order, Wn, btype=btype)
    return filtfilt(b, a, y)

def reduce_noise_once(y, sr, noise_clip=None, stationary=True):
    if y.ndim == 2:
        y = y.mean(axis=1)
    if noise_clip is not None:
        return nr.reduce_noise(y=y, y_noise=noise_clip, sr=sr, stationary=False, prop_decrease=0.9)
    else:
        return nr.reduce_noise(y=y, sr=sr, stationary=stationary, prop_decrease=0.8)

def peak(target_dbfs=-1.0):
    return 10 ** (target_dbfs / 20.0)


# ------------------ 조인(전역 노멀라이즈 + 크로스페이드) ------------------
def write_joined_with_crossfade(chunks, out_wav, sr, global_gain=1.0, crossfade_ms=50):
    """
    chunks: 각 청크 wav 경로(이미 처리 완료된 파일들, sr/채널 동일)
    crossfade_ms: 청크 경계에서 부드럽게 연결
    """
    fade_n = int(sr * (crossfade_ms / 1000.0))
    prev_tail = None
    with sf.SoundFile(str(out_wav), mode="w", samplerate=sr, channels=1, subtype="PCM_16") as w:
        for i, p in enumerate(chunks):
            y, srx = sf.read(str(p))
            if y.ndim == 2:
                y = y.mean(axis=1)
            if srx != sr:
                raise RuntimeError("샘플레이트가 일치하지 않습니다.")
            y = (y * global_gain).astype(np.float32)

            if fade_n > 0 and len(y) > 2 * fade_n:
                head, mid, tail = y[:fade_n], y[fade_n:-fade_n], y[-fade_n:]
            else:
                head, mid, tail = y[:0], y, y[-0:]

            if prev_tail is None:
                if len(head):
                    w.write(head)
                if len(mid):
                    w.write(mid)
                prev_tail = tail.copy() if len(tail) else None
            else:
                n = fade_n if prev_tail is not None else 0
                if n > 0 and len(head) >= n and len(prev_tail) >= n:
                    t = np.linspace(0, 1, n, endpoint=False, dtype=np.float32)
                    blended = prev_tail[-n:] * (1.0 - t) + head[:n] * t
                    w.write(blended)
                    if len(head) > n:
                        w.write(head[n:])
                else:
                    if len(head):
                        w.write(head)
                if len(mid):
                    w.write(mid)
                prev_tail = tail.copy() if len(tail) else None

        if prev_tail is not None and len(prev_tail):
            w.write(prev_tail)


# ------------------ 인코딩 ------------------
def encode_audio(in_wav, out_path, outfmt="mp3", bitrate="320k", sr=None, mono=None):
    """
    WAV -> MP3/FLAC/WAV 재인코드
    mono가 None이면 채널 수를 유지합니다.
    """
    out_path = pathlib.Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def add_common(cmd):
        if sr:
            cmd += ["-ar", str(sr)]
        if mono is not None:
            cmd += ["-ac", "1" if mono else "2"]
        cmd += [str(out_path)]
        return cmd

    if outfmt.lower() == "mp3":
        cmd = ["ffmpeg", "-y", "-i", str(in_wav), "-c:a", "libmp3lame", "-b:a", str(bitrate)]
        run(add_common(cmd))
    elif outfmt.lower() == "flac":
        cmd = ["ffmpeg", "-y", "-i", str(in_wav), "-c:a", "flac"]
        run(add_common(cmd))
    elif outfmt.lower() == "wav":
        cmd = ["ffmpeg", "-y", "-i", str(in_wav)]
        run(add_common(cmd))
    else:
        raise ValueError(f"지원하지 않는 출력 형식: {outfmt}")


# ------------------ 메인 파이프라인 ------------------
def main():
    ap = argparse.ArgumentParser(description="긴 파일도 안전하게: 분할 보컬 분리+노이즈 리덕션+전역 노멀라이즈")
    ap.add_argument("input_media", type=pathlib.Path, help="입력 (mp3/mp4/wav/…)")
    ap.add_argument("-o", "--outdir", type=pathlib.Path, default=pathlib.Path("outputs"))

    ap.add_argument("--sr", type=int, default=44100, help="내부 처리 샘플레이트")
    ap.add_argument("--mono", action="store_true", help="초기 디코드/최종 인코드에 모노 적용")
    ap.add_argument("--separation", choices=["auto", "demucs", "spleeter"], default="auto")
    ap.add_argument("--demucs_segment", type=int, default=30, help="Demucs 내부 세그먼트(초)")
    ap.add_argument("--demucs_overlap", type=float, default=0.25, help="Demucs 세그먼트 오버랩")

    ap.add_argument("--noise_start", type=float, default=0.0)
    ap.add_argument("--noise_dur", type=float, default=0.0)
    ap.add_argument("--bandpass", type=str, default=None, help="예: '80,14000' (scipy 필요)")

    ap.add_argument("--outfmt", choices=["mp3", "wav", "flac"], default="mp3")
    ap.add_argument("--bitrate", type=str, default="320k")

    # 길이 보장 + 메모리 관리
    ap.add_argument("--chunk", type=int, default=300, help="분할 처리 길이(초). 0이면 전체 처리 시도")
    ap.add_argument("--auto_chunk_threshold", type=int, default=1800, help="원본 길이(초) 초과 시 강제 분할")
    ap.add_argument("--crossfade_ms", type=int, default=50, help="청크 경계 크로스페이드(ms)")

    args = ap.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    # 입력 길이 확인
    src_dur = ffprobe_duration_sec(args.input_media)
    stem = args.input_media.stem
    wav_raw = args.outdir / f"{stem}_raw.wav"

    # 1) 디코드
    decode_to_wav(args.input_media, wav_raw, sr=args.sr, mono=args.mono or False)

    # 밴드패스 파싱
    bandpass = None
    if args.bandpass:
        try:
            low, high = [float(v.strip()) for v in args.bandpass.split(",")]
            bandpass = (low, high)
        except Exception:
            print("[경고] --bandpass 파싱 실패. 예: --bandpass 80,14000")

    # 긴 파일 자동 분할 결정
    use_chunk = False
    if args.chunk and args.chunk > 0:
        use_chunk = True
    if src_dur is not None and args.auto_chunk_threshold and src_dur > args.auto_chunk_threshold:
        use_chunk = True

    clean_wav = args.outdir / f"{stem}_voice_clean.wav"
    final_path = args.outdir / f"{stem}_voice_clean.{args.outfmt}"

    if not use_chunk:
        # -------- 전체 처리(메모리 여유가 있을 때) --------
        vocals_wav = separate_vocals(
            wav_raw, args.outdir, engine=args.separation,
            demucs_segment=args.demucs_segment, demucs_overlap=args.demucs_overlap
        )
        y, sr = sf.read(str(vocals_wav))
        if y.ndim == 2:
            y = y.mean(axis=1)

        # 노이즈 프로파일(지정 시)
        noise_clip = None
        if args.noise_dur > 0:
            s = int(args.noise_start * sr); e = int((args.noise_start + args.noise_dur) * sr)
            if e > s and e <= len(y):
                noise_clip = y[s:e]

        # (선택) 밴드패스 → 노이즈 리덕션
        if bandpass and _HAS_SCIPY:
            y = _butter_filter(y, sr, low=bandpass[0], high=bandpass[1], order=4)
        y = reduce_noise_once(y, sr, noise_clip=noise_clip, stationary=(args.noise_dur == 0.0))

        # 전역 피크 노멀라이즈(-1 dBFS)
        target = peak(-1.0)
        g = min(1.0, target / (np.max(np.abs(y)) + 1e-12))
        y = np.clip(y * g, -1.0, 1.0)

        sf.write(str(clean_wav), y, sr)
        # 최종 인코드: 채널 유지(사용자가 --mono 준 경우에만 모노 강제)
        encode_audio(clean_wav, final_path, outfmt=args.outfmt, bitrate=args.bitrate,
                     sr=args.sr, mono=(True if args.mono else None))
        print(f"\n[완료] 보컬 파일: {final_path}")
        return 0

    # -------- 분할 처리(메모리 절약 + 이어받기) --------
    tmp_dir = args.outdir / "_tmp_chunks"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    parts = split_wav(wav_raw, args.chunk, tmp_dir)

    processed_paths = []
    peaks = []
    sr_ref = None

    # 노이즈 프로파일 고정(첫 청크에서만 추출)
    noise_clip_global = None

    # Spleeter 엔진 재사용(있을 때만)
    spleeter_sep = None
    if args.separation == "spleeter" or (args.separation == "auto" and not tool_exists("demucs")):
        try:
            from spleeter.separator import Separator
            spleeter_sep = Separator("spleeter:2stems")
        except Exception as e:
            print(f"[경고] Spleeter 로드 실패: {e}. 필요 시 'pip install spleeter tensorflow-cpu==2.11.0 numpy==1.26.4'로 재설치하십시오.")
            spleeter_sep = None

    for idx, part in enumerate(parts):
        out_part = tmp_dir / f"proc_{idx:06d}.wav"

        # 이미 처리된 청크는 건너뜀(이어받기)
        if out_part.exists():
            print(f"[{idx+1}/{len(parts)}] 이미 처리됨: {out_part.name} → 건너뜀")
            processed_paths.append(out_part)
            y_tmp, sr0 = sf.read(str(out_part))
            if y_tmp.ndim == 2:
                y_tmp = y_tmp.mean(axis=1)
            peaks.append(float(np.max(np.abs(y_tmp)) + 1e-12))
            if sr_ref is None:
                sr_ref = sr0
            continue

        print(f"[{idx+1}/{len(parts)}] 분리 중: {part.name} ({args.separation})")
        try:
            # 엔진 선택
            if args.separation == "spleeter":
                vocals = _spleeter_separate(part, tmp_dir / "sep", offset=0.0, duration=None, sep_instance=spleeter_sep)
            elif args.separation == "demucs" or args.separation == "auto":
                engine = "demucs" if (args.separation == "demucs" or tool_exists("demucs")) else "spleeter"
                if engine == "demucs":
                    vocals = _demucs_separate(part, tmp_dir / "sep",
                                              segment=args.demucs_segment, overlap=args.demucs_overlap)
                else:
                    vocals = _spleeter_separate(part, tmp_dir / "sep", offset=0.0, duration=None, sep_instance=spleeter_sep)
            else:
                raise ValueError("알 수 없는 separation")

            y, sr = sf.read(str(vocals))
            if sr_ref is None:
                sr_ref = sr
            if y.ndim == 2:
                y = y.mean(axis=1)

            # 첫 청크에서 노이즈 프로파일 준비
            if idx == 0 and args.noise_dur > 0:
                s = int(args.noise_start * sr); e = int((args.noise_start + args.noise_dur) * sr)
                if e > s and e <= len(y):
                    noise_clip_global = y[s:e]

            # (선택) 밴드패스
            if bandpass and _HAS_SCIPY:
                y = _butter_filter(y, sr, low=bandpass[0], high=bandpass[1], order=4)

            # 노이즈 리덕션
            y = reduce_noise_once(y, sr, noise_clip=noise_clip_global,
                                  stationary=(noise_clip_global is None))

            sf.write(str(out_part), y, sr)
            processed_paths.append(out_part)
            peaks.append(float(np.max(np.abs(y)) + 1e-12))
            print(f"[{idx+1}/{len(parts)}] 완료: {out_part.name}")

        except Exception as e:
            print(f"[경고][{idx+1}/{len(parts)}] 처리 실패: {part.name} → {e}. 다음 청크로 계속합니다.")
            continue

    # 전역 피크 계산 → 전체에 동일 게인 적용
    if not processed_paths:
        raise RuntimeError("처리된 청크가 없습니다. 상위 로그를 확인하십시오.")
    global_peak = max(peaks)
    target = peak(-1.0)
    gain = min(1.0, target / global_peak) if global_peak > 0 else 1.0

    # 크로스페이드로 이어붙이기(길이 보존)
    write_joined_with_crossfade(processed_paths, clean_wav, sr_ref, global_gain=gain,
                                crossfade_ms=args.crossfade_ms)

    # 최종 인코드: 채널 유지(사용자가 --mono 준 경우에만 모노 강제)
    encode_audio(clean_wav, final_path, outfmt=args.outfmt, bitrate=args.bitrate,
                 sr=args.sr, mono=(True if args.mono else None))

    print(f"\n[완료] 보컬 파일: {final_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
