#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
MP4 → 오디오 추출 스크립트 (품질 저하 방지)
- 가능하면 스트림 복사(무손실)로 추출
- 불가 시 무손실(FLAC/WAV)로 변환
- Python 3.9 호환 (typing.Optional 사용)
"""

import argparse
import json
import shutil
import subprocess
from pathlib import Path
import sys
from typing import Optional  # Python 3.9 호환을 위한 Optional

SUPPORTED_COPY_CODECS = {
    "aac":  ".m4a",
    "alac": ".m4a",
    "mp3":  ".mp3",
}

def which_or_exit(name: str):
    if shutil.which(name) is None:
        print(f"[오류] '{name}' 실행 파일을 찾을 수 없습니다. FFmpeg/FFprobe가 PATH에 있는지 확인하세요.")
        sys.exit(1)

def run(cmd):
    try:
        res = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
            text=True
        )
        return res.stdout.strip()
    except subprocess.CalledProcessError as e:
        # ffmpeg는 보통 stderr에 메시지를 남김
        msg = e.stderr.strip() or e.stdout.strip()
        print("[FFmpeg 오류]", msg)
        sys.exit(1)

def probe_audio_stream(input_path: Path, stream_index: int = 0):
    """
    입력 파일의 a:{index} 오디오 스트림 메타데이터를 JSON으로 조회
    """
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", f"a:{stream_index}",
        "-show_entries", "stream=codec_name,codec_long_name,bit_rate,sample_rate,channels",
        "-of", "json", str(input_path)
    ]
    out = run(cmd)
    info = json.loads(out or "{}")
    streams = info.get("streams", [])
    if not streams:
        print("[오류] 오디오 스트림을 찾을 수 없습니다.")
        sys.exit(1)
    return streams[0]

def auto_output_path(input_path: Path, codec_name: str, forced_format: Optional[str]):
    """
    출력 경로 자동 결정:
    - 사용자가 포맷을 강제 지정했다면 그 확장자 사용
    - 아니면 복사 가능한 코덱은 해당 컨테이너 확장자, 불가 시 .flac
    """
    if forced_format:
        ext = "." + forced_format.lower()
        return input_path.with_suffix(ext)

    if codec_name in SUPPORTED_COPY_CODECS:
        return input_path.with_suffix(SUPPORTED_COPY_CODECS[codec_name])
    else:
        return input_path.with_suffix(".flac")

def convert(
    input_path: Path,
    output_path: Path,
    codec_name: str,
    overwrite: bool,
    forced_format: Optional[str]
):
    """
    변환 실행:
    - forced_format이 None/auto이면: 가능하면 copy, 아니면 무손실(FLAC)
    - forced_format 지정 시 규칙에 따름
    """
    base_cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(input_path), "-vn"]
    if not overwrite:
        base_cmd.insert(1, "-n")  # 존재 시 중단
    else:
        base_cmd.insert(1, "-y")  # 덮어쓰기

    method = ""
    cmd = base_cmd.copy()

    if forced_format is None or forced_format == "auto":
        if codec_name in SUPPORTED_COPY_CODECS:
            # 스트림 복사 (컨테이너만 변경)
            cmd += ["-map", "0:a:0", "-c:a", "copy"]
            if output_path.suffix.lower() == ".m4a":
                cmd += ["-movflags", "+faststart"]
            method = "stream_copy"
        else:
            # 복사 불가 → 무손실 FLAC
            output_path = output_path.with_suffix(".flac")
            cmd += ["-map", "0:a:0", "-c:a", "flac", "-compression_level", "5"]
            method = "lossless_flac"
    else:
        fmt = forced_format.lower()
        if fmt in ("m4a",):
            if codec_name in ("aac", "alac"):
                cmd += ["-map", "0:a:0", "-c:a", "copy", "-movflags", "+faststart"]
                method = "stream_copy"
            else:
                # m4a 강제 → 고품질 AAC 재인코딩(손실 가능)
                cmd += ["-map", "0:a:0", "-c:a", "aac", "-b:a", "320k"]
                method = "aac_encode_320k"
        elif fmt in ("flac",):
            output_path = output_path.with_suffix(".flac")
            cmd += ["-map", "0:a:0", "-c:a", "flac", "-compression_level", "5"]
            method = "lossless_flac"
        elif fmt in ("wav",):
            output_path = output_path.with_suffix(".wav")
            cmd += ["-map", "0:a:0", "-c:a", "pcm_s16le"]
            method = "lossless_wav"
        elif fmt in ("mp3",):
            if codec_name == "mp3":
                cmd += ["-map", "0:a:0", "-c:a", "copy"]
                method = "stream_copy"
            else:
                cmd += ["-map", "0:a:0", "-c:a", "libmp3lame", "-b:a", "320k"]
                method = "mp3_encode_320k"
        else:
            print(f"[오류] 지원하지 않는 포맷 지정: {forced_format}")
            sys.exit(1)

    cmd.append(str(output_path))
    run(cmd)
    return output_path, method

def print_summary(src_path: Path, dst_path: Path, method: str, src_meta: dict):
    dst_meta = probe_audio_stream(dst_path, 0)

    def human_bitrate(bps):
        try:
            bps = int(bps)
            return f"{bps/1000:.0f} kbps"
        except Exception:
            return "N/A"

    print("\n=== 변환 요약 ===")
    print(f"입력 : {src_path.name}")
    print(f"출력 : {dst_path.name}")
    print(f"방법 : {method}")

    print("\n[원본 오디오]")
    print(f"  코덱        : {src_meta.get('codec_name', 'N/A')} ({src_meta.get('codec_long_name','')})")
    print(f"  샘플레이트  : {src_meta.get('sample_rate','N/A')} Hz")
    print(f"  채널        : {src_meta.get('channels','N/A')}")
    print(f"  비트레이트  : {human_bitrate(src_meta.get('bit_rate'))}")

    print("\n[출력 오디오]")
    print(f"  코덱        : {dst_meta.get('codec_name','N/A')} ({dst_meta.get('codec_long_name','')})")
    print(f"  샘플레이트  : {dst_meta.get('sample_rate','N/A')} Hz")
    print(f"  채널        : {dst_meta.get('channels','N/A')}")
    print(f"  비트레이트  : {human_bitrate(dst_meta.get('bit_rate'))}")

    if method == "stream_copy":
        print("\n[품질 보장] 재인코딩 없이 스트림 복사되었습니다. → 원본과 완전히 동일한 품질입니다.")
    elif method.startswith("lossless_"):
        print("\n[품질 보장] 무손실 포맷으로 변환되어 추가 손실 없이 추출되었습니다. (원본보다 나빠지지 않습니다.)")
    else:
        print("\n[주의] 사용자가 손실 코덱으로 강제 변환하였습니다. 원본 대비 품질 저하 가능성이 있습니다.")

def main():
    which_or_exit("ffmpeg")
    which_or_exit("ffprobe")

    p = argparse.ArgumentParser(description="MP4 → 오디오 추출 (품질 저하 방지)")
    p.add_argument("input", help="입력 MP4 파일 경로")
    p.add_argument("-o", "--output", help="출력 파일 경로(확장자 포함). 미지정 시 자동 결정")
    p.add_argument("--format", choices=["auto", "m4a", "flac", "wav", "mp3"], default="auto",
                   help="출력 포맷. 기본값: auto (가능하면 복사, 불가 시 FLAC)")
    p.add_argument("-y", "--overwrite", action="store_true", help="동일 이름이 있을 때 덮어쓰기")
    args = p.parse_args()

    in_path = Path(args.input)
    if not in_path.exists():
        print(f"[오류] 입력 파일을 찾을 수 없습니다: {in_path}")
        sys.exit(1)

    src_meta = probe_audio_stream(in_path, 0)
    codec_name = (src_meta.get("codec_name") or "").lower()

    forced_fmt: Optional[str] = None if args.format == "auto" else args.format
    out_path = Path(args.output) if args.output else auto_output_path(in_path, codec_name, forced_fmt)

    out_path, method = convert(in_path, out_path, codec_name, args.overwrite, forced_fmt)
    print_summary(in_path, out_path, method, src_meta)

if __name__ == "__main__":
    main()
