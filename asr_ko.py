#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
asr_ko.py
- 로컬에서 한국어 포함 다국어 음성파일을 텍스트로 전사(faster-whisper)
- SRT/VTT/TXT/JSON 출력 지원
- 선택적 간단 요약(kss + TF-IDF 기반 추출 요약)
- 단일 파일 또는 폴더 일괄 처리
- [개선] 세그먼트 종료 시점 기준 '구간(초) 기반 진행률/ETA' 표시
"""

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

from tqdm import tqdm
from tqdm import tqdm as _tqdm  # 내부(초 단위) 진행률 바
from faster_whisper import WhisperModel

# 요약용
try:
    import kss  # 한국어 문장 분할
    _HAS_KSS = True
except Exception:
    _HAS_KSS = False

from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np


AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".aac", ".wma", ".flac", ".ogg", ".opus", ".mp4", ".mkv", ".webm"}


@dataclass
class Segment:
    start: float
    end: float
    text: str


def find_audio_files(path: Path) -> List[Path]:
    if path.is_file():
        return [path]
    files = []
    for p in path.rglob("*"):
        if p.suffix.lower() in AUDIO_EXTS and p.is_file():
            files.append(p)
    return sorted(files)


def format_timestamp(seconds: float, srt: bool = True) -> str:
    if seconds < 0:
        seconds = 0
    ms = int(round(seconds * 1000))
    h = ms // 3600000
    ms -= h * 3600000
    m = ms // 60000
    ms -= m * 60000
    s = ms // 1000
    ms -= s * 1000
    # SRT: 00:00:00,000  / VTT: 00:00:00.000
    sep = "," if srt else "."
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def write_txt(out_path: Path, segments: List[Segment], lang: str):
    out_path.write_text("\n".join(seg.text.strip() for seg in segments).strip(), encoding="utf-8")


def write_json(out_path: Path, segments: List[Segment], lang: str):
    data = {
        "language": lang,
        "segments": [{"start": seg.start, "end": seg.end, "text": seg.text} for seg in segments],
    }
    out_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def write_srt(out_path: Path, segments: List[Segment], lang: str):
    lines = []
    for i, seg in enumerate(segments, start=1):
        start = format_timestamp(seg.start, srt=True)
        end = format_timestamp(seg.end, srt=True)
        text = seg.text.strip()
        lines.append(f"{i}")
        lines.append(f"{start} --> {end}")
        lines.append(text)
        lines.append("")  # blank line
    out_path.write_text("\n".join(lines), encoding="utf-8")


def write_vtt(out_path: Path, segments: List[Segment], lang: str):
    lines = ["WEBVTT", ""]
    for seg in segments:
        start = format_timestamp(seg.start, srt=False)
        end = format_timestamp(seg.end, srt=False)
        text = seg.text.strip()
        lines.append(f"{start} --> {end}")
        lines.append(text)
        lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def naive_sent_split(text: str) -> List[str]:
    # kss가 없으면 간단한 regex 분할(한국어에 보수적)
    pattern = r"(?<=[\.!\?]|다\.)\s+"
    sents = re.split(pattern, text.strip())
    return [s.strip() for s in sents if len(s.strip()) > 0]


def summarize_extractive(text: str, top_k: int = 5) -> List[str]:
    """
    언어 불문 간단 추출 요약.
    - kss가 있으면 안정적인 문장 분리
    - 한국어 특성을 고려하여 TF-IDF를 char n-gram 기반으로 구성
    - 상위 점수 문장 top_k를 원문 순서 유지해 반환
    """
    if not text or not text.strip():
        return []

    if _HAS_KSS:
        sentences = [s.strip() for s in kss.split_sentences(text) if s.strip()]
    else:
        sentences = naive_sent_split(text)

    if len(sentences) <= top_k:
        return sentences

    vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), min_df=1, max_df=0.95)
    X = vec.fit_transform(sentences)
    scores = np.asarray(X.sum(axis=1)).ravel()

    top_idx = scores.argsort()[::-1][:top_k]
    top_idx_sorted = sorted(top_idx)  # 원문 순서 유지
    return [sentences[i] for i in top_idx_sorted]


def transcribe_one(
    model: WhisperModel,
    audio_path: Path,
    language: Optional[str],
    beam_size: int,
    vad_filter: bool,
    task: str = "transcribe",
) -> Tuple[List[Segment], str]:
    """
    (참고용) faster-whisper 전사 수행. 진행률 표시가 필요 없을 때 사용 가능합니다.
    """
    segments = []
    seg_iter, info = model.transcribe(
        str(audio_path),
        language=language,
        beam_size=beam_size,
        vad_filter=vad_filter,
        task=task,
    )
    for seg in seg_iter:
        segments.append(Segment(start=seg.start, end=seg.end, text=seg.text))

    detected_lang = info.language if hasattr(info, "language") and info.language else (language or "unknown")
    return segments, detected_lang


def main():
    parser = argparse.ArgumentParser(description="Korean-first ASR (faster-whisper) with simple extractive summarization.")
    parser.add_argument("input", type=str, help="오디오/비디오 파일 또는 폴더 경로")
    parser.add_argument("--outdir", type=str, default="transcripts", help="결과 저장 폴더 (기본: transcripts)")
    parser.add_argument("--out", nargs="+", default=["txt"], choices=["txt", "srt", "vtt", "json"], help="출력 형식들")
    parser.add_argument("--model", type=str, default="small", help="Whisper 모델 (tiny/base/small/medium/large-v3 등)")
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"], help="추론 장치")
    parser.add_argument("--compute-type", type=str, default="int8", help="추론 정밀도(cpu: int8 권장, cuda: float16 권장)")
    parser.add_argument("--language", type=str, default=None, help="언어 고정(예: ko). 미지정 시 자동 감지")
    parser.add_argument("--beam-size", type=int, default=1, help="빔서치 크기(품질↑ 속도↓). 1~5 권장")
    parser.add_argument("--vad", action="store_true", help="VAD 활성화(무음 구간 제외)")
    parser.add_argument("--summarize", action="store_true", help="전사 결과를 간단 추출 요약")
    parser.add_argument("--summary-sentences", type=int, default=5, help="요약 문장 수")
    parser.add_argument("--task", type=str, default="transcribe", choices=["transcribe", "translate"], help="translate 선택 시 영어 번역 전사")

    args = parser.parse_args()

    in_path = Path(args.input).expanduser().resolve()
    outdir = Path(args.outdir).expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    files = find_audio_files(in_path)
    if not files:
        print("처리할 오디오/비디오 파일을 찾지 못했습니다.", file=sys.stderr)
        sys.exit(1)

    print(f"[INFO] 대상 파일 수: {len(files)}")
    print(f"[INFO] 모델 로딩: {args.model} (device={args.device}, compute_type={args.compute_type})")
    model = WhisperModel(args.model, device=args.device, compute_type=args.compute_type)

    # 파일 단위 진행률 표시
    for f in tqdm(files, desc="Transcribing", unit="file"):
        try:
            # === 세그먼트 단위(초 기반) 진행률 표시가 가능한 전사 루프 ===
            segments: List[Segment] = []
            seg_iter, info = model.transcribe(
                str(f),
                language=args.language,
                beam_size=args.beam_size,
                vad_filter=args.vad,
                task=args.task,
            )

            total_dur = getattr(info, "duration", None)
            pbar = None
            if total_dur and total_dur > 0:
                pbar = _tqdm(total=total_dur, unit="sec", leave=False, desc=f"{f.name}")

            last = 0.0
            for seg in seg_iter:
                segments.append(Segment(start=seg.start, end=seg.end, text=seg.text))
                if pbar:
                    # 세그먼트 종료 시각까지 진행률 반영
                    delta = max(0.0, (seg.end or 0.0) - last)
                    pbar.update(delta)
                    last = seg.end or last

            if pbar:
                # 혹시 남은 미세 오차 보정
                if last and total_dur and last < total_dur:
                    pbar.update(max(0.0, total_dur - last))
                pbar.close()

            detected_lang = info.language if hasattr(info, "language") and info.language else (args.language or "unknown")

            # === 출력 ===
            stem = f.stem
            for fmt in args.out:
                out_path = outdir / f"{stem}.{fmt}"
                if fmt == "txt":
                    write_txt(out_path, segments, detected_lang)
                elif fmt == "json":
                    write_json(out_path, segments, detected_lang)
                elif fmt == "srt":
                    write_srt(out_path, segments, detected_lang)
                elif fmt == "vtt":
                    write_vtt(out_path, segments, detected_lang)

            # === 요약(선택) ===
            if args.summarize:
                full_text = "\n".join(seg.text for seg in segments).strip()
                summary_sents = summarize_extractive(full_text, top_k=max(1, args.summary_sentences))
                sum_path = outdir / f"{stem}.summary.txt"
                sum_path.write_text("\n".join(f"- {s}" for s in summary_sents), encoding="utf-8")

        except Exception as e:
            print(f"[ERROR] {f.name}: {e}", file=sys.stderr)

    print(f"[DONE] 결과 폴더: {outdir}")


if __name__ == "__main__":
    main()
