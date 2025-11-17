# extract_bass_demucs.py
import argparse
from pathlib import Path
import sys

def main():
    p = argparse.ArgumentParser(description="Extract bass stem using Demucs")
    p.add_argument("input", help="Audio file path (wav/mp3/flac 등)")
    p.add_argument("-o", "--out", default="separated_out", help="출력 기본 폴더")
    p.add_argument("-n", "--model", default="htdemucs", help="모델명 (예: htdemucs, htdemucs_ft)")
    p.add_argument("-d", "--device", default=None, help="cuda 또는 cpu (미지정 시 Demucs 기본값)")
    p.add_argument("--mp3", action="store_true", help="WAV 대신 MP3로 저장")
    p.add_argument("--bitrate", type=int, default=320, help="MP3 비트레이트 kbps")
    p.add_argument("--shifts", type=int, default=0, help="품질 향상용 shift-averaging (느려짐)")
    p.add_argument("--segment", type=float, default=None, help="세그먼트 길이(초), 메모리 절약")
    args = p.parse_args()

    import demucs.separate as ds

    cli = []
    if args.mp3:
        cli += ["--mp3", "--mp3-bitrate", str(args.bitrate)]
    cli += ["--two-stems", "bass", "-n", args.model, "-o", args.out]
    if args.device:
        cli += ["-d", args.device]
    if args.shifts:
        cli += ["--shifts", str(args.shifts)]
    if args.segment:
        cli += ["--segment", str(args.segment)]
    cli += [args.input]

    # Demucs 메인 진입점 호출 (CLI와 동일 동작)
    ds.main(cli)  # 문서화된 방식입니다. :contentReference[oaicite:2]{index=2}

    # 생성된 bass 파일 경로 찾기 및 출력
    track = Path(args.input).stem
    out_root = Path(args.out)
    # 일반적으로 out/<model>/<track>/bass.wav 로 생성
    candidates = list((out_root / args.model / track).glob("bass.*"))
    if not candidates:
        # 혹시 모델명이 다른 폴더명으로 저장된 경우를 대비한 탐색
        candidates = list(out_root.rglob(f"{track}/bass.*"))
    if candidates:
        print(str(candidates[0]))
    else:
        print("베이스 stem을 찾지 못했습니다. 로그를 확인하세요.", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()
