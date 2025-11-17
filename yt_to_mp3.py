import sys
from pathlib import Path
from yt_dlp import YoutubeDL

def download_audio(urls, out_dir="downloads", codec="mp3", quality="192"):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": str(Path(out_dir) / "%(title)s.%(ext)s"),
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": codec,
                "preferredquality": quality,  # kbps (예: 128, 192, 320)
            },
            {"key": "FFmpegMetadata"},  # 제목/설명 등 메타데이터 삽입
        ],
        "noprogress": False,
        "ignoreerrors": True,
        "continuedl": True,
    }
    with YoutubeDL(ydl_opts) as ydl:
        ydl.download(urls)

if __name__ == "__main__":
    if len(sys.argv) == 1:
        print("사용법: python yt_to_mp3.py <유튜브_URL> [추가_URL ...]")
        print("또는 urls.txt에 URL을 줄바꿈으로 넣고: python yt_to_mp3.py -f urls.txt")
        sys.exit(0)

    if sys.argv[1] == "-f" and len(sys.argv) >= 3:
        txt = Path(sys.argv[2])
        urls = [line.strip() for line in txt.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        urls = sys.argv[1:]
    download_audio(urls, out_dir="downloads", codec="mp3", quality="192")
    print("완료되었습니다.")
