"""XTTS-v2 voice cloning CLI.

Usage:
    .venv/bin/python synth.py --ref my_voice.wav --text "안녕하세요" --out out.wav
"""
import argparse
import os
import re
import time

import numpy as np
import soundfile as sf
import torch

# MPS 미지원 연산은 CPU로 폴백
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

SAMPLE_RATE = 24000


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?。…])\s+|\n+", text.strip())
    return [p for p in parts if p.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True, help="참조 음성 wav (본인 목소리, 6~30초)")
    ap.add_argument("--text", required=True)
    ap.add_argument("--lang", default="ko")
    ap.add_argument("--out", default="out.wav")
    ap.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    args = ap.parse_args()

    from TTS.api import TTS  # 지연 import: 인자 오류 시 빠르게 종료

    device = args.device
    if device == "mps" and not torch.backends.mps.is_available():
        device = "cpu"

    t0 = time.time()
    tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)
    print(f"model loaded in {time.time() - t0:.1f}s on {device}")

    chunks = []
    for s in split_sentences(args.text):
        t1 = time.time()
        wav = tts.tts(text=s, speaker_wav=args.ref, language=args.lang)
        chunks.append(np.asarray(wav, dtype=np.float32))
        chunks.append(np.zeros(int(SAMPLE_RATE * 0.25), dtype=np.float32))  # 문장 사이 무음
        print(f"  [{time.time() - t1:.1f}s] {s}")

    sf.write(args.out, np.concatenate(chunks), SAMPLE_RATE)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
