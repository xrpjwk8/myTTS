"""대화형 TTS: 모델 1회 로드 후 텍스트를 입력하면 바로 재생 (macOS afplay).

Usage:
    .venv/bin/python chat.py --ref my_voice.wav
종료: 빈 줄 + Enter, 또는 Ctrl+C / Ctrl+D
"""
import argparse
import os
import subprocess
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import soundfile as sf
import torch

from synth import SAMPLE_RATE, split_sentences

OUT_DIR = Path("outputs")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True, help="참조 음성 wav (본인 목소리)")
    ap.add_argument("--lang", default="ko")
    ap.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    ap.add_argument("--temperature", type=float, default=0.65)
    ap.add_argument("--no-play", action="store_true", help="재생하지 않고 파일만 저장")
    args = ap.parse_args()

    from TTS.api import TTS

    device = args.device
    if device == "mps" and not torch.backends.mps.is_available():
        device = "cpu"

    print(f"모델 로딩 중... ({device})")
    t0 = time.time()
    tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)
    print(f"로드 완료 {time.time() - t0:.1f}s")

    # 참조 음성 조건은 한 번만 계산해서 재사용
    model = tts.synthesizer.tts_model
    latents, embedding = model.get_conditioning_latents(audio_path=[args.ref])

    OUT_DIR.mkdir(exist_ok=True)
    n = 0
    print("텍스트를 입력하세요 (빈 줄이면 종료).")
    while True:
        try:
            text = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not text:
            break

        t1 = time.time()
        chunks = []
        for s in split_sentences(text):
            out = model.inference(
                text=s,
                language=args.lang,
                gpt_cond_latent=latents,
                speaker_embedding=embedding,
                temperature=args.temperature,
            )
            chunks.append(np.asarray(out["wav"], dtype=np.float32))
            chunks.append(np.zeros(int(SAMPLE_RATE * 0.25), dtype=np.float32))
        wav = np.concatenate(chunks)

        n += 1
        path = OUT_DIR / f"{time.strftime('%H%M%S')}_{n:03d}.wav"
        sf.write(path, wav, SAMPLE_RATE)
        dur = len(wav) / SAMPLE_RATE
        took = time.time() - t1
        print(f"  {dur:.1f}s 음성 / {took:.1f}s 소요 (RTF {took / dur:.2f}) -> {path}")
        if not args.no_play:
            subprocess.run(["afplay", str(path)])


if __name__ == "__main__":
    main()
