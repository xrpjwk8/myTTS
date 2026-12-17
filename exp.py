"""참조 음성/샘플링 파라미터 비교 실험. 같은 문장을 여러 설정으로 합성."""
import os, time
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
from pathlib import Path
import numpy as np, soundfile as sf
from TTS.api import TTS
from synth import SAMPLE_RATE, split_sentences

TEXT = "안녕하세요, 제 목소리로 만든 음성이에요. 오늘은 날씨가 정말 좋네요. 혹시 내일 시간 괜찮으세요?"
base = dict(temperature=0.65, repetition_penalty=2.0, top_k=50, top_p=0.85, speed=1.0)
steady = dict(temperature=0.4, repetition_penalty=5.0, top_k=20, top_p=0.7, speed=1.0)
VARIANTS = {
    "A_base":         ("my_voice.wav",       base),
    "B_steady":       ("my_voice.wav",       steady),
    "C_tightref":     ("my_voice_tight.wav", base),
    "D_tight_steady": ("my_voice_tight.wav", steady),
    "E_tight_steady_fast": ("my_voice_tight.wav", {**steady, "speed": 1.1}),
}

tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to("cpu")
m = tts.synthesizer.tts_model
out = Path("outputs/exp"); out.mkdir(parents=True, exist_ok=True)
for name, (ref, p) in VARIANTS.items():
    lat, emb = m.get_conditioning_latents(audio_path=[ref])
    t = time.time(); ch = []
    for s in split_sentences(TEXT):
        w = m.inference(text=s, language="ko", gpt_cond_latent=lat, speaker_embedding=emb, **p)["wav"]
        ch += [np.asarray(w, dtype=np.float32), np.zeros(int(SAMPLE_RATE*0.25), dtype=np.float32)]
    sf.write(out / f"{name}.wav", np.concatenate(ch), SAMPLE_RATE)
    print(f"{name}: {time.time()-t:.1f}s")
