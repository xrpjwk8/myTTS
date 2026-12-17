"""GPT-SoVITS 제로샷 합성. usage: python sovits_synth.py --ref refs/ref_a.wav --text "..." --out outputs/x.wav"""
import argparse, os, sys, time
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "GPT-SoVITS")
CWD = os.getcwd()
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import soundfile as sf

ap = argparse.ArgumentParser()
ap.add_argument("--ref", required=True); ap.add_argument("--ref-text", default=None)
ap.add_argument("--text", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--version", default="v2"); ap.add_argument("--device", default="cpu")
ap.add_argument("--sovits"); ap.add_argument("--gpt")  # 파인튜닝 가중치 경로
ap.add_argument("--temperature", type=float, default=0.8)
ap.add_argument("--top_k", type=int, default=15); ap.add_argument("--speed", type=float, default=1.0)
a = ap.parse_args()
ref = os.path.abspath(a.ref); out = os.path.abspath(a.out)
a.sovits_abs = a.sovits or ""; a.gpt_abs = a.gpt or ""
if a.sovits: a.sovits_abs = os.path.abspath(a.sovits)
if a.gpt: a.gpt_abs = os.path.abspath(a.gpt)
os.chdir(ROOT); sys.path[:0] = [ROOT, os.path.join(ROOT, "GPT_SoVITS")]
ref_text = a.ref_text or open(os.path.splitext(ref)[0] + ".txt", encoding="utf-8").read().strip()

from TTS_infer_pack.TTS import TTS, TTS_Config
import yaml
section = yaml.safe_load(open("GPT_SoVITS/configs/tts_infer.yaml"))[a.version]
section.update(device=a.device, is_half=False)
if a.sovits: section["vits_weights_path"] = os.path.abspath(a.sovits_abs)
if a.gpt: section["t2s_weights_path"] = os.path.abspath(a.gpt_abs)
cfg = TTS_Config({"custom": section})
print("version:", cfg.version, "| vits:", cfg.vits_weights_path)
t0 = time.time(); tts = TTS(cfg); print(f"loaded {time.time()-t0:.1f}s")
t0 = time.time()
sr, wav = next(tts.run(dict(text=a.text, text_lang="ko", ref_audio_path=ref, prompt_text=ref_text, prompt_lang="ko",
    top_k=a.top_k, temperature=a.temperature, speed_factor=a.speed, text_split_method="cut5",
    fragment_interval=0.25, parallel_infer=False, seed=42)))
os.makedirs(os.path.dirname(out), exist_ok=True); sf.write(out, wav, sr)
print(f"saved {out} ({len(wav)/sr:.1f}s audio, {time.time()-t0:.1f}s)")
