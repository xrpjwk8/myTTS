"""mini ElevenLabs: FastAPI server around the fine-tuned GPT-SoVITS voice.

run:  .venv-sovits/bin/python server.py   (http://127.0.0.1:8000)
"""
import io, json, os, sys, threading, time

BASE = os.path.dirname(os.path.abspath(__file__))
GSV = os.path.join(BASE, "GPT-SoVITS")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import soundfile as sf
import yaml
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

CFG = json.load(open(os.path.join(BASE, "models/me/config.json"), encoding="utf-8"))
MAX_CHARS = 500

os.chdir(GSV)
sys.path[:0] = [GSV, os.path.join(GSV, "GPT_SoVITS")]
from TTS_infer_pack.TTS import TTS, TTS_Config  # noqa: E402

section = yaml.safe_load(open("GPT_SoVITS/configs/tts_infer.yaml"))[CFG["version"]]
section.update(device="cpu", is_half=False,
               vits_weights_path=os.path.join(BASE, CFG["sovits"]),
               t2s_weights_path=os.path.join(BASE, CFG["gpt"]))
t0 = time.time()
tts = TTS(TTS_Config({"custom": section}))
print(f"model loaded in {time.time()-t0:.1f}s")
REFS = {r["id"]: dict(r, audio=os.path.join(BASE, r["audio"])) for r in CFG["refs"]}
DEFAULT_REF = CFG["refs"][0]["id"]
lock = threading.Lock()  # one synthesis at a time

app = FastAPI(title="myTTS")


class Req(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_CHARS)
    speed: float = Field(1.0, ge=0.6, le=1.4)
    temperature: float = Field(0.8, ge=0.1, le=1.5)
    top_k: int = Field(15, ge=1, le=50)
    seed: int = 42
    ref_id: str = DEFAULT_REF


@app.get("/refs")
def refs():
    return [{"id": r["id"], "label": r["label"]} for r in REFS.values()]


@app.get("/")
def index():
    return FileResponse(os.path.join(BASE, "static/index.html"))


@app.get("/health")
def health():
    return {"ok": True, "version": CFG["version"], "note": CFG.get("note")}


@app.post("/tts")
def synth(r: Req):
    text = r.text.strip()
    if not text:
        raise HTTPException(400, "empty text")
    ref = REFS.get(r.ref_id)
    if ref is None:
        raise HTTPException(400, f"unknown ref_id: {r.ref_id}")
    t0 = time.time()
    with lock:
        sr, wav = next(tts.run(dict(
            text=text, text_lang="ko", ref_audio_path=ref["audio"], prompt_text=ref["text"],
            prompt_lang="ko", top_k=r.top_k, temperature=r.temperature, speed_factor=r.speed,
            text_split_method="cut5", fragment_interval=0.25, parallel_infer=False, seed=r.seed)))
    buf = io.BytesIO()
    sf.write(buf, np.asarray(wav), sr, format="WAV", subtype="PCM_16")
    dur = len(wav) / sr
    return Response(buf.getvalue(), media_type="audio/wav", headers={
        "X-Audio-Seconds": f"{dur:.2f}", "X-Gen-Seconds": f"{time.time()-t0:.2f}"})


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
