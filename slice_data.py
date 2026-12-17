"""녹음을 문장 단위로 슬라이싱. GPT-SoVITS의 slicer2 사용."""
import os, sys, glob
import numpy as np, soundfile as sf
sys.path.insert(0, "GPT-SoVITS/tools")
from slicer2 import Slicer

SR = 32000
THRESH, MIN_LEN, MIN_INT, HOP, SIL_KEPT = [int(x) for x in (sys.argv[1:6] or [-40, 2500, 400, 10, 600])]
OUT = "data/slices"; os.makedirs(OUT, exist_ok=True)
for f in glob.glob(f"{OUT}/*.wav"): os.remove(f)

slicer = Slicer(sr=SR, threshold=THRESH, min_length=MIN_LEN, min_interval=MIN_INT, hop_size=HOP, max_sil_kept=SIL_KEPT)
durs = []
for path in sorted(glob.glob("data/raw/p*.wav")):
    name = os.path.splitext(os.path.basename(path))[0]
    audio, sr = sf.read(path, dtype="float32"); assert sr == SR
    if name == "p1":  # 노이즈 바닥 참고용
        fr = np.sqrt(np.convolve(audio**2, np.ones(3200)/3200, mode="valid")[::3200])
        print("rms dB percentiles (5/25/50/75/95):", np.round(20*np.log10(np.percentile(fr, [5,25,50,75,95]) + 1e-9), 1))
    for chunk, start, end in slicer.slice(audio):
        m = np.abs(chunk).max()
        if m > 1: chunk = chunk / m
        chunk = (chunk / (np.abs(chunk).max() + 1e-9) * (0.9 * 0.25)) + (1 - 0.25) * chunk
        fn = f"{OUT}/{name}_{start:010d}.wav"
        sf.write(fn, chunk, SR, subtype="PCM_16"); durs.append(len(chunk) / SR)
d = np.array(durs)
print(f"slices={len(d)} total={d.sum():.0f}s min={d.min():.1f} median={np.median(d):.1f} max={d.max():.1f}")
print("길이 분포:", {k: int(((d >= a) & (d < b)).sum()) for k, (a, b) in {"<3s": (0, 3), "3-6s": (3, 6), "6-10s": (6, 10), "10-15s": (10, 15), ">=15s": (15, 999)}.items()})
