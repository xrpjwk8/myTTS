"""파트5~8: 슬라이스 → Whisper 전사 → 대본(record_script2.md) 정렬, 재녹음은 마지막 테이크만 채택.
결과: data2/transcripts.tsv, data2/selected.tsv"""
import glob, os, re, difflib, sys
import numpy as np, soundfile as sf
sys.path.insert(0, "GPT-SoVITS/tools")
from slicer2 import Slicer
from faster_whisper import WhisperModel

SR = 32000
for f in glob.glob("data2/slices/*.wav"): os.remove(f)
sl = Slicer(sr=SR, threshold=-40, min_length=4500, min_interval=700, hop_size=10, max_sil_kept=700)
files = []
for path in sorted(glob.glob("data2/raw/p*.wav")):
    name = os.path.basename(path)[:-4]
    audio, _ = sf.read(path, dtype="float32")
    fr = np.sqrt(np.convolve(audio**2, np.ones(3200)/3200, mode="valid")[::3200])
    print(name, "noise floor dB (5/50/95):", np.round(20*np.log10(np.percentile(fr, [5, 50, 95]) + 1e-9), 1), "peak", round(float(np.abs(audio).max()), 2))
    for chunk, start, end in sl.slice(audio):
        m = np.abs(chunk).max()
        if m > 1: chunk = chunk / m
        chunk = (chunk / (np.abs(chunk).max() + 1e-9) * (0.9 * 0.25)) + (1 - 0.25) * chunk
        fn = f"data2/slices/{name}_{start:010d}.wav"; sf.write(fn, chunk, SR, subtype="PCM_16"); files.append(fn)
print("slices:", len(files))

script = [re.sub(r"^\d+\.\s*", "", l).strip() for l in open("record_script2.md", encoding="utf-8") if re.match(r"^\d+\.\s", l)]
norm = lambda s: re.sub(r"[^가-힣a-z]", "", s.lower())
N = [norm(s) for s in script]
model = WhisperModel("small", device="cpu", compute_type="int8")
rows, ptr = [], 0
for i, path in enumerate(files):
    segs, _ = model.transcribe(path, language="ko", beam_size=5)
    w = " ".join(s.text.strip() for s in segs).strip()
    best = (0.0, None, None)
    for st in range(max(0, ptr - 4), min(len(script), ptr + 5)):
        for k in range(1, 4):
            if st + k > len(script): break
            r = difflib.SequenceMatcher(None, norm(w), "".join(N[st:st + k])).ratio()
            if r > best[0] + 1e-9: best = (r, st, k)
    r, st, k = best
    if r >= 0.8: ptr = max(ptr, st + k)
    rows.append(dict(i=i, path=path, dur=sf.info(path).duration, r=r, st=st, k=k, whisper=w))

# 마지막 테이크 우선: 뒤에서부터 보며 이미 채택된 문장과 겹치면 버림
covered, sel = set(), []
for row in reversed(rows):
    if row["r"] < 0.8: continue
    span = set(range(row["st"], row["st"] + row["k"]))
    if span & covered: row["dup"] = True; continue
    covered |= span; sel.append(row)
sel.sort(key=lambda x: x["i"])
with open("data2/transcripts.tsv", "w", encoding="utf-8") as f:
    f.write("file\tdur\tratio\tspan\tstatus\twhisper\n")
    for x in rows:
        status = "KEEP" if x in sel else ("DUP-earlier-take" if x.get("dup") else "LOWMATCH")
        f.write(f"{os.path.basename(x['path'])}\t{x['dur']:.1f}\t{x['r']:.2f}\t{x['st']+1}-{x['st']+x['k']}\t{status}\t{x['whisper']}\n")
with open("data2/selected.tsv", "w", encoding="utf-8") as f:
    for x in sel: f.write(f"{os.path.basename(x['path'])}\t{' '.join(script[x['st']:x['st']+x['k']])}\t{x['r']:.2f}\n")
miss = [n + 1 for n in range(len(script)) if n not in covered]
tot = sum(x["dur"] for x in sel)
print(f"slices {len(rows)} keep {len(sel)} ({tot:.0f}s={tot/60:.1f}min) dup {sum(1 for x in rows if x.get('dup'))} lowmatch {sum(1 for x in rows if x['r']<0.8)}")
print("script sentences not covered:", miss)
