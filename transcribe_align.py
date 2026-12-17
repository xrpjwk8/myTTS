"""슬라이스 전사(Whisper) + 녹음 대본과 순서대로 정렬해 교정. 결과: data/transcripts.tsv"""
import glob, re, difflib, os
from faster_whisper import WhisperModel
import soundfile as sf

script = [re.sub(r"^\d+\.\s*", "", l).strip() for l in open("record_script.md", encoding="utf-8") if re.match(r"^\d+\.\s", l)]
norm = lambda s: re.sub(r"[^0-9a-zA-Z가-힣]", "", s)
N = [norm(s) for s in script]

model = WhisperModel("small", device="cpu", compute_type="int8")
rows, ptr = [], 0
for path in sorted(glob.glob("data/slices/*.wav"), key=lambda p: (os.path.basename(p)[:2], os.path.basename(p))):
    segs, _ = model.transcribe(path, language="ko", beam_size=5)
    w = " ".join(s.text.strip() for s in segs).strip()
    best = (0.0, None, None)
    for start in range(max(0, ptr - 1), min(len(script), ptr + 4)):
        for k in range(1, 5):
            if start + k > len(script): break
            r = difflib.SequenceMatcher(None, norm(w), "".join(N[start:start + k])).ratio()
            if r > best[0]: best = (r, start, k)
    r, st, k = best
    if r >= 0.75:
        text, src, ptr = " ".join(script[st:st + k]), "script", st + k
    else:
        text, src = w, "whisper"
    dur = sf.info(path).duration
    rows.append((path, dur, src, r, text, w))
with open("data/transcripts.tsv", "w", encoding="utf-8") as f:
    f.write("file\tdur\tsource\tratio\ttext\twhisper\n")
    for p, d, s, r, t, w in rows: f.write(f"{p}\t{d:.1f}\t{s}\t{r:.2f}\t{t}\t{w}\n")
n_s = sum(r[2] == "script" for r in rows)
print(f"{len(rows)} slices, script-matched {n_s}, need review {len(rows)-n_s}, script sentences covered up to #{ptr}/{len(script)}")
for p, d, s, r, t, w in rows:
    if s != "script": print(f"REVIEW {os.path.basename(p)} ({d:.1f}s, best {r:.2f}): whisper='{w}'")
