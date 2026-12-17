import json, urllib.request, subprocess, re, difflib
from faster_whisper import WhisperModel
m = WhisperModel("small", device="cpu", compute_type="int8")
S = "어떻게 들리는지 한번 들어보세요. 이걸 어떻게 해야 할지 모르겠어요. 그렇게 말하면 어떡해요?"
norm = lambda s: re.sub(r"[^가-힣]", "", s)
def tts(text, **kw):
    req = urllib.request.Request("http://127.0.0.1:8000/tts", json.dumps(dict(text=text, **kw)).encode(), {"Content-Type": "application/json"})
    return urllib.request.urlopen(req).read()
def score(label, text, **kw):
    f = f"outputs/diag/{label}.wav"; open(f, "wb").write(tts(text, **kw))
    hyp = "".join(x.text for x in m.transcribe(f, language="ko")[0])
    n = hyp.count("어떻게"), hyp.count("어떡")
    print(f"{label:28s} 어떻게={n[0]}/2 어떡해={n[1]}/1 | {hyp[:60]}", flush=True)
for seed in (1, 2, 3):
    score(f"base_seed{seed}", S, seed=seed)
for t in (0.5, 0.65):
    score(f"temp{t}", S, temperature=t)
score("phonetic", S.replace("어떻게", "어떠케").replace("어떡해", "어떠캐").replace("그렇게", "그러케"))
score("speed0.9", S, speed=0.9)
