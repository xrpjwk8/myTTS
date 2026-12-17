import glob, re, difflib, os
from faster_whisper import WhisperModel
texts = {
 "t1": "내일 아침에는 일찍 일어나서 산책을 하고, 점심에는 친구들과 맛있는 파스타를 먹을 계획이에요.",
 "t2": "이 프로젝트는 제 목소리를 학습한 모델로, 입력한 글을 자연스러운 음성으로 읽어 줍니다. 생각보다 훨씬 잘 되는 것 같아요.",
 "t3": "혹시 지금 몇 시인지 알려주실 수 있나요? 오늘은 정말 정신없는 하루였어요!",
}
norm = lambda s: re.sub(r"[^가-힣a-z0-9]", "", s.lower())
m = WhisperModel("small", device="cpu", compute_type="int8")
res = {}
for f in sorted(glob.glob("outputs/ft2/*.wav")):
    name = os.path.basename(f)[:-4]; s, g, k = name.split("__")
    hyp = "".join(x.text for x in m.transcribe(f, language="ko")[0])
    ref = norm(texts[k]); h = norm(hyp)
    cer = 1 - difflib.SequenceMatcher(None, ref, h).ratio()
    res.setdefault((s, g), []).append(cer)
    print(name, f"{cer:.2f}", hyp[:50], flush=True)
print()
for k, v in res.items(): print(k, f"mean CER {sum(v)/len(v):.3f}")
