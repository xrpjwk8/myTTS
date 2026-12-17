"""기존(p1~4) + 신규(p5~8) 합쳐서 data/sovits_train_v2 (+zip) 생성."""
import os, shutil, soundfile as sf
OLD = "data/sovits_train"; NEW = "data2/slices"; OUT = "data/sovits_train_v2"
DROP = {"p6_0000664960.wav"}  # '모이는/보이는' 불명확
MANUAL = {  # 쪼개진 문장·숫자 문장은 medium Whisper로 확인한 텍스트
    "p6_0003303360.wav": "팔월 이십오 일에 시월 삼십일 일까지 일정을 확인해요.",
    "p8_0001130240.wav": "좋은 데이터를 만드는 가장 쉬운 방법은 조용한 곳에서,",
    "p8_0001270080.wav": "같은 마이크로, 일정한 거리를 유지하며 녹음을 하는 거예요.",
    "p8_0003959680.wav": "비가 오는 날에는 창밖을 바라보면서 따뜻한 차를 마시고,",
    "p8_0004118400.wav": "좋아하는 책을 천천히 읽는 시간이 참 좋아요.",
    "p7_0002312320.wav": "그럼 내일 아홉 시에 만나요. 늦지 마세요!",  # '아침' 생략하고 읽음
}
shutil.rmtree(OUT, ignore_errors=True); os.makedirs(f"{OUT}/wavs")
lines = [l.rstrip("\n") for l in open(f"{OLD}/train.list", encoding="utf-8") if l.strip()]
for l in lines: shutil.copy(f"{OLD}/wavs/{l.split('|')[0]}", f"{OUT}/wavs/")
new = {}
for l in open("data2/selected.tsv", encoding="utf-8"):
    f, t, r = l.rstrip("\n").split("\t"); new[f] = t.strip()
new.update(MANUAL)
for f in DROP: new.pop(f, None)
for f, t in sorted(new.items()):
    shutil.copy(f"{NEW}/{f}", f"{OUT}/wavs/{f}"); lines.append(f"{f}|me|KO|{t}")
open(f"{OUT}/train.list", "w", encoding="utf-8").write("\n".join(lines) + "\n")
d = [sf.info(f"{OUT}/wavs/{l.split('|')[0]}").duration for l in lines]
print(f"old {len(lines)-len(new)} + new {len(new)} = {len(lines)} clips, {sum(d):.0f}s ({sum(d)/60:.1f}min), min {min(d):.1f} max {max(d):.1f}")
