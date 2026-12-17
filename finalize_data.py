"""교정 반영 + 학습 목록(.list) 생성 + Colab용 폴더 정리."""
import csv, os, shutil
import soundfile as sf

DROP = {"p1_0000280000.wav", "p1_0000477440.wav", "p3_0001918720.wav"}
FIX = {
    "p1_0002417920.wav": "잠깐만요, 전화 좀 받고 올게요. 네, 여보세요?",
    "p1_0002578880.wav": "아, 안녕하세요. 네, 지금 괜찮아요. 그럼 이따가 다시 연락드릴게요. 좋은 하루 보내세요.",
    "p3_0000650880.wav": "저는 삼 년 전부터 이 동네에서 살고 있어요. 전화번호는 공일공의 일이삼사, 오육칠팔이에요.",
}
OUT = "data/sovits_train"
shutil.rmtree(OUT, ignore_errors=True); os.makedirs(f"{OUT}/wavs")
rows = list(csv.DictReader(open("data/transcripts.tsv", encoding="utf-8"), delimiter="\t"))
lines, total = [], 0.0
for r in rows:
    name = os.path.basename(r["file"])
    if name in DROP: continue
    text = FIX.get(name, r["text"]).strip()
    shutil.copy(r["file"], f"{OUT}/wavs/{name}")
    lines.append(f"{name}|me|KO|{text}"); total += sf.info(r["file"]).duration
open(f"{OUT}/train.list", "w", encoding="utf-8").write("\n".join(lines) + "\n")
print(f"{len(lines)} clips, {total:.0f}s ({total/60:.1f}min) -> {OUT}/train.list")
