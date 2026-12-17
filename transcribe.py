"""참조 음성 전사 (faster-whisper). usage: python transcribe.py my_voice.wav"""
import sys
from faster_whisper import WhisperModel

m = WhisperModel("small", device="cpu", compute_type="int8")
segs, info = m.transcribe(sys.argv[1], language="ko", beam_size=5, vad_filter=False)
for s in segs:
    print(f"{s.start:6.2f} {s.end:6.2f} ({s.end - s.start:4.1f}s) {s.text.strip()}")
