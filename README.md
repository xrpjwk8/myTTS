# myTTS

내 목소리를 클로닝하는 미니 ElevenLabs. [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS) v2Pro를 내 음성 약 10분으로 파인튜닝하고, FastAPI 서버 + 웹 UI로 쓴다.

> 본인 목소리 전용. 타인 음성 복제 금지, 공유 시 AI 합성임을 표기.

## 실행

```bash
./run.sh          # 서버 시작 + 준비되면 Chrome으로 http://127.0.0.1:8000/ 열기
```

- 서버: `server.py` (FastAPI, `POST /tts`, `GET /refs`, `GET /health`), UI: `static/index.html`
- 추론은 Mac CPU, 문장당 약 3~4초
- 톤 레퍼런스(기본/차분/밝게)는 `models/me/config.json`의 `refs`

## 레포에 없는 것 (직접 준비)

음성 데이터와 모델 파일은 개인 데이터라 `.gitignore`로 제외했다.

- `GPT-SoVITS/`: `git clone https://github.com/RVC-Boss/GPT-SoVITS` + 사전학습 모델
- `.venv-sovits/`: Python 3.11 가상환경 (`requirements.lock.txt` 참고)
- `models/me/{sovits.pth,gpt.ckpt,config.json}`: 학습한 가중치
- `refs/*.wav`: 톤 레퍼런스 클립

## 학습 파이프라인

1. 대본 녹음: `record_script.md`(파트 1~4), `record_script2.md`(파트 5~8, ㅎ 받침·격음화·연음 위주)
2. 전처리: ffmpeg 32kHz mono → slicer → faster-whisper 전사 → 대본과 정렬(재녹음은 마지막 테이크만 사용)
   - 1차: `slice_data.py`, `transcribe_align.py`, `finalize_data.py` (순서대로)
   - 1차 자르기 설정: `python slice_data.py -40 4500 700 10 700` (무음 기준 dB, 최소 길이, 최소 무음 간격, hop, 남길 무음. 뒤 4개는 ms). 코드 기본값과 다르며, 값이 바뀌면 파일 이름이 달라져 `finalize_data.py`의 `DROP`/`FIX`가 적용되지 않음. 2차 `prep2.py`도 같은 값
   - `prep.sh`는 학습 파이프라인과 별개: 녹음 하나를 24kHz mono로 바꾸고 앞뒤 무음 제거·음량 정규화
   - 2차: `prep2.py`, `finalize_data2.py` (1차 59클립 + 2차 67클립 = 126클립, 9.9분)
3. 학습: Google Colab T4, GPT-SoVITS WebUI (`colab_train.ipynb` 참고)
   - SoVITS 8 epoch(batch 7), GPT 12 epoch(batch 7), v2Pro
4. 비교: `ft_compare.py`(조합 비교), `ft_cer.py`(Whisper CER), `ab_v2.py`(v1/v2 A/B)

## 기록

| 단계 | 내용 |
|---|---|
| 모델 선택 | XTTS-v2보다 GPT-SoVITS가 한국어 더 자연스러움 |
| 1차 학습 | 4.9분(59클립). 조합 비교 결과 SoVITS e8 + GPT e12가 실제 목소리와 가장 비슷. GPT=운율/억양, SoVITS=음색 |
| 문제 | "어떻게→어떠게"처럼 ㅎ 받침 발음이 뭉개짐. 시드/온도/표기 변경으로는 해결 안 됨, Whisper로도 검출 불가(귀로 판단) |
| 2차 학습 | 해당 발음 위주로 재녹음해 9.9분(126클립)으로 재학습. 발음이 훨씬 또렷해져 채택 |
| 현재 모델 | SoVITS e8 + GPT e12 (2차). 이전 모델은 `models/me_v1/`에 백업 |

## 팁

- 재녹음은 마지막 테이크만 쓰고, 고역통과(70Hz)로 저역 노이즈 제거
- Colab 무료 GPU 한도가 차면 계정별로 따로 계산됨
- 학습 후 Colab 런타임과 업로드한 음성 데이터는 삭제

## 후속 과제

- [ ] `server.py` 모델 선택 기능: `models/` 아래 폴더를 스캔해 UI 드롭다운으로 목소리를 고르고, 선택 시에만 모델을 다시 로드 (목소리를 2개 이상 쓰게 될 때)
- [ ] 긴 글을 문장 단위로 나눠 합성 후 이어 붙이기 (현재 입력 500자 제한)
