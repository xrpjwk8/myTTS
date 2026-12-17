#!/bin/bash
# myTTS 서버 실행: 이미 떠 있으면 브라우저만 열고, 아니면 서버를 켠 뒤 준비되면 브라우저를 연다.
cd "$(dirname "$0")" || exit 1

URL="http://127.0.0.1:8000/"

if curl -s -o /dev/null "${URL}health"; then
  echo "서버가 이미 실행 중입니다. 브라우저를 엽니다."
  open -a "Google Chrome" "$URL"
  exit 0
fi

# 준비되면(모델 로드 30~40초) 브라우저 열기
(
  for _ in $(seq 1 120); do
    if curl -s -o /dev/null "${URL}health"; then
      open -a "Google Chrome" "$URL"
      exit 0
    fi
    sleep 1
  done
) &

echo "서버 시작 중... (종료: Ctrl+C)"
PYTORCH_ENABLE_MPS_FALLBACK=1 exec .venv-sovits/bin/python server.py
