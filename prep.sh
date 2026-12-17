#!/usr/bin/env bash
# 녹음 파일을 24kHz 모노 wav로 변환 + 앞뒤 무음만 제거 + 볼륨 정규화
# usage: ./prep.sh input.m4a my_voice.wav
set -euo pipefail
in="$1"; out="${2:-my_voice.wav}"
trim="silenceremove=start_periods=1:start_threshold=-45dB:start_silence=0.15"
ffmpeg -y -loglevel error -i "$in" -ac 1 -ar 24000 \
  -af "${trim},areverse,${trim},areverse,loudnorm=I=-20:TP=-2" \
  "$out"
echo "saved $out ($(ffprobe -v error -show_entries format=duration -of csv=p=0 "$out")s)"
