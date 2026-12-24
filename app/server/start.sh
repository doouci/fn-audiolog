#!/bin/bash
set -e
mkdir -p /data/logs "${AUDIOLOG_SUMMARY_ROOT:-/summary}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
AUDIOLOG_LIVE="${AUDIOLOG_LIVE:-0}"

# 实时听写引擎（默认关闭：整段 Qwen3-ASR 批量转写承担识别，关掉可省约 2.5GB 内存）
if [ "$AUDIOLOG_LIVE" = "1" ]; then
  WLK_BACKEND="${WLK_BACKEND:-funasr}"
  WLK_LANGUAGE="${WLK_LANGUAGE:-zh}"
  WLK_EXTRA="${WLK_EXTRA:---diarization}"
  nohup wlk --host 127.0.0.1 --port 8001 \
      --backend funasr --language "$WLK_LANGUAGE" --pcm-input $WLK_EXTRA \
      > /data/logs/wlk.log 2>&1 &
fi

# 统一网关：监听挂载进来的 Unix Socket（${GATEWAY_SOCKET}，通常是 /app/target/app.sock）
if [ -n "$GATEWAY_SOCKET" ]; then
  rm -f "$GATEWAY_SOCKET"
  uvicorn main:app --uds "$GATEWAY_SOCKET" --log-level info &
  pid=$!
  for i in $(seq 1 60); do
    if [ -S "$GATEWAY_SOCKET" ]; then
      chmod 666 "$GATEWAY_SOCKET" 2>/dev/null || true
      break
    fi
    sleep 0.2
  done
  wait $pid
else
  exec uvicorn main:app --host 0.0.0.0 --port 8000 --log-level info
fi
