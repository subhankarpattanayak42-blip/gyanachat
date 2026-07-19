#!/bin/bash
# Auto-chain: wait for first training PID, then resume training
PID=$1
shift

echo "[chainer] Watching PID $PID..."
while kill -0 "$PID" 2>/dev/null; do
  sleep 15
done

echo "[chainer] Training done. Starting next chunk..."
cd /Users/subhankar/gyanachat || exit 1
python3 gyanachat/train.py "$@"
echo "[chainer] Next chunk complete."
