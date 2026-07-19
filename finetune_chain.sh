#!/bin/bash
# Auto-chain: wait for continued pretraining → then fine-tune on chat
PID=$1
shift
FT_ARGS="$@"

echo "[chainer-ft] Watching PID $PID..."
while kill -0 "$PID" 2>/dev/null; do
  sleep 30
done

echo "[chainer-ft] Continued pretraining done. Starting fine-tuning..."
cd /Users/subhankar/gyanachat || exit 1
python3 -m gyanachat.finetune $FT_ARGS
echo "[chainer-ft] Fine-tuning complete."