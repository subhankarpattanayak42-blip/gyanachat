#!/bin/bash
# Watcher: polls checkpoint. When iter >= 15000 and no training process running,
# triggers fine-tuning automatically.

echo "[finetune-watcher] Starting..."
cd /Users/subhankar/gyanachat || exit 1

while true; do
  sleep 30

  # Check if any training is currently running
  if pgrep -f "gyanachat/train\.py" > /dev/null; then
    continue  # training still active, keep waiting
  fi

  # Check checkpoint iteration
  iter=$(python3 -c "
import torch, sys
try:
  ckpt = torch.load('checkpoints/ckpt.pt', map_location='cpu', weights_only=False)
  print(ckpt.get('iter_num', 0))
except Exception as e:
  print(0)
" 2>/dev/null)

  if [ "$iter" -ge 15000 ] 2>/dev/null; then
    echo "[finetune-watcher] Mega training done (iter $iter). Starting fine-tuning..."

    python3 finetune.py \
      --pretrained checkpoints/ckpt.pt \
      --data_dir data/chat_processed \
      --out_dir checkpoints \
      --iters 2000 \
      --lr 1e-4 \
      --batch_size 8 \
      --block_size 256

    echo "[finetune-watcher] Fine-tuning complete. Switch API to ckpt_finetuned.pt to use it."
    exit 0
  fi
done
