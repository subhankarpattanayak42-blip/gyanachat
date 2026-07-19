#!/bin/bash
# Full pipeline chainer: Phase 1 → Phase 2 → Phase 3
PID=$1

# Phase 2 config
P2_DATA="data/processed"
P2_OUT="checkpoints"
P2_ITERS=30000
P2_LR=1e-4

# Phase 3 config
P3_DATA="data/chat_only"
P3_OUT="checkpoints_finetune"
P3_ITERS=5000
P3_LR=5e-5
P3_FREEZE=2

cd /Users/subhankar/gyanachat || exit 1

echo "[chainer] Waiting for Phase 1 (PID $PID)..."
while kill -0 "$PID" 2>/dev/null; do sleep 60; done
echo "[chainer] Phase 1 done. Starting Phase 2..."

# Phase 2: continued pretrain on blended data
python3 -m gyanachat.train \
  --data_dir "$P2_DATA" \
  --out_dir "$P2_OUT" \
  --max_iters "$P2_ITERS" \
  --batch_size 8 --lr "$P2_LR" --block_size 128 \
  --n_layer 4 --n_head 4 --n_embd 256

echo "[chainer] Phase 2 done. Starting Phase 3..."

# Phase 3: fine-tune on chat-only
python3 -m gyanachat.finetune \
  --base_ckpt "$P2_OUT/ckpt.pt" \
  --data_dir "$P3_DATA" \
  --out_dir "$P3_OUT" \
  --max_iters "$P3_ITERS" \
  --batch_size 8 --lr "$P3_LR" --freeze_layers "$P3_FREEZE"

echo "[chainer] All phases complete!"
