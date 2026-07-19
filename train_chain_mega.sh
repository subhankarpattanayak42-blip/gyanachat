#!/bin/bash
# Wait for current training PID, then resume with MEGA data on same small model.
PID=$1

echo "[mega-chainer] Watching PID $PID..."
while kill -0 "$PID" 2>/dev/null; do
  sleep 20
done

echo "[mega-chainer] Current training done. Resuming with MEGA data (1.9M tokens)..."
cd /Users/subhankar/gyanachat || exit 1

# Resume from checkpoint, same small model, but now data/processed has MEGA data
python3 gyanachat/train.py \
  --data_dir data/processed \
  --out_dir checkpoints \
  --max_iters 15000 \
  --batch_size 8 \
  --n_layer 4 \
  --n_head 4 \
  --n_embd 256 \
  --lr 3e-4 \
  --block_size 128

echo "[mega-chainer] MEGA run complete."
