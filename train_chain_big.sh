#!/bin/bash
# Auto-chain: wait for training PID, then start FRESH bigger-model training
PID=$1
shift

echo "[chainer-big] Watching PID $PID..."
while kill -0 "$PID" 2>/dev/null; do
  sleep 15
done

echo "[chainer-big] Small-model training done. Starting BIG model training..."
cd /Users/subhankar/gyanachat || exit 1

# Save old checkpoint so we don't accidentally resume from small model
mv checkpoints/ckpt.pt "checkpoints/ckpt_small_$(date +%m%d_%H%M).pt" 2>/dev/null || true

# Fresh big-model training on same BPE data
python3 gyanachat/train.py \
  --no-resume \
  --data_dir data/processed \
  --out_dir checkpoints \
  --max_iters 10000 \
  --batch_size 6 \
  --n_layer 6 \
  --n_head 8 \
  --n_embd 512 \
  --lr 2e-4 \
  --block_size 256

echo "[chainer-big] Big model training complete."
