"""Modal GPU training for GyanaChat big model.
Usage: modal run modal_train.py
"""

import os
import sys
import modal
from pathlib import Path

# Ensure Modal sees the gyanachat package
app = modal.App("gyanachat-train")

# Persistent volume to cache data across runs
vol = modal.Volume.from_name("gyanachat-data", create_if_missing=True)

# PyTorch + GPU image
image = (
    modal.Image.debian_slim()
    .pip_install("torch", "tiktoken", "numpy", "tqdm")
)

@app.function(
    image=image,
    gpu="T4",  # ~48M params fits easily on a T4
    timeout=60 * 60,  # 1 hour max
    volumes={"/data": vol},  # persistent volume mount
)
def train_big_model(
    max_iters: int = 10000,
    n_layer: int = 6,
    n_head: int = 8,
    n_embd: int = 512,
    block_size: int = 256,
    batch_size: int = 128,
    lr: float = 2e-4,
):
    """Train GyanaChat big model on GPU. Uploads result to volume + returns checkpoint bytes."""
    import torch

    # Push gyanachat code into Python path
    sys.path.insert(0, "/data")
    from gyanachat.model import GyanaGPT
    from gyanachat.bpe_tokenizer import BPETokenizer
    from gyanachat.data import prepare_bpe_data
    from gyanachat.config import GyanaConfig
    from gyanachat.train import train as run_train

    data_dir = "/data/processed"
    out_dir = "/data/checkpoints"
    raw_path = "/data/raw/combined.txt"

    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)

    # Prepare BPE data (only if not already there)
    tokenizer_path = os.path.join(data_dir, "tokenizer.json")
    if not os.path.exists(tokenizer_path):
        assert os.path.exists(raw_path), f"Raw data missing: {raw_path}"
        tokenizer, data = prepare_bpe_data(raw_path, data_dir)
    else:
        print("BPE data already cached on volume")

    config = GyanaConfig()
    config.max_iters = max_iters
    config.lr_decay_iters = max_iters
    config.warmup_iters = min(300, max_iters // 10)
    config.eval_interval = max(200, max_iters // 10)
    config.batch_size = batch_size
    config.n_layer = n_layer
    config.n_head = n_head
    config.n_embd = n_embd
    config.block_size = block_size
    config.learning_rate = lr
    config.device = "cuda"
    config.grad_clip = 1.0
    config.min_lr = lr / 10

    print(f"Training BIG model: {n_layer}L/{n_head}H/{n_embd}D, {max_iters} iters, batch={batch_size} on GPU")
    run_train(config, data_dir, out_dir, resume=False)

    # Load and return checkpoint bytes for download
    ckpt_path = os.path.join(out_dir, "ckpt.pt")
    with open(ckpt_path, "rb") as f:
        return f.read()


@app.local_entrypoint
def main():
    """Entrypoint: trains on GPU and writes checkpoint back to local disk."""
    print("Uploading local data to Modal volume...")
    local_ckpt = Path("checkpoints") / "ckpt.pt"
    if local_ckpt.exists():
        local_ckpt.rename(f"checkpoints/ckpt_small_{modal.local.now().strftime('%m%d_%H%M')}.pt")

    print("Training GyanaChat BIG model on Modal GPU...")
    ckpt_bytes = train_big_model.remote()

    # Write checkpoint back locally so API auto-reloads
    out_path = Path("checkpoints") / "ckpt.pt"
    out_path.parent.mkdir(exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(ckpt_bytes)

    size_mb = out_path.stat().st_size / 1e6
    print(f"✅ Checkpoint saved to {out_path} ({size_mb:.1f} MB)")
    print(f"   API at http://localhost:5000 will auto-reload it.")
