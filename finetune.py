"""Fine-tune GyanaChat on chat-formatted data starting from a pre-trained checkpoint.

Usage:
    python3 finetune.py --pretrained checkpoints/ckpt.pt --data_dir data/chat_processed --iters 2000 --lr 1e-4
"""

import os
import sys
import torch
import math
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gyanachat.model import GyanaGPT
from gyanachat.bpe_tokenizer import BPETokenizer
from gyanachat.config import GyanaConfig


def get_lr(it, warmup_iters, lr_decay_iters, learning_rate, min_lr):
    if it < warmup_iters:
        return learning_rate * it / warmup_iters
    if it > lr_decay_iters:
        return min_lr
    decay_ratio = (it - warmup_iters) / (lr_decay_iters - warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (learning_rate - min_lr)


def finetune(
    pretrained_path: str,
    data_dir: str,
    out_dir: str,
    iters: int = 2000,
    lr: float = 1e-4,
    batch_size: int = 8,
    block_size: int = 256,
    val_ratio: float = 0.05,
):
    os.makedirs(out_dir, exist_ok=True)
    device = "cpu"

    # Load tokenizer
    tokenizer = BPETokenizer.load(os.path.join(data_dir, "tokenizer.json"))

    # Load dataset
    data = torch.load(os.path.join(data_dir, "data.pt"))
    n = int((1 - val_ratio) * len(data))
    train_data = data[:n]
    val_data = data[n:]
    print(f"Chat tokens: {len(data):,} (train {len(train_data):,}, val {len(val_data):,})")

    # Load pretrained checkpoint
    print(f"Loading pretrained model from {pretrained_path}...")
    pretrained = torch.load(pretrained_path, map_location=device, weights_only=False)
    pretrained_config = pretrained["config"]
    pretrained_config.device = device
    # Override block_size for fine-tuning if chat needs longer context
    pretrained_config.block_size = block_size
    pretrained_config.max_iters = iters
    pretrained_config.lr_decay_iters = iters
    pretrained_config.eval_interval = max(100, iters // 10)
    pretrained_config.warmup_iters = min(100, iters // 10)
    pretrained_config.batch_size = batch_size
    pretrained_config.learning_rate = lr
    pretrained_config.min_lr = lr / 10
    pretrained_config.vocab_size = tokenizer.vocab_size

    model = GyanaGPT(pretrained_config).to(device)
    model.load_state_dict(pretrained["model"], strict=False)
    print(f"Model params: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    # Optimizer
    optimizer = model.configure_optimizers(
        weight_decay=0.1, learning_rate=lr, betas=(0.9, 0.99)
    )

    iter_num = 0
    best_val_loss = float("inf")

    def get_batch(split):
        d = train_data if split == "train" else val_data
        if len(d) <= block_size:
            raise ValueError(f"Dataset too small: {len(d)} <= {block_size}")
        ix = torch.randint(len(d) - block_size, (batch_size,))
        x = torch.stack([d[i : i + block_size] for i in ix])
        y = torch.stack([d[i + 1 : i + block_size + 1] for i in ix])
        return x.to(device), y.to(device)

    @torch.no_grad()
    def estimate_loss():
        out = {}
        model.eval()
        for split in ["train", "val"]:
            losses = torch.zeros(min(50, max(1, len(val_data) // block_size)))
            for k in range(len(losses)):
                try:
                    X, Y = get_batch(split)
                    _, loss = model(X, Y)
                    losses[k] = loss.item()
                except ValueError:
                    break
            out[split] = losses.mean() if losses.numel() > 0 else float("inf")
        model.train()
        return out

    model.train()
    t0 = __import__("time").time()

    while True:
        lr_now = get_lr(
            iter_num, pretrained_config.warmup_iters, pretrained_config.lr_decay_iters, lr, lr / 10
        )
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        if iter_num % pretrained_config.eval_interval == 0 or iter_num == 0:
            losses = estimate_loss()
            t1 = __import__("time").time()
            print(
                f"Finetune {iter_num}: train {losses['train']:.4f}, val {losses['val']:.4f}, "
                f"lr {lr_now:.6f}, time {(t1 - t0):.1f}s"
            )
            t0 = t1
            if losses["val"] < best_val_loss:
                best_val_loss = losses["val"]
                ckpt = {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "config": pretrained_config,
                    "iter_num": iter_num,
                    "best_val_loss": best_val_loss,
                }
                torch.save(ckpt, os.path.join(out_dir, "ckpt_finetuned.pt"))
                print(f"  -> saved finetuned checkpoint (val {best_val_loss:.4f})")

        if iter_num >= iters:
            break

        try:
            xb, yb = get_batch("train")
        except ValueError:
            print("Dataset exhausted. Stopping.")
            break

        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        iter_num += 1

    print(f"Fine-tuning complete. Best val loss: {best_val_loss:.4f}")
    print(f"Checkpoint: {os.path.join(out_dir, 'ckpt_finetuned.pt')}")


def main():
    parser = argparse.ArgumentParser(description="Fine-tune GyanaChat on chat data")
    parser.add_argument("--pretrained", type=str, default="checkpoints/ckpt.pt")
    parser.add_argument("--data_dir", type=str, default="data/chat_processed")
    parser.add_argument("--out_dir", type=str, default="checkpoints")
    parser.add_argument("--iters", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--block_size", type=int, default=256)
    args = parser.parse_args()

    assert os.path.exists(args.pretrained), f"Pretrained checkpoint not found: {args.pretrained}"

    # Ensure chat data is tokenized
    if not os.path.exists(os.path.join(args.data_dir, "data.pt")):
        print(f"Tokenizing chat data into {args.data_dir}...")
        from gyanachat.data import prepare_bpe_data
        os.makedirs(args.data_dir, exist_ok=True)
        prepare_bpe_data("data/raw/chat_corpus.txt", args.data_dir)

    finetune(
        args.pretrained,
        args.data_dir,
        args.out_dir,
        iters=args.iters,
        lr=args.lr,
        batch_size=args.batch_size,
        block_size=args.block_size,
    )


if __name__ == "__main__":
    main()
