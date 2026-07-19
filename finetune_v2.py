"""Conservative fine-tuning script for GyanaChat v2.
Lower LR, fewer iters, more data → better generalization, less memorization.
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


def finetune_v2(
    pretrained: str,
    data_dir: str,
    out_dir: str,
    iters: int = 800,
    lr: float = 5e-5,
    batch_size: int = 12,
    block_size: int = 128,
    val_ratio: float = 0.05,
):
    os.makedirs(out_dir, exist_ok=True)
    device = "cpu"

    tokenizer = BPETokenizer.load(os.path.join(data_dir, "tokenizer.json"))
    data = torch.load(os.path.join(data_dir, "data.pt"))
    n = int((1 - val_ratio) * len(data))
    train_data = data[:n]
    val_data = data[n:]
    print(f"V2 chat tokens: {len(data):,} (train {len(train_data):,}, val {len(val_data):,})")

    print(f"Loading pretrained: {pretrained}")
    pretrained = torch.load(pretrained, map_location=device, weights_only=False)
    cfg = pretrained["config"]
    cfg.block_size = block_size
    cfg.max_iters = iters
    cfg.batch_size = batch_size
    cfg.learning_rate = lr
    cfg.min_lr = lr / 20
    cfg.warmup_iters = min(50, iters // 10)
    cfg.eval_interval = max(50, iters // 10)
    cfg.lr_decay_iters = iters
    cfg.vocab_size = tokenizer.vocab_size

    model = GyanaGPT(cfg).to(device)
    # Load pretrained weights but don't freeze anything — we want adaptation
    model.load_state_dict(pretrained["model"], strict=False)
    print(f"Params: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    optimizer = model.configure_optimizers(
        weight_decay=0.1, learning_rate=lr, betas=(0.9, 0.99)
    )

    iter_num = 0
    best_val = float("inf")

    def get_batch(split):
        d = train_data if split == "train" else val_data
        ix = torch.randint(len(d) - block_size, (batch_size,))
        x = torch.stack([d[i : i + block_size] for i in ix])
        y = torch.stack([d[i + 1 : i + block_size + 1] for i in ix])
        return x.to(device), y.to(device)

    @torch.no_grad()
    def estimate_loss():
        out = {}
        model.eval()
        for split in ["train", "val"]:
            losses = torch.zeros(min(30, max(1, len(val_data) // block_size)))
            for k in range(len(losses)):
                X, Y = get_batch(split)
                _, loss = model(X, Y)
                losses[k] = loss.item()
            out[split] = losses.mean()
        model.train()
        return out

    model.train()
    t0 = __import__("time").time()

    while True:
        # Cosine decay with short warmup
        if iter_num < cfg.warmup_iters:
            lr_now = lr * iter_num / cfg.warmup_iters
        else:
            decay_ratio = (iter_num - cfg.warmup_iters) / (cfg.lr_decay_iters - cfg.warmup_iters)
            coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
            lr_now = cfg.min_lr + coeff * (lr - cfg.min_lr)

        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        if iter_num % cfg.eval_interval == 0 or iter_num == 0:
            losses = estimate_loss()
            t1 = __import__("time").time()
            print(f"FT {iter_num}: train {losses['train']:.4f}, val {losses['val']:.4f}, lr {lr_now:.6f}, time {(t1-t0):.1f}s")
            t0 = t1
            if losses["val"] < best_val:
                best_val = losses["val"]
                torch.save({
                    "model": model.state_dict(),
                    "config": cfg,
                    "iter_num": iter_num,
                    "best_val_loss": best_val,
                }, os.path.join(out_dir, "ckpt_finetuned_v2.pt"))
                print(f"  -> saved (val {best_val:.4f})")

        if iter_num >= iters:
            break

        xb, yb = get_batch("train")
        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        iter_num += 1

    print(f"Done. Best val: {best_val:.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pretrained", type=str, default="checkpoints/ckpt.pt")
    parser.add_argument("--data_dir", type=str, default="data/chat_processed_v2")
    parser.add_argument("--out_dir", type=str, default="checkpoints")
    parser.add_argument("--iters", type=int, default=800)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--batch_size", type=int, default=12)
    parser.add_argument("--block_size", type=int, default=128)
    args = parser.parse_args()

    if not os.path.exists(os.path.join(args.data_dir, "data.pt")):
        print("Tokenizing chat data...")
        from gyanachat.data import prepare_bpe_data
        os.makedirs(args.data_dir, exist_ok=True)
        prepare_bpe_data("data/raw/chat_corpus_v2.txt", args.data_dir)

    finetune_v2(**vars(args))


if __name__ == "__main__":
    main()
