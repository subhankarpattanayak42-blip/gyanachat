"""Fine-tune v3.5: start from FINETUNED v1 checkpoint + clean v3 data."""

import os
import sys
import torch
import math

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gyanachat.model import GyanaGPT
from gyanachat.bpe_tokenizer import BPETokenizer


def finetune_v35(pretrained: str, data_dir: str, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    device = "cpu"

    tok = BPETokenizer.load(os.path.join(data_dir, "tokenizer.json"))
    data = torch.load(os.path.join(data_dir, "data.pt"))
    n = int(0.9 * len(data))
    train, val = data[:n], data[n:]
    print(f"v3.5 tokens: {len(data):,} (train {len(train):,}, val {len(val):,})")

    ckpt = torch.load(pretrained, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    cfg.block_size = 128
    cfg.batch_size = 8
    cfg.learning_rate = 3e-5
    cfg.min_lr = 5e-6
    cfg.warmup_iters = 30
    cfg.eval_interval = 100
    cfg.lr_decay_iters = 1000
    cfg.vocab_size = tok.vocab_size

    model = GyanaGPT(cfg).to(device)
    model.load_state_dict(ckpt["model"], strict=False)
    print(f"Params: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    opt = model.configure_optimizers(weight_decay=0.1, learning_rate=cfg.learning_rate, betas=(0.9, 0.99))

    it, best = 0, float("inf")

    def get_batch(split):
        d = train if split == "train" else val
        ix = torch.randint(len(d) - cfg.block_size, (cfg.batch_size,))
        x = torch.stack([d[i : i + cfg.block_size] for i in ix])
        y = torch.stack([d[i + 1 : i + cfg.block_size + 1] for i in ix])
        return x.to(device), y.to(device)

    @torch.no_grad()
    def est_loss():
        model.eval()
        out = {}
        for split in ["train", "val"]:
            losses = torch.zeros(20)
            for k in range(len(losses)):
                X, Y = get_batch(split)
                _, loss = model(X, Y)
                losses[k] = loss.item()
            out[split] = losses.mean()
        model.train()
        return out

    model.train()
    while it < 1000:
        if it % cfg.eval_interval == 0:
            L = est_loss()
            print(f"FT35 {it}: train {L['train']:.4f}, val {L['val']:.4f}")
            if L["val"] < best:
                best = L["val"]
                torch.save({"model": model.state_dict(), "config": cfg, "iter_num": it, "best_val": best},
                           os.path.join(out_dir, "ckpt_finetuned_v35.pt"))
                print(f"  -> saved (val {best:.4f})")

        if it < cfg.warmup_iters:
            lr = cfg.learning_rate * it / cfg.warmup_iters
        else:
            decay = (it - cfg.warmup_iters) / (cfg.lr_decay_iters - cfg.warmup_iters)
            lr = cfg.min_lr + 0.5 * (1 + math.cos(math.pi * decay)) * (cfg.learning_rate - cfg.min_lr)

        for pg in opt.param_groups:
            pg["lr"] = lr

        xb, yb = get_batch("train")
        _, loss = model(xb, yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        it += 1

    print(f"Done. Best val: {best:.4f}")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--pretrained", default="checkpoints/ckpt_finetuned.pt")
    p.add_argument("--data_dir", default="data/chat_processed_v3")
    p.add_argument("--out_dir", default="checkpoints")
    a = p.parse_args()
    finetune_v35(a.pretrained, a.data_dir, a.out_dir)
