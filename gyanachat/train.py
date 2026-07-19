"""Training script for GyanaChat — BPE version."""

import os
import time
import math
import argparse
import torch

from gyanachat.model import GyanaGPT
from gyanachat.bpe_tokenizer import BPETokenizer
from gyanachat.data import prepare_bpe_data
from gyanachat.config import GyanaConfig


def get_lr(it, warmup_iters, lr_decay_iters, learning_rate, min_lr):
    if it < warmup_iters:
        return learning_rate * it / warmup_iters
    if it > lr_decay_iters:
        return min_lr
    decay_ratio = (it - warmup_iters) / (lr_decay_iters - warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (learning_rate - min_lr)


def train(config: GyanaConfig, data_dir: str, out_dir: str, resume: bool = True):
    os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(1337)

    tokenizer = BPETokenizer.load(os.path.join(data_dir, 'tokenizer.json'))
    config.vocab_size = tokenizer.vocab_size

    data_path = os.path.join(data_dir, 'data.pt')
    data = torch.load(data_path)

    n = int(0.9 * len(data))
    train_data = data[:n]
    val_data = data[n:]

    model = GyanaGPT(config).to(config.device)
    print(f"Model params: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    optimizer = model.configure_optimizers(weight_decay=0.1, learning_rate=config.learning_rate, betas=(0.9, 0.99))

    iter_num = 0
    best_val_loss = float('inf')
    ckpt_file = os.path.join(out_dir, 'ckpt.pt')

    # Resume from checkpoint if available
    if resume and os.path.exists(ckpt_file):
        print(f"Resuming from checkpoint: {ckpt_file}")
        checkpoint = torch.load(ckpt_file, map_location=config.device, weights_only=False)
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        iter_num = checkpoint.get('iter_num', 0)
        best_val_loss = checkpoint.get('best_val_loss', float('inf'))
        print(f"  -> Resumed at iteration {iter_num}, best val loss {best_val_loss:.4f}")

    t0 = time.time()

    def get_batch(split):
        d = train_data if split == 'train' else val_data
        ix = torch.randint(len(d) - config.block_size, (config.batch_size,))
        x = torch.stack([d[i:i + config.block_size] for i in ix])
        y = torch.stack([d[i + 1:i + config.block_size + 1] for i in ix])
        x, y = x.to(config.device), y.to(config.device)
        return x, y

    @torch.no_grad()
    def estimate_loss():
        out = {}
        model.eval()
        for split in ['train', 'val']:
            losses = torch.zeros(config.eval_iters)
            for k in range(config.eval_iters):
                X, Y = get_batch(split)
                _, loss = model(X, Y)
                losses[k] = loss.item()
            out[split] = losses.mean()
        model.train()
        return out

    model.train()
    while True:
        lr = get_lr(iter_num, config.warmup_iters, config.lr_decay_iters, config.learning_rate, config.min_lr)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

        if iter_num % config.eval_interval == 0 or iter_num == 0:
            losses = estimate_loss()
            t1 = time.time()
            print(f"Step {iter_num}: train {losses['train']:.4f}, val {losses['val']:.4f}, lr {lr:.6f}, time {(t1-t0):.1f}s")
            t0 = t1
            if losses['val'] < best_val_loss:
                best_val_loss = losses['val']
                checkpoint = {
                    'model': model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'config': config,
                    'iter_num': iter_num,
                    'best_val_loss': best_val_loss,
                }
                torch.save(checkpoint, os.path.join(out_dir, 'ckpt.pt'))
                print(f"  -> saved checkpoint (val {best_val_loss:.4f})")

        if iter_num >= config.max_iters:
            break

        xb, yb = get_batch('train')
        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        optimizer.step()

        iter_num += 1

    print(f"Training complete. Best val loss: {best_val_loss:.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default='data/processed')
    parser.add_argument('--out_dir', type=str, default='checkpoints')
    parser.add_argument('--max_iters', type=int, default=5000)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--n_layer', type=int, default=4)
    parser.add_argument('--n_head', type=int, default=4)
    parser.add_argument('--n_embd', type=int, default=256)
    parser.add_argument('--block_size', type=int, default=256)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--no-resume', action='store_true', help='Start from scratch even if checkpoint exists')
    args = parser.parse_args()

    config = GyanaConfig()
    config.max_iters = args.max_iters
    config.batch_size = args.batch_size
    config.n_layer = args.n_layer
    config.n_head = args.n_head
    config.n_embd = args.n_embd
    config.block_size = args.block_size
    config.lr_decay_iters = args.max_iters
    config.learning_rate = args.lr
    config.warmup_iters = min(200, args.max_iters // 10)
    config.eval_interval = max(100, args.max_iters // 10)

    train(config, args.data_dir, args.out_dir, resume=not args.no_resume)


if __name__ == '__main__':
    main()
