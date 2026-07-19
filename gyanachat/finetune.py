"""Fine-tuning GyanaChat on chat-only data.
Loads the best continued-pretrained checkpoint and trains ONLY on chat data
with most layers frozen and a very low learning rate.
"""

import os
import time
import math
import torch
import argparse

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


def finetune(base_ckpt: str, data_dir: str, out_dir: str,
             max_iters: int = 10000, batch_size: int = 8,
             lr: float = 5e-5, block_size: int = 128,
             freeze_layers: int = 2):
    """
    freeze_layers: number of transformer blocks to freeze from beginning (bottom).
    For a 4-layer model, freeze_layers=2 means blocks 0,1 frozen, blocks 2,3 trainable.
    """
    os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(1337)

    # Load checkpoint from continued pretraining
    print(f"Loading base checkpoint: {base_ckpt}")
    checkpoint = torch.load(base_ckpt, map_location='cpu', weights_only=False)
    config = checkpoint['config']
    config.vocab_size = 50261  # BPE vocab
    config.batch_size = batch_size
    config.block_size = block_size
    config.device = 'cpu'

    tokenizer = BPETokenizer.load(os.path.join(data_dir, 'tokenizer.json'))

    # Load model
    model = GyanaGPT(config)
    model.load_state_dict(checkpoint['model'])
    print(f"Base model: {sum(p.numel() for p in model.parameters())/1e6:.2f}M params")

    # Freeze layers
    frozen_count = 0
    trainable_count = 0

    # Freeze embedding layers
    for name, param in model.transformer.wte.named_parameters():
        param.requires_grad = False
        frozen_count += param.numel()
    for name, param in model.transformer.wpe.named_parameters():
        param.requires_grad = False
        frozen_count += param.numel()

    # Freeze first N transformer blocks
    for i, block in enumerate(model.transformer.h):
        if i < freeze_layers:
            for param in block.parameters():
                param.requires_grad = False
                frozen_count += param.numel()
        else:
            for param in block.parameters():
                param.requires_grad = True
                trainable_count += param.numel()

    # Keep final layernorm and lm_head trainable (always)
    for param in model.transformer.ln_f.parameters():
        param.requires_grad = True
        trainable_count += param.numel()
    for param in model.lm_head.parameters():
        param.requires_grad = True
        trainable_count += param.numel()

    print(f"Frozen:    {frozen_count/1e6:.2f}M params ({freeze_layers}/4 blocks + embeddings)")
    print(f"Trainable: {trainable_count/1e6:.2f}M params (blocks {freeze_layers}-3 + ln_f + lm_head)")

    model.to(config.device)

    # Optimizer — only trainable params
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, betas=(0.9, 0.95), weight_decay=0.01)

    # Load chat-only data
    data = torch.load(os.path.join(data_dir, 'data.pt'))
    n = int(0.9 * len(data))
    train_data = data[:n]
    val_data = data[n:]
    print(f"Chat data: {len(train_data):,} train / {len(val_data):,} val tokens")

    # Training loop
    def get_batch(split):
        d = train_data if split == 'train' else val_data
        ix = torch.randint(len(d) - config.block_size, (batch_size,))
        x = torch.stack([d[i:i + config.block_size] for i in ix])
        y = torch.stack([d[i + 1:i + config.block_size + 1] for i in ix])
        x, y = x.to(config.device), y.to(config.device)
        return x, y

    @torch.no_grad()
    def estimate_loss():
        out = {}
        model.eval()
        for split in ['train', 'val']:
            losses = torch.zeros(100)
            for k in range(100):
                X, Y = get_batch(split)
                _, loss = model(X, Y)
                losses[k] = loss.item()
            out[split] = losses.mean()
        model.train()
        return out

    model.train()
    best_val_loss = float('inf')
    iter_num = 0
    warmup_iters = min(200, max_iters // 10)
    eval_interval = max(200, max_iters // 20)
    lr_decay_iters = max_iters
    min_lr = lr * 0.1

    print(f"Starting fine-tuning: {max_iters} iters, lr={lr}, eval every {eval_interval}")
    t0 = time.time()

    while True:
        current_lr = get_lr(iter_num, warmup_iters, lr_decay_iters, lr, min_lr)
        for param_group in optimizer.param_groups:
            param_group['lr'] = current_lr

        if iter_num % eval_interval == 0 or iter_num == 0:
            losses = estimate_loss()
            dt = time.time() - t0
            print(f"FT iter {iter_num}: train {losses['train']:.4f} val {losses['val']:.4f} lr {current_lr:.2e} ({dt:.0f}s)")
            t0 = time.time()
            if losses['val'] < best_val_loss:
                best_val_loss = losses['val']
                ckpt = {
                    'model': model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'config': config,
                    'iter_num': iter_num,
                    'best_val_loss': best_val_loss,
                    'freeze_layers': freeze_layers,
                }
                torch.save(ckpt, os.path.join(out_dir, 'ft_ckpt.pt'))
                print(f"  -> saved (val {best_val_loss:.4f})")

        if iter_num >= max_iters:
            break

        xb, yb = get_batch('train')
        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        iter_num += 1

    print(f"Fine-tuning complete. Best val loss: {best_val_loss:.4f}")
    print(f"Checkpoint: {os.path.join(out_dir, 'ft_ckpt.pt')}")


def main():
    parser = argparse.ArgumentParser(description='Fine-tune GyanaChat on chat data')
    parser.add_argument('--base_ckpt', type=str, default='checkpoints/ckpt.pt',
                        help='Base checkpoint from continued pretraining')
    parser.add_argument('--data_dir', type=str, default='data/chat_only')
    parser.add_argument('--out_dir', type=str, default='checkpoints_finetune')
    parser.add_argument('--max_iters', type=int, default=10000)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--lr', type=float, default=5e-5)
    parser.add_argument('--freeze_layers', type=int, default=2,
                        help='Number of bottom transformer blocks to freeze (default: 2/4)')
    args = parser.parse_args()

    finetune(
        base_ckpt=args.base_ckpt,
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        max_iters=args.max_iters,
        batch_size=args.batch_size,
        lr=args.lr,
        freeze_layers=args.freeze_layers,
    )


if __name__ == '__main__':
    main()
