#!/usr/bin/env python3
"""End-to-end GyanaChat training pipeline with BPE & real data."""

import os
import sys
import argparse

# Ensure gyanachat is importable
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gyanachat.data import prepare_bpe_data
from gyanachat.train import train, GyanaConfig


def ensure_data(raw_path, args):
    """Ensure raw text data exists. Download real corpora if needed."""
    if os.path.exists(raw_path):
        return raw_path

    print(f"Raw data not found at {raw_path}")
    print("Downloading real text corpora...")

    from download_data import fetch_corpora, combine_files

    # Download multiple corpora and combine them
    files = fetch_corpora(names=['tiny_shakespeare', 'alice_wonderland', 'sherlock_holmes'],
                          out_dir='data/raw')
    if not files:
        print("Download failed. Generating synthetic data as fallback...")
        os.system(f"python3 {os.path.join(os.path.dirname(__file__), 'generate_data.py')} {raw_path}")
        return raw_path

    os.makedirs(os.path.dirname(raw_path), exist_ok=True)
    combine_files(files, raw_path)
    return raw_path


def main():
    parser = argparse.ArgumentParser(description='GyanaChat — Train a tiny LLM from scratch')
    parser.add_argument('--data', type=str, default='data/raw/combined.txt', help='Raw text file')
    parser.add_argument('--processed', type=str, default='data/processed', help='Output dir for tokenized data')
    parser.add_argument('--out', type=str, default='checkpoints', help='Checkpoint output dir')
    parser.add_argument('--iters', type=int, default=5000, help='Training iterations')
    parser.add_argument('--batch_size', type=int, default=12)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--n_layer', type=int, default=6)
    parser.add_argument('--n_head', type=int, default=6)
    parser.add_argument('--n_embd', type=int, default=384)
    parser.add_argument('--block_size', type=int, default=256)
    parser.add_argument('--download_only', action='store_true', help='Only download data')
    args = parser.parse_args()

    # Step 1: Get data
    raw_path = ensure_data(args.data, args)
    print(f"Using data: {raw_path} ({os.path.getsize(raw_path):,} bytes)")

    if args.download_only:
        print("Data ready. Exiting (--download_only).")
        return

    # Step 2: Tokenize with BPE
    print(f"Preparing BPE data...")
    tokenizer, data = prepare_bpe_data(raw_path, args.processed)

    # Step 3: Train
    print(f"Training GyanaGPT... Checkpoints -> {args.out}")
    config = GyanaConfig()
    config.max_iters = args.iters
    config.lr_decay_iters = args.iters
    config.batch_size = args.batch_size
    config.n_layer = args.n_layer
    config.n_head = args.n_head
    config.n_embd = args.n_embd
    config.block_size = args.block_size
    config.learning_rate = args.lr
    config.warmup_iters = min(200, args.iters // 10)
    config.eval_interval = max(100, args.iters // 10)

    train(config, args.processed, args.out)
    print("\nDone! Run `python3 chat.py` to interact.")


if __name__ == '__main__':
    main()
