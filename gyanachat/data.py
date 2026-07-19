"""Data loading and preparation for GyanaChat — now with BPE tokenizer."""

import os
import torch
from torch.utils.data import Dataset

from .bpe_tokenizer import BPETokenizer


class BPETextDataset(Dataset):
    """Dataset using BPE subword tokens."""
    def __init__(self, data_path, tokenizer, block_size):
        self.tokenizer = tokenizer
        self.block_size = block_size

        with open(data_path, 'r', encoding='utf-8') as f:
            text = f.read()

        self.data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
        print(f"Loaded dataset: {len(self.data)} tokens (tokenizer vocab: {tokenizer.vocab_size})")

    def __len__(self):
        return max(1, len(self.data) - self.block_size)

    def __getitem__(self, idx):
        x = self.data[idx:idx + self.block_size]
        y = self.data[idx + 1:idx + self.block_size + 1]
        return x, y


def prepare_bpe_data(raw_path, out_dir, special_tokens=None):
    """Read raw text, train BPE tokenizer, save tokenized data."""
    os.makedirs(out_dir, exist_ok=True)

    with open(raw_path, 'r', encoding='utf-8') as f:
        text = f.read()

    tokenizer = BPETokenizer(special_tokens=special_tokens or ['<|user|>', '<|assistant|>', '<|end|>', '<|pad|>'])
    tokenizer.save(os.path.join(out_dir, 'tokenizer.json'))

    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    torch.save(data, os.path.join(out_dir, 'data.pt'))

    print(f"Vocab size: {tokenizer.vocab_size} (base: {tokenizer.base_vocab_size}, special: {len(tokenizer.special_tokens)})")
    print(f"Total tokens: {len(data)}")
    return tokenizer, data
