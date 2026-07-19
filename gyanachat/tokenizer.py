"""Simple character-level tokenizer for GyanaChat."""

import json
import os


class CharTokenizer:
    """Character-level tokenizer with special chat tokens."""

    def __init__(self):
        self.stoi = {}
        self.itos = {}
        self.vocab_size = 0

    def train(self, text, special_tokens=None):
        special_tokens = special_tokens or []
        chars = sorted(list(set(text)))
        all_tokens = special_tokens + chars
        self.stoi = {ch: i for i, ch in enumerate(all_tokens)}
        self.itos = {i: ch for i, ch in enumerate(all_tokens)}
        self.vocab_size = len(self.stoi)
        return self

    def encode(self, s):
        return [self.stoi.get(c, self.stoi.get('<|unk|>', 0)) for c in s]

    def decode(self, l):
        return ''.join([self.itos[i] for i in l])

    def save(self, path):
        with open(path, 'w') as f:
            json.dump({'stoi': self.stoi, 'itos': self.itos}, f, indent=2)

    def load(self, path):
        with open(path, 'r') as f:
            data = json.load(f)
        self.stoi = {k: int(v) for k, v in data['stoi'].items()}
        self.itos = {int(k): v for k, v in data['itos'].items()}
        self.vocab_size = len(self.stoi)
        return self

    def special_token_id(self, token):
        return self.stoi.get(token, None)
