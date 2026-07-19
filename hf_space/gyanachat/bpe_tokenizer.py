"""BPETokenizer — tiktoken gpt2 encoding + custom chat tokens."""

import json
import os
from typing import List

try:
    import tiktoken
except ImportError:
    raise ImportError("tiktoken required. Run: pip install tiktoken")


class BPETokenizer:
    """Wrapper around tiktoken with custom special tokens prepended as new IDs."""

    def __init__(self, encoding='gpt2', special_tokens=None):
        self.enc = tiktoken.get_encoding(encoding)
        self.base_vocab_size = self.enc.n_vocab

        self.special_tokens = special_tokens or ['<|user|>', '<|assistant|>', '<|end|>', '<|pad|>']
        self.special_to_id = {tok: self.base_vocab_size + i for i, tok in enumerate(self.special_tokens)}
        self.id_to_special = {v: k for k, v in self.special_to_id.items()}

        self.vocab_size = self.base_vocab_size + len(self.special_tokens)
        self.encoding_name = encoding

    def encode(self, text: str, allowed_special=None) -> List[int]:
        """Encode text; custom tokens are preserved as atomic units."""
        # Replace each special token with a placeholder that tiktoken won't split
        # We'll do a simple replacement strategy
        placeholders = {}
        temp = text
        for tok in self.special_tokens:
            placeholder = f"\x00{tok}\x00"
            if tok in temp:
                placeholders[placeholder] = tok
                temp = temp.replace(tok, placeholder)

        # Encode without the placeholders (they shouldn't be in gpt2 vocab)
        # Actually, \x00 might get encoded. Let's use a different approach:
        # Split on special tokens, encode pieces, insert special IDs.
        parts = [text]
        for tok in self.special_tokens:
            new_parts = []
            for part in parts:
                if tok in part:
                    split = part.split(tok)
                    for i, s in enumerate(split):
                        new_parts.append(s)
                        if i < len(split) - 1:
                            new_parts.append(tok)
                else:
                    new_parts.append(part)
            parts = new_parts

        ids = []
        for part in parts:
            if part in self.special_tokens:
                ids.append(self.special_to_id[part])
            else:
                ids.extend(self.enc.encode(part, allowed_special=set(self.special_tokens) if allowed_special else set()))
        return ids

    def decode(self, ids: List[int]) -> str:
        """Decode IDs back to text."""
        pieces = []
        for i in ids:
            if i in self.id_to_special:
                pieces.append(self.id_to_special[i])
            elif i < self.base_vocab_size:
                pieces.append(self.enc.decode([i]))
            else:
                pieces.append('<|unk|>')
        return ''.join(pieces)

    def special_token_id(self, token: str):
        return self.special_to_id.get(token)

    def save(self, path: str):
        data = {
            'encoding_name': self.encoding_name,
            'base_vocab_size': self.base_vocab_size,
            'special_tokens': self.special_tokens,
            'special_to_id': self.special_to_id,
        }
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)

    @classmethod
    def load(cls, path: str):
        with open(path, 'r') as f:
            data = json.load(f)
        tok = cls.__new__(cls)
        tok.enc = tiktoken.get_encoding(data['encoding_name'])
        tok.base_vocab_size = data['base_vocab_size']
        tok.special_tokens = data['special_tokens']
        tok.special_to_id = {k: int(v) for k, v in data['special_to_id'].items()}
        tok.id_to_special = {int(v): k for k, v in data['special_to_id'].items()}
        tok.vocab_size = tok.base_vocab_size + len(tok.special_tokens)
        tok.encoding_name = data['encoding_name']
        return tok
