#!/usr/bin/env python3
"""Non-interactive test of GyanaChat generation."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from gyanachat.model import GyanaGPT
from gyanachat.tokenizer import CharTokenizer

tok = CharTokenizer().load('data/processed/tokenizer.json')
ckpt = torch.load('checkpoints/ckpt.pt', map_location='cpu', weights_only=False)
cfg = ckpt['config']

model = GyanaGPT(cfg)
model.load_state_dict(ckpt['model'])
model.eval()

tokens = tok.encode('<|user|>What is AI?<|assistant|>')
idx = torch.tensor([tokens], dtype=torch.long)

with torch.no_grad():
    out = model.generate(idx, max_new_tokens=50, temperature=0.8, top_k=40)

response = tok.decode(out[0].tolist())
print('--- Generated ---')
print(response)
print('---')
