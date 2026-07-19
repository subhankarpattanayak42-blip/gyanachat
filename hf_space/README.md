---
title: GyanaChat
emoji: 🧠
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 4.44.0
app_file: app.py
pinned: false
license: mit
---

# GyanaChat 🧠

A **16M parameter GPT-style transformer** trained from scratch on a MacBook CPU.

### Architecture
- **12 blocks** (no, 4), 4 attention heads, 256 embedding dimension
- GPT-2 BPE tokenizer (50,257 tokens + 4 chat special tokens)
- Trained on classic books (Shakespeare, Doyle, Austen) + 217K custom chat turns
- Three-phase training: pretrain → continued pretrain → fine-tune

### Built by
Subhankar Pattanayak — built with PyTorch and Hermes Agent