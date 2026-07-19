# GyanaChat 🧠

A **16M parameter GPT-style transformer** trained from scratch on a MacBook CPU.

Built with PyTorch, BPE tokenizer, and 4-layer decoder-only GPT architecture. Trained on classic literature (Shakespeare, Sherlock Holmes, Alice in Wonderland, Pride & Prejudice) blended with 217K custom chat conversation turns.

---

## 🌐 Live Demo

**[→ Try it on Google Colab](https://colab.research.google.com/github/subhankarpattanayak42-blip/gyanachat/blob/main/demo.ipynb)**

Or run locally:
```bash
git clone https://github.com/subhankarpattanayak42-blip/gyanachat.git
cd gyanachat
pip install -r requirements.txt

# Download checkpoint from Releases
# (or train your own: python3 run.py --iters 7200 --lr 3e-4)

# Start API
python3 api.py
# → http://localhost:5000
```

---

## 📊 Architecture

| Component | Value |
|-----------|-------|
| Model | Decoder-only GPT (nanoGPT-style) |
| Parameters | **16M** |
| Layers | 4 |
| Attention Heads | 4 |
| Embedding Dim | 256 |
| Context Length | 128 tokens |
| Vocabulary | BPE (50,257 + 4 chat tokens) |
| Training Time | ~5 hours on MacBook CPU |

## 🏋️ Training Pipeline

```
Phase 1:  0 → 7,200  iters  Books only              (pretrain)
Phase 2:  7,200 → 30,000    Books + Chat blended     (continued pretrain)
Phase 3:  Load best → 5,000 Chat-only, frozen layers (fine-tune)
```

**Data:** 4 classic books + 702 unique Q&A templates → 217K chat turns

## 💬 Sample Conversations

```
You: What is the capital of India?
GyanaChat: New Delhi.                                          ✅

You: How do I boil an egg?
GyanaChat: Boil water, gently lower the egg in, cook 
           for 6-8 minutes, then cool in ice water.            ✅

You: Tell me a joke.
GyanaChat: What do you call a bear with no teeth? 
           A gummy bear.                                       ✅

You: What is the meaning of life?
GyanaChat: That is a deep question. Many say it is to 
           find purpose, love, and happiness.                  ✅

You: Who created you?
GyanaChat: Subhankar built me with the help of Hermes Agent.  ✅
```

## 🚀 Deployment

### API Server
```bash
python3 api.py
# Endpoints: /health, /chat, /generate, /
```

### Browser UI
Open `http://localhost:5000/` for the dark-theme chat interface.

### cURL
```bash
curl -X POST http://localhost:5000/chat \
  -H "Content-Type: application/json" \
  -d '{"message":"hello"}'
```

## 📁 Project Structure

```
gyanachat/
├── gyanachat/
│   ├── model.py          # GyanaGPT (from scratch transformer)
│   ├── bpe_tokenizer.py  # tiktoken + chat special tokens
│   ├── data.py           # BPE data preparation
│   ├── train.py          # Training loop with resume
│   ├── finetune.py       # Chat-only fine-tuning
│   ├── chat.py           # Interactive CLI
│   └── config.py         # GyanaConfig
├── api.py                # Flask API + auto-reload
├── ui/index.html         # Dark-theme chat UI
├── download_data.py      # Book corpus downloader
├── generate_chat_corpus.py  # Q&A template generator
├── run.py                # End-to-end pipeline
├── hf_space/             # HuggingFace Space deploy
└── requirements.txt      # Dependencies
```

## 🧠 How It Works

1. **Character-level tokenizer** → upgraded to BPE (GPT-2 vocab + 4 chat tokens)
2. **Decoder-only transformer** with causal self-attention, LayerNorm, GELU, weight tying
3. **AdamW optimizer** with cosine LR decay, warmup, gradient clipping
4. **Checkpoint resume** — train in chunks, auto-resume from best weights
5. **Fine-tuning** — freeze 2/4 blocks, train top layers on chat-only data

## 📜 License

MIT — built by **[Subhankar Pattanayak](https://github.com/subhankarpattanayak42-blip)** with [Hermes Agent](https://hermes-agent.nousresearch.com)
