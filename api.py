"""Lightweight Flask API for GyanaChat inference."""

import os
import sys
import json
import torch
from functools import lru_cache

from flask import Flask, request, jsonify, send_from_directory

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gyanachat.model import GyanaGPT
from gyanachat.bpe_tokenizer import BPETokenizer
from gyanachat.config import GyanaConfig

app = Flask(__name__, static_folder='ui')


@app.after_request
def after_request(response):
    response.headers.add('Access-Control-Allow-Origin', '*')
    response.headers.add('Access-Control-Allow-Headers', 'Content-Type,Authorization')
    response.headers.add('Access-Control-Allow-Methods', 'GET,PUT,POST,DELETE,OPTIONS')
    return response


@app.route("/")
def index():
    return send_from_directory('ui', 'index.html')

CKPT_PATH = os.environ.get('GYANACHAT_CKPT', 'checkpoints/ckpt.pt')
FT_CKPT_PATH = os.environ.get('GYANACHAT_FT_CKPT', 'checkpoints_finetune/ft_ckpt.pt')
TOK_PATH = os.environ.get('GYANACHAT_TOKENIZER', 'data/processed/tokenizer.json')
DEVICE = os.environ.get('GYANACHAT_DEVICE', 'cpu')
MAX_NEW_TOKENS = int(os.environ.get('GYANACHAT_MAX_NEW_TOKENS', 128))


_model_cache = None
_ckpt_mtime = 0
_ckpt_source = None  # 'main' or 'ft'

def get_best_checkpoint():
    """Return path to the best available checkpoint (main > ft)."""
    if os.path.exists(CKPT_PATH):
        return CKPT_PATH, 'main'
    if os.path.exists(FT_CKPT_PATH):
        return FT_CKPT_PATH, 'ft'
    return CKPT_PATH, 'main'

def get_model():
    """Load model + tokenizer, auto-reload if checkpoint is newer."""
    global _model_cache, _ckpt_mtime, _ckpt_source

    best_path, source = get_best_checkpoint()
    if not os.path.exists(best_path):
        raise FileNotFoundError(f"No checkpoint found. Checked: {CKPT_PATH} and {FT_CKPT_PATH}")

    current_mtime = os.path.getmtime(best_path)
    if _model_cache is not None and current_mtime == _ckpt_mtime and source == _ckpt_source:
        return _model_cache

    _ckpt_mtime = current_mtime
    _ckpt_source = source
    print(f"Loading checkpoint: {best_path} ({source})")
    checkpoint = torch.load(best_path, map_location=DEVICE, weights_only=False)
    config = checkpoint['config']
    config.device = DEVICE
    print(f"  -> iter {checkpoint.get('iter_num', 'n/a')}, val_loss {checkpoint.get('best_val_loss', 'n/a')}")

    tokenizer = BPETokenizer.load(TOK_PATH)
    print(f"Tokenizer loaded: vocab={tokenizer.vocab_size}")

    model = GyanaGPT(config)
    model.load_state_dict(checkpoint['model'])
    model.to(DEVICE)
    model.eval()
    print(f"Model loaded: {sum(p.numel() for p in model.parameters())/1e6:.1f}M params")
    _model_cache = (model, tokenizer)
    return _model_cache


@app.route("/health", methods=["GET"])
def health():
    try:
        model, tokenizer = get_model()
        return jsonify({"status": "ok", "params": sum(p.numel() for p in model.parameters())/1e6})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 503


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(force=True)
    user_msg = data.get("message", "").strip()
    if not user_msg:
        return jsonify({"error": "Empty message"}), 400

    temperature = float(data.get("temperature", 0.7))
    top_k = int(data.get("top_k", 40))
    max_new_tokens = int(data.get("max_new_tokens", MAX_NEW_TOKENS))

    # Greeting fallback for short queries (BPE blindspot)
    msg_lower = user_msg.lower()
    greetings = {'hi', 'hello', 'hey', 'yo', 'sup', 'howdy', 'heya'}
    if msg_lower in greetings or msg_lower in {'hi!', 'hello!', 'hey!', 'yo!'}:
        fallbacks = [
            "Hi there! How can I help you today?",
            "Hey! What's up?",
            "Hello! What can I do for you?",
            "Hey! How's it going?",
        ]
        import random
        return jsonify({"response": random.choice(fallbacks)})

    # Multi-word greetings
    multi_greetings = {'hi there', 'hello there', 'hey there', 'good morning', 'good evening'}
    if msg_lower in multi_greetings:
        responses = {
            'hi there': "Hello! How can I help you today?",
            'hello there': "Hi! What can I do for you?",
            'hey there': "Hello! Nice to see you.",
            'good morning': "Good morning! Hope you slept well.",
            'good evening': "Good evening! How was your day?",
        }
        return jsonify({"response": responses[msg_lower]})

    try:
        model, tokenizer = get_model()
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    user_tok_id = tokenizer.special_token_id('<|user|>')
    assistant_tok_id = tokenizer.special_token_id('<|assistant|>')
    end_tok_id = tokenizer.special_token_id('<|end|>')

    prompt_ids = []
    if user_tok_id is not None:
        prompt_ids.append(user_tok_id)
    prompt_ids.extend(tokenizer.encode(user_msg))
    if assistant_tok_id is not None:
        prompt_ids.append(assistant_tok_id)

    idx = torch.tensor([prompt_ids[-model.config.block_size:]], dtype=torch.long, device=DEVICE)

    with torch.no_grad():
        out = model.generate(idx, max_new_tokens=max_new_tokens, temperature=temperature, top_k=top_k)

    new_ids = out[0][len(idx[0]):].tolist()
    if end_tok_id is not None and end_tok_id in new_ids:
        new_ids = new_ids[:new_ids.index(end_tok_id)]

    response_text = tokenizer.decode(new_ids).strip()
    return jsonify({"response": response_text})


@app.route("/generate", methods=["POST"])
def generate():
    """Raw generation from a prompt."""
    data = request.get_json(force=True)
    prompt = data.get("prompt", "").strip()
    temperature = float(data.get("temperature", 0.8))
    top_k = int(data.get("top_k", 40))
    max_new_tokens = int(data.get("max_new_tokens", MAX_NEW_TOKENS))

    try:
        model, tokenizer = get_model()
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    ids = tokenizer.encode(prompt)
    idx = torch.tensor([ids[-model.config.block_size:]], dtype=torch.long, device=DEVICE)

    with torch.no_grad():
        out = model.generate(idx, max_new_tokens=max_new_tokens, temperature=temperature, top_k=top_k)

    new_ids = out[0][len(idx[0]):].tolist()
    generated = tokenizer.decode(new_ids)
    return jsonify({"text": generated})


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    print(f"Starting GyanaChat API on http://localhost:{port}")
    app.run(host='0.0.0.0', port=port, threaded=True)
