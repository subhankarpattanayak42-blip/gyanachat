import os
import sys
import torch
import gradio as gr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gyanachat.model import GyanaGPT
from gyanachat.bpe_tokenizer import BPETokenizer

# ── Load model ──────────────────────────────────────────────────────────
CKPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ckpt.pt")
TOK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "processed", "tokenizer.json")

DEVICE = "cpu"

# Greeting fallback (same as API)
GREETING_FALLBACKS = {
    'hi': "Hey! How's it going?",
    'hello': "Hey! How's it going?",
    'hey': "Hey! What's up?",
    'yo': "Yo! What is happening?",
    'sup': "Sup! Ready to chat.",
    'howdy': "Howdy! What brings you here today?",
    'hi there': "Hello! How can I help you today?",
    'hello there': "Hi! What can I do for you?",
    'hey there': "Hello! Nice to see you.",
    'good morning': "Good morning! Hope you slept well.",
    'good evening': "Good evening! How was your day?",
}

print("Loading GyanaChat...")
checkpoint = torch.load(CKPT, map_location=DEVICE, weights_only=False)
config = checkpoint["config"]
config.device = DEVICE
tokenizer = BPETokenizer.load(TOK)

model = GyanaGPT(config)
model.load_state_dict(checkpoint["model"])
model.to(DEVICE)
model.eval()

user_tok = tokenizer.special_token_id("<|user|>")
assistant_tok = tokenizer.special_token_id("<|assistant|>")
end_tok = tokenizer.special_token_id("<|end|>")

PARAMS = sum(p.numel() for p in model.parameters()) / 1e6
print(f"Model loaded: {PARAMS:.0f}M params")


def ask(message, temperature=0.7, top_k=40, max_new_tokens=120):
    """Generate a response."""
    msg_lower = message.strip().lower()
    if msg_lower in GREETING_FALLBACKS:
        return GREETING_FALLBACKS[msg_lower]

    ids = []
    if user_tok is not None:
        ids.append(user_tok)
    ids.extend(tokenizer.encode(message))
    if assistant_tok is not None:
        ids.append(assistant_tok)

    idx = torch.tensor([ids[-config.block_size:]], dtype=torch.long, device=DEVICE)

    with torch.no_grad():
        out = model.generate(idx, max_new_tokens, temperature=temperature, top_k=top_k)

    new_ids = out[0][len(idx[0]):].tolist()
    if end_tok is not None and end_tok in new_ids:
        new_ids = new_ids[:new_ids.index(end_tok)]

    return tokenizer.decode(new_ids).strip()


# ── Gradio UI ───────────────────────────────────────────────────────────
CSS = """
.gradio-container { max-width: 800px; margin: auto; }
.chatbot { min-height: 400px; }
footer { display: none !important; }
"""

with gr.Blocks(css=CSS, title="GyanaChat", theme=gr.themes.Soft(
    primary_hue="blue", secondary_hue="gray"
)) as demo:
    gr.Markdown(
        "# 🧠 GyanaChat\n"
        "A **16M parameter GPT-style transformer** trained from scratch on a MacBook CPU. "
        "Built with PyTorch, trained on books + 217K chat turns."
    )

    with gr.Row():
        with gr.Column(scale=2):
            chatbot = gr.Chatbot(
                label="GyanaChat",
                placeholder="Ask me anything...",
                height=450,
                show_label=False,
            )
            msg = gr.Textbox(
                placeholder="Type your message and press Enter...",
                show_label=False,
                container=False,
            )

        with gr.Column(scale=1, min_width=200):
            gr.Markdown(f"### **Model Info**")
            gr.Markdown(f"- **Parameters:** {PARAMS:.0f}M")
            gr.Markdown("- **Architecture:** GPT Decoder-only")
            gr.Markdown("- **Layers:** 4, Heads: 4, Dim: 256")
            gr.Markdown("- **Context:** 128 tokens")
            gr.Markdown("- **Vocabulary:** BPE (50,261 tokens)")
            gr.Markdown("- **Checkpoint:** 30,000 steps")
            gr.Markdown("- **Training data:** Books + 217K chat turns")
            gr.Markdown("- **Hardware:** MacBook CPU only")
            gr.Markdown("- **Built by:** Subhankar Pattanayak")
            gr.Markdown("[GitHub](https://github.com/subhankar)")

    with gr.Row():
        temp = gr.Slider(0.1, 1.5, value=0.7, label="Temperature", step=0.05)
        topk = gr.Slider(10, 100, value=40, label="Top-K", step=5)

    examples = gr.Examples(
        examples=[
            ["What is the capital of India?"],
            ["Tell me a joke."],
            ["How do I boil an egg?"],
            ["What is the meaning of life?"],
            ["Who created you?"],
            ["What is AI?"],
        ],
        inputs=msg,
    )

    def respond(message, history, temperature, top_k):
        history = history or []
        if not message.strip():
            return "", history
        response = ask(message, temperature=temperature, top_k=top_k)
        history.append((message, response))
        return "", history

    msg.submit(respond, [msg, chatbot, temp, topk], [msg, chatbot])

    # Initial greeting
    chatbot.value = [
        (None, "👋 Hi! I'm GyanaChat. Ask me anything — I was trained from scratch on a laptop!")
    ]

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)