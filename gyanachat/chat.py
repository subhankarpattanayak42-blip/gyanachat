"""Interactive chat with GyanaChat — BPE version."""

import os
import torch

from gyanachat.model import GyanaGPT
from gyanachat.bpe_tokenizer import BPETokenizer
from gyanachat.config import GyanaConfig


def find_tokenizer(checkpoint_path):
    ckpt_dir = os.path.dirname(checkpoint_path)
    candidates = [
        os.path.join(ckpt_dir, 'tokenizer.json'),
        os.path.join(ckpt_dir, '..', 'data', 'processed', 'tokenizer.json'),
        os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'processed', 'tokenizer.json'),
    ]
    for c in candidates:
        p = os.path.abspath(c)
        if os.path.exists(p):
            return p
    raise FileNotFoundError("tokenizer.json not found near checkpoint")


def load_model(checkpoint_path, device='cpu'):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = checkpoint['config']
    config.device = device
    model = GyanaGPT(config)
    model.load_state_dict(checkpoint['model'])
    model.to(device)
    model.eval()
    return model


def chat(checkpoint_path, device='cpu', max_new_tokens=256, temperature=0.8, top_k=40):
    model = load_model(checkpoint_path, device)
    tok_path = find_tokenizer(checkpoint_path)
    tokenizer = BPETokenizer.load(tok_path)
    print(f"Tokenizer: {tok_path} (vocab: {tokenizer.vocab_size})")

    user_tok_id = tokenizer.special_token_id('<|user|>')
    assistant_tok_id = tokenizer.special_token_id('<|assistant|>')
    end_tok_id = tokenizer.special_token_id('<|end|>')

    context = []
    print("GyanaChat ready! Type 'quit' to exit.\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if user_input.lower() in ('quit', 'exit', 'q'):
            break

        prompt_ids = []
        if user_tok_id is not None:
            prompt_ids.append(user_tok_id)
        prompt_ids.extend(tokenizer.encode(user_input))
        if assistant_tok_id is not None:
            prompt_ids.append(assistant_tok_id)

        context.extend(prompt_ids)
        idx = torch.tensor([context[-model.config.block_size:]], dtype=torch.long, device=device)

        with torch.no_grad():
            out = model.generate(idx, max_new_tokens=max_new_tokens, temperature=temperature, top_k=top_k)

        new_ids = out[0][len(idx[0]):].tolist()

        if end_tok_id is not None and end_tok_id in new_ids:
            end_pos = new_ids.index(end_tok_id)
            new_ids = new_ids[:end_pos]

        response = tokenizer.decode(new_ids)
        print(f"GyanaChat: {response}\n")

        context.extend(new_ids)
        if end_tok_id is not None:
            context.append(end_tok_id)


def main():
    import argparse
    parser = argparse.ArgumentParser(description='GyanaChat — Chat with your trained model')
    parser.add_argument('--checkpoint', type=str, default='checkpoints/ckpt.pt')
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--max_new_tokens', type=int, default=128)
    parser.add_argument('--temperature', type=float, default=0.8)
    parser.add_argument('--top_k', type=int, default=40)
    args = parser.parse_args()

    chat(args.checkpoint, args.device, args.max_new_tokens, args.temperature, args.top_k)


if __name__ == '__main__':
    main()
