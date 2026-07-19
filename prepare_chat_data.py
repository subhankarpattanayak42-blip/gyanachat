"""Generate synthetic chat-formatted training data for fine-tuning GyanaChat."""

import os
import random


SAMPLES = [
    ("What is the capital of France?", "The capital of France is Paris."),
    ("What is 2 + 2?", "2 + 2 equals 4."),
    ("Explain gravity in one sentence.", "Gravity is the force that pulls objects toward each other, especially toward the center of a planet."),
    ("Who wrote Romeo and Juliet?", "William Shakespeare wrote Romeo and Juliet, likely around 1594-1596."),
    ("Tell me a joke.", "Why don't scientists trust atoms? Because they make up everything!"),
    ("What is machine learning?", "Machine learning is a branch of artificial intelligence where systems learn patterns from data to make predictions or decisions without being explicitly programmed."),
    ("Hello!", "Hello! How can I help you today?"),
    ("How are you?", "I'm doing well, thank you for asking. How are you?"),
    ("What is Python?", "Python is a high-level, interpreted programming language known for its readability and versatility."),
    ("Who are you?", "I am GyanaChat, a small language model built from scratch by Subhankar Pattanayak."),
    ("Tell me about your father.", "My name GyanaChat honors Gyana, the father of my creator. He is the reason I exist."),
    ("What is the meaning of life?", "Philosophers have debated this for millennia. A practical answer: to learn, to connect, and to leave things better than you found them."),
    ("How do I make pasta?", "Boil water, add salt, cook pasta for the time on the package, drain, and toss with your favorite sauce."),
    ("What is the weather?", "I don't have real-time internet access, but you can check a weather app or ask your phone's assistant."),
    ("Write a haiku about coding.", "Fingers tap the keys. Bug appears and disappears. Code compiles at last."),
    ("What is your favorite color?", "As a neural network, I don't have eyes, but if I had to choose, I'd say electric blue."),
    ("Summarize the plot of Hamlet.", "Prince Hamlet seeks revenge after his uncle kills his father and marries his mother, leading to a tragic chain of deaths."),
    ("How do I learn programming?", "Start with Python, write small projects every day, read others' code, and don't fear debugging — that's where real learning happens."),
    ("What is SAP?", "SAP is a German software corporation that builds enterprise software to manage business operations and customer relations."),
    ("Tell me about AI.", "Artificial Intelligence is the simulation of human intelligence processes by machines, especially computer systems."),
]


def generate_chat_corpus(n=500, out_path="data/raw/chat_corpus.txt"):
    """Expand base samples with light variation into N chat turns."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    variations = [
        lambda q: q.replace("What is", "Can you tell me what"),
        lambda q: q.replace("Tell me", "Could you tell me"),
        lambda q: q.replace("Explain", "Could you explain"),
        lambda q: "Hi. " + q,
        lambda q: "Quick question: " + q,
        lambda r: r + " Let me know if you need more details!",
        lambda r: r + " Does that help?",
        lambda r: "Sure! " + r,
    ]

    with open(out_path, "w", encoding="utf-8") as f:
        for i in range(n):
            q, a = random.choice(SAMPLES)
            # Occasionally apply a variation
            if random.random() < 0.3:
                q = random.choice(variations[:5])(q)
            if random.random() < 0.3:
                a = random.choice(variations[5:])(a)

            f.write(f"<|user|>{q}<|end|>\n")
            f.write(f"<|assistant|>{a}<|end|>\n\n")

    size = os.path.getsize(out_path)
    print(f"Generated chat corpus: {out_path} ({size:,} bytes, {n} turns)")
    return out_path


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=2000, help="Number of chat turns")
    parser.add_argument("--out", type=str, default="data/raw/chat_corpus.txt")
    args = parser.parse_args()
    generate_chat_corpus(args.n, args.out)
