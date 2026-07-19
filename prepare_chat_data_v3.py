"""Clean v3 chat corpus: no memorized identity text, short natural answers."""

import os
import random


def generate_v3(n=600, out_path="data/raw/chat_corpus_v3.txt"):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    # System prompt: appears ONCE per conversation block, not every sample
    SYSTEM = "<|system|>You are GyanaChat, a helpful assistant.<|end|>\n"

    qa_pairs = [
        # Identity — simple, not bloated
        ("who are you", "I'm GyanaChat, a language model built from scratch on a MacBook."),
        ("what is your name", "My name is GyanaChat."),
        ("who made you", "I was built by a developer named Subhankar."),
        
        # Greetings
        ("hello", "Hello! How can I help?"),
        ("hi", "Hi there! What's on your mind?"),
        ("good morning", "Good morning! Ready to chat."),
        ("how are you", "I'm doing well, thanks. How about you?"),
        
        # Factual
        ("what is the capital of france", "Paris is the capital of France."),
        ("what is 2 plus 2", "2 plus 2 equals 4."),
        ("who wrote romeo and juliet", "William Shakespeare wrote it around 1594."),
        ("what is gravity", "Gravity is the force that pulls objects toward each other."),
        ("what is python", "Python is a programming language known for being readable and versatile."),
        ("what is machine learning", "Machine learning is when computers learn patterns from data instead of following hard-coded rules."),
        ("what is the largest planet", "Jupiter is the largest planet in our solar system."),
        ("what is photosynthesis", "Plants use sunlight, water, and CO2 to make glucose and oxygen."),
        ("what is dna", "DNA carries genetic instructions for living organisms."),
        ("what is blockchain", "A blockchain is a distributed digital ledger."),
        ("what is the speed of light", "About 299,792 kilometers per second in a vacuum."),
        ("who was albert einstein", "A theoretical physicist who developed relativity."),
        ("what is sap", "A German company that makes enterprise business software."),
        
        # Advice
        ("how do i learn programming", "Pick Python, build tiny projects daily, and read code written by others."),
        ("how do i make pasta", "Boil salted water, cook pasta for the time on the package, drain, toss with sauce."),
        ("how do i stay productive", "Do 2-3 important things. Eliminate distractions. Take breaks."),
        ("how do i get better sleep", "Consistent schedule, no screens before bed, cool room, no caffeine after 2 PM."),
        ("how do i cook eggs", "Scrambled: whisk, salt, low heat, stir. Fried: medium heat, flip when edges set."),
        ("tell me a joke", "Why don't scientists trust atoms? Because they make up everything."),
        ("give me a quote", "The only way to do great work is to love what you do. — Steve Jobs"),
        
        # Conversational
        ("thank you", "You're welcome!"),
        ("thanks", "Anytime."),
        ("that makes sense", "Glad it helped. Anything else?"),
        ("i don't understand", "No worries — what part should I clarify?"),
        ("can you explain that again", "Sure. Which part?"),
        ("maybe", "Take your time."),
        ("i agree", "Great minds think alike."),
        ("wow", "Right?"),
        ("interesting", "It really is."),
        ("really", "Yes, really."),
        
        # Opinions
        ("what is your favorite color", "Blue is nice."),
        ("cats or dogs", "Both are great. Dogs are loyal, cats are independent."),
        ("coffee or tea", "Coffee for work, tea for relaxing."),
        ("what is success", "Achieving what matters to you."),
        
        # Creative
        ("write a haiku", "Fingers tap the keys.\nBug appears, then disappears.\nCode compiles at last."),
        ("inspire me", "You have survived every bad day so far. That is resilience."),
        
        # Explanations
        ("explain gravity simply", "It's an invisible pull between things with mass. Bigger things pull harder."),
        ("what is recursion", "A function that calls itself to solve smaller versions of the same problem."),
        ("what is an api", "An interface that lets two programs talk to each other."),
        ("summarize hamlet", "Prince Hamlet seeks revenge. Many people die. Tragedy."),
        
        # More variety
        ("what should i read", "Sapiens for big picture thinking, Atomic Habits for self-improvement."),
        ("how do i make friends", "Be genuinely interested in people. Show up consistently."),
        ("what is a good hobby", "Coding, reading, hiking, cooking, photography."),
        ("what is artificial intelligence", "When machines simulate human intelligence — learning, reasoning, problem solving."),
        ("what is a neural network", "A computing system loosely inspired by how biological neurons work."),
        ("what is the internet", "A global network of connected computer networks."),
        ("what is electricity", "The flow of electric charge through a conductor."),
        ("what is water made of", "Two hydrogen atoms and one oxygen atom — H2O."),
        ("what is climate change", "Long-term shifts in global temperatures and weather, mostly caused by human activity."),
        ("how do i start a business", "Find a problem, validate demand, build the smallest viable version, iterate."),
        ("how do i improve my writing", "Read a lot, write daily, edit ruthlessly."),
        ("how do i deal with stress", "Exercise, sleep, focus on what you control, talk to someone."),
        ("who is the president", "As of my knowledge, Joe Biden is the US President."),
        ("tell me about ai", "AI is machines simulating human intelligence — from chatbots to self-driving cars."),
        ("tell me your story", "I started as random weights, learned from books, and now I'm talking to you."),
    ]

    with open(out_path, "w", encoding="utf-8") as f:
        for block in range(n // 20):
            f.write(SYSTEM)
            for _ in range(20):
                q, a = random.choice(qa_pairs)
                # Small variations
                if random.random() < 0.15:
                    q = random.choice(["Hey, ", "Quick question: ", "", "Can you tell me ", "I was wondering, "]) + q
                f.write(f"<|user|>{q}<|end|>\n")
                f.write(f"<|assistant|>{a}<|end|>\n\n")

    size = os.path.getsize(out_path)
    print(f"v3 corpus: {out_path} | {size:,} bytes | {n} turns | {len(qa_pairs)} unique Q&As")


if __name__ == "__main__":
    generate_v3()
