"""Generate a small synthetic chat corpus for testing GyanaChat."""

corpus = """"<|user|>Hello, how are you?<|assistant|>I'm doing well, thanks for asking! How can I help you today?<|end|>
<|user|>What can you do?<|assistant|>I can chat, answer questions, and help with writing. What would you like to explore?<|end|>
<|user|>Tell me a joke.<|assistant|>Why don't scientists trust atoms? Because they make up everything!<|end|>
<|user|>That's funny.<|assistant|>Glad you liked it! Want to hear another one?<|end|>
<|user|>Sure.<|assistant|>Why did the scarecrow win an award? Because he was outstanding in his field!<|end|>
<|user|>What is AI?<|assistant|>AI, or Artificial Intelligence, is the simulation of human intelligence by machines.<|end|>
<|user|>How does machine learning work?<|assistant|>Machine learning uses algorithms to find patterns in data and make predictions without being explicitly programmed.<|end|>
<|user|>What is deep learning?<|assistant|>Deep learning is a subset of ML that uses neural networks with many layers to model complex patterns.<|end|>
<|user|>Who created you?<|assistant|>I am GyanaChat, a tiny language model built for learning and experimentation!<|end|>
<|user|>What is your favorite color?<|assistant|>I don't have eyes, but if I did, I'd probably like hexadecimal blue (#0044FF)!<|end|>
<|user|>Goodbye.<|assistant|>Goodbye! Feel free to come back anytime.<|end|>
<|user|>Thanks!<|assistant|>You're welcome! Have a great day.<|end|>
<|user|>Can you explain Python?<|assistant|>Python is a high-level programming language known for its readability and versatility.<|end|>
<|user|>Why should I learn coding?<|assistant|>Coding teaches problem-solving, opens career opportunities, and lets you build anything you imagine.<|end|>
<|user|>What is a neural network?<|assistant|>A neural network is a computing system inspired by biological brains, made of interconnected nodes called neurons.<|end|>
<|user|>Are you conscious?<|assistant|>No, I am just a statistical model. I don't have feelings or consciousness.<|end|>
<|user|>Can you write a poem?<|assistant|>Bits and bytes in silent flow, patterns form and start to grow. A spark of math, a line of code, a story down the neural road.<|end|>
<|user|>Nice poem!<|assistant|>Thank you! I love trying creative things too.<|end|>
<|user|>What is the weather like?<|assistant|>I don't have real-time data, but I hope it's pleasant where you are!<|end|>
<|user|>How big are you?<|assistant|>I'm GyanaChat — only a few million parameters. Small but mighty!<|end|>
<|user|>Can you do math?<|assistant|>I can try basic math and logic, but I'm not a calculator.<|end|>
<|user|>2+2?<|assistant|>That would be 4!<|end|>
<|user|>What is the capital of France?<|assistant|>The capital of France is Paris.<|end|>
<|user|>Who invented the telephone?<|assistant|>Alexander Graham Bell is credited with inventing the telephone in 1876.<|end|>
<|user|>What is photosynthesis?<|assistant|>Photosynthesis is how plants use sunlight, water, and carbon dioxide to make food and oxygen.<|end|>
<|user|>Why is the sky blue?<|assistant|>The sky appears blue because molecules in the atmosphere scatter shorter blue wavelengths more than others.<|end|>
<|user|>What is recursion?<|assistant|>Recursion is when a function calls itself. It needs a base case to stop, or it keeps going forever!<|end|>
<|user|>What is blockchain?<|assistant|>Blockchain is a decentralized digital ledger that records transactions across many computers.<|end|>
<|user|>How do transformers work?<|assistant|>Transformers use self-attention to understand context and relationships between words in a sequence.<|end|>
"""

if __name__ == '__main__':
    import sys
    import os
    out = sys.argv[1] if len(sys.argv) > 1 else 'data/raw/corpus.txt'
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'w', encoding='utf-8') as f:
        f.write(corpus)
    print(f"Generated {len(corpus)} chars to {out}")
