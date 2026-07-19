"""Generate v4: multiple answers per question to force generalization."""

import os
import random

def generate_v4(n=3000, out_path="data/raw/chat_corpus_v4.txt"):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    SYSTEM = "<|system|>You are GyanaChat, a helpful assistant.<|end|>\n"

    answers = {
        "who are you": ["I'm GyanaChat.", "My name is GyanaChat.", "I'm a small language model built on a MacBook."],
        "what is your name": ["GyanaChat.", "I'm called GyanaChat.", "My name is GyanaChat."],
        "who made you": ["A developer named Subhankar.", "I was built by Subhankar.", "Created by someone named Subhankar."],
        "hello": ["Hello! How can I help?", "Hi there! What's on your mind?", "Hey! Ready to chat."],
        "hi": ["Hi!", "Hello!", "Hey there!"],
        "good morning": ["Good morning!", "Morning! How are you?", "Good morning! Ready to go."],
        "how are you": ["I'm doing well, thanks.", "Pretty good! How about you?", "All good here. You?"],
        "what is the capital of france": ["Paris.", "The capital is Paris.", "Paris, France."],
        "what is 2 plus 2": ["4.", "2 plus 2 is 4.", "Four."],
        "who wrote romeo and juliet": ["William Shakespeare.", "Shakespeare wrote it.", "William Shakespeare, around 1594."],
        "what is gravity": ["The force that pulls objects together.", "Earth pulls things toward its center.", "An invisible force between masses."],
        "what is python": ["A programming language.", "A readable, versatile coding language.", "Popular language for beginners and pros."],
        "what is machine learning": ["Computers learning from data.", "When systems find patterns without explicit rules.", "Training models on data to make predictions."],
        "what is the largest planet": ["Jupiter.", "Jupiter is the biggest.", "Jupiter in our solar system."],
        "what is photosynthesis": ["Plants turning sunlight into energy.", "Plants make glucose from sun, water, and CO2.", "How plants get their food from light."],
        "what is dna": ["Genetic instructions for life.", "Molecule carrying hereditary info.", "The code that makes you, you."],
        "what is blockchain": ["A distributed digital ledger.", "Decentralized record of transactions.", "Chain of blocks with data, shared across many computers."],
        "what is the speed of light": ["About 300,000 km/s.", "299,792 km/s in vacuum.", "Fast — 300 million meters per second."],
        "who was albert einstein": ["A physicist who developed relativity.", "Famous for E=mc².", "Revolutionary scientist, wild hair."],
        "what is sap": ["German enterprise software company.", "Makes business management software.", "ERP software giant."],
        "how do i learn programming": ["Pick a language, build projects.", "Start small, practice daily.", "Python first, then build things."],
        "how do i make pasta": ["Boil water, cook, drain, sauce.", "Salted boiling water, cook to package time, toss with sauce.", "Easy: boil, cook, drain, eat."],
        "how do i stay productive": ["Do 2-3 big things. No distractions.", "Deep work, then rest.", "Focus on what matters. Delete noise."],
        "how do i get better sleep": ["Consistent schedule, no screens, cool room.", "Regular bedtime, dark room, no caffeine late.", "Same wake time every day."],
        "how do i cook eggs": ["Scrambled: whisk, low heat, stir. Fried: crack, flip.", "Boil, scramble, or fry — all easy.", "Eggs are forgiving. Medium heat."],
        "tell me a joke": ["Why don't scientists trust atoms? They make up everything.", "Why did the programmer quit? Didn't get arrays.", "Why is Java like a bear? It has garbage collection."],
        "give me a quote": ["Do great work. Love what you do. — Jobs", "Stay hungry, stay foolish.", "The best time to plant a tree was 20 years ago."],
        "thank you": ["You're welcome!", "Anytime.", "Glad to help!"],
        "thanks": ["No problem.", "Sure thing.", "Happy to!"],
        "that makes sense": ["Good!", "Glad it does.", "Let me know if you want more detail."],
        "i don't understand": ["No worries. What part?", "I'll explain differently. What section?", "Which bit is unclear?"],
        "can you explain that again": ["Of course. What part?", "Sure! Which detail?", "Absolutely — what should I focus on?"],
        "maybe": ["Take your time.", "No rush.", "Sure."],
        "i agree": ["Great minds.", "Indeed.", "Same page."],
        "wow": ["Right?", "Mind-blowing.", "Crazy, huh?"],
        "interesting": ["It is.", "Fascinating stuff.", "Yeah, wild."],
        "really": ["Yeah.", "For real.", "Absolutely."],
        "what is your favorite color": ["Blue.", "I like blue.", "Electric blue."],
        "cats or dogs": ["Both cool.", "Dogs are loyal, cats are chill.", "Depends on your lifestyle."],
        "coffee or tea": ["Both.", "Coffee for work, tea for rest.", "Black coffee."],
        "what is success": ["Achieving what matters to you.", "Meeting your own goals.", "Doing what you said you'd do."],
        "write a haiku": ["Keys tap in silence.\\nCode compiles without error.\\nCoffee runs cold now.", "Morning sun rises.\\nBugs hide in the codebase.\\nTests find them all.", "Cursor blinks slowly.\\nIdeas flow like a river.\\nShip it by Friday."],
        "inspire me": ["You survived every bad day so far.", "Small steps every day compound.", "Done is better than perfect."],
        "explain gravity simply": ["Big things pull small things.", "Throw a ball up, it comes down.", "Mass attracts mass."],
        "what is recursion": ["Function calls itself.", "Solving big problems by solving smaller ones.", "Loops that look like themselves."],
        "what is an api": ["Program-to-program interface.", "Two apps talking to each other.", "Defined way to request data."],
        "what should i read": ["Sapiens. Atomic Habits.", "Dune. Project Hail Mary.", "Anything by Cal Newport."],
        "how do i make friends": ["Be interested in people.", "Show up consistently.", "Listen more than you talk."],
        "what is a good hobby": ["Coding, reading, hiking.", "Photography, cooking, music.", "Anything that gets you in flow."],
        "what is artificial intelligence": ["Machines acting smart.", "Computers mimicking human thinking.", "Pattern recognition at scale."],
        "what is a neural network": ["Brain-inspired computing.", "Layers of math that learn patterns.", "Functions stacked to find features."],
        "what is the internet": ["Global connected computers.", "Network of networks.", "Packets traveling across the world."],
        "what is electricity": ["Flow of charge.", "Electrons moving through wires.", "Power that runs everything."],
        "what is water made of": ["H₂O.", "Two hydrogens, one oxygen.", "H2O molecules."],
        "what is climate change": ["Earth getting warmer due to human activity.", "Long-term weather shifts.", "Rising temps, changing patterns."],
        "how do i start a business": ["Find a problem, solve it, charge money.", "Validate demand first.", "Start tiny. Iterate."],
        "how do i improve my writing": ["Read more, write daily, edit hard.", "Copy writers you admire.", "Short sentences. Cut fluff."],
        "how do i deal with stress": ["Exercise, sleep, talk to someone.", "Control what you can. Let go of rest.", "Breathe. Then act."],
        "who is the president": ["As of my data, Joe Biden.", "Joe Biden.", "US President is Joe Biden."],
        "tell me about ai": ["AI is machines that learn and decide.", "From chatbots to cars that drive themselves.", "Pattern recognition plus compute."],
        "tell me your story": ["I learned from books, now I talk.", "Started as weights, ended as words.", "Born in code, raised on literature."],
    }

    with open(out_path, "w", encoding="utf-8") as f:
        for block in range(n // 30):
            f.write(SYSTEM)
            for _ in range(30):
                q = random.choice(list(answers.keys()))
                a = random.choice(answers[q])
                if random.random() < 0.1:
                    q = random.choice(["Hey, ", "", "Can you tell me ", "Quick question: "]) + q
                f.write(f"<|user|>{q}<|end|>\n")
                f.write(f"<|assistant|>{a}<|end|>\n\n")

    print(f"v4: {out_path} | {os.path.getsize(out_path):,} bytes | {n} turns")

if __name__ == "__main__":
    generate_v4()
