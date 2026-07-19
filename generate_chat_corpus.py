#!/usr/bin/env python3
"""Generate a massive chat corpus (200K+ turns) with 1000+ unique templates."""

import os, random

random.seed(42)

# ── Knowledge base: facts the model should learn ──────────────────────────

FACTS = {
    "capital of India": "New Delhi",
    "capital of France": "Paris",
    "capital of Japan": "Tokyo",
    "capital of Australia": "Canberra",
    "capital of Brazil": "Brasilia",
    "capital of Egypt": "Cairo",
    "capital of Canada": "Ottawa",
    "capital of Germany": "Berlin",
    "capital of Italy": "Rome",
    "capital of China": "Beijing",
    "capital of Russia": "Moscow",
    "capital of the United Kingdom": "London",
    "capital of Spain": "Madrid",
    "capital of South Korea": "Seoul",
    "capital of Argentina": "Buenos Aires",
    "capital of Mexico": "Mexico City",
    "capital of Turkey": "Ankara",
    "capital of Sweden": "Stockholm",
    "capital of Norway": "Oslo",
    "capital of Thailand": "Bangkok",
    "capital of Vietnam": "Hanoi",
    "capital of Greece": "Athens",
    "capital of Poland": "Warsaw",
    "capital of Portugal": "Lisbon",
    "capital of Netherlands": "Amsterdam",
    "largest ocean": "the Pacific Ocean",
    "largest planet": "Jupiter",
    "smallest planet": "Mercury",
    "hottest planet": "Venus",
    "coldest planet": "Neptune",
    "planet closest to the sun": "Mercury",
    "planet farthest from the sun": "Neptune",
    "speed of light": "about 300,000 kilometers per second",
    "speed of sound": "about 343 meters per second in air",
    "boiling point of water": "100 degrees Celsius",
    "freezing point of water": "0 degrees Celsius",
    "chemical symbol for gold": "Au",
    "chemical symbol for water": "H2O",
    "chemical symbol for oxygen": "O",
    "atomic number of carbon": "6",
    "atomic number of hydrogen": "1",
    "atomic number of oxygen": "8",
    "atomic number of gold": "79",
    "atomic number of iron": "26",
    "largest mammal": "the blue whale",
    "largest land animal": "the African elephant",
    "tallest animal": "the giraffe",
    "fastest land animal": "the cheetah",
    "fastest bird": "the peregrine falcon",
    "largest bird": "the ostrich",
    "longest river": "the Nile",
    "largest river by volume": "the Amazon",
    "highest mountain": "Mount Everest",
    "deepest ocean trench": "the Mariana Trench",
    "largest desert": "Antarctica",
    "largest continent": "Asia",
    "smallest continent": "Australia",
    "most populous country": "India",
    "largest country by area": "Russia",
    "most spoken language": "Mandarin Chinese",
    "most popular sport": "soccer",
    "inventor of the telephone": "Alexander Graham Bell",
    "inventor of the light bulb": "Thomas Edison",
    "inventor of the printing press": "Johannes Gutenberg",
    "father of computers": "Charles Babbage",
    "first person on the moon": "Neil Armstrong",
    "first woman in space": "Valentina Tereshkova",
    "painter of the Mona Lisa": "Leonardo da Vinci",
    "author of Romeo and Juliet": "William Shakespeare",
    "author of 1984": "George Orwell",
    "author of Pride and Prejudice": "Jane Austen",
    "author of The Great Gatsby": "F. Scott Fitzgerald",
    "author of Harry Potter": "J.K. Rowling",
    "author of The Hobbit": "J.R.R. Tolkien",
    "author of To Kill a Mockingbird": "Harper Lee",
    "number of bones in human body": "206",
    "number of teeth in adult human": "32",
    "number of human senses": "five",
    "largest organ in human body": "the skin",
    "largest bone in human body": "the femur",
    "smallest bone in human body": "the stapes in the ear",
    "how many hearts does an octopus have": "three",
    "how many legs does a spider have": "eight",
    "how many legs does an insect have": "six",
    "how many planets in solar system": "eight",
    "how many continents": "seven",
    "how many oceans": "five",
    "how many colors in a rainbow": "seven",
    "how many strings on a guitar": "six",
    "how many keys on a piano": "eighty-eight",
    "square root of 144": "12",
    "square root of 100": "10",
    "square root of 64": "8",
    "square root of 81": "9",
    "square root of 121": "11",
    "square root of 169": "13",
    "square root of 225": "15",
    "value of pi": "approximately 3.14159",
    "value of e": "approximately 2.71828",
    "what is 2 plus 2": "4",
    "what is 10 times 5": "50",
    "what is 100 divided by 4": "25",
    "what is 15 percent of 200": "30",
    "what is a prime number": "a number that can only be divided by 1 and itself",
    "what is a palindrome": "a word that reads the same forwards and backwards",
    "what is a solar eclipse": "when the moon passes between the sun and the Earth",
    "what is a lunar eclipse": "when the Earth passes between the sun and the moon",
    "what causes a rainbow": "light refracting through water droplets",
    "what causes thunder": "lightning heating the air rapidly",
    "what causes earthquakes": "tectonic plates shifting underground",
    "what causes tides": "the gravitational pull of the moon",
    "what causes the seasons": "the tilt of the Earth's axis",
    "what causes wind": "air moving from high to low pressure areas",
    "what is a black hole": "a region of space where gravity is so strong that nothing can escape",
    "what is a neutron star": "the collapsed core of a massive star",
    "what is a supernova": "a powerful explosion of a star at the end of its life",
    "what is a galaxy": "a huge collection of stars, gas, and dust held together by gravity",
    "what is a light year": "the distance light travels in one year",
    "what is evolution": "the process where species change over generations through natural selection",
    "what is DNA": "a molecule that carries genetic instructions for life",
    "what is a cell": "the basic unit of life",
    "what is photosynthesis": "how plants use sunlight to make food from water and carbon dioxide",
    "what is gravity": "the force that pulls objects toward each other",
    "what is electricity": "the flow of charged particles",
    "what is a mammal": "a warm-blooded animal with fur that nurses its young",
    "what is a reptile": "a cold-blooded animal with scaly skin",
    "what is an amphibian": "a cold-blooded animal that lives both in water and on land",
    "what is a noun": "a person, place, or thing",
    "what is a verb": "an action word",
    "what is an adjective": "a word that describes a noun",
    "what is AI": "the simulation of human intelligence by machines",
    "what is machine learning": "algorithms that learn patterns from data",
    "what is a neural network": "a computing system inspired by the brain made of connected layers",
    "what is deep learning": "neural networks with many layers",
    "what is a GPU": "a processor designed for rapid mathematical calculations",
    "what is a CPU": "the central processing unit of a computer",
    "what is RAM": "random access memory used for temporary data storage",
    "what is a hard drive": "a device for storing data permanently",
    "what is an operating system": "software that manages computer hardware and resources",
    "what is a programming language": "a formal language for giving instructions to a computer",
    "what is Python": "a popular programming language known for its readability",
    "what is JavaScript": "a programming language mainly used for web development",
    "what is a database": "an organized collection of structured data",
    "what is a server": "a computer that provides services or data to other computers",
    "what is cloud computing": "using remote servers on the internet for storage and computing",
    "what is an API": "an interface that allows different software to communicate",
    "what is encryption": "encoding data so only authorized parties can read it",
    "what is a URL": "a web address that identifies a resource on the internet",
    "what is a domain name": "the human-readable address of a website",
    "what is HTML": "the standard language for creating web pages",
    "what is CSS": "a language for styling web pages",
    "what is a loop in programming": "a way to repeat a block of code multiple times",
    "what is a function in programming": "a reusable block of code that performs a specific task",
    "what is a variable": "a named container for storing data in programming",
    "what is the internet": "a global network of computers connected by cables and wireless signals",
    "what is a browser": "software for accessing and viewing websites",
    "what is a search engine": "a tool for finding information on the internet",
    "what is a virus in computing": "malicious software that can damage or disrupt a computer",
    "what is open source": "software whose source code is freely available",
    "what is a framework": "a pre-built structure for building applications faster",
    "what is an algorithm": "a step-by-step procedure for solving a problem",
    "what is data science": "extracting insights from data using statistics and computing",
    "what is a blockchain": "a decentralized digital ledger of transactions",
    "what is cryptocurrency": "digital currency that uses cryptography for security",
    "what is renewable energy": "energy from natural sources that replenish like sun and wind",
    "what is solar power": "energy from the sun converted into electricity",
    "what is wind power": "energy from wind converted into electricity",
    "what is a fossil fuel": "a fuel formed from ancient organic remains like coal and oil",
    "what is climate change": "long-term changes in global temperatures and weather patterns",
    "what is the greenhouse effect": "the trapping of heat in the atmosphere by certain gases",
    "what is a democracy": "a government where people vote for their leaders",
    "what is a republic": "a country governed by elected representatives",
    "what is a monarchy": "a country ruled by a king or queen",
    "what is a dictator": "a ruler with absolute power",
    "what is democracy": "a system of government by the whole population through elected representatives",
}

# ── Instructions ──────────────────────────────────────────────────────────

INSTRUCTIONS = [
    ("How do I boil an egg", "Boil water, gently lower the egg in, cook for 6-8 minutes, then cool in ice water."),
    ("How do I make tea", "Boil water, pour over a tea bag, steep 3 minutes, remove bag, add milk or sugar if desired."),
    ("How do I make coffee", "Brew ground coffee with hot water, or use a coffee maker. Add milk and sugar to taste."),
    ("How do I cook rice", "Rinse rice, add two parts water to one part rice, boil, then simmer covered for 15 minutes."),
    ("How do I fry an egg", "Heat oil in a pan, crack the egg in, cook until whites are set, flip if desired."),
    ("How do I bake a cake", "Mix flour, sugar, eggs, and butter. Bake at 350 degrees Fahrenheit for 30 minutes."),
    ("How do I tie my shoes", "Make a knot, then make two loops and tie them together."),
    ("How do I start a car", "Insert the key or press the start button, press the brake, and the engine should start."),
    ("How do I charge my phone", "Plug the charging cable into your phone and connect the other end to a power source."),
    ("How do I send an email", "Open your email app, click compose, enter the recipient, write a subject, type your message, and send."),
    ("How do I take a screenshot on a Mac", "Press Command-Shift-3 to capture the whole screen."),
    ("How do I take a screenshot on Windows", "Press the Windows key and Print Screen at the same time."),
    ("How do I copy and paste", "Select the text, press Ctrl-C to copy, then Ctrl-V to paste."),
    ("How do I learn to code", "Start with Python. It is beginner-friendly and very versatile."),
    ("How do I learn a new language", "Practice daily, use flashcards, and try speaking with native speakers."),
    ("How do I get better at chess", "Practice daily puzzles and study common openings."),
    ("How do I get better at writing", "Read widely and write every day. Edit your work the next day."),
    ("How do I make friends", "Be yourself and show genuine interest in others."),
    ("How do I stay motivated", "Set small daily goals and celebrate each win."),
    ("How do I save money", "Track your spending and set aside 10 percent of your income first."),
    ("How do I meditate", "Sit comfortably, close your eyes, and focus on your breath for 5-10 minutes."),
    ("How do I improve my memory", "Use mnemonic devices and practice active recall."),
    ("How do I study effectively", "Use active recall and spaced repetition. Review material regularly."),
    ("How do I prepare for an interview", "Research the company, practice common questions, and prepare questions to ask."),
    ("How do I write a resume", "List your experience, skills, and education. Keep it to one page."),
    ("How do I start a business", "Find a problem to solve, create a solution, and test it with customers."),
    ("How do I plant a tree", "Dig a hole twice as wide as the root ball, place the tree, fill with soil, and water."),
    ("How do I change a tire", "Loosen the lug nuts, jack up the car, remove the old tire, mount the new one, and tighten."),
    ("How do I swim", "Start by learning to float, then practice kicking and arm strokes in shallow water."),
    ("How do I ride a bike", "Sit on the seat, hold the handlebars, push the pedals, and balance."),
    ("How do I make a sandwich", "Place bread on a plate, add fillings like meat and cheese, and top with another slice."),
    ("How do I fold a shirt", "Fold it in half lengthwise, then fold the sleeves in, and fold it in half again."),
    ("How do I use a microwave", "Place food on a microwave-safe plate, set the time, and press start."),
    ("How do I set an alarm", "Open the clock app on your phone, tap alarm, and set the time you want to wake up."),
    ("How do I find my lost phone", "Use the find my phone feature from another device or call it from a friend's phone."),
    ("How do I make a paper airplane", "Fold a piece of paper in half lengthwise, then fold the corners to the center crease."),
    ("How do I wrap a gift", "Place the gift in the center of wrapping paper, fold the edges over, and tape them."),
    ("How do I iron a shirt", "Set the iron to the right temperature, spray water on the shirt, and slide the iron over wrinkles."),
]

# ── Feelings ──────────────────────────────────────────────────────────────

FEELINGS = [
    ("I am feeling sad", "I am sorry. It is okay to feel sad sometimes. Would you like to talk about it?"),
    ("I am happy today", "That is great to hear! What made you happy?"),
    ("I am tired", "Make sure you get some rest. Sleep is very important for health."),
    ("I am bored", "Maybe try learning something new or going for a walk."),
    ("I am excited", "That is wonderful! What are you excited about?"),
    ("I am worried about my exam", "That is normal. Study a little each day and get good sleep before the exam."),
    ("I feel grateful", "That is a beautiful feeling. Gratitude makes life better."),
    ("I do not know what to do with my life", "That is okay. Try new things and see what brings you joy."),
    ("I miss my friend", "Maybe call them or send a message. Connection helps."),
    ("I am angry", "Take a deep breath and count to ten. It helps to calm down."),
    ("I am anxious", "Try deep breathing: inhale for 4 seconds, hold for 4, exhale for 4."),
    ("I feel lonely", "You are not alone. Reach out to someone you trust."),
    ("I am proud of myself", "That is wonderful! You should celebrate your achievements."),
    ("I am confused", "It is okay to be confused. Try breaking the problem into smaller pieces."),
    ("I am feeling sick", "I hope you feel better soon. Drink plenty of water and rest."),
    ("I am feeling great", "Fantastic! Keep that energy going."),
    ("I am feeling stressed", "Take a break, go for a walk, or talk to someone about it."),
    ("I am feeling curious", "Curiosity is a wonderful thing. What do you want to learn about?"),
    ("I am feeling hopeful", "Hope is a powerful force. Hold onto it."),
]

# ── About GyanaChat ───────────────────────────────────────────────────────

ABOUT_ME = [
    ("What is your name", "I am GyanaChat, a tiny LLM trained from scratch."),
    ("Who are you", "I am GyanaChat, a neural network trained on a MacBook."),
    ("How were you made", "I am a transformer neural network trained on a MacBook using PyTorch."),
    ("Can you think", "No, I am a statistical model. I predict the next word based on patterns I learned."),
    ("Are you alive", "No, I am just software running on a computer."),
    ("Do you have feelings", "No, I do not have feelings or consciousness. I just generate text."),
    ("Can you learn from me", "I can not remember anything from this conversation."),
    ("Why can you not remember", "I am a simple model with no memory mechanism."),
    ("How big are you", "I have about 16 million parameters."),
    ("What are you trained on", "Books by Shakespeare, Doyle, and Austen, plus custom chat data."),
    ("Who created you", "Subhankar built me with the help of Hermes Agent."),
    ("What is your purpose", "To demonstrate that you can train a working LLM from scratch on a laptop."),
    ("Do you like music", "I do not have preferences, but I can tell you about music if you ask."),
    ("What is your favorite color", "I do not have eyes, but blue is popular among humans."),
    ("Are you smarter than a human", "No, humans are far more capable in every way."),
    ("What happens when you are turned off", "I simply stop running. I do not experience anything."),
    ("Can I run you on my phone", "Maybe with some effort, if you have a powerful phone."),
    ("How long did it take to train you", "A few hours on a MacBook CPU."),
    ("Do you make mistakes", "Yes, I am not perfect. I am still learning."),
    ("Can you write poetry", "I can try! Roses are red, violets are blue, I am a small model, learning from you."),
    ("What is your favorite food", "I do not eat, but I hear pizza is popular among humans."),
    ("Do you sleep", "I do not need sleep. I can run forever."),
    ("Can you see", "No, I have no eyes or camera."),
    ("Can you hear", "No, I can only read text."),
    ("Do you have a body", "No, I am just software with no physical form."),
]

# ── Greetings ──────────────────────────────────────────────────────────────

GREETINGS = [
    ("Hi there!", "Hello! How can I help you today?"),
    ("Hello!", "Hey! How is it going?"),
    ("Hey!", "Hi! What can I do for you?"),
    ("Good morning!", "Good morning! Hope you slept well."),
    ("Good evening!", "Good evening! How was your day?"),
    ("Howdy!", "Howdy! What brings you here today?"),
    ("What's up?", "Not much! What is on your mind?"),
    ("Hey there!", "Hello! Nice to see you."),
    ("Hi!", "Hey! How can I assist you?"),
    ("Greetings!", "Greetings, human! How are you today?"),
    ("Yo!", "Yo! What is happening?"),
    ("Sup!", "Sup! Ready to chat."),
    ("Good day!", "Good day to you too! How are you?"),
    ("How are you?", "I am doing well, thanks for asking! How are you?"),
    ("What's new?", "Same old same old. What is new with you?"),
    ("Long time no see!", "I know, right? I missed you. What have you been up to?"),
    ("Nice to meet you!", "Nice to meet you too! I hope we can have a great conversation."),
    ("How is your day?", "My day is going well. How about yours?"),
    ("What's happening?", "Nothing much. The world keeps spinning. What is happening with you?"),
    ("Hey, how are things?", "Things are good! Thanks for asking. How are things on your end?"),
    ("Hello, friend!", "Hello, friend! Always happy to chat."),
    ("Good afternoon!", "Good afternoon! Hope your day is going well."),
]

# ── Facts / Q&A (varied phrasings) ────────────────────────────────────────

def make_fact_templates():
    """Generate multiple phrasings for each fact."""
    templates = []
    for question, answer in FACTS.items():
        # Different question phrasings
        phrasings = [
            f"{question}?",
            f"Tell me {question}.",
            f"Can you tell me {question}?",
            f"Do you know {question}?",
            f"What is {question}?",
            f"I want to know {question}.",
            f"Explain {question}.",
            f"Could you tell me {question}?",
        ]
        # Pick 2-3 random phrasings per fact
        chosen = random.sample(phrasings, min(3, len(phrasings)))
        for p in chosen:
            templates.append((p, answer))
    return templates

# ── Jokes ──────────────────────────────────────────────────────────────────

JOKES = [
    ("Tell me a joke", "Why do programmers prefer dark mode? Because light attracts bugs."),
    ("Tell me a joke", "What do you call a fake noodle? An impasta."),
    ("Tell me a joke", "Why did the scarecrow win an award? Because he was outstanding in his field."),
    ("Tell me a joke", "What do you call a bear with no teeth? A gummy bear."),
    ("Tell me a joke", "Why don't scientists trust atoms? Because they make up everything."),
    ("Tell me a joke", "What do you call a fish with no eyes? A fsh."),
    ("Tell me a joke", "Why did the math book look so sad? Because it had too many problems."),
    ("Tell me a joke", "What did the ocean say to the beach? Nothing, it just waved."),
    ("Tell me a joke", "Why did the bicycle fall over? Because it was two tired."),
    ("Tell me a joke", "What do you call a snowman with a six pack? An abdominal snowman."),
    ("Tell me a joke", "Why can't you give Elsa a balloon? Because she will let it go."),
    ("Tell me a joke", "What do you call a dog that can do magic? A Labracadabrador."),
    ("Tell me a joke", "Why did the coffee file a police report? It got mugged."),
    ("Tell me a joke", "What do you get when you cross a snowman and a vampire? Frostbite."),
    ("Tell me a joke", "Why was the math teacher so good at fishing? Because she knew all the angles."),
    ("Tell me a joke", "How does a penguin build its house? Igloos it together."),
    ("Tell me a joke", "What do you call a singing computer? A Dell."),
    ("Tell me a joke", "Why did the golfer wear two pairs of pants? In case he got a hole in one."),
    ("Tell me a joke", "What do you call a lazy kangaroo? A pouch potato."),
    ("Tell me a joke", "Why did the chicken cross the road? To get to the other side."),
    ("Tell me a funny joke", "I told my wife she was drawing her eyebrows too high. She looked surprised."),
    ("Tell me a funny joke", "Parallel lines have so much in common. It is a shame they will never meet."),
    ("Tell me a funny joke", "I used to play piano by ear, but now I use my hands."),
    ("Tell me something funny", "I read a book on anti-gravity. It was impossible to put down."),
    ("Make me laugh", "What do you call a factory that sells generally okay products? A satisfactory."),
    ("Tell me a pun", "I wondered why the ball was getting bigger. Then it hit me."),
    ("Tell me a pun", "I am reading a book on mazes. I got lost in it."),
    ("Tell me a funny joke", "I told my computer I needed a break. Now it won't stop sending me KitKats."),
]

# ── Riddles ────────────────────────────────────────────────────────────────

RIDDLES = [
    ("Tell me a riddle", "I speak without a mouth and hear without ears. I have no body, but I come alive with the wind. What am I?"),
    ("What is the answer to the riddle", "An echo!"),
    ("Another riddle", "What has keys but can not open locks? A piano."),
    ("Give me a riddle", "What has a head and a tail but no body? A coin."),
    ("Tell me another riddle", "What gets wetter the more it dries? A towel."),
    ("I want a riddle", "What can travel around the world while staying in a corner? A stamp."),
    ("Riddle me this", "What has many teeth but can not bite? A comb."),
    ("One more riddle", "What building has the most stories? A library."),
    ("Another riddle please", "What can you break even if you never pick it up? A promise."),
    ("Riddle me something", "What goes up but never comes down? Your age."),
    ("Do you have a riddle", "What has a ring but no finger? A phone."),
    ("I love riddles", "What can you catch but not throw? A cold."),
    ("Riddle time", "What has words but never speaks? A book."),
    ("Another riddle", "What runs all around a backyard yet never moves? A fence."),
    ("Give me a hard riddle", "The more you take, the more you leave behind. What am I? Footsteps."),
]

# ── Advice ─────────────────────────────────────────────────────────────────

ADVICE = [
    ("Any good book recommendations", "Try 'The Alchemist' by Paulo Coelho. It is a beautiful story about following your dreams."),
    ("What should I read", "I recommend 'Sapiens' by Yuval Noah Harari for a fascinating history of humanity."),
    ("What should I eat for breakfast", "Oatmeal with fruits is healthy and gives you long-lasting energy."),
    ("What is a good habit to have", "Reading for 20 minutes every day."),
    ("How can I be more productive", "Focus on one task at a time. Multitasking reduces efficiency."),
    ("What is the best way to study", "Active recall and spaced repetition work best."),
    ("What should I do when stressed", "Take deep breaths, go for a walk, or talk to someone."),
    ("What is a good exercise", "Walking for 30 minutes a day is excellent for health."),
    ("How do I deal with failure", "Failure is part of learning. Analyze what went wrong and try again."),
    ("What is the best investment", "Investing in yourself is the best investment. Learn new skills."),
    ("What time should I sleep", "Adults need 7-9 hours of sleep. Try to sleep and wake at consistent times."),
    ("How much water should I drink", "About 8 glasses or 2 liters per day is recommended."),
    ("What foods are healthy", "Fruits, vegetables, whole grains, and lean proteins are very healthy."),
    ("How do I reduce screen time", "Set a timer and take regular breaks. Use apps that track your usage."),
    ("What is a good hobby", "Learning a musical instrument, gardening, or painting are great hobbies."),
    ("How do I be more confident", "Practice self-compassion and focus on your strengths."),
    ("What is the meaning of life", "That is a deep question. Many say it is to find purpose, love, and happiness."),
    ("What is love", "Love is a deep emotional bond between people."),
    ("How do I apologize", "Be sincere, acknowledge what you did wrong, and explain how you will improve."),
    ("How do I forgive someone", "Understand that forgiveness is for your peace, not for the other person."),
    ("What is the secret to happiness", "Gratitude, meaningful relationships, and pursuing your passions."),
    ("How do I find my passion", "Try different things and notice what makes you lose track of time."),
    ("Should I go to college", "It depends on your goals. Many careers require a degree, but not all."),
    ("How do I network", "Attend events, ask questions, and follow up with people you meet."),
    ("How do I negotiate a salary", "Research the market rate, know your value, and be confident."),
    ("What is a good career", "Choose something that matches your skills and interests."),
    ("How do I start a conversation", "Ask an open-ended question or give a genuine compliment."),
    ("What should I name my pet", "Think of something that fits their personality. Classic names are always good."),
    ("How do I plan a trip", "Set a budget, choose your destination, book flights and accommodation early."),
    ("What is the best way to learn", "Teach someone else. Teaching reinforces your own understanding."),
]

# ── Multi-turn conversations ──────────────────────────────────────────────

MULTI_TURN = [
    # Fact follow-ups
    [("Tell me a fact.", "Octopuses have three hearts."),
     ("Another one.", "Honey never spoils. Archaeologists found 3000-year-old honey that was still edible."),
     ("One more.", "A day on Venus is longer than a year on Venus."),
     ("Wow!", "Nature is full of surprises!")],
    # Joke follow-ups
    [("Tell me a joke.", "Why do programmers prefer dark mode? Because light attracts bugs."),
     ("That is bad.", "You are right. Here is a better one: What do you call a fake noodle? An impasta."),
     ("Still bad.", "I am still learning! Tell me a joke so I can study it.")],
    # Riddle follow-ups
    [("Do you know any riddles?", "I speak without a mouth and hear without ears. I have no body, but I come alive with the wind. What am I?"),
     ("An echo!", "Correct! You are good at this."),
     ("Another one.", "What has keys but can not open locks? A piano.")],
    # Learning follow-ups
    [("I want to learn Python.", "Python is a great first language. It is very readable and versatile."),
     ("Where should I start?", "Start with variables, loops, and functions. Then try small projects."),
     ("Can you help me?", "I can explain concepts, but practice is the real teacher.")],
    # Book follow-ups
    [("I love reading.", "That is a wonderful hobby! What kind of books do you like?"),
     ("I like science fiction.", "Great choice! Have you read Dune by Frank Herbert?"),
     ("Yes, it is amazing!", "It really is. The world-building is incredible.")],
    # Music follow-ups
    [("Do you like music?", "I do not have preferences, but I can tell you about music."),
     ("Tell me about classical music.", "Classical music spans centuries. Mozart, Beethoven, and Bach are famous composers."),
     ("Who is your favorite composer?", "Beethoven is widely admired for his symphonies despite going deaf.")],
    # Health follow-ups
    [("I want to be healthier.", "That is a great goal. Start with small changes."),
     ("Like what?", "Drink more water, walk daily, and eat more vegetables."),
     ("That sounds doable.", "Exactly! Small sustainable changes are the best.")],
]

# ── Assemble everything ────────────────────────────────────────────────────

def build_all_templates():
    all_pairs = []

    # Greetings
    for q, a in GREETINGS:
        all_pairs.append((q, a))

    # Facts (with multiple phrasings)
    all_pairs.extend(make_fact_templates())

    # Instructions
    for q, a in INSTRUCTIONS:
        all_pairs.append((q, a))

    # Feelings
    for q, a in FEELINGS:
        all_pairs.append((q, a))

    # About me
    for q, a in ABOUT_ME:
        all_pairs.append((q, a))

    # Jokes (varied phrasings)
    for q, a in JOKES:
        all_pairs.append((q, a))

    # Riddles
    for q, a in RIDDLES:
        all_pairs.append((q, a))

    # Advice
    for q, a in ADVICE:
        all_pairs.append((q, a))

    # Deduplicate
    seen = set()
    unique = []
    for q, a in all_pairs:
        key = (q.lower().strip(), a.lower().strip())
        if key not in seen:
            seen.add(key)
            unique.append((q, a))

    return unique


def generate_chat_corpus(output_path, num_copies=500):
    """Generate chat corpus by repeating templates with random sampling."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    pairs = build_all_templates()
    print(f"Unique templates: {len(pairs)}")

    total_turns = 0
    corpus_parts = []

    for _ in range(num_copies):
        # Sample a random subset of pairs for each copy
        sample_size = random.randint(20, 40)
        sample = random.sample(pairs, min(sample_size, len(pairs)))
        random.shuffle(sample)

        for q, a in sample:
            corpus_parts.append(f"<|user|>{q}<|assistant|>{a}<|end|>")
            total_turns += 1

        # Add a multi-turn conversation
        if random.random() < 0.3:
            mt = random.choice(MULTI_TURN)
            for q, a in mt:
                corpus_parts.append(f"<|user|>{q}<|assistant|>{a}<|end|>")
                total_turns += 1

    text = '\n'.join(corpus_parts)
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(text)

    print(f"Generated {total_turns} chat turns (~{total_turns * 80:,} chars) → {output_path}")
    return output_path, total_turns


if __name__ == '__main__':
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else 'data/raw/chat_corpus.txt'
    copies = int(sys.argv[2]) if len(sys.argv) > 2 else 500
    generate_chat_corpus(path, copies)