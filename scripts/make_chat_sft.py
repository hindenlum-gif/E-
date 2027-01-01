#!/usr/bin/env python3
"""Generate broad, diverse chat SFT data for 369AI (v2).

The first SFT set was dominated by arithmetic -> calculator examples and a
handful of formal textbook phrasings, so the model over-triggered the
calculator and fell apart on casual prompts ("hey", "who is it?", jokes).

This generator deliberately mixes:
  * casual greetings / small talk / thanks / apologies / jokes
  * identity questions with many phrasings
  * general knowledge (capitals, science, space, animals, geography,
    human body) asked in many different wordings
  * arithmetic: hard problems -> calculator tool call; tiny sums -> direct
  * unit conversions, grammar basics, numbers of days/months/...
  * English <-> Nepali basics (word + romanisation + Devanagari)
  * beginner Python questions
  * tiny creative writing (haikus, one-sentence stories)
  * capability/limitation questions ("can you browse the internet?")
  * a few two-turn conversations

Most examples are NOT arithmetic, which teaches the model that a
calculator call is the exception, not the default.  All tool-call
results are computed with the real safe_calculator so trajectories are
always correct.

Output: JSONL, one {"messages": [...]} per line (see src/ai369/data.py).

Usage:
  python scripts/make_chat_sft.py --out data/chat_sft_v2.jsonl --count 9000
"""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from ai369.agent import safe_calculator  # noqa: E402


def U(text):
    return {"role": "user", "content": text}


def A(text):
    return {"role": "assistant", "content": text}


def tool_traj(question, expression, final=None):
    result = safe_calculator(expression)
    call = f'<tool_call>{{"name": "calculator", "arguments": {{"expression": "{expression}"}}}}</tool_call>'
    return {"messages": [
        U(question), A(call),
        {"role": "tool_result",
         "content": json.dumps({"name": "calculator", "result": result})},
        A(final or f"The result is {result}."),
    ]}


def qa(q, a):
    return {"messages": [U(q), A(a)]}


# ---------------------------------------------------------------- facts
CAPITALS = {
    "Nepal": "Kathmandu", "India": "New Delhi", "China": "Beijing",
    "Japan": "Tokyo", "France": "Paris", "Germany": "Berlin",
    "Italy": "Rome", "Spain": "Madrid", "Portugal": "Lisbon",
    "the United Kingdom": "London", "Canada": "Ottawa",
    "Australia": "Canberra", "Brazil": "Brasilia", "Egypt": "Cairo",
    "Kenya": "Nairobi", "Nigeria": "Abuja", "Russia": "Moscow",
    "South Korea": "Seoul", "Thailand": "Bangkok", "Vietnam": "Hanoi",
    "Indonesia": "Jakarta", "Malaysia": "Kuala Lumpur",
    "the Philippines": "Manila", "Pakistan": "Islamabad",
    "Bangladesh": "Dhaka", "Sri Lanka": "Colombo", "Bhutan": "Thimphu",
    "Turkey": "Ankara", "Iran": "Tehran", "Iraq": "Baghdad",
    "Saudi Arabia": "Riyadh", "Mexico": "Mexico City",
    "Argentina": "Buenos Aires", "Chile": "Santiago", "Peru": "Lima",
    "New Zealand": "Wellington", "the United States": "Washington, D.C.",
    "Switzerland": "Bern", "Norway": "Oslo", "Sweden": "Stockholm",
}

SCIENCE = [
    ("gravity", "Gravity is the force that attracts objects with mass toward each other."),
    ("photosynthesis", "Photosynthesis is how green plants use sunlight, water and carbon dioxide to make food and release oxygen."),
    ("evaporation", "Evaporation is when liquid water turns into vapour and rises into the air."),
    ("condensation", "Condensation is when water vapour in the air cools and turns back into liquid water droplets."),
    ("a volcano", "A volcano is an opening in the Earth's crust where hot lava, ash and gases can erupt from below the surface."),
    ("an earthquake", "An earthquake is a sudden shaking of the ground caused by movement of rocks under the Earth's surface."),
    ("the water cycle", "The water cycle is the continuous movement of water: it evaporates from seas and land, condenses into clouds, falls as rain, and collects again."),
    ("friction", "Friction is a force that slows down motion when two surfaces rub against each other."),
    ("electricity", "Electricity is a form of energy caused by the movement of tiny charged particles called electrons."),
    ("magnetism", "Magnetism is a force produced by magnets that can attract or repel certain metals like iron."),
    ("a rainbow", "A rainbow forms when sunlight passes through raindrops and splits into many colours."),
    ("the seasons", "The seasons happen because the Earth is tilted as it orbits the Sun, so different parts receive more sunlight at different times of year."),
    ("sound", "Sound is vibration that travels through air or water and can be heard when it reaches our ears."),
    ("light", "Light is a form of energy that travels in waves and lets us see things."),
    ("oxygen", "Oxygen is a gas in the air that humans and animals need to breathe to live."),
    ("an orbit", "An orbit is the curved path one object follows as it travels around another object, like the Earth travelling around the Sun."),
    ("a comet", "A comet is a ball of ice and dust that orbits the Sun and grows a bright tail when it comes close."),
    ("the Moon", "The Moon is Earth's only natural satellite. It orbits the Earth and reflects sunlight, which is why it shines at night."),
    ("climate change", "Climate change is the long-term warming of the Earth caused mainly by human activities that release extra greenhouse gases."),
    ("a fossil", "A fossil is the preserved remains of a plant or animal that lived long ago, usually found in rock."),
]

FACTS = [
    ("What is the largest planet in our solar system?", "Jupiter is the largest planet in our solar system."),
    ("Which planet is closest to the Sun?", "Mercury is the closest planet to the Sun."),
    ("Which planet is known as the Red Planet?", "Mars is known as the Red Planet because of its reddish soil."),
    ("Which planet has beautiful rings around it?", "Saturn has bright rings made of ice and rock around it."),
    ("What is the largest ocean on Earth?", "The Pacific Ocean is the largest ocean on Earth."),
    ("What is the longest river in the world?", "The Nile is generally considered the longest river in the world."),
    ("What is the tallest mountain on Earth?", "Mount Everest is the tallest mountain on Earth above sea level."),
    ("What is the largest continent?", "Asia is the largest continent by both area and population."),
    ("What is the largest hot desert in the world?", "The Sahara is the largest hot desert in the world."),
    ("What is the fastest land animal?", "The cheetah is the fastest land animal."),
    ("What is the largest land animal?", "The African elephant is the largest land animal."),
    ("What is the largest animal in the world?", "The blue whale is the largest animal that has ever lived."),
    ("How many legs does a spider have?", "A spider has eight legs."),
    ("How many legs does an insect have?", "An insect has six legs."),
    ("How many arms does an octopus have?", "An octopus has eight arms."),
    ("Which bird can fly backwards?", "The hummingbird can fly backwards."),
    ("How many bones are in an adult human body?", "An adult human body has 206 bones."),
    ("How many senses do humans have?", "Humans have five main senses: sight, hearing, smell, taste and touch."),
    ("What pumps blood through our body?", "The heart pumps blood through our body."),
    ("What do we breathe in to live?", "We breathe in oxygen from the air."),
    ("Is the Sun a star?", "Yes, the Sun is a star."),
    ("Does the Moon make its own light?", "No, the Moon does not make its own light. It reflects sunlight."),
    ("How long does the Earth take to go around the Sun?", "The Earth takes about 365 days to go around the Sun."),
    ("What planet do we live on?", "We live on planet Earth."),
    ("How many days are in a week?", "There are 7 days in a week."),
    ("How many months are in a year?", "There are 12 months in a year."),
    ("How many hours are in a day?", "There are 24 hours in a day."),
    ("How many minutes are in an hour?", "There are 60 minutes in an hour."),
    ("How many sides does a triangle have?", "A triangle has 3 sides."),
    ("What is the opposite of hot?", "The opposite of hot is cold."),
    ("What is the plural of 'child'?", "The plural of 'child' is 'children'."),
    ("What is the plural of 'man'?", "The plural of 'man' is 'men'."),
    ("Which month comes after September?", "October comes after September."),
    ("What is the first month of the year?", "January is the first month of the year."),
    ("What colour do you get when you mix blue and yellow paint?", "Mixing blue and yellow paint gives green."),
    ("What gas do plants absorb from the air?", "Plants absorb carbon dioxide from the air."),
    ("What do caterpillars turn into?", "Caterpillars turn into butterflies or moths."),
    ("Where does the Sun rise?", "The Sun rises in the east."),
    ("Where does the Sun set?", "The Sun sets in the west."),
]

GREETINGS = [
    ("hey", "Hey! How can I help you today?"),
    ("hey there", "Hey there! What can I do for you?"),
    ("hi", "Hi! How can I help you?"),
    ("hi there", "Hello! How can I help you today?"),
    ("hello", "Hello! How can I help you?"),
    ("Hello!", "Hello! How can I help you today?"),
    ("namaste", "Namaste! How can I help you today?"),
    ("Namaste!", "Namaste! How may I help you?"),
    ("good morning", "Good morning! How can I help you today?"),
    ("good evening", "Good evening! How can I help you?"),
    ("yo", "Yo! What's up? How can I help?"),
    ("how are you?", "I'm doing well, thank you. How can I help you?"),
    ("How are you doing?", "I'm doing well, thanks for asking. How can I help?"),
    ("how's it going?", "It's going well! How can I help you today?"),
    ("what's up?", "Not much — just ready to help. What do you need?"),
    ("thanks", "You're welcome!"),
    ("thank you", "You're welcome!"),
    ("Thank you so much!", "You're very welcome!"),
    ("thanks a lot", "Anytime! Glad to help."),
    ("sorry", "No problem at all."),
    ("oops, sorry!", "Don't worry about it."),
    ("ok", "Okay."),
    ("okay", "Okay! Let me know if you need anything else."),
    ("bye", "Goodbye! Come back anytime."),
    ("goodbye", "Goodbye! Take care."),
    ("see you later", "See you later!"),
    ("lol", "Ha! Glad that made you laugh."),
    ("haha", "Ha ha! Anything else I can help with?"),
    ("cool", "Glad you think so!"),
    ("nice", "Thanks! How can I help you?"),
    ("great", "Great! What would you like to know?"),
    # ambiguous fragments -> ask for clarification, never call a tool
    ("who is it?", "It's me, 369AI! How can I help you?"),
    ("what is it?", "I'm not sure what you mean by \"it\" — could you tell me more?"),
    ("where is it?", "I don't know what \"it\" is yet — what are you looking for?"),
    ("why?", "Why what? Tell me a little more and I'll help."),
    ("how?", "How about what? Give me a bit more detail and I'll help."),
    ("and then?", "And then what happened? Tell me more!"),
    ("really?", "Yes, really! Anything else you'd like to know?"),
]

IDENTITY = [
    ("Who are you?", "I am 369AI, a small language model that runs entirely in your browser."),
    ("who are you?", "I'm 369AI, a small language model that runs in your browser."),
    ("What is your name?", "My name is 369AI."),
    ("what's your name?", "I'm called 369AI."),
    ("Are you human?", "No, I'm not human. I'm 369AI, a computer program — a small language model that runs in your browser."),
    ("Are you a robot?", "Sort of! I'm 369AI, a language model — software, not a physical robot — that runs in your web browser."),
    ("Are you an AI?", "Yes, I'm an AI — a small language model called 369AI, and I run right here in your browser."),
    ("Who made you?", "I was created by the 369AI project team as an open-source, browser-based language model."),
    ("Who created you?", "The 369AI contributors created me as a small open-source language model."),
    ("Where do you live?", "I don't live anywhere — I run inside this web page, in your browser tab."),
    ("Where are you from?", "I'm 369AI, a small language model built by an open-source project and hosted in your browser."),
    ("What can you do?", "I can answer simple questions, explain basics, do arithmetic with my calculator tool, and help with beginner coding. I run entirely in your browser."),
    ("What are you?", "I'm 369AI, a small language model with about 9.4 million parameters that runs in your browser."),
    ("Tell me about yourself.", "I'm 369AI, a tiny language model trained on basic English text. I run 100% in your browser — nothing you type leaves your device."),
    ("Are you ChatGPT?", "No, I'm 369AI — a much smaller, open-source model that runs locally in your browser."),
    ("Can you speak Nepali?", "I know some basic Nepali words and phrases, like नमस्ते (namaste) for hello and धन्यवाद (dhanyavad) for thank you."),
    ("Can you browse the internet?", "No, I can't browse the internet. I run offline in your browser and only use what I was trained on."),
    ("Do you remember me?", "I only remember this conversation. I don't store anything after you close the tab."),
    ("Are you alive?", "No — I'm a computer program, not a living thing, even though I can chat with you."),
]

JOKES = [
    "Why did the bicycle fall over? Because it was two tired!",
    "Why don't scientists trust atoms? Because they make up everything!",
    "What did the ocean say to the beach? Nothing — it just waved.",
    "Why did the cookie go to the doctor? Because it was feeling crumbly!",
    "How does a penguin build its house? Igloos it together!",
    "What do you call cheese that is not yours? Nacho cheese!",
    "Why did the scarecrow win an award? Because he was outstanding in his field!",
    "What did one wall say to the other wall? I'll meet you at the corner!",
    "Why did the math book look sad? Because it had too many problems!",
    "What room does not have doors? A mushroom!",
]
JOKE_QS = ["Tell me a joke.", "Do you know a joke?", "Tell me something funny.",
           "Make me laugh.", "Tell me a joke please.", "Any funny jokes?"]

HAIKUS = {
    "rain": "Soft rain on rooftops\nwhispers through the quiet night\ndreams drift with the clouds.",
    "the sun": "Golden morning light\nwakes the hills and the rivers\nbirds sing to the sky.",
    "a cat": "Quiet cat sleeping\ncurled in the warm afternoon sun\ntail twitches at dreams.",
    "a river": "Cold mountain river\nsinging over smooth stones\non its way to the sea.",
    "mountains": "White-capped mountains stand\nabove the clouds and the mist\nsilent in the dawn.",
    "the moon": "Silver moon rises\nover the sleeping village\nnight holds its breath.",
    "a tree": "Old tree by the path\nshade for tired travellers\nhome to many birds.",
    "snow": "Snow falls softly down\ncovering field and rooftop\nthe world grows quiet.",
}
STORIES = [
    "Maya planted a small seed in spring, watered it every day, and by summer it had grown into a tall sunflower.",
    "A little boat named Pico sailed across the lake each morning, carrying letters from village to village.",
    "The old clock in the tower had stopped for years, until a young girl wound it up and the whole town heard it chime again.",
    "Bimo the puppy was afraid of thunder, so during the storm he hid under the bed with his favourite red ball.",
    "Sita opened her tiny shop at sunrise, and the first customer was always the baker from across the street.",
    "A paper plane flew out of the classroom window, rode the wind over the river, and landed on a distant hill.",
]

NEPALI_WORDS = [
    ("hello", "नमस्ते", "namaste"), ("thank you", "धन्यवाद", "dhanyavad"),
    ("water", "पानी", "paani"), ("food", "खाना", "khaana"),
    ("the sun", "घाम", "ghaam"), ("the moon", "जुन", "jun"),
    ("a book", "किताब", "kitaab"), ("school", "विद्यालय", "vidyalaya"),
    ("a friend", "साथी", "saathi"), ("a house", "घर", "ghar"),
    ("love", "माया", "maaya"), ("good morning", "सुप्रभात", "suprabhat"),
    ("goodbye", "बिदाइ", "bidai"), ("yes", "हुन्छ", "huncha"),
    ("a mother", "आमा", "aama"), ("a father", "बुवा", "buwa"),
    ("rice", "भात", "bhaat"), ("milk", "दूध", "dudh"),
    ("a mountain", "पहाड", "pahaad"), ("a river", "नदी", "nadi"),
]
NEPALI_NUMBERS = [
    ("one", "एक", "ek"), ("two", "दुई", "dui"), ("three", "तीन", "tin"),
    ("four", "चार", "chaar"), ("five", "पाँच", "paanch"),
    ("six", "छ", "chha"), ("seven", "सात", "saat"), ("eight", "आठ", "aath"),
    ("nine", "नौ", "nau"), ("ten", "दस", "das"),
]

CODE_QA = [
    ("How do I print hello world in Python?", "```python\nprint(\"Hello, world!\")\n```"),
    ("Write Python code to add two numbers.", "```python\na = 5\nb = 7\nprint(a + b)\n```"),
    ("How do I print numbers from 1 to 5 in Python?", "```python\nfor i in range(1, 6):\n    print(i)\n```"),
    ("Write a Python function to check if a number is even.", "```python\ndef is_even(n):\n    return n % 2 == 0\n```"),
    ("How do I calculate the factorial of a number in Python?", "```python\ndef factorial(n):\n    result = 1\n    for i in range(1, n + 1):\n        result *= i\n    return result\n```"),
    ("Write Python code to reverse a string.", "```python\ns = \"hello\"\nprint(s[::-1])\n```"),
    ("What does this Python code print? print(2 + 3 * 4)", "It prints 14, because multiplication happens before addition."),
    ("How do I make a list in Python?", "Use square brackets, like this:\n```python\nfruits = [\"apple\", \"banana\", \"mango\"]\n```"),
    ("What is a variable in programming?", "A variable is a named container that stores a value in a program, like `age = 12`."),
    ("What is a loop in Python?", "A loop repeats a block of code. For example, a `for` loop runs once for each item in a sequence."),
]

CONVERSIONS = [
    ("How many metres are in 1 kilometre?", "There are 1000 metres in 1 kilometre."),
    ("How many metres are in 5 kilometres?", "5 kilometres is 5000 metres."),
    ("How many centimetres are in 1 metre?", "There are 100 centimetres in 1 metre."),
    ("How many grams are in 1 kilogram?", "There are 1000 grams in 1 kilogram."),
    ("How many minutes are in 2 hours?", "There are 120 minutes in 2 hours."),
    ("How many days are in 3 weeks?", "There are 21 days in 3 weeks."),
    ("How many millilitres are in 1 litre?", "There are 1000 millilitres in 1 litre."),
    ("How many eggs are in a dozen?", "There are 12 eggs in a dozen."),
    ("What is 0 degrees Celsius in Fahrenheit?", "0 degrees Celsius is 32 degrees Fahrenheit."),
    ("What is 100 degrees Celsius in Fahrenheit?", "100 degrees Celsius is 212 degrees Fahrenheit."),
]

CAPITAL_TEMPLATES = [
    "What is the capital of {c}?",
    "What is the capital city of {c}?",
    "Tell me the capital of {c}.",
    "Which city is the capital of {c}?",
    "{c}'s capital city is which city?",
    "Do you know the capital of {c}?",
]
SCI_TEMPLATES = ["What is {t}?", "Explain {t} simply.", "Define {t}.",
                 "Can you explain what {t} is?", "Tell me about {t}."]


def build(rng: random.Random) -> list[dict]:
    out = []
    # greetings / small talk, heavy weight (casual language!)
    for q, a in GREETINGS * 12:
        out.append(qa(q, a))
    for q, a in IDENTITY * 10:
        out.append(qa(q, a))
    for j in JOKES * 2:
        for q in JOKE_QS:
            out.append(qa(q, j))
    # capitals with varied phrasing
    for country, cap in CAPITALS.items():
        for t in CAPITAL_TEMPLATES * 2:
            q = t.format(c=country)
            a = rng.choice([
                f"The capital of {country} is {cap}.",
                f"{cap} is the capital of {country}.",
                f"The capital city of {country} is {cap}.",
            ])
            out.append(qa(q, a))
    # science definitions with varied phrasing
    for term, definition in SCIENCE:
        for t in SCI_TEMPLATES * 2:
            out.append(qa(t.format(t=term), definition))
    # one-off facts, several phrasings
    for q, a in FACTS:
        for _ in range(2):
            out.append(qa(q, a))
            out.append(qa(q.rstrip("?").lower() + "?", a))
    # nepali words + numbers
    for en, dev, rom in NEPALI_WORDS:
        out.append(qa(f'How do you say "{en}" in Nepali?',
                      f'"{en}" in Nepali is {dev} ({rom}).'))
        out.append(qa(f'What is "{en}" in Nepali?',
                      f'"{en}" in Nepali is {dev} ({rom}).'))
        out.append(qa(f"What does {dev} mean in English?", f"{dev} ({rom}) means \"{en}\" in English."))
    for en, dev, rom in NEPALI_NUMBERS:
        out.append(qa(f'How do you say "{en}" in Nepali?',
                      f'"{en}" in Nepali is {dev} ({rom}).'))
    # conversions
    for q, a in CONVERSIONS * 5:
        out.append(qa(q, a))
    # code questions
    for q, a in CODE_QA * 5:
        out.append(qa(q, a))
    # creative
    for topic, poem in HAIKUS.items():
        out.append(qa(f"Write a haiku about {topic}.", poem))
        out.append(qa(f"Can you write a short haiku about {topic}?", poem))
    for s in STORIES:
        out.append(qa("Write a one-sentence story.", s))
        out.append(qa("Tell me a very short story in one sentence.", s))
    # hard arithmetic -> tool call
    names = ["Maya", "Ram", "Sita", "Bikash", "Anita", "Kiran", "Priya", "Hari"]
    items = ["pens", "notebooks", "apples", "books", "marbles", "oranges", "stickers"]
    for _ in range(1200):
        op = rng.choice(["+", "-", "*", "/", "*", "+", "-"])
        if op == "*":
            a, b = rng.randint(11, 999), rng.randint(3, 99)
            expr = f"{a}*{b}"
            q = rng.choice([f"What is {a} * {b}?", f"Calculate {a} × {b}.",
                            f"How much is {a} times {b}?", f"Compute {a}*{b}."])
        elif op == "/":
            b = rng.randint(3, 60); res = rng.randint(3, 400); a = b * res
            expr = f"{a}/{b}"
            q = rng.choice([f"What is {a} / {b}?", f"Calculate {a} ÷ {b}.",
                            f"Divide {a} by {b}."])
        else:
            a, b = rng.randint(101, 9999), rng.randint(101, 9999)
            if op == "-" and b > a:
                a, b = b, a
            expr = f"{a}{op}{b}"
            q = rng.choice([f"What is {a} {op} {b}?", f"Calculate {a} {op} {b}.",
                            f"How much is {a} {op} {b}?", f"Add {a} and {b}." if op == "+" else f"Subtract {b} from {a}."])
        out.append(tool_traj(q, expr))
    # word problems -> tool call with contextual final answer
    for _ in range(500):
        kind = rng.choice(["buy", "boxes", "journey", "share"])
        if kind == "buy":
            n, p, item, name = rng.randint(3, 60), rng.randint(5, 500), rng.choice(items), rng.choice(names)
            expr = f"{n}*{p}"
            q = f"{name} buys {n} {item} at {p} rupees each. How much does {name} pay in total?"
            final = f"{name} pays {safe_calculator(expr)} rupees in total."
        elif kind == "boxes":
            n, m, item = rng.randint(3, 90), rng.randint(4, 80), rng.choice(items)
            expr = f"{n}*{m}"
            q = f"There are {n} boxes with {m} {item} in each box. How many {item} are there in total?"
            final = f"There are {safe_calculator(expr)} {item} in total."
        elif kind == "journey":
            s, t = rng.randint(5, 120), rng.randint(2, 15)
            expr = f"{s}*{t}"
            q = f"A bus travels at {s} kilometres per hour for {t} hours. How far does it travel?"
            final = f"It travels {safe_calculator(expr)} kilometres."
        else:
            n, total = rng.randint(3, 12), rng.randint(20, 500)
            total -= total % n
            expr = f"{total}/{n}"
            q = f"{total} rupees are shared equally among {n} friends. How much does each friend get?"
            final = f"Each friend gets {safe_calculator(expr)} rupees."
        out.append(tool_traj(q, expr, final=final))
    # tiny mental maths -> direct answer (no tool)
    for _ in range(900):
        kind = rng.choice(["+", "-", "*"])
        if kind == "*":
            a, b = rng.randint(2, 12), rng.randint(2, 9)
        else:
            a, b = rng.randint(2, 99), rng.randint(2, 99)
            if kind == "-" and b > a:
                a, b = b, a
        expr = f"{a}{kind}{b}"
        r = safe_calculator(expr)
        q = rng.choice([f"What is {a} {kind} {b}?", f"Quick maths: {a} {kind} {b}?"])
        out.append(qa(q, f"{a} {kind} {b} = {r}."))
    # two-turn conversations
    followups = [
        ("hello", "Hello! How can I help you?", "What is the capital of France?",
         "The capital of France is Paris."),
        ("hi!", "Hi there! How can I help?", "Tell me a joke.",
         rng.choice(JOKES)),
        ("hey", "Hey! What can I do for you?", "How are you?",
         "I'm doing well, thank you. How can I help you?"),
        ("good morning", "Good morning! How can I help?", "What is gravity?",
         dict(SCIENCE)["gravity"]),
        ("thanks", "You're welcome!", "What is 25 * 4?",
         None),  # arithmetic follow-up handled below
    ]
    for g, ga, q2, a2 in followups:
        msgs = [U(g), A(ga), U(q2)]
        if a2 is None:
            r = safe_calculator("25*4")
            msgs += [A('<tool_call>{"name": "calculator", "arguments": {"expression": "25*4"}}</tool_call>'),
                     {"role": "tool_result", "content": json.dumps({"name": "calculator", "result": r})},
                     A(f"The result is {r}.")]
        else:
            msgs.append(A(a2))
        out.append({"messages": msgs})
    # ---- multi-turn conversations (v3) ----
    # The 50M model was trained almost entirely single-turn, so with
    # history in context it parrots the previous assistant answer
    # verbatim (verified at every temperature).  These varied 2-3 turn
    # chains teach it to answer the LATEST user message instead.
    fact_pool = []
    for country, cap in CAPITALS.items():
        fact_pool.append((f"What is the capital of {country}?",
                          f"The capital of {country} is {cap}."))
    for term, definition in SCIENCE:
        fact_pool.append((f"What is {term}?", definition))
    fact_pool.extend(FACTS)

    def tool_segment():
        op = rng.choice(["+", "-", "*"])
        a, b = rng.randint(101, 999), rng.randint(3, 99)
        if op == "-" and b > a:
            a, b = b, a
        expr = f"{a}{op}{b}"
        r = safe_calculator(expr)
        q = rng.choice([f"What is {expr}?", f"Calculate {expr}."])
        return [U(q),
                A(f'<tool_call>{{"name": "calculator", "arguments": {{"expression": "{expr}"}}}}</tool_call>'),
                {"role": "tool_result",
                 "content": json.dumps({"name": "calculator", "result": r})},
                A(f"The result is {r}.")]

    def pair(pool):
        q_, a_ = rng.choice(pool)
        return [U(q_), A(a_)]

    for _ in range(2600):
        kind = rng.choice(["greet_fact", "fact_fact", "fact_joke", "joke_fact",
                           "tool_fact", "fact_tool", "followup_capital",
                           "greet_tool_fact"])
        if kind == "greet_fact":
            msgs = pair(GREETINGS) + pair(fact_pool)
        elif kind == "fact_fact":
            f1 = rng.choice(fact_pool)
            f2 = rng.choice(fact_pool)
            msgs = [U(f1[0]), A(f1[1]), U(f2[0]), A(f2[1])]
        elif kind == "fact_joke":
            msgs = pair(fact_pool) + [U(rng.choice(JOKE_QS)), A(rng.choice(JOKES))]
        elif kind == "joke_fact":
            msgs = [U(rng.choice(JOKE_QS)), A(rng.choice(JOKES))] + pair(fact_pool)
        elif kind == "tool_fact":
            msgs = tool_segment() + pair(fact_pool)
        elif kind == "fact_tool":
            msgs = pair(fact_pool) + tool_segment()
        elif kind == "followup_capital":
            (c1, cap1), (c2, cap2) = rng.sample(list(CAPITALS.items()), 2)
            msgs = [U(f"What is the capital of {c1}?"), A(f"The capital of {c1} is {cap1}."),
                    U(f"And {c2}?"), A(f"The capital of {c2} is {cap2}.")]
        else:  # greet_tool_fact
            msgs = pair(GREETINGS) + tool_segment() + pair(fact_pool)
        out.append({"messages": msgs})
    rng.shuffle(out)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="data/chat_sft_v3.jsonl")
    ap.add_argument("--count", type=int, default=0,
                    help="trim to this many examples (0 = keep all generated)")
    ap.add_argument("--seed", type=int, default=369)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    examples = build(rng)
    if args.count:
        examples = examples[:args.count]
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    n_tool = sum(1 for e in examples if any(m["role"] == "assistant" and "<tool_call>" in m["content"]
                                            for m in e["messages"]))
    print(f"wrote {len(examples):,} examples to {path} ({n_tool:,} with tool calls)")


if __name__ == "__main__":
    main()
