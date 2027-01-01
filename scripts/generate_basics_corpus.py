#!/usr/bin/env python3
"""Generate the 369AI "basics" training corpus (~10M tokens).

Everything here is original, template-generated text (seeded, fully
reproducible): plain-English paragraphs, definitions, geography and
science facts, arithmetic (plain, word-problem and tool-call forms),
unit conversions, vocabulary/grammar drills, English<->Nepali basics,
Python code basics, reading comprehension, and chat-format Q&A using
the 369AI role/tool protocol.  It is sized for a first real training
run of the ~10M model -- not a substitute for a large natural corpus
(see docs/DATA.md), but enough for coherent basics: spelling,
grammar, common facts, arithmetic formatting and tool-calling.

Outputs:
  data/basics_corpus.txt   documents separated by <|endoftext|>
  data/basics_sft.jsonl    chat/tool conversations collected en route

Token count: target is in characters (~5 chars/token measured for
this template-style text with the trained BPE tokenizer), so the
default 51M chars lands at roughly 10M tokens (measured on the
shipped run: 51,000,385 chars -> 10,113,295 tokens).
The exact count is reported by scripts/prepare_data.py.

Examples:
  python scripts/generate_basics_corpus.py --target-chars 51000000
  python scripts/generate_basics_corpus.py --target-chars 200000 --out /tmp/mini.txt
"""
import argparse
import json
import random
from pathlib import Path

rng = random.Random(369)

CAPITALS = [
    ("France", "Paris"), ("Japan", "Tokyo"), ("Nepal", "Kathmandu"),
    ("India", "New Delhi"), ("China", "Beijing"), ("Australia", "Canberra"),
    ("Canada", "Ottawa"), ("Brazil", "Brasilia"), ("Egypt", "Cairo"),
    ("Germany", "Berlin"), ("Italy", "Rome"), ("Spain", "Madrid"),
    ("the United Kingdom", "London"), ("the United States", "Washington, D.C."),
    ("South Korea", "Seoul"), ("Thailand", "Bangkok"), ("Vietnam", "Hanoi"),
    ("Indonesia", "Jakarta"), ("Malaysia", "Kuala Lumpur"), ("Singapore", "Singapore"),
    ("Pakistan", "Islamabad"), ("Bangladesh", "Dhaka"), ("Sri Lanka", "Sri Jayawardenepura Kotte"),
    ("Norway", "Oslo"), ("Sweden", "Stockholm"), ("Finland", "Helsinki"),
    ("Denmark", "Copenhagen"), ("the Netherlands", "Amsterdam"), ("Belgium", "Brussels"),
    ("Switzerland", "Bern"), ("Austria", "Vienna"), ("Poland", "Warsaw"),
    ("Greece", "Athens"), ("Turkey", "Ankara"), ("Iran", "Tehran"),
    ("Iraq", "Baghdad"), ("Israel", "Jerusalem"), ("Saudi Arabia", "Riyadh"),
    ("Kenya", "Nairobi"), ("Nigeria", "Abuja"), ("Ethiopia", "Addis Ababa"),
    ("South Africa", "Pretoria"), ("Argentina", "Buenos Aires"), ("Chile", "Santiago"),
    ("Peru", "Lima"), ("Colombia", "Bogota"), ("Mexico", "Mexico City"),
    ("New Zealand", "Wellington"), ("Russia", "Moscow"), ("Ukraine", "Kyiv"),
]

DEFINITIONS = [
    ("photosynthesis", "Photosynthesis is the process by which green plants use sunlight, water and carbon dioxide to make food and oxygen."),
    ("gravity", "Gravity is the force that attracts objects with mass toward each other."),
    ("an ecosystem", "An ecosystem is a community of living organisms interacting with their physical environment."),
    ("a fraction", "A fraction represents a part of a whole, written as a numerator over a denominator."),
    ("a prime number", "A prime number is a whole number greater than 1 whose only factors are 1 and itself."),
    ("evaporation", "Evaporation is the process by which a liquid turns into vapour."),
    ("a habitat", "A habitat is the natural environment where a plant or animal lives."),
    ("democracy", "Democracy is a system of government in which citizens choose their leaders by voting."),
    ("inflation", "Inflation is a general rise in prices over time, which reduces the purchasing power of money."),
    ("an algorithm", "An algorithm is a step-by-step procedure for solving a problem or completing a task."),
    ("a variable", "In programming, a variable is a named container for storing a value."),
    ("a function", "In programming, a function is a reusable block of code that performs a task."),
    ("the water cycle", "The water cycle is the continuous movement of water through evaporation, condensation and precipitation."),
    ("a volcano", "A volcano is an opening in the Earth crust through which lava, ash and gases can erupt."),
    ("an earthquake", "An earthquake is a sudden shaking of the ground caused by movement of rock below the surface."),
    ("a constitution", "A constitution is a set of fundamental principles or laws that govern a state."),
    ("a budget", "A budget is a plan for how money will be earned and spent over a period of time."),
    ("recycling", "Recycling is converting waste materials into new products to reduce consumption of raw materials."),
    ("a renewable resource", "A renewable resource is a natural resource that can be replenished naturally over time, such as sunlight or wind."),
    ("a fossil fuel", "A fossil fuel is a fuel formed from the remains of ancient plants and animals, such as coal, oil and natural gas."),
    ("the Moon", "The Moon is Earth only natural satellite; it orbits Earth about once every 27 days."),
    ("an orbit", "An orbit is the curved path of an object around a planet or star."),
    ("a galaxy", "A galaxy is a huge collection of stars, gas and dust held together by gravity."),
    ("DNA", "DNA is the molecule that carries genetic instructions for the development and functioning of living organisms."),
    ("a vaccine", "A vaccine is a substance that trains the immune system to recognise and fight a disease."),
    ("bacteria", "Bacteria are microscopic single-celled organisms found in almost every habitat on Earth."),
    ("a verb", "A verb is a word that expresses an action, occurrence or state of being."),
    ("a noun", "A noun is a word that names a person, place, thing or idea."),
    ("an adjective", "An adjective is a word that describes or modifies a noun."),
    ("a metaphor", "A metaphor is a figure of speech that describes one thing as if it were another."),
    ("a summary", "A summary is a short statement of the main points of a text or speech."),
    ("supply", "In economics, supply is the quantity of a good that producers are willing to sell at a given price."),
    ("demand", "In economics, demand is the quantity of a good that consumers are willing to buy at a given price."),
    ("a market", "A market is a place or system where buyers and sellers exchange goods and services."),
    ("an earthquake-resistant building", "An earthquake-resistant building is designed to withstand shaking during an earthquake without collapsing."),
    ("a server", "A server is a computer or program that provides services or data to other computers."),
    ("the internet", "The internet is a global network of connected computers that communicate using standard protocols."),
    ("artificial intelligence", "Artificial intelligence is the field of building systems that can perform tasks that normally require human intelligence."),
    ("a language model", "A language model is a system trained on text to predict and generate language."),
    ("machine learning", "Machine learning is a way for computers to learn patterns from data without being explicitly programmed for every rule."),
]

TOPIC_SENTENCES = {
    "the solar system": [
        "The Sun is the star at the centre of our solar system.",
        "Eight planets orbit the Sun, from Mercury closest to the Sun to Neptune farthest away.",
        "Earth is the only planet known to support life.",
        "Venus is the hottest planet because of its thick atmosphere.",
        "Mars is called the red planet because its surface contains rusty iron dust.",
        "Jupiter is the largest planet in our solar system.",
        "Saturn is famous for its bright rings of ice and rock.",
        "The Moon shines by reflecting sunlight toward Earth.",
        "Asteroids are small rocky bodies that mostly orbit between Mars and Jupiter.",
        "A year on Neptune lasts about 165 Earth years.",
    ],
    "water and weather": [
        "Water evaporates from oceans, lakes and rivers when it is heated by the Sun.",
        "Water vapour cools in the air and condenses into tiny droplets that form clouds.",
        "When droplets grow heavy enough, they fall as rain, snow, sleet or hail.",
        "The water cycle moves water continuously between the land, the oceans and the air.",
        "Weather describes short-term conditions of the atmosphere, while climate describes long-term patterns.",
        "Mountains affect weather because air cools as it rises, often causing rain on one side.",
        "Nepal has diverse climates, from subtropical lowlands in the south to alpine conditions in the Himalayas.",
        "The monsoon brings most of Nepal rain between June and September.",
        "Floods are more likely when soil is saturated and rivers rise quickly.",
        "Clean water protects health because contaminated water spreads many diseases.",
    ],
    "plants and animals": [
        "Plants make their own food through photosynthesis in their leaves.",
        "Roots absorb water and minerals from the soil.",
        "Pollinators such as bees help flowers make seeds.",
        "A food chain shows who eats whom in an ecosystem.",
        "Herbivores eat plants, carnivores eat other animals, and omnivores eat both.",
        "Camouflage helps some animals hide from predators or prey.",
        "Migration is the seasonal movement of animals to find food, water or breeding grounds.",
        "Endangered species are animals and plants at risk of disappearing forever.",
        "National parks protect habitats so wildlife can survive.",
        "The one-horned rhinoceros lives in the lowland forests and grasslands of southern Nepal.",
    ],
    "the human body": [
        "The heart pumps blood through the body in a continuous cycle.",
        "The lungs take in oxygen and release carbon dioxide when we breathe.",
        "Bones support the body and protect organs such as the brain.",
        "Muscles allow movement by contracting and relaxing.",
        "The brain controls thinking, memory, movement and feelings.",
        "Skin is the largest organ of the human body.",
        "Drinking clean water, eating a balanced diet and sleeping well support health.",
        "Exercise strengthens the heart, muscles and bones.",
        "Washing hands with soap prevents many infections.",
        "Vaccines help the immune system recognise harmful germs before they cause serious illness.",
    ],
    "Nepal": [
        "Nepal is a landlocked country in South Asia, bordered by India to the south, east and west, and by China to the north.",
        "The capital of Nepal is Kathmandu, its largest city.",
        "Mount Everest, the highest mountain on Earth, lies on Nepal northern border.",
        "The Himalayas run across northern Nepal and are the source of many great rivers.",
        "Nepali is the national language of Nepal, written in the Devanagari script.",
        "Dashain and Tihar are among the most celebrated festivals in Nepal.",
        "The Kathmandu Valley contains seven UNESCO World Heritage Sites.",
        "Nepal agriculture depends heavily on the summer monsoon rains.",
        "Tourism and remittances are important parts of Nepal economy.",
        "The constitution of Nepal was promulgated in 2015.",
    ],
    "computers and the internet": [
        "A computer processes information using hardware directed by software instructions.",
        "The internet connects networks of computers so they can exchange data using shared protocols.",
        "A web browser is a program used to access and display pages on the web.",
        "Data sent over a network is divided into small packets that are reassembled at their destination.",
        "Passwords protect accounts, and using a unique password for each service is safer.",
        "Software updates often fix security problems, so devices should be kept up to date.",
        "Cloud computing provides computing resources on demand over the internet.",
        "Artificial intelligence systems learn patterns from data such as text, images or sound.",
        "A language model generates text by predicting likely next tokens one at a time.",
        "Small models can run on phones and in browsers, which makes them cheap and private to use.",
    ],
    "money and work": [
        "Money is anything generally accepted in exchange for goods and services.",
        "People earn income by working, selling goods, or providing services.",
        "Saving part of income helps pay for future needs and emergencies.",
        "A budget lists expected income and planned spending.",
        "Banks accept deposits, make loans, and provide payment services.",
        "Supply and demand influence prices in a market.",
        "Entrepreneurs start businesses and take financial risks to create products or services.",
        "Remittances from workers abroad are an important source of income for many households in Nepal.",
        "Comparing prices before buying helps shoppers get fair value.",
        "Taxes collected by a government help pay for public services such as schools and roads.",
    ],
    "safety and first aid": [
        "In an earthquake, drop, cover and hold on until the shaking stops.",
        "If someone is choking and cannot breathe, call for help and follow first-aid guidance.",
        "Look both ways before crossing a road.",
        "Helmets reduce the risk of head injury when cycling or riding a motorcycle.",
        "Keep medicines and chemicals away from children.",
        "If a fire starts, leave the building quickly and do not re-enter for belongings.",
        "Washing vegetables and cooking food thoroughly reduces the risk of food poisoning.",
        "Boiling or filtering drinking water makes it safer when the supply is uncertain.",
        "Learn the emergency number for your area and share it with family members.",
        "Strong, earthquake-resistant construction saves lives during earthquakes.",
    ],
    "history basics": [
        "The printing press, developed in Europe in the fifteenth century, spread books and knowledge widely.",
        "Humans first landed on the Moon in 1969 during the Apollo 11 mission.",
        "The first aeroplane flight was made by the Wright brothers in 1903.",
        "Ancient trade routes such as the Silk Road connected Asia, Europe and Africa.",
        "The wheel was invented thousands of years ago and transformed transport.",
        "Writing systems developed independently in several parts of the world.",
        "Nepal was never colonised by a foreign power, though it had close relations with British India.",
        "The industrial revolution changed how goods were produced, moving work into factories.",
        "Democratic governments became more common during the nineteenth and twentieth centuries.",
        "Archaeology studies the human past through artefacts and remains.",
    ],
    "the environment": [
        "Climate change refers to long-term shifts in temperatures and weather patterns.",
        "Burning fossil fuels releases carbon dioxide, a greenhouse gas that traps heat.",
        "Planting trees absorbs carbon dioxide and provides habitats for wildlife.",
        "Reducing, reusing and recycling waste conserves resources and energy.",
        "Clean air and clean water are essential for human health.",
        "Biodiversity loss is a major environmental problem caused by habitat destruction.",
        "Renewable energy sources such as solar, wind and hydro power produce little pollution.",
        "Nepal hydropower potential comes from its steep, snow-fed rivers.",
        "Deforestation increases erosion and makes floods and landslides more likely.",
        "Everyday choices, such as saving electricity and water, add up across millions of people.",
    ],
}

TRANSLATIONS = [
    ("hello", "नमस्ते", "namaste"), ("thank you", "धन्यवाद", "dhanyavad"),
    ("good morning", "शुभ प्रभात", "shubha prabhat"), ("goodbye", "बिदाइ", "bidai"),
    ("how are you?", "तपाईंलाई कस्तो छ?", "tapainlai kasto chha?"),
    ("I am fine", "म ठिक छु", "ma thik chhu"), ("what is your name?", "तपाईंको नाम के हो?", "tapainko naam ke ho?"),
    ("my name is", "मेरो नाम हो", "mero naam ho"), ("water", "पानी", "paani"),
    ("food", "खाना", "khana"), ("house", "घर", "ghar"), ("school", "विद्यालय", "vidyalaya"),
    ("friend", "साथी", "sathi"), ("love", "माया", "maya"), ("book", "किताब", "kitab"),
    ("yes", "हो", "ho"), ("no", "होइन", "hoina"), ("please", "कृपया", "kripaya"),
    ("sorry", "माफ गर्नुहोस्", "maaf garnuhos"), ("today", "आज", "aaj"),
    ("tomorrow", "भोलि", "bholi"), ("yesterday", "हिजो", "hijo"),
    ("one", "एक", "ek"), ("two", "दुई", "dui"), ("three", "तीन", "tin"),
    ("mother", "आमा", "aama"), ("father", "बाबा", "baba"), ("brother", "भाइ", "bhai"),
    ("sister", "बहिनी", "bahini"), ("sun", "सूर्य", "surya"), ("moon", "चन्द्रमा", "chandrama"),
    ("mountain", "हिमाल", "himal"), ("river", "नदी", "nadi"), ("earth", "पृथ्वी", "prithvi"),
    ("sky", "आकाश", "akash"), ("good", "राम्रो", "ramro"), ("bad", "नराम्रो", "naramro"),
]

SYNONYMS = [
    ("happy", "glad"), ("big", "large"), ("small", "little"), ("fast", "quick"),
    ("begin", "start"), ("end", "finish"), ("buy", "purchase"), ("help", "assist"),
    ("important", "essential"), ("hard", "difficult"), ("easy", "simple"),
    ("smart", "clever"), ("strong", "powerful"), ("beautiful", "lovely"),
    ("angry", "furious"), ("calm", "peaceful"), ("rich", "wealthy"), ("poor", "needy"),
]
ANTONYMS = [
    ("hot", "cold"), ("day", "night"), ("up", "down"), ("in", "out"),
    ("early", "late"), ("first", "last"), ("buy", "sell"), ("give", "take"),
    ("open", "closed"), ("happy", "sad"), ("rich", "poor"), ("young", "old"),
    ("easy", "difficult"), ("safe", "dangerous"), ("near", "far"), ("love", "hate"),
]
PLURALS = [
    ("child", "children"), ("man", "men"), ("woman", "women"), ("tooth", "teeth"),
    ("foot", "feet"), ("mouse", "mice"), ("city", "cities"), ("baby", "babies"),
    ("box", "boxes"), ("watch", "watches"), ("leaf", "leaves"), ("potato", "potatoes"),
    ("day", "days"), ("book", "books"), ("hero", "heroes"), ("photo", "photos"),
]

NAMES = ["Aarav", "Priya", "Sita", "Ram", "Hari", "Gita", "Bikash", "Anita", "Ramesh", "Sunita",
         "Kiran", "Maya", "Deepak", "Pooja", "Santosh", "Kamala", "Nabin", "Rita", "Ashok", "Bimala"]
ITEMS = [("book", 12), ("pen", 3), ("notebook", 8), ("apple", 2), ("orange", 3), ("toy", 15),
         ("shirt", 25), ("hat", 10), ("ball", 6), ("cake", 20), ("ticket", 5), ("plant", 7)]
PLACES = ["Kathmandu", "Pokhara", "Lalitpur", "Bhaktapur", "Chitwan", "Dharan", "Butwal", "Hetauda", "Nepalgunj", "Dhangadhi"]


def _num(v):
    if isinstance(v, float) and float(v).is_integer():
        return str(int(v))
    return str(v)


class Emitter:
    def __init__(self, fh, out_sft, max_sft):
        self.fh = fh
        self.chars = 0
        self.docs = 0
        self.sft_path = out_sft
        self.max_sft = max_sft
        self.sft = []

    def emit(self, text, example=None):
        self.fh.write(text.rstrip("\n") + "\n<|endoftext|>\n")
        self.chars += len(text) + 16
        self.docs += 1
        if example is not None and len(self.sft) < self.max_sft:
            self.sft.append(example)


def chat_text(messages):
    parts = []
    for m in messages:
        parts.append(f"<|{m['role']}|>\n{m['content']}<|endoftext|>\n")
    return "".join(parts).rstrip("\n")


def add_chat(em, user, assistant_msgs, direct=None):
    """Emit a chat document; assistant_msgs are the turns after user."""
    messages = [{"role": "user", "content": user}] + assistant_msgs
    return em.emit(chat_text(messages), example={"messages": messages})


def tool_msgs(tool_name, arguments, result, final):
    call = f'<tool_call>{{"name": "{tool_name}", "arguments": {json.dumps(arguments)}}}</tool_call>'
    return [
        {"role": "assistant", "content": call},
        {"role": "tool_result", "content": json.dumps({"name": tool_name, "result": result})},
        {"role": "assistant", "content": final},
    ]


def gen_paragraph(em):
    topic = rng.choice(list(TOPIC_SENTENCES))
    sents = rng.sample(TOPIC_SENTENCES[topic], k=rng.randint(4, 7))
    title = topic[0].upper() + topic[1:]
    body = f"{title}\n" + " ".join(sents)
    em.emit(body)


def gen_definition(em):
    term, definition = rng.choice(DEFINITIONS)
    style = rng.random()
    if style < 0.35:
        em.emit(f"Definition: {definition}\nThe term is {term}.")
    elif style < 0.7:
        q = rng.choice([f"What is {term}?", f"Define {term}.", f"Explain {term} simply."])
        add_chat(em, q, [{"role": "assistant", "content": definition}])
    else:
        em.emit(f"Question: What does \"{term}\" mean?\nAnswer: {definition}")


def gen_capital(em):
    country, capital = rng.choice(CAPITALS)
    style = rng.random()
    if style < 0.4:
        add_chat(em, f"What is the capital of {country}?",
                 [{"role": "assistant", "content": f"The capital of {country} is {capital}."}])
    elif style < 0.7:
        em.emit(f"The capital of {country} is {capital}.")
    else:
        add_chat(em, f"Which city is the capital of {country}?",
                 [{"role": "assistant", "content": f"{capital} is the capital of {country}."}])


def _arith():
    kind = rng.choice(["+", "-", "*", "/", "%", "**"])
    if kind == "+":
        a, b = rng.randint(2, 999), rng.randint(2, 999); r = a + b
    elif kind == "-":
        a, b = rng.randint(10, 999), rng.randint(2, 500); r = a - b
    elif kind == "*":
        a, b = rng.randint(2, 99), rng.randint(2, 99); r = a * b
    elif kind == "/":
        b = rng.randint(2, 30); r = rng.randint(2, 60); a = b * r
    elif kind == "%":
        a, b = rng.randint(10, 999), rng.randint(2, 60); r = a % b
    else:
        a = rng.randint(2, 15); b = rng.randint(2, 4); r = a ** b
    return a, kind, b, r


def gen_arithmetic(em):
    a, op, b, r = _arith()
    expr = f"{a}{op}{b}"
    style = rng.random()
    if style < 0.3:
        em.emit(f"What is {a} {op} {b}? {a} {op} {b} = {_num(r)}.")
    elif style < 0.55:
        add_chat(em, f"What is {a} {op} {b}?",
                 [{"role": "assistant", "content": f"{a} {op} {b} = {_num(r)}."}])
    elif style < 0.85:
        add_chat(em, f"Calculate {a} {op} {b}.",
                 tool_msgs("calculator", {"expression": expr}, r if not isinstance(r, float) else _num(r),
                           f"The result is {_num(r)}."))
    else:
        em.emit(f"Arithmetic drill: {expr} = {_num(r)}. {a} {op} {b} equals {_num(r)}.")


def gen_word_problem(em):
    name = rng.choice(NAMES)
    item, price = rng.choice(ITEMS)
    style = rng.random()
    if style < 0.5:
        n = rng.randint(2, 20); total = n * price
        q = f"{name} buys {n} {item}s at {price} rupees each. How much does {name} pay in total?"
        if rng.random() < 0.5:
            add_chat(em, q, tool_msgs("calculator", {"expression": f"{n}*{price}"}, total,
                                      f"{n} × {price} = {total} rupees."))
        else:
            add_chat(em, q, [{"role": "assistant", "content": f"{name} pays {total} rupees in total."}])
    elif style < 0.75:
        total_items = rng.randint(10, 200); gave = rng.randint(2, total_items - 1); left = total_items - gave
        q = f"{name} had {total_items} {item}s and gave {gave} away. How many {item}s are left?"
        add_chat(em, q, [{"role": "assistant", "content": f"{total_items} − {gave} = {left}. So {left} {item}s are left."}])
    else:
        per = rng.randint(2, 30); groups = rng.randint(2, 30); total = per * groups
        q = f"A classroom has {groups} rows with {per} students in each row. How many students are there in total?"
        em.emit(f"Question: {q}\nAnswer: {groups} × {per} = {total} students.")


def gen_conversion(em):
    kind = rng.choice(["km-m", "m-cm", "h-min", "kg-g", "c-f", "l-ml"])
    if kind == "km-m":
        v = rng.randint(1, 500); a = f"{v} kilometres is {v*1000} metres."
        q = f"Convert {v} kilometres to metres."
    elif kind == "m-cm":
        v = rng.randint(1, 500); a = f"{v} metres is {v*100} centimetres."
        q = f"How many centimetres are in {v} metres?"
    elif kind == "h-min":
        v = rng.randint(1, 48); a = f"{v} hours is {v*60} minutes."
        q = f"Convert {v} hours to minutes."
    elif kind == "kg-g":
        v = rng.randint(1, 200); a = f"{v} kilograms is {v*1000} grams."
        q = f"Convert {v} kilograms to grams."
    elif kind == "l-ml":
        v = rng.randint(1, 100); a = f"{v} litres is {v*1000} millilitres."
        q = f"How many millilitres are in {v} litres?"
    else:
        c = rng.choice([0, 10, 20, 25, 30, 37, 40, 100]); f = c * 9 / 5 + 32
        a = f"{c} degrees Celsius is {_num(f)} degrees Fahrenheit."
        q = f"What is {c} degrees Celsius in Fahrenheit?"
    if rng.random() < 0.5:
        add_chat(em, q, [{"role": "assistant", "content": a}])
    else:
        em.emit(f"Q: {q}\nA: {a}")


def gen_sequences(em):
    kind = rng.choice(["add", "mul"])
    if kind == "add":
        start = rng.randint(1, 50); d = rng.randint(2, 15)
        seq = [start + i * d for i in range(5)]; nxt = start + 5 * d
    else:
        start = rng.randint(1, 10); d = rng.randint(2, 6)
        seq = [start * (d ** i) for i in range(5)]; nxt = start * (d ** 5)
    q = f"What is the next number in the sequence {', '.join(map(str, seq))}, ...?"
    if rng.random() < 0.5:
        add_chat(em, q, [{"role": "assistant", "content": f"The next number is {nxt}."}])
    else:
        em.emit(f"Sequence: {', '.join(map(str, seq))}, ... The next number is {nxt}.")


def gen_vocab(em):
    kind = rng.choice(["syn", "ant", "plural"])
    if kind == "plural":
        w, p = rng.choice(PLURALS)
        q, a = f"What is the plural of \"{w}\"?", f"The plural of \"{w}\" is \"{p}\"."
    elif kind == "syn":
        w, s = rng.choice(SYNONYMS)
        q, a = f"What is a synonym for \"{w}\"?", f"A synonym for \"{w}\" is \"{s}\"."
    else:
        w, s = rng.choice(ANTONYMS)
        q, a = f"What is the opposite of \"{w}\"?", f"The opposite of \"{w}\" is \"{s}\"."
    if rng.random() < 0.5:
        add_chat(em, q, [{"role": "assistant", "content": a}])
    else:
        em.emit(f"Q: {q}\nA: {a}")


def gen_translation(em):
    en, ne, tr = rng.choice(TRANSLATIONS)
    style = rng.random()
    if style < 0.4:
        add_chat(em, rng.choice([f"How do you say \"{en}\" in Nepali?",
                                 f"Translate \"{en}\" into Nepali."]),
                 [{"role": "assistant", "content": f"\"{en}\" in Nepali is {ne} ({tr})."}])
    elif style < 0.7:
        add_chat(em, f"What does \"{ne}\" mean in English?",
                 [{"role": "assistant", "content": f"{ne} means \"{en}\" in English."}])
    else:
        em.emit(f"English: {en} | Nepali: {ne} ({tr})")


CODE_TEMPLATES = [
    lambda: (
        "A simple Python function that adds two numbers:",
        f"def add(a, b):\n    return a + b\n\nprint(add({rng.randint(1,99)}, {rng.randint(1,99)}))",
    ),
    lambda: (
        "Python loop that prints numbers from 1 to 5:",
        "for i in range(1, 6):\n    print(i)",
    ),
    lambda: (
        "Python code that computes the square of a number:",
        f"x = {rng.randint(2,30)}\nprint(x * x)",
    ),
    lambda: (
        "A Python function that checks whether a number is even:",
        "def is_even(n):\n    return n % 2 == 0\n\nprint(is_even(10))",
    ),
    lambda: (
        "Python code that sums a list of numbers:",
        f"numbers = {[rng.randint(1,50) for _ in range(6)]}\ntotal = sum(numbers)\nprint(total)",
    ),
    lambda: (
        "Python code using a dictionary:",
        "student = {\"name\": \"Sita\", \"marks\": 85}\nprint(student[\"name\"])",
    ),
    lambda: (
        "Python code with an if statement:",
        f"marks = {rng.randint(30,100)}\nif marks >= 40:\n    print(\"Pass\")\nelse:\n    print(\"Fail\")",
    ),
    lambda: (
        "Python code that builds a list of squares:",
        "squares = [x * x for x in range(1, 6)]\nprint(squares)",
    ),
]


def gen_code(em):
    intro, code = rng.choice(CODE_TEMPLATES)()
    em.emit(f"{intro}\n\n```python\n{code}\n```")


def gen_comprehension(em):
    name = rng.choice(NAMES); place = rng.choice(PLACES)
    item = rng.choice(["bicycle", "book", "camera", "kite", "garden", "painting"])
    rng_n = rng.randint(2, 9)
    passage = (f"{name} lives in {place}. Every morning, {name} walks to school with a friend. "
               f"Last week {name} bought a new {item} for {rng_n} hundred rupees. "
               f"{name} likes the {item} because it is useful and beautiful.")
    q = rng.choice([f"Where does {name} live?", f"What did {name} buy last week?",
                    f"How much did the {item} cost?"])
    a = {"live": f"{name} lives in {place}.", "buy": f"{name} bought a new {item}.",
         "much": f"It cost {rng_n} hundred rupees."}
    ans = a["live"] if "live" in q else a["buy"] if "buy" in q else a["much"]
    if rng.random() < 0.5:
        add_chat(em, f"Read the passage and answer: \"{passage}\" Question: {q}",
                 [{"role": "assistant", "content": ans}])
    else:
        em.emit(f"Passage: {passage}\nQuestion: {q}\nAnswer: {ans}")


GREETINGS = [
    ("Hello!", "Hello! How can I help you today?"),
    ("Hi, who are you?", "I am 369AI, a small language model. I can answer simple questions, explain basics, and use a calculator tool for arithmetic."),
    ("What can you do?", "I can chat, explain basic concepts, answer simple factual questions, do small calculations with my calculator tool, and help with beginner code."),
    ("Thank you!", "You are welcome."),
    ("Good morning!", "Good morning! How can I help you?"),
    ("What is your name?", "My name is 369AI."),
    ("Are you human?", "No, I am 369AI, an artificial intelligence language model."),
    ("How are you?", "I am doing well, thank you. How can I help you?"),
]


def gen_chat_misc(em):
    q, a = rng.choice(GREETINGS)
    if rng.random() < 0.6:
        add_chat(em, q, [{"role": "assistant", "content": a}])
    else:
        em.emit(f"User: {q}\nAssistant: {a}")


GENERATORS = [
    (gen_paragraph, 16), (gen_definition, 12), (gen_capital, 8),
    (gen_arithmetic, 22), (gen_word_problem, 10), (gen_conversion, 6),
    (gen_sequences, 4), (gen_vocab, 6), (gen_translation, 8),
    (gen_code, 8), (gen_comprehension, 6), (gen_chat_misc, 5),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--target-chars", type=int, default=51_000_000,
                    help="approximate corpus size in characters (~5 chars/token)")
    ap.add_argument("--out", default="data/basics_corpus.txt")
    ap.add_argument("--sft-out", default="data/basics_sft.jsonl")
    ap.add_argument("--max-sft-examples", type=int, default=15000)
    ap.add_argument("--seed", type=int, default=369)
    args = ap.parse_args()
    global rng
    rng = random.Random(args.seed)

    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    funcs, weights = zip(*GENERATORS)
    with open(out, "w", encoding="utf-8") as fh:
        em = Emitter(fh, args.sft_out, args.max_sft_examples)
        while em.chars < args.target_chars:
            rng.choices(funcs, weights=weights, k=1)[0](em)
        sft_path = Path(args.sft_out); sft_path.parent.mkdir(parents=True, exist_ok=True)
        with open(sft_path, "w", encoding="utf-8") as sf:
            for ex in em.sft:
                sf.write(json.dumps(ex, ensure_ascii=False) + "\n")
    print(f"wrote {args.out}: {em.docs:,} documents, {em.chars:,} chars (~{em.chars/5.0:,.0f} tokens est.)")
    print(f"wrote {args.sft_out}: {len(em.sft):,} SFT conversations")


if __name__ == "__main__":
    main()
