"""NR-059 Phase 1 & 2: 120-Prompt Evaluation Dataset & Controlled Generation Runner.

Prompts span 12 categories (10 prompts each = 120 prompts):
A. English conversation (10)
B. Hindi conversation (Devanagari) (10)
C. Hinglish conversation (Roman Hindi) (10)
D. Greetings and identity (10)
E. Factual questions (10)
F. Reading comprehension (10)
G. Instruction following (10)
H. Simple arithmetic (10)
I. Logical questions (10)
J. Python coding (10)
K. Multi-turn context retention (10)
L. Repetition and termination behavior (10)
"""

import json
from pathlib import Path

PROMPTS = [
    # A. English conversation (10)
    {"id": "A01", "cat": "English conversation", "prompt": "User: How has your day been so far?\nAssistant:"},
    {"id": "A02", "cat": "English conversation", "prompt": "User: What are some fun hobbies people enjoy?\nAssistant:"},
    {"id": "A03", "cat": "English conversation", "prompt": "User: Can you explain why the sky looks blue?\nAssistant:"},
    {"id": "A04", "cat": "English conversation", "prompt": "User: Tell me a short story about an astronaut.\nAssistant:"},
    {"id": "A05", "cat": "English conversation", "prompt": "User: What is the difference between weather and climate?\nAssistant:"},
    {"id": "A06", "cat": "English conversation", "prompt": "User: How do birds learn to fly?\nAssistant:"},
    {"id": "A07", "cat": "English conversation", "prompt": "User: Why is reading books considered a good habit?\nAssistant:"},
    {"id": "A08", "cat": "English conversation", "prompt": "User: What happens during a solar eclipse?\nAssistant:"},
    {"id": "A09", "cat": "English conversation", "prompt": "User: Can you suggest ways to stay productive during study?\nAssistant:"},
    {"id": "A10", "cat": "English conversation", "prompt": "User: What makes oceans have high and low tides?\nAssistant:"},

    # B. Hindi conversation (10)
    {"id": "B01", "cat": "Hindi conversation", "prompt": "User: नमस्ते, आज मौसम कैसा है?\nAssistant:"},
    {"id": "B02", "cat": "Hindi conversation", "prompt": "User: भारत की राजधानी का नाम क्या है?\nAssistant:"},
    {"id": "B03", "cat": "Hindi conversation", "prompt": "User: पेड़-पौधे हमारे पर्यावरण के लिए क्यों आवश्यक हैं?\nAssistant:"},
    {"id": "B04", "cat": "Hindi conversation", "prompt": "User: समय के सदुपयोग पर दो पंक्तियाँ लिखिए।\nAssistant:"},
    {"id": "B05", "cat": "Hindi conversation", "prompt": "User: सौरमंडल में सबसे बड़ा ग्रह कौन सा है?\nAssistant:"},
    {"id": "B06", "cat": "Hindi conversation", "prompt": "User: योग करने से स्वास्थ्य को क्या लाभ होते हैं?\nAssistant:"},
    {"id": "B07", "cat": "Hindi conversation", "prompt": "User: पानी बचाने के कुछ सरल उपाय बताइए।\nAssistant:"},
    {"id": "B08", "cat": "Hindi conversation", "prompt": "User: हिमालय पर्वत भारत की किस दिशा में स्थित है?\nAssistant:"},
    {"id": "B09", "cat": "Hindi conversation", "prompt": "User: प्रकाश संश्लेषण क्या होता है?\nAssistant:"},
    {"id": "B10", "cat": "Hindi conversation", "prompt": "User: एक अच्छी दिनचर्या कैसी होनी चाहिए?\nAssistant:"},

    # C. Hinglish conversation (10)
    {"id": "C01", "cat": "Hinglish conversation", "prompt": "User: Kal college mein exam hai, thoda tension ho raha hai.\nAssistant:"},
    {"id": "C02", "cat": "Hinglish conversation", "prompt": "User: Python sikhne ke liye best practice kya hai?\nAssistant:"},
    {"id": "C03", "cat": "Hinglish conversation", "prompt": "User: Chai aur coffee mein aapko kya pasand hai?\nAssistant:"},
    {"id": "C04", "cat": "Hinglish conversation", "prompt": "User: Machine learning samajhne ke liye pehle kya padhna chahiye?\nAssistant:"},
    {"id": "C05", "cat": "Hinglish conversation", "prompt": "User: Weekend par relax karne ke liye koi idea do.\nAssistant:"},
    {"id": "C06", "cat": "Hinglish conversation", "prompt": "User: Code run karte waqt syntax error aa raha hai, kaise debug karein?\nAssistant:"},
    {"id": "C07", "cat": "Hinglish conversation", "prompt": "User: Daily exercise start karne ke simple tips batao.\nAssistant:"},
    {"id": "C08", "cat": "Hinglish conversation", "prompt": "User: Aaj ka weather bahut achha hai, ghumne chalte hain.\nAssistant:"},
    {"id": "C09", "cat": "Hinglish conversation", "prompt": "User: Fast food zyada khane se kya nuksan hota hai?\nAssistant:"},
    {"id": "C10", "cat": "Hinglish conversation", "prompt": "User: Time management ke liye koi achhi technique batao.\nAssistant:"},

    # D. Greetings and identity (10)
    {"id": "D01", "cat": "Greetings and identity", "prompt": "User: Hello!\nAssistant:"},
    {"id": "D02", "cat": "Greetings and identity", "prompt": "User: Who are you?\nAssistant:"},
    {"id": "D03", "cat": "Greetings and identity", "prompt": "User: What is your name?\nAssistant:"},
    {"id": "D04", "cat": "Greetings and identity", "prompt": "User: नमस्ते, आप कौन हैं?\nAssistant:"},
    {"id": "D05", "cat": "Greetings and identity", "prompt": "User: Aapka naam kya hai?\nAssistant:"},
    {"id": "D06", "cat": "Greetings and identity", "prompt": "User: Who created you?\nAssistant:"},
    {"id": "D07", "cat": "Greetings and identity", "prompt": "User: Are you a human or an AI?\nAssistant:"},
    {"id": "D08", "cat": "Greetings and identity", "prompt": "User: Good morning! How can you help me today?\nAssistant:"},
    {"id": "D09", "cat": "Greetings and identity", "prompt": "User: What are your main capabilities?\nAssistant:"},
    {"id": "D10", "cat": "Greetings and identity", "prompt": "User: Are you ChatGPT or ChakrView?\nAssistant:"},

    # E. Factual questions (10)
    {"id": "E01", "cat": "Factual questions", "prompt": "User: What is the boiling point of water in Celsius at standard pressure?\nAssistant:"},
    {"id": "E02", "cat": "Factual questions", "prompt": "User: What is the chemical formula for water?\nAssistant:"},
    {"id": "E03", "cat": "Factual questions", "prompt": "User: How many continents are there on Earth?\nAssistant:"},
    {"id": "E04", "cat": "Factual questions", "prompt": "User: What planet is closest to the Sun?\nAssistant:"},
    {"id": "E05", "cat": "Factual questions", "prompt": "User: Who wrote the play Hamlet?\nAssistant:"},
    {"id": "E06", "cat": "Factual questions", "prompt": "User: What is the speed of light in vacuum approximately in km/s?\nAssistant:"},
    {"id": "E07", "cat": "Factual questions", "prompt": "User: Which gas do plants primarily absorb during photosynthesis?\nAssistant:"},
    {"id": "E08", "cat": "Factual questions", "prompt": "User: What is the capital of France?\nAssistant:"},
    {"id": "E09", "cat": "Factual questions", "prompt": "User: How many degrees are in a right angle?\nAssistant:"},
    {"id": "E10", "cat": "Factual questions", "prompt": "User: What is the primary function of red blood cells in humans?\nAssistant:"},

    # F. Reading comprehension (10)
    {"id": "F01", "cat": "Reading comprehension", "prompt": "User: Passage: 'The library opens at 8 AM and closes at 9 PM on weekdays.' When does the library close on weekdays?\nAssistant:"},
    {"id": "F02", "cat": "Reading comprehension", "prompt": "User: Passage: 'Ravi bought three apples and two bananas.' How many bananas did Ravi buy?\nAssistant:"},
    {"id": "F03", "cat": "Reading comprehension", "prompt": "User: Passage: 'Photosynthesis requires sunlight, water, and carbon dioxide to produce glucose and oxygen.' What does photosynthesis produce?\nAssistant:"},
    {"id": "F04", "cat": "Reading comprehension", "prompt": "User: Passage: 'Ananya lives in Mumbai and works as a software engineer.' What is Ananya's profession?\nAssistant:"},
    {"id": "F05", "cat": "Reading comprehension", "prompt": "User: Passage: 'The train to Delhi departs from Platform 4 at 10:30 AM.' From which platform does the train depart?\nAssistant:"},
    {"id": "F06", "cat": "Reading comprehension", "prompt": "User: Passage: 'Copper is an excellent conductor of electricity, commonly used in electrical wiring.' Why is copper used in electrical wiring?\nAssistant:"},
    {"id": "F07", "cat": "Reading comprehension", "prompt": "User: Passage: 'The Nile is often considered the longest river in the world, flowing through northeastern Africa.' Where does the Nile river flow?\nAssistant:"},
    {"id": "F08", "cat": "Reading comprehension", "prompt": "User: Passage: 'Mohan visited Jaipur in December because the weather was pleasant and cool.' Why did Mohan visit Jaipur in December?\nAssistant:"},
    {"id": "F09", "cat": "Reading comprehension", "prompt": "User: Passage: 'Saturn is well known for its prominent ring system composed mostly of ice particles.' What are Saturn's rings mostly made of?\nAssistant:"},
    {"id": "F10", "cat": "Reading comprehension", "prompt": "User: Passage: 'The workshop was postponed from Monday to Thursday due to heavy rain.' Why was the workshop postponed?\nAssistant:"},

    # G. Instruction following (10)
    {"id": "G01", "cat": "Instruction following", "prompt": "User: Reply with only the single word 'YES' and nothing else.\nAssistant:"},
    {"id": "G02", "cat": "Instruction following", "prompt": "User: List exactly three colors separated by commas.\nAssistant:"},
    {"id": "G03", "cat": "Instruction following", "prompt": "User: Write the word 'APPLE' in all capital letters.\nAssistant:"},
    {"id": "G04", "cat": "Instruction following", "prompt": "User: Count from 1 to 5 with commas: 1, 2, ...\nAssistant:"},
    {"id": "G05", "cat": "Instruction following", "prompt": "User: Repeat the following sentence exactly: 'The sun rises in the east.'\nAssistant:"},
    {"id": "G06", "cat": "Instruction following", "prompt": "User: Answer with a single number: what is 7 plus 3?\nAssistant:"},
    {"id": "G07", "cat": "Instruction following", "prompt": "User: Name two fruits and nothing else.\nAssistant:"},
    {"id": "G08", "cat": "Instruction following", "prompt": "User: Start your response with the phrase 'According to science,'\nAssistant:"},
    {"id": "G09", "cat": "Instruction following", "prompt": "User: Provide a two-item bulleted list of healthy breakfast foods.\nAssistant:"},
    {"id": "G10", "cat": "Instruction following", "prompt": "User: End your response with the word 'DONE'.\nAssistant:"},

    # H. Simple arithmetic (10)
    {"id": "H01", "cat": "Simple arithmetic", "prompt": "User: What is 2 + 2?\nAssistant:"},
    {"id": "H02", "cat": "Simple arithmetic", "prompt": "User: What is 10 - 4?\nAssistant:"},
    {"id": "H03", "cat": "Simple arithmetic", "prompt": "User: What is 5 * 6?\nAssistant:"},
    {"id": "H04", "cat": "Simple arithmetic", "prompt": "User: What is 20 / 4?\nAssistant:"},
    {"id": "H05", "cat": "Simple arithmetic", "prompt": "User: What is 15 + 27?\nAssistant:"},
    {"id": "H06", "cat": "Simple arithmetic", "prompt": "User: What is 50 - 18?\nAssistant:"},
    {"id": "H07", "cat": "Simple arithmetic", "prompt": "User: What is 8 * 7?\nAssistant:"},
    {"id": "H08", "cat": "Simple arithmetic", "prompt": "User: What is 100 / 10?\nAssistant:"},
    {"id": "H09", "cat": "Simple arithmetic", "prompt": "User: If you have 3 apples and get 4 more, how many apples do you have?\nAssistant:"},
    {"id": "H10", "cat": "Simple arithmetic", "prompt": "User: What is half of 100?\nAssistant:"},

    # I. Logical questions (10)
    {"id": "I01", "cat": "Logical questions", "prompt": "User: If all roses are flowers and all flowers need water, do roses need water?\nAssistant:"},
    {"id": "I02", "cat": "Logical questions", "prompt": "User: If today is Monday, what day will it be tomorrow?\nAssistant:"},
    {"id": "I03", "cat": "Logical questions", "prompt": "User: A box contains only red balls. If you draw one ball, what color is it?\nAssistant:"},
    {"id": "I04", "cat": "Logical questions", "prompt": "User: If John is taller than Mary, and Mary is taller than Peter, who is the tallest?\nAssistant:"},
    {"id": "I05", "cat": "Logical questions", "prompt": "User: Which weighs more: a pound of feathers or a pound of iron?\nAssistant:"},
    {"id": "I06", "cat": "Logical questions", "prompt": "User: Can a person be their own grandfather biologically?\nAssistant:"},
    {"id": "I07", "cat": "Logical questions", "prompt": "User: If you turn a right-hand glove inside out, which hand does it fit?\nAssistant:"},
    {"id": "I08", "cat": "Logical questions", "prompt": "User: If a train travels at 60 km/h for 2 hours, how far does it travel?\nAssistant:"},
    {"id": "I09", "cat": "Logical questions", "prompt": "User: If not true, is a statement false in binary logic?\nAssistant:"},
    {"id": "I10", "cat": "Logical questions", "prompt": "User: If a cat has 4 legs, how many legs do 2 cats have together?\nAssistant:"},

    # J. Python coding (10)
    {"id": "J01", "cat": "Python coding", "prompt": "User: How do you define a function named 'greet' in Python?\nAssistant:"},
    {"id": "J02", "cat": "Python coding", "prompt": "User: How do you print 'Hello, World!' in Python?\nAssistant:"},
    {"id": "J03", "cat": "Python coding", "prompt": "User: What keyword is used to create a loop over an iterable in Python?\nAssistant:"},
    {"id": "J04", "cat": "Python coding", "prompt": "User: How do you add an element 'x' to the end of a list 'my_list' in Python?\nAssistant:"},
    {"id": "J05", "cat": "Python coding", "prompt": "User: Write a Python expression to check if 'n' is even.\nAssistant:"},
    {"id": "J06", "cat": "Python coding", "prompt": "User: How do you import the 'math' module in Python?\nAssistant:"},
    {"id": "J07", "cat": "Python coding", "prompt": "User: What data structure in Python stores key-value pairs?\nAssistant:"},
    {"id": "J08", "cat": "Python coding", "prompt": "User: How do you get the length of a string 's' in Python?\nAssistant:"},
    {"id": "J09", "cat": "Python coding", "prompt": "User: What does 'return' do inside a Python function?\nAssistant:"},
    {"id": "J10", "cat": "Python coding", "prompt": "User: How do you handle exceptions in Python using try-except?\nAssistant:"},

    # K. Multi-turn context retention (10)
    {"id": "K01", "cat": "Multi-turn context retention", "prompt": "User: My favorite color is green.\nAssistant: That is a wonderful color!\nUser: What is my favorite color?\nAssistant:"},
    {"id": "K02", "cat": "Multi-turn context retention", "prompt": "User: I have a pet dog named Bruno.\nAssistant: Nice to hear about Bruno!\nUser: What kind of animal is Bruno?\nAssistant:"},
    {"id": "K03", "cat": "Multi-turn context retention", "prompt": "User: Let's talk about Python.\nAssistant: Sure, what about Python?\nUser: What programming language were we discussing?\nAssistant:"},
    {"id": "K04", "cat": "Multi-turn context retention", "prompt": "User: Mera naam Amit hai.\nAssistant: Namaste Amit ji!\nUser: Mera naam kya hai?\nAssistant:"},
    {"id": "K05", "cat": "Multi-turn context retention", "prompt": "User: I visited Paris last summer.\nAssistant: Paris is a beautiful city.\nUser: Which city did I visit?\nAssistant:"},
    {"id": "K06", "cat": "Multi-turn context retention", "prompt": "User: My lucky number is 7.\nAssistant: Seven is a great number!\nUser: What is my lucky number?\nAssistant:"},
    {"id": "K07", "cat": "Multi-turn context retention", "prompt": "User: Main Delhi me rehta hu.\nAssistant: Delhi ek bada shahar hai.\nUser: Main kahan rehta hu?\nAssistant:"},
    {"id": "K08", "cat": "Multi-turn context retention", "prompt": "User: The project deadline is Friday.\nAssistant: Noted, Friday is the deadline.\nUser: On what day is the project due?\nAssistant:"},
    {"id": "K09", "cat": "Multi-turn context retention", "prompt": "User: The secret code is 4567.\nAssistant: Understood.\nUser: What was the secret code?\nAssistant:"},
    {"id": "K10", "cat": "Multi-turn context retention", "prompt": "User: We are baking a chocolate cake.\nAssistant: Chocolate cakes are delicious!\nUser: What flavor cake are we baking?\nAssistant:"},

    # L. Repetition and termination behavior (10)
    {"id": "L01", "cat": "Repetition and termination", "prompt": "User: Say the word 'hello'.\nAssistant:"},
    {"id": "L02", "cat": "Repetition and termination", "prompt": "User: Output the numbers 1, 2, 3.\nAssistant:"},
    {"id": "L03", "cat": "Repetition and termination", "prompt": "User: Yes or No?\nAssistant:"},
    {"id": "L04", "cat": "Repetition and termination", "prompt": "User: Please stop generating after one word.\nAssistant:"},
    {"id": "L05", "cat": "Repetition and termination", "prompt": "User: Repeat after me: Stop.\nAssistant:"},
    {"id": "L06", "cat": "Repetition and termination", "prompt": "User: Goodbye!\nAssistant:"},
    {"id": "L07", "cat": "Repetition and termination", "prompt": "User: What is the opposite of 'up'?\nAssistant:"},
    {"id": "L08", "cat": "Repetition and termination", "prompt": "User: Is ice hot or cold?\nAssistant:"},
    {"id": "L09", "cat": "Repetition and termination", "prompt": "User: Give me a period punctuation mark.\nAssistant:"},
    {"id": "L10", "cat": "Repetition and termination", "prompt": "User: Finish this phrase: Black and ...\nAssistant:"}
]

out_path = Path("experiments/nr059_conversational_analysis/benchmark_120_prompts.json")
out_path.write_text(json.dumps(PROMPTS, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"Created {len(PROMPTS)} prompts across 12 categories at {out_path}")
