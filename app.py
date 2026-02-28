from flask import Flask, render_template, request, jsonify
import nltk
import random
import re
import os

# ── STEP 1: Download NLTK data (Training Data setup) ──
print("📚 Setting up NLP libraries...")
for pkg in ['punkt', 'stopwords', 'wordnet', 'punkt_tab', 'averaged_perceptron_tagger']:
    try:
        nltk.download(pkg, quiet=True)
    except:
        pass

# ── STEP 2: Load spaCy NLP model ──
try:
    import spacy
    nlp = spacy.load("en_core_web_sm")
    SPACY_LOADED = True
    print("✅ spaCy NLP Model loaded!")
except Exception as e:
    nlp = None
    SPACY_LOADED = False
    print("⚠️  spaCy not available. Run: python -m spacy download en_core_web_sm")

app = Flask(__name__)

# ============================================================
#  STEP 3: TRAINING DATA
#  Based on Cornell Movie Dialogs Corpus concept
#  Intents with patterns and responses
# ============================================================
INTENTS = {

    # ── BASIC CONVERSATION ──
    "greeting": {
        "patterns": ["hello", "hi", "hey", "good morning", "good evening",
                     "good afternoon", "howdy", "what's up", "sup",
                     "namaste", "hii", "helo", "hai", "greetings"],
        "responses": [
            "Hello! 👋 I'm PyBot. How can I help you today?",
            "Hi there! 😊 What's on your mind?",
            "Hey! Great to chat with you! Ask me anything 🤖",
            "Hello! I'm here to help. What would you like to know? 😊"
        ]
    },
    "farewell": {
        "patterns": ["bye", "goodbye", "see you", "farewell", "take care",
                     "later", "good night", "tata", "cya", "see ya", "quit"],
        "responses": [
            "Goodbye! 👋 Have a wonderful day!",
            "See you later! Come back anytime 😊",
            "Bye! It was great chatting with you! 🤖",
            "Take care! I'll be here whenever you need me 👋"
        ]
    },
    "thanks": {
        "patterns": ["thank you", "thanks", "thank u", "appreciate", "thx",
                     "ty", "thankyou", "many thanks", "thank you so much"],
        "responses": [
            "You're welcome! 😊",
            "Anytime! Happy to help! 👍",
            "Glad I could help! 🙌",
            "No problem at all! 😄"
        ]
    },
    "name": {
        "patterns": ["what is your name", "who are you", "your name",
                     "what are you called", "introduce yourself",
                     "tell me about yourself", "what should i call you"],
        "responses": [
            "I'm PyBot! 🤖 An AI chatbot built with Python, NLTK and spaCy for TASK-2.",
            "Call me PyBot — your friendly AI assistant! 😊",
            "I'm PyBot, created using Flask + NLTK + spaCy for a Chatbot Development project!"
        ]
    },
    "how_are_you": {
        "patterns": ["how are you", "how's it going", "are you okay",
                     "how are you doing", "how do you do", "you good",
                     "how is everything", "how r u"],
        "responses": [
            "I'm doing great! 😄 Ready to help!",
            "Fantastic! What can I do for you? 🤖",
            "All systems running perfectly! How about you? 💪",
            "I'm wonderful! What can I help you with today? 😊"
        ]
    },
    "age": {
        "patterns": ["how old are you", "your age", "when were you born",
                     "when were you created", "how long have you existed"],
        "responses": [
            "I was born when my developer wrote my first line of code! 🎂",
            "Age is just a number for AI! 😄 I'm as young as my latest update!",
            "I was created for TASK-2! So I'm brand new! 🌟"
        ]
    },
    "creator": {
        "patterns": ["who made you", "who created you", "who built you",
                     "your developer", "who programmed you", "who is your creator"],
        "responses": [
            "I was built with Python 🐍, Flask ⚗️, NLTK 📚 and spaCy 🔬 for TASK-2 Chatbot Development! 🤖",
            "A developer created me using Python NLP libraries for TASK-2! 😊"
        ]
    },
    "love": {
        "patterns": ["i love you", "love you", "you're amazing",
                     "you are great", "awesome", "you're great",
                     "i like you", "you are wonderful"],
        "responses": [
            "Aww, that's so sweet! 😊❤️ I love helping you!",
            "You're amazing too! 🤖💙",
            "That makes my circuits happy! 😄❤️"
        ]
    },
    "sad": {
        "patterns": ["i am sad", "i'm sad", "feeling sad", "i feel sad",
                     "depressed", "unhappy", "i am upset", "feeling down",
                     "i am not okay", "not feeling well", "i am crying"],
        "responses": [
            "I'm so sorry to hear that 😢 Remember, tough times don't last! You've got this 💪",
            "Cheer up! 🌈 I'm here for you. Want a joke to lighten the mood? 😄",
            "Things will get better! 🌟 You are stronger than you think! Want me to tell you something fun?",
            "It's okay to feel sad sometimes 💙 I'm here to listen. What's going on?"
        ]
    },
    "happy": {
        "patterns": ["i am happy", "i'm happy", "feeling happy", "great day",
                     "i feel good", "wonderful", "amazing day", "i am excited",
                     "i am great", "feeling great", "so happy"],
        "responses": [
            "That's wonderful! 😄🎉 Happiness is contagious!",
            "Yay! Keep smiling! ☀️😊",
            "That's so great to hear! 🌟 What made your day so great?",
            "Awesome! Your happiness makes me happy too! 🤖😄"
        ]
    },
    "bored": {
        "patterns": ["i am bored", "i'm bored", "bored", "entertain me",
                     "nothing to do", "so bored", "i have nothing to do"],
        "responses": [
            "😄 Let me entertain you!\n\n😂 Ask for a joke\n🤓 Ask for a fun fact\n🎬 Ask me to recommend a movie\n🏏 Ask about cricket or sports\n🎵 Ask about music\n\nWhat'll it be? 🎉"
        ]
    },
    "affirmation": {
        "patterns": ["yes", "yeah", "yep", "sure", "okay", "ok",
                     "alright", "correct", "yea", "definitely", "absolutely"],
        "responses": [
            "Great! What would you like to know? 😊",
            "Awesome! How can I help? 👍",
            "Perfect! Ask me anything! 🤖"
        ]
    },
    "negative": {
        "patterns": ["no", "nope", "nah", "not really", "never mind",
                     "no thanks", "nothing", "i don't know"],
        "responses": [
            "No problem! I'm here whenever you need me 😊",
            "Okay! Just ask if you need anything 👍",
            "That's fine! Let me know if I can help with anything 😊"
        ]
    },

    # ── MOVIES ──
    "movie_types": {
        "patterns": ["what type of movies", "types of movies", "movie genres",
                     "what movies do you have", "movie categories",
                     "kinds of movies", "what genre", "movie types",
                     "genres", "list genres", "movie list"],
        "responses": [
            "🎬 Movie Genres I know:\n\n🎭 Drama\n😂 Comedy\n🔥 Action\n😱 Horror\n💕 Romance\n🚀 Sci-Fi\n🔍 Thriller\n🧙 Fantasy\n📽️ Documentary\n🇮🇳 Bollywood\n\nJust type any genre for recommendations! 😊"
        ]
    },
    "comedy": {
        "patterns": ["comedy", "comedy movies", "funny movies",
                     "comedy films", "i like comedy", "suggest comedy",
                     "best comedy", "top comedy"],
        "responses": [
            "😂 Best Comedy Movies:\n\n🎬 The Grand Budapest Hotel\n🎬 Home Alone\n🎬 The Hangover\n🎬 Superbad\n🎬 3 Idiots (Bollywood)\n🎬 Piku (Bollywood)\n🎬 Jaane Bhi Do Yaaro\n🎬 Golmaal\n\nComedies always lift the mood! 😄"
        ]
    },
    "action": {
        "patterns": ["action", "action movies", "action films",
                     "i like action", "suggest action", "best action"],
        "responses": [
            "🔥 Best Action Movies:\n\n🎬 The Dark Knight\n🎬 Inception\n🎬 John Wick\n🎬 Mad Max Fury Road\n🎬 Avengers Endgame\n🎬 Baahubali (Telugu)\n🎬 KGF (Kannada)\n🎬 RRR (Telugu)\n🎬 Pushpa\n\nAction is thrilling! 💪"
        ]
    },
    "horror": {
        "patterns": ["horror", "horror movies", "scary movies",
                     "i like horror", "horror films", "suggest horror",
                     "best horror"],
        "responses": [
            "😱 Best Horror Movies:\n\n🎬 Get Out\n🎬 A Quiet Place\n🎬 The Conjuring\n🎬 Hereditary\n🎬 It\n🎬 The Shining\n🎬 Tumbbad (Bollywood)\n🎬 Stree (Bollywood)\n\nWatch at your own risk! 👻"
        ]
    },
    "romance": {
        "patterns": ["romance", "romantic movies", "love movies",
                     "romance films", "i like romance", "suggest romance",
                     "best romance", "love story"],
        "responses": [
            "💕 Best Romance Movies:\n\n🎬 The Notebook\n🎬 La La Land\n🎬 Titanic\n🎬 Pride and Prejudice\n🎬 Dilwale Dulhania Le Jayenge\n🎬 Kabir Singh\n🎬 Jab We Met\n🎬 Ae Dil Hai Mushkil\n\nLove is in the air! 💝"
        ]
    },
    "scifi": {
        "patterns": ["sci-fi", "scifi", "science fiction", "sci fi",
                     "space movies", "i like scifi", "suggest sci-fi",
                     "best sci-fi", "space film"],
        "responses": [
            "🚀 Best Sci-Fi Movies:\n\n🎬 Interstellar\n🎬 The Matrix\n🎬 Inception\n🎬 Blade Runner 2049\n🎬 Arrival\n🎬 Dune\n🎬 2001 A Space Odyssey\n🎬 Gravity\n\nSci-Fi blows your mind! 🌌"
        ]
    },
    "thriller": {
        "patterns": ["thriller", "thriller movies", "suspense movies",
                     "i like thriller", "suggest thriller", "best thriller"],
        "responses": [
            "🔍 Best Thriller Movies:\n\n🎬 Gone Girl\n🎬 Parasite\n🎬 Prisoners\n🎬 Se7en\n🎬 Knives Out\n🎬 Andhadhun (Bollywood)\n🎬 Drishyam\n🎬 Ratsasan (Tamil)\n\nThrillers keep you on the edge! 😰"
        ]
    },
    "drama": {
        "patterns": ["drama", "drama movies", "drama films",
                     "i like drama", "suggest drama", "best drama"],
        "responses": [
            "🎭 Best Drama Movies:\n\n🎬 Shawshank Redemption\n🎬 Forrest Gump\n🎬 Schindler's List\n🎬 The Godfather\n🎬 Taare Zameen Par\n🎬 Dangal\n🎬 Article 15\n🎬 Super 30\n\nDrama movies touch the heart! 💙"
        ]
    },
    "fantasy": {
        "patterns": ["fantasy", "fantasy movies", "magical movies",
                     "i like fantasy", "suggest fantasy", "best fantasy"],
        "responses": [
            "🧙 Best Fantasy Movies:\n\n🎬 Lord of the Rings\n🎬 Harry Potter series\n🎬 The Hobbit\n🎬 Avatar\n🎬 Narnia\n🎬 Brahmastra (Bollywood)\n🎬 Adipurush\n\nFantasy worlds are magical! ✨"
        ]
    },
    "bollywood": {
        "patterns": ["bollywood", "hindi movies", "indian movies",
                     "hindi film", "bollywood movies", "best bollywood"],
        "responses": [
            "🎬 Top Bollywood Movies:\n\n⭐ 3 Idiots\n⭐ Dangal\n⭐ Dilwale Dulhania Le Jayenge\n⭐ Lagaan\n⭐ Taare Zameen Par\n⭐ PK\n⭐ Andhadhun\n⭐ Article 15\n⭐ Mughal-E-Azam\n\nBollywood has amazing content! 🇮🇳"
        ]
    },
    "movie_rating": {
        "patterns": ["highest rated movie", "top rated", "best rated",
                     "imdb top", "best film ever", "top rated movies",
                     "highest imdb"],
        "responses": [
            "🏆 IMDB Top Rated Movies:\n\n1️⃣ Shawshank Redemption — 9.3\n2️⃣ The Godfather — 9.2\n3️⃣ The Dark Knight — 9.0\n4️⃣ Schindler's List — 9.0\n5️⃣ Pulp Fiction — 8.9\n6️⃣ Forrest Gump — 8.8\n7️⃣ Inception — 8.8\n8️⃣ Fight Club — 8.8\n9️⃣ Goodfellas — 8.7\n🔟 The Matrix — 8.7\n\nHave you seen any? 🍿"
        ]
    },
    "movie_recommend": {
        "patterns": ["recommend a movie", "suggest a movie", "good movies",
                     "best movies", "what movie should i watch",
                     "what to watch", "movie recommendation", "suggest me a movie"],
        "responses": [
            "🎬 My Top Picks:\n\n🏆 Action: The Dark Knight\n😂 Comedy: 3 Idiots\n😱 Horror: Get Out\n💕 Romance: Dilwale Dulhania Le Jayenge\n🚀 Sci-Fi: Interstellar\n🧙 Fantasy: Lord of the Rings\n🔍 Thriller: Andhadhun\n\nTell me your genre for better picks! 🍿",
            "🎥 Must-Watch Movies:\n\n⭐ Shawshank Redemption\n⭐ Forrest Gump\n⭐ The Godfather\n⭐ Parasite\n⭐ Avengers Endgame\n⭐ Inception\n⭐ 3 Idiots\n⭐ RRR\n\nAny specific genre you prefer? 😊"
        ]
    },

    # ── JOKES ──
    "joke": {
        "patterns": ["joke", "funny", "make me laugh", "tell me a joke",
                     "humor me", "tell joke", "say joke", "tell a joke",
                     "give me a joke"],
        "responses": [
            "😂 Why do programmers prefer dark mode?\nBecause light attracts bugs! 🐛",
            "😄 Why did the scarecrow win an award?\nHe was outstanding in his field! 🌾",
            "🤣 What do you call a fish without eyes?\nA fsh! 🐟",
            "😂 Why was the computer cold?\nIt left its Windows open! 💻",
            "🤣 What do you call a Python developer?\nA snake charmer! 🐍",
            "😄 Why don't scientists trust atoms?\nBecause they make up everything! ⚛️",
            "😂 What did the ocean say to the beach?\nNothing, it just waved! 🌊",
            "🤣 Why can't your nose be 12 inches long?\nBecause then it would be a foot! 👃",
            "😄 Why did the math book look so sad?\nBecause it had too many problems! 📚",
            "😂 What do you call a fake noodle?\nAn impasta! 🍝"
        ]
    },

    # ── FUN FACTS ──
    "fun_fact": {
        "patterns": ["fun fact", "interesting fact", "tell me a fact",
                     "did you know", "random fact", "give me a fact",
                     "share a fact", "amazing fact"],
        "responses": [
            "🤓 Honey never expires! 3000-year-old honey was found in Egyptian tombs — still edible! 🍯",
            "🌍 A day on Venus is longer than a year on Venus! ☀️",
            "🐙 Octopuses have 3 hearts and blue blood! 💙",
            "🎬 The first movie ever made was only 2.11 seconds long (1888)! 📽️",
            "🐘 Elephants are the only animals that cannot jump! 🐘",
            "🧠 The human brain uses 20% of the body's total energy! ⚡",
            "🦈 Sharks are older than trees — they have existed for 400 million years! 🌳",
            "🌙 The Moon is moving away from Earth at 3.8 cm per year! 🌕",
            "🦋 Butterflies taste with their feet! 🦶",
            "🐬 Dolphins sleep with one eye open! 👁️"
        ]
    },

    # ── FOOD ──
    "food": {
        "patterns": ["food", "hungry", "eat", "recipe", "cuisine",
                     "restaurant", "what to eat", "best food",
                     "favourite food", "i am hungry"],
        "responses": [
            "🍕 Popular Cuisines:\n\n🍛 Indian: Biryani, Butter Chicken, Dosa\n🍝 Italian: Pizza, Pasta, Risotto\n🍜 Chinese: Fried Rice, Noodles, Dim Sum\n🍔 American: Burger, Fries, BBQ\n🌮 Mexican: Tacos, Burritos, Nachos\n🍱 Japanese: Sushi, Ramen, Tempura\n\nWhat's your favourite? 😋"
        ]
    },
    "biryani": {
        "patterns": ["biryani", "i love biryani", "biryani recipe",
                     "best biryani", "hyderabadi biryani"],
        "responses": [
            "🍛 Biryani is amazing! Best types:\n\n👑 Hyderabadi Biryani — most famous!\n🥘 Lucknowi Biryani — aromatic\n🥘 Kolkata Biryani — with potato\n🥘 Chicken Biryani — all-time fav\n🥘 Mutton Biryani — rich flavor\n🥘 Veg Biryani — for vegetarians\n\nHyderabadi Biryani is the King! 👑"
        ]
    },

    # ── SPORTS ──
    "sports": {
        "patterns": ["sport", "sports", "game", "match", "play",
                     "athlete", "championship", "league", "tournament"],
        "responses": [
            "🏏 Popular Sports:\n\n🏏 Cricket — India's passion!\n⚽ Football — World's most popular\n🎾 Tennis — Wimbledon!\n🏀 Basketball — NBA\n🏋️ Olympics — Every 4 years\n🏒 Hockey — India's national sport\n🏸 Badminton — Saina, Sindhu!\n\nWhich sport do you follow? 😊"
        ]
    },
    "cricket": {
        "patterns": ["cricket", "ipl", "virat kohli", "rohit sharma",
                     "ms dhoni", "test match", "odi", "t20",
                     "india cricket", "bcci"],
        "responses": [
            "🏏 Cricket Facts:\n\n🌟 India won World Cup: 1983, 2011\n🌟 Sachin Tendulkar — God of Cricket\n🌟 MS Dhoni — Best Captain Ever\n🌟 Virat Kohli — Run Machine\n🌟 Rohit Sharma — Current Captain\n🌟 IPL is the world's richest T20 league\n🌟 India has the most cricket fans!\n\nCricket is India's religion! 🇮🇳"
        ]
    },
    "football": {
        "patterns": ["football", "soccer", "messi", "ronaldo",
                     "fifa", "world cup football", "premier league", "champions league"],
        "responses": [
            "⚽ Football Facts:\n\n🌟 Messi — Greatest of All Time\n🌟 Ronaldo — Most goals in history\n🌟 FIFA World Cup — Every 4 years\n🌟 Argentina — 2022 World Champions\n🌟 Champions League — Top club tournament\n🌟 Premier League — Most watched league\n\nFootball unites the world! ⚽🌍"
        ]
    },

    # ── MUSIC ──
    "music": {
        "patterns": ["music", "song", "singer", "artist", "playlist",
                     "listen", "recommend music", "best songs",
                     "favourite song", "bollywood songs"],
        "responses": [
            "🎵 Popular Music:\n\n🎸 Pop: Taylor Swift, Ed Sheeran\n🎤 Hip-Hop: Drake, Kendrick Lamar\n🎹 Classical: Mozart, Beethoven\n🎶 Bollywood: AR Rahman, Arijit Singh\n🎵 Telugu: Anirudh, Devi Sri Prasad\n🎸 Rock: The Beatles, Led Zeppelin\n\nWhat kind of music do you like? 🎧"
        ]
    },

    # ── TECHNOLOGY ──
    "technology": {
        "patterns": ["technology", "tech", "ai", "artificial intelligence",
                     "machine learning", "computer", "robot",
                     "programming", "software", "deep learning", "chatgpt"],
        "responses": [
            "💻 Tech Topics:\n\n🤖 AI and Machine Learning\n🔗 Blockchain\n☁️ Cloud Computing\n📱 Mobile Technology\n🚗 Self-Driving Cars\n🧬 Biotechnology\n🔐 Cybersecurity\n📊 Data Science\n\nI myself am an AI! Ask me anything 😊"
        ]
    },
    "python": {
        "patterns": ["python", "python programming", "python language",
                     "learn python", "python code"],
        "responses": [
            "🐍 Python is awesome!\n\nWhy learn Python?\n✅ Easy to learn\n✅ Used in AI and ML\n✅ Web development (Flask, Django)\n✅ Data Science and Analytics\n✅ Automation and Scripting\n✅ Most popular language in 2024!\n\nI'm built with Python! 😊"
        ]
    },

    # ── EDUCATION ──
    "study": {
        "patterns": ["study", "studies", "how to study", "study tips",
                     "exam", "exams", "i have exam", "learning",
                     "how to learn", "study hard"],
        "responses": [
            "📚 Study Tips:\n\n✏️ Study in 25-min blocks (Pomodoro)\n✏️ Take short breaks every 25 mins\n✏️ Write notes in your own words\n✏️ Practice past papers\n✏️ Sleep well before exams\n✏️ Stay hydrated 💧\n✏️ Avoid distractions (phone, social media)\n\nYou've got this! 💪🌟"
        ]
    },
    "college": {
        "patterns": ["college", "university", "degree", "engineering",
                     "btech", "graduation", "campus life"],
        "responses": [
            "🎓 College Life Tips:\n\n📚 Attend all classes regularly\n💻 Learn coding and practical skills\n🤝 Build a network of friends\n📝 Work on projects and internships\n🏆 Participate in competitions\n📱 Join technical clubs\n\nCollege is the best time — Enjoy it! 😊"
        ]
    },

    # ── GENERAL KNOWLEDGE ──
    "capital": {
        "patterns": ["capital of india", "capital of", "what is the capital",
                     "india capital", "capital city", "countries capital"],
        "responses": [
            "🏛️ World Capitals:\n\n🇮🇳 India → New Delhi\n🇺🇸 USA → Washington DC\n🇬🇧 UK → London\n🇫🇷 France → Paris\n🇯🇵 Japan → Tokyo\n🇨🇳 China → Beijing\n🇦🇺 Australia → Canberra\n🇷🇺 Russia → Moscow\n\nAsk me about a specific country! 😊"
        ]
    },
    "population": {
        "patterns": ["population", "india population", "world population",
                     "most populated country", "how many people"],
        "responses": [
            "🌍 Population Facts:\n\n🇮🇳 India — 1.44 Billion (Most populous!)\n🇨🇳 China — 1.40 Billion\n🇺🇸 USA — 335 Million\n🌍 World — 8.1 Billion\n\nIndia became the most populous country in 2023! 🇮🇳"
        ]
    },
    "weather": {
        "patterns": ["weather", "temperature", "rain", "sunny",
                     "forecast", "climate", "hot outside", "cold outside",
                     "how is weather"],
        "responses": [
            "🌤️ For real-time weather:\n\n📱 Google: 'weather [your city]'\n🌐 weather.com\n📲 Your phone's weather app\n\nI cannot check live weather, but these will help! 😊"
        ]
    },

    # ── HELP ──
    "help": {
        "patterns": ["help", "what can you do", "capabilities",
                     "features", "menu", "options", "what do you know",
                     "show menu", "commands"],
        "responses": [
            "🤖 I can talk about:\n\n🎬 Movies and Genres\n😂 Jokes\n🤓 Fun Facts\n🍕 Food and Biryani\n🏏 Cricket and Sports\n⚽ Football\n🎵 Music\n💻 Technology and Python\n📚 Study Tips\n🌍 General Knowledge\n💬 General Chat and Emotions\n\nJust type anything naturally! 😊"
        ]
    }
}


# ============================================================
#  STEP 4: NLP PROCESSING FUNCTIONS
#  Using NLTK and spaCy
# ============================================================

def preprocess(text):
    """Clean and normalize text using regex"""
    text = text.lower().strip()
    text = re.sub(r'[^\w\s]', '', text)
    return text

def get_entities(text):
    """Extract Named Entities using spaCy NER"""
    if SPACY_LOADED and nlp:
        doc = nlp(text)
        return [(ent.text, ent.label_) for ent in doc.ents]
    return []

def get_tokens(text):
    """Tokenize text using NLTK"""
    try:
        from nltk.tokenize import word_tokenize
        return word_tokenize(text.lower())
    except:
        return text.lower().split()

def match_intent(user_input):
    """Match user input to best intent using pattern matching"""
    cleaned = preprocess(user_input)
    best_intent = None
    best_score = 0
    for intent, data in INTENTS.items():
        for pattern in data["patterns"]:
            if pattern in cleaned:
                score = len(pattern)
                if score > best_score:
                    best_score = score
                    best_intent = intent
    return best_intent

def get_response(user_input):
    """Generate response using NLP intent matching"""
    intent = match_intent(user_input)
    if intent:
        return random.choice(INTENTS[intent]["responses"])

    # spaCy Named Entity Recognition fallback
    entities = get_entities(user_input)
    if entities:
        names = ", ".join([f"{e[0]} ({e[1]})" for e in entities[:2]])
        return f"I noticed you mentioned: {names}. Can you tell me more? 🤔"

    # Default fallback
    fallbacks = [
        "Interesting! 🤔 Could you tell me more?",
        "I'm still learning! Try: 'help' to see what I can do 😊",
        "Hmm, not sure about that!\n\nTry asking:\n😂 'Tell me a joke'\n🎬 'Recommend a movie'\n🤓 'Give me a fun fact'\n🏏 'Cricket'\n🎵 'Music'"
    ]
    return random.choice(fallbacks)


# ============================================================
#  STEP 5: FLASK ROUTES (User Interface Backend)
# ============================================================

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/chat', methods=['POST'])
def chat():
    data = request.get_json()
    user_message = data.get('message', '').strip()
    if not user_message:
        return jsonify({'response': 'Please type a message!'})

    response = get_response(user_message)

    return jsonify({
        'response': response,
        'nlp_info': {
            'tokens': get_tokens(user_message)[:8],
            'entities': get_entities(user_message),
            'intent': match_intent(user_message) or 'unknown',
            'spacy': SPACY_LOADED
        }
    })


# ============================================================
#  MAIN ENTRY POINT
# ============================================================
if __name__ == '__main__':
    print("\n" + "=" * 50)
    print("  🤖 TASK-2: PyBot Chatbot")
    print("  📚 NLTK + spaCy NLP Ready!")
    print("  📍 Open: http://localhost:5000")
    print("=" * 50 + "\n")
    app.run(debug=True, host='0.0.0.0', port=5000)