"""
chatbot/trainer.py
Trains the ChatterBot on Cornell Movie Dialogs Corpus from Kaggle.

Expected Kaggle dataset files inside data/cornell/:
  - movie_lines.txt
  - movie_conversations.txt

Dataset format (pipe-separated with ' +++$+++ '):
  movie_lines.txt:     lineID +++$+++ characterID +++$+++ movieID +++$+++ character +++$+++ text
  movie_conversations: char1 +++$+++ char2 +++$+++ movieID +++$+++ [lineIDs]
"""

import os
import ast
from chatterbot.trainers import ListTrainer

# ─── Paths ────────────────────────────────────────────────────────────────────
DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data', 'cornell')
LINES_FILE = os.path.join(DATA_DIR, 'movie_lines.txt')
CONVOS_FILE = os.path.join(DATA_DIR, 'movie_conversations.txt')

SEPARATOR = ' +++$+++ '
MAX_CONVERSATIONS = 500   # Increase for better accuracy (slower training)
MAX_LINE_LENGTH = 200     # Skip very long lines


def load_lines(filepath: str) -> dict:
    """Load movie_lines.txt → {lineID: text}"""
    lines = {}
    encodings = ['utf-8', 'latin-1', 'cp1252']

    for enc in encodings:
        try:
            with open(filepath, encoding=enc, errors='ignore') as f:
                for line in f:
                    parts = line.strip().split(SEPARATOR)
                    if len(parts) >= 5:
                        line_id = parts[0].strip()
                        text = parts[4].strip()
                        if text and len(text) <= MAX_LINE_LENGTH:
                            lines[line_id] = text
            print(f"✅ Loaded {len(lines):,} lines from {filepath}")
            return lines
        except Exception as e:
            print(f"⚠️  Encoding {enc} failed: {e}")

    return lines


def load_conversations(filepath: str) -> list:
    """Load movie_conversations.txt → list of [lineID, lineID, ...]"""
    conversations = []
    encodings = ['utf-8', 'latin-1', 'cp1252']

    for enc in encodings:
        try:
            with open(filepath, encoding=enc, errors='ignore') as f:
                for line in f:
                    parts = line.strip().split(SEPARATOR)
                    if len(parts) >= 4:
                        try:
                            # Parse the list of line IDs e.g. "['L194', 'L195']"
                            id_list = ast.literal_eval(parts[3].strip())
                            conversations.append(id_list)
                        except Exception:
                            # Try simple string parsing
                            raw = parts[3].strip().strip("[]").replace("'", "")
                            id_list = [x.strip() for x in raw.split(',')]
                            conversations.append(id_list)
            print(f"✅ Loaded {len(conversations):,} conversations")
            return conversations
        except Exception as e:
            print(f"⚠️  Encoding {enc} failed: {e}")

    return conversations


def build_training_pairs(lines: dict, conversations: list) -> list:
    """
    Convert conversations into flat Q&A pairs for ListTrainer.
    Returns a flat list: [q1, a1, q2, a2, ...]
    """
    training_data = []

    for convo in conversations[:MAX_CONVERSATIONS]:
        # Resolve line IDs to text
        texts = [lines[lid] for lid in convo if lid in lines]
        if len(texts) >= 2:
            training_data.extend(texts)

    print(f"📦 Built {len(training_data):,} training utterances from {min(MAX_CONVERSATIONS, len(conversations))} conversations")
    return training_data


def train_on_cornell(chatbot_instance):
    """
    Main entry point called by app.py to train the chatbot.
    """
    if not os.path.exists(LINES_FILE):
        print(f"⚠️  '{LINES_FILE}' not found.")
        print("    Please place Cornell Movie Dialogs Corpus files in data/cornell/")
        print("    Download from Kaggle: https://www.kaggle.com/datasets/Cornell-University/movie-dialog-corpus")
        _train_fallback(chatbot_instance)
        return

    lines = load_lines(LINES_FILE)

    if os.path.exists(CONVOS_FILE):
        conversations = load_conversations(CONVOS_FILE)
        training_data = build_training_pairs(lines, conversations)
    else:
        # Fallback: use lines directly (less coherent but still works)
        print("⚠️  movie_conversations.txt not found. Training on raw lines.")
        training_data = list(lines.values())[:MAX_CONVERSATIONS * 4]

    if not training_data:
        print("⚠️  No training data found. Using fallback.")
        _train_fallback(chatbot_instance)
        return

    trainer = ListTrainer(chatbot_instance)
    trainer.train(training_data)
    print(f"🎉 Chatbot trained on {len(training_data)} utterances!")


def _train_fallback(chatbot_instance):
    """Minimal fallback training so the bot can respond."""
    fallback_data = [
        "Hello!", "Hi there! How can I help you?",
        "How are you?", "I'm doing great, thanks for asking!",
        "What is your name?", "I'm MovieChatBot, trained on movie dialogues!",
        "Tell me a joke.", "Why did the robot go on vacation? Because he had a byte to eat!",
        "Goodbye!", "Goodbye! Have a great day!",
        "What can you do?", "I can chat with you, answer questions, and discuss movies!",
        "Who made you?", "I was built with Python, ChatterBot, NLTK, and spaCy.",
        "Thank you", "You're welcome! Anything else I can help with?",
    ]
    trainer = ListTrainer(chatbot_instance)
    trainer.train(fallback_data)
    print("⚠️  Trained on fallback data only. Add Cornell data for better results.")
