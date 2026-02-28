"""
nlp/processor.py
NLTK + spaCy NLP processing for the chatbot.
"""

import nltk
import spacy

# Download required NLTK data (runs once)
def download_nltk_resources():
    resources = ['punkt', 'stopwords', 'averaged_perceptron_tagger', 'wordnet']
    for r in resources:
        try:
            nltk.download(r, quiet=True)
        except Exception:
            pass

download_nltk_resources()

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk import pos_tag


def load_nlp():
    """Load the spaCy English model."""
    try:
        nlp = spacy.load('en_core_web_sm')
        print("✅ spaCy model loaded.")
        return nlp
    except OSError:
        print("⚠️  spaCy model not found. Run: python -m spacy download en_core_web_sm")
        return None


def process_input(user_input: str, nlp) -> dict:
    """
    Process user input using NLTK and spaCy.

    Returns:
        dict with keys: tokens, pos_tags, entities, lemmas, sentiment_hint
    """
    result = {
        'original': user_input,
        'tokens': [],
        'pos_tags': [],
        'entities': [],
        'lemmas': [],
        'sentiment_hint': 'neutral'
    }

    # ── NLTK Processing ─────────────────────────────────────────────────────
    stop_words = set(stopwords.words('english'))
    lemmatizer = WordNetLemmatizer()

    tokens = word_tokenize(user_input.lower())
    filtered_tokens = [t for t in tokens if t.isalpha() and t not in stop_words]
    lemmas = [lemmatizer.lemmatize(t) for t in filtered_tokens]
    pos_tags = pos_tag(filtered_tokens)

    result['tokens'] = filtered_tokens
    result['lemmas'] = lemmas
    result['pos_tags'] = [(word, tag) for word, tag in pos_tags]

    # Simple sentiment hint (keyword-based)
    positive_words = {'good', 'great', 'happy', 'love', 'awesome', 'wonderful', 'nice', 'like'}
    negative_words = {'bad', 'hate', 'terrible', 'awful', 'worst', 'sad', 'angry', 'dislike'}

    token_set = set(filtered_tokens)
    if token_set & positive_words:
        result['sentiment_hint'] = 'positive'
    elif token_set & negative_words:
        result['sentiment_hint'] = 'negative'

    # ── spaCy Processing ────────────────────────────────────────────────────
    if nlp:
        doc = nlp(user_input)
        entities = [(ent.text, ent.label_) for ent in doc.ents]
        result['entities'] = entities

    return result
