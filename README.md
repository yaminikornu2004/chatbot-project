# 🎬 MovieChatBot

A conversational chatbot built with **Python**, **ChatterBot**, **NLTK**, and **spaCy**, trained on the **Cornell Movie Dialogs Corpus** from Kaggle.

---

## 📁 Folder Structure

```
chatbot-project/
├── app.py                  # Flask backend + chatbot init
├── Procfile                # Heroku deploy config
├── requirements.txt        # Python dependencies
├── runtime.txt             # Python version
├── database.sqlite3        # Auto-generated after training
├── templates/
│   └── index.html          # Chat web UI
├── static/
│   ├── css/style.css       # Styling
│   ├── js/chat.js          # Frontend logic
│   └── images/             # Icons/assets
├── data/
│   └── cornell/
│       ├── movie_lines.txt          ← Place Kaggle files here
│       └── movie_conversations.txt  ← Place Kaggle files here
├── nlp/
│   └── processor.py        # NLTK + spaCy NLP logic
├── chatbot/
│   └── trainer.py          # Training on Cornell data
└── README.md
```

---

## ⚙️ Setup Instructions

### 1. Clone & Install

```bash
git clone <your-repo-url>
cd chatbot-project
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### 2. Add Cornell Movie Data (Kaggle)

Download from Kaggle:
👉 https://www.kaggle.com/datasets/Cornell-University/movie-dialog-corpus

Place these two files in `data/cornell/`:
- `movie_lines.txt`
- `movie_conversations.txt`

### 3. Run the App

```bash
python app.py
```

Open your browser at: `http://localhost:5000`

The chatbot will **auto-train** on first run (takes ~1–2 minutes).

---

## 🚀 Deploy to Heroku

```bash
# Install Heroku CLI, then:
heroku login
heroku create your-chatbot-name

git init
git add .
git commit -m "Deploy chatbot"

heroku git:remote -a your-chatbot-name
git push heroku main

heroku open
```

---

## 🧠 How It Works

| Component | Role |
|-----------|------|
| **ChatterBot** | Core chatbot engine with SQL storage |
| **Cornell Corpus** | Training data (movie dialogues) |
| **NLTK** | Tokenization, POS tagging, lemmatization |
| **spaCy** | Named entity recognition (NER) |
| **Flask** | REST API backend (`/chat` endpoint) |
| **HTML/CSS/JS** | Responsive web chat interface |
| **Heroku** | Free cloud deployment |

---

## 🔧 Configuration

Edit `chatbot/trainer.py` to adjust:
- `MAX_CONVERSATIONS` — how many dialogues to train on (default: 500)
- `MAX_LINE_LENGTH`   — max character length per line (default: 200)

---

## 📜 License

MIT License
