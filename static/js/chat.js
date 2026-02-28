// ── chat.js ────────────────────────────────────────────────────────────────────
// Handles all frontend chat logic: sending messages, rendering bubbles, NLP panel.

const messagesEl  = document.getElementById('messages');
const inputEl     = document.getElementById('user-input');
const nlpPanel    = document.getElementById('nlp-panel');
const nlpTokens   = document.getElementById('nlp-tokens');
const nlpEntities = document.getElementById('nlp-entities');

// ── Helpers ───────────────────────────────────────────────────────────────────

function getTime() {
  return new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
}

function scrollToBottom() {
  messagesEl.scrollTop = messagesEl.scrollHeight;
}

function appendMessage(text, sender = 'bot') {
  const msgDiv    = document.createElement('div');
  const bubbleDiv = document.createElement('div');
  const timeSpan  = document.createElement('span');

  msgDiv.classList.add('message', sender === 'user' ? 'user-message' : 'bot-message');
  bubbleDiv.classList.add('bubble');
  bubbleDiv.textContent = text;
  timeSpan.classList.add('timestamp');
  timeSpan.textContent = getTime();

  msgDiv.appendChild(bubbleDiv);
  msgDiv.appendChild(timeSpan);
  messagesEl.appendChild(msgDiv);
  scrollToBottom();
  return msgDiv;
}

function showTyping() {
  const typingDiv = document.createElement('div');
  typingDiv.classList.add('message', 'bot-message');
  typingDiv.id = 'typing-indicator';
  typingDiv.innerHTML = `
    <div class="bubble typing-bubble">
      <span></span><span></span><span></span>
    </div>`;
  messagesEl.appendChild(typingDiv);
  scrollToBottom();
}

function removeTyping() {
  const el = document.getElementById('typing-indicator');
  if (el) el.remove();
}

function updateNlpPanel(tokens, entities) {
  if (!tokens.length && !entities.length) {
    nlpPanel.style.display = 'none';
    return;
  }
  nlpPanel.style.display = 'flex';
  nlpTokens.textContent   = tokens.length   ? `Tokens: ${tokens.join(', ')}` : '';
  nlpEntities.textContent = entities.length ? ` | Entities: ${entities.map(e => `${e[0]} (${e[1]})`).join(', ')}` : '';
}

// ── Core Send Logic ───────────────────────────────────────────────────────────

async function sendMessage() {
  const text = inputEl.value.trim();
  if (!text) return;

  // Render user bubble
  appendMessage(text, 'user');
  inputEl.value = '';
  inputEl.focus();

  // Show typing indicator
  showTyping();

  try {
    const res  = await fetch('/chat', {
      method:  'POST',
      headers: { 'Content-Type': 'application/json' },
      body:    JSON.stringify({ message: text })
    });

    const data = await res.json();
    removeTyping();

    if (res.ok) {
      appendMessage(data.reply || 'No response.', 'bot');
      updateNlpPanel(data.tokens || [], data.entities || []);
    } else {
      appendMessage('⚠️ Error: ' + (data.error || 'Server error.'), 'bot');
    }
  } catch (err) {
    removeTyping();
    appendMessage('⚠️ Could not reach the server. Is Flask running?', 'bot');
    console.error(err);
  }
}

// ── Event Listeners ───────────────────────────────────────────────────────────

inputEl.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    sendMessage();
  }
});
