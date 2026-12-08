# Terminal Chatbot (Groq API)

A terminal-based AI chatbot with conversation memory, persona selection, model switching, and automatic history summarization.

## What It Does

- **Startup Personas**: Choose between `Tutor`, `Interviewer`, or `Hinglish friend`, each with its own system prompt.
- **Streaming Responses**: Prints tokens word-by-word as they arrive from the Groq API.
- **Token & Speed Metrics**: Displays response time, tokens/sec, and prompt/completion/total token counts after each reply.
- **Rolling Memory Summarization**: Automatically summarizes older turns once the conversation exceeds `MAX_HISTORY` while keeping the system prompt and the most recent messages intact.
- **Slash Commands**:
  - `/clear` — Reset chat history (keeps the active persona)
  - `/save [file]` — Save conversation history to JSON (defaults to `chat_history.json`)
  - `/load [file]` — Load a saved conversation from JSON (defaults to `chat_history.json`)
  - `/model [name]` — Switch between `openai/gpt-oss-20b` and `openai/gpt-oss-120b`
  - `quit` / `exit` — Exit the chatbot

## How to Run It

1. Add your Groq API key to a `.env` file in the project root:
   ```env
   GROQ_API_KEY=your_key_here
   ```

2. Run with `uv`:
   ```bash
   uv run chatbot/chatbot.py
   ```
   Or with a standard virtual environment:
   ```bash
   python -m venv .venv
   source .venv/bin/activate        # Windows: .venv\Scripts\activate
   pip install groq python-dotenv
   python chatbot/chatbot.py
   ```

## One Thing I Learned

LLMs are stateless—they don't remember anything between API calls. "Memory" is just resending the `messages` list on every turn, which means token usage grows linearly with conversation length. Bounding that growth with rolling summarization (while always preserving `messages[0]`, the system prompt) keeps costs and context size under control without losing earlier facts. Also, Groq's Python SDK doesn't take `stream_options` like OpenAI's SDK; instead, it attaches streaming token counts on the final chunk via `chunk.x_groq.usage` (with an empty `choices` list).
