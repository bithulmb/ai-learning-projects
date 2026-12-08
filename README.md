# AI Projects

A collection of hands-on AI/LLM projects built with Python and the Groq API.

## Projects

| Project | Description | Docs |
| --- | --- | --- |
| **Terminal Chatbot** | Streaming terminal chatbot with personas, slash commands (`/clear`, `/save`, `/load`, `/model`), token/speed metrics, and rolling conversation summarization. | [chatbot/README.md](chatbot/README.md) |

## Setup

### Prerequisites
- Python `>=3.14`
- [`uv`](https://docs.astral.sh/uv/) (recommended) or `pip`
- A Groq API key

### Installation

1. Install dependencies:
   ```bash
   uv sync
   ```

2. Create a `.env` file in the repository root:
   ```env
   GROQ_API_KEY=your_key_here
   ```

3. Run a project (for example, the terminal chatbot):
   ```bash
   uv run chatbot/chatbot.py
   ```

## Repository Structure

```text
ai-projects/
├── chatbot/
│   ├── chatbot.py      # Terminal chatbot with memory, personas, and model switching
│   └── README.md       # Project-specific documentation
├── pyproject.toml      # Project dependencies and Python version
└── README.md           # Repository overview
```
