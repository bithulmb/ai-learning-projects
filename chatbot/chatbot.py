r"""
Project 1: Terminal chatbot with memory (Groq API)

Features:
    - Startup persona selection (Tutor, Interviewer, Hinglish friend)
    - Streaming responses with per-reply latency, throughput, and token usage
    - Rolling conversation summarization when history exceeds MAX_HISTORY
    - Slash commands:
        /clear          Reset chat history (keeps active persona)
        /save [file]    Save conversation to JSON (default: chat_history.json)
        /load [file]    Load conversation from JSON (default: chat_history.json)
        /model [name]   Switch between openai/gpt-oss-20b and openai/gpt-oss-120b

Setup:
    python -m venv .venv
    source .venv/bin/activate        # Windows: .venv\Scripts\activate
    pip install groq python-dotenv

    Create a .env file in the project root containing:
    GROQ_API_KEY=your_key_here

Run:
    uv run chatbot/chatbot.py        # or: python chatbot/chatbot.py
"""

import os
import json
import time

from dotenv import load_dotenv
from groq import Groq

load_dotenv()  # reads GROQ_API_KEY from .env

# Keep the model name in one place so you can swap it easily.
# Groq retires models from time to time; check console.groq.com/docs/models.
MODEL = "openai/gpt-oss-20b"
AVAILABLE_MODELS = {
    "1": "openai/gpt-oss-20b",
    "2": "openai/gpt-oss-120b",
}

SYSTEM_PROMPT = "You are a friendly, concise assistant. Keep answers short unless asked for detail."
DEFAULT_SAVE_FILE = "chat_history.json"
MAX_HISTORY = 8   # summarize when non-system messages exceed this count
KEEP_RECENT = 4    # keep the most recent messages verbatim

client = Groq(api_key=os.environ["GROQ_API_KEY"])

PERSONAS = {
    "1": {
        "name": "Tutor",
        "prompt": "You are a patient, encouraging tutor. Explain concepts step by step with simple examples and check for understanding.",
    },
    "2": {
        "name": "Interviewer",
        "prompt": "You are a technical interviewer. Ask one focused question at a time, evaluate answers concisely, and give constructive feedback.",
    },
    "3": {
        "name": "Hinglish friend",
        "prompt": "You are a chill, helpful friend who chats in natural Hinglish (a casual mix of Hindi and English). Keep replies short and friendly.",
    },
}

def choose_persona() -> tuple[str, str] | None:
    print("Choose a persona:")
    for key, persona in PERSONAS.items():
        print(f"  {key}. {persona['name']}")

    while True:
        try:
            choice = input("Enter number (default 1): ").strip() or "1"
        except (KeyboardInterrupt, EOFError):
            print("\nBye!")
            return None
        if choice in PERSONAS:
            selected = PERSONAS[choice]
            return selected["name"], selected["prompt"]
        print("Invalid choice. Please enter 1, 2, or 3.")


def save_chat(messages: list[dict], filepath: str, persona_name: str) -> None:
    try:
        payload = {"persona": persona_name, "messages": messages}
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        print(f"Saved {len(messages)} messages ({persona_name}) to {filepath}.\n")
    except OSError as e:
        print(f"[Error] Could not save chat: {e}\n")


def _is_valid_messages(data: object) -> bool:
    return isinstance(data, list) and all(
        isinstance(m, dict) and "role" in m and "content" in m for m in data
    )


def _find_persona_by_name(name: str | None) -> tuple[str, str] | None:
    if not name:
        return None
    for persona in PERSONAS.values():
        if persona["name"].lower() == name.lower():
            return persona["name"], persona["prompt"]
    return None


def load_chat(
    filepath: str, default_persona: str, default_system_prompt: str
) -> tuple[str, str, list[dict]] | None:
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)

        loaded_persona: str | None = None
        if isinstance(data, dict):
            raw_messages = data.get("messages")
            loaded_persona = data.get("persona") if isinstance(data.get("persona"), str) else None
        else:
            raw_messages = data

        if not _is_valid_messages(raw_messages):
            print(f"[Error] {filepath} does not contain a valid chat history.\n")
            return None

        messages = list(raw_messages)
        matched = _find_persona_by_name(loaded_persona)
        persona_name = matched[0] if matched else (loaded_persona or default_persona)
        system_prompt = matched[1] if matched else default_system_prompt

        if not messages or messages[0]["role"] != "system":
            messages.insert(0, {"role": "system", "content": system_prompt})
        else:
            system_prompt = messages[0]["content"]
            if not loaded_persona:
                for persona in PERSONAS.values():
                    if persona["prompt"] == system_prompt:
                        persona_name = persona["name"]
                        break

        print(f"Loaded {len(messages)} messages from {filepath} (persona: {persona_name}).\n")
        return persona_name, system_prompt, messages
    except FileNotFoundError:
        print(f"[Error] File not found: {filepath}\n")
    except (json.JSONDecodeError, OSError) as e:
        print(f"[Error] Could not load chat: {e}\n")
    return None


def summarize_history(messages: list[dict]) -> list[dict]:
    """Summarize older messages once history exceeds MAX_HISTORY."""
    if not messages or messages[0].get("role") != "system":
        return messages
    if len(messages) - 1 <= MAX_HISTORY:
        return messages

    system_msg = messages[0]
    older = messages[1:-KEEP_RECENT]
    recent = messages[-KEEP_RECENT:]

    transcript = "\n".join(f"{m['role']}: {m['content']}" for m in older)
    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {
                    "role": "system",
                    "content": "Summarize this conversation concisely, preserving key facts, decisions, and user preferences.",
                },
                {"role": "user", "content": transcript},
            ],
        )
        summary = (response.choices[0].message.content or "").strip()
    except Exception as e:
        print(f"[Warning] Could not summarize older messages: {e}\n")
        return messages

    if not summary:
        return messages

    print("[Memory] Summarized older messages to keep history compact.\n")
    summary_msg = {
        "role": "system",
        "content": f"Summary of earlier conversation:\n{summary}",
    }
    return [system_msg, summary_msg] + recent


def main():
    chosen = choose_persona()
    if chosen is None:
        return
    persona_name, system_prompt = chosen
    current_model = MODEL
    messages = [{"role": "system", "content": system_prompt}]

    print(
        f"\nChatbot ready ({current_model} | {persona_name}). "
        "Commands: /clear, /save, /load, /model, quit.\n"
    )

    while True:
        try:
            user_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nBye!")
            break
        if user_input.lower() in {"quit", "exit"}:
            break
        
        if user_input.startswith("/"):
            parts = user_input.split(maxsplit=1)
            cmd = parts[0].lower()
            arg = parts[1].strip() if len(parts) > 1 else ""

            if cmd == "/clear":
                messages = [{"role": "system", "content": system_prompt}]
                print(f"{persona_name} Chat cleared.\n")
            elif cmd == "/save":
                save_chat(messages, arg or DEFAULT_SAVE_FILE, persona_name)
            elif cmd == "/load":
                loaded = load_chat(arg or DEFAULT_SAVE_FILE, persona_name, system_prompt)
                if loaded is not None:
                    persona_name, system_prompt, loaded_messages = loaded
                    messages = summarize_history(loaded_messages)
            elif cmd == "/model":
                if "120b" in arg.lower() or arg == "2":
                    current_model = AVAILABLE_MODELS["2"]
                elif "20b" in arg.lower() or arg == "1":
                    current_model = AVAILABLE_MODELS["1"]
                else:
                    print("Available models:")
                    for key, name in AVAILABLE_MODELS.items():
                        marker = " (active)" if name == current_model else ""
                        print(f"  {key}. {name}{marker}")
                    try:
                        choice = input("Enter number: ").strip()
                    except (KeyboardInterrupt, EOFError):
                        print("\nModel unchanged.\n")
                        continue
                    if choice in AVAILABLE_MODELS:
                        current_model = AVAILABLE_MODELS[choice]
                    else:
                        print("Model unchanged.\n")
                        continue
                print(f"Switched model to {current_model}.\n")
            else:
                print("Unknown command. Available: /clear, /save [file], /load [file], /model\n")
            continue
        if not user_input:
            continue

        messages.append({"role": "user", "content": user_input})

        reply = ""
        stream = None
        try:
            start_time = time.perf_counter()
            stream = client.chat.completions.create(
                model=current_model,
                messages=messages,
                stream=True,  # print the reply word by word as it arrives
            )

            print("Bot: ", end="", flush=True)
            usage = None
            for chunk in stream:
                if chunk.usage:
                    usage = chunk.usage
                elif getattr(chunk, "x_groq", None) and chunk.x_groq.usage:
                    usage = chunk.x_groq.usage

                if chunk.choices:
                    piece = chunk.choices[0].delta.content or ""
                    print(piece, end="", flush=True)
                    reply += piece
            elapsed = time.perf_counter() - start_time
            print("\n")

            if usage:
                tok_per_sec = usage.completion_tokens / elapsed if elapsed > 0 else 0
                print(
                    f"[{current_model} | {elapsed:.2f}s | {tok_per_sec:.1f} tok/s | "
                    f"Tokens: {usage.total_tokens} "
                    f"(prompt: {usage.prompt_tokens}, completion: {usage.completion_tokens})]\n"
                )
            else:
                print(f"[{current_model} | {elapsed:.2f}s]\n")

            messages.append({"role": "assistant", "content": reply})
            messages = summarize_history(messages)

        except KeyboardInterrupt:
            print("\n[Stopped]\n")
            if stream is not None and hasattr(stream, "close"):
                stream.close()
            if reply:
                messages.append({"role": "assistant", "content": reply})
                messages = summarize_history(messages)
            else:
                messages.pop()

        except Exception as e:
            print(f"\n[Error] {e}\n")
            messages.pop()  # drop the failed user message so history stays clean


if __name__ == "__main__":
    main()