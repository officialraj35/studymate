# StudyMate.ai

A responsive personal study workspace built with Flask, HTML, CSS and vanilla JavaScript. Includes an AI tutor, mind maps, PDF study tools, quizzes, spaced-repetition flashcards, a Pomodoro timer, tasks and exam countdowns.

## Run locally

1. Install Python 3.10+.
2. Open a terminal in this folder and run:
   ```bash
   pip install -r requirements.txt
   ```
3. Copy `.env.example` to `.env` and set a strong `SECRET_KEY`.
4. Configure an AI provider (required for AI features):
   - **Google Gemini:** add your key as `GEMINI_API_KEY=your_key` in `.env` (recommended easiest setup).
   - **Anthropic Claude:** add `ANTHROPIC_API_KEY=your_key` in `.env`.
   - **Local Ollama:** install Ollama, run `ollama pull llama3.2`, and keep Ollama running. Optional: set `OLLAMA_MODEL` and `OLLAMA_URL`.
5. Start the app:
   ```bash
   python app.py
   ```
6. Visit http://127.0.0.1:5000.

The AI status in the tutor view shows whether an API key is configured. AI services require a valid provider key or a running local Ollama server; the front end cannot create an AI model by itself.

## Environment variables

- `SECRET_KEY` — Flask session signing key (set this for deployment).
- `GEMINI_API_KEY` — Google AI Studio API key.
- `GEMINI_MODEL` — defaults to `gemini-2.5-flash`.
- `ANTHROPIC_API_KEY` — optional Claude key.
- `AI_MODEL` — Claude model override.
- `OLLAMA_URL` — defaults to `http://localhost:11434`.
- `OLLAMA_MODEL` — defaults to `llama3.2`.

## Deploy

Use a Python web service with build command `pip install -r requirements.txt` and start command `gunicorn app:app`. Set `SECRET_KEY` and an AI provider key in the host's environment settings. Attach persistent storage for `data/db.json`, or replace the prototype JSON store with a production database. Use HTTPS in production.

## Notes

- Uploaded PDFs must contain selectable text; scanned-image OCR is not included.
- User data is stored in the local `data/db.json` prototype database.
- Never commit `.env`, API keys or user data to source control.
