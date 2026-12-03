"""StudyMate.ai - AI-powered personal study platform (Flask backend)."""

import os
import json
import re
import time
import datetime as dt
import shutil

from pathlib import Path
from collections import Counter
from functools import wraps

from flask import Flask, request, session, jsonify, render_template
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.exceptions import HTTPException
from jinja2 import ChoiceLoader, FileSystemLoader


# ==============================
# ENVIRONMENT CONFIGURATION
# ==============================

ENV_FILE = Path(__file__).resolve().parent / ".env"

if ENV_FILE.exists():
    for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()

        if not line or line.startswith("#"):
            continue

        if line.startswith("export "):
            line = line[7:].lstrip()

        if "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(
                key.strip(),
                value.strip().strip('"').strip("'")
            )


# ==============================
# OPTIONAL LIBRARIES
# ==============================

try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None

try:
    from docx import Document as DocxDocument
except ImportError:
    DocxDocument = None

try:
    import anthropic
    client = (
        anthropic.Anthropic()
        if os.getenv("ANTHROPIC_API_KEY")
        else None
    )
except Exception:
    client = None


# ==============================
# FLASK INITIALIZATION
# ==============================

BASE_DIR = Path(__file__).resolve().parent

TEMPLATE_DIRS = [
    BASE_DIR / "templates",
    BASE_DIR / "StudyMate" / "templates",
    BASE_DIR.parent / "templates",
    BASE_DIR.parent / "StudyMate" / "templates",
]

existing_template_dirs = [
    str(path)
    for path in TEMPLATE_DIRS
    if path.is_dir()
]

app = Flask(__name__)

if existing_template_dirs:
    app.jinja_loader = ChoiceLoader([
        FileSystemLoader(path)
        for path in existing_template_dirs
    ])

app.secret_key = os.getenv("SECRET_KEY", "dev-change-me")

app.config["JSON_SORT_KEYS"] = False

app.config.update(
    MAX_CONTENT_LENGTH=15 * 1024 * 1024,
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax"
)


# ==============================
# DATABASE CONFIGURATION
# ==============================

# Vercel's deployed application directory is read-only.
# Use /tmp on Vercel; use the local project data folder during development.
# NOTE: /tmp is temporary and is NOT persistent across serverless instances.
if os.getenv("VERCEL") == "1":
    DB_DIR = os.getenv("STUDYMATE_DATA_DIR", "/tmp/studymate_data")
else:
    DB_DIR = os.getenv(
        "STUDYMATE_DATA_DIR",
        str(BASE_DIR / "data")
    )

os.makedirs(DB_DIR, exist_ok=True)

DB = os.path.join(DB_DIR, "db.json")

NOKEY = (
    "AI is not configured yet. Add a valid GEMINI_API_KEY "
    "or ANTHROPIC_API_KEY to your .env file."
)

today = lambda: dt.date.today().isoformat()


def load():
    """Safely load the user database."""

    if not os.path.exists(DB):
        return {"users": {}}

    try:
        with open(DB, "r", encoding="utf-8") as f:
            data = json.load(f)

        if (
            not isinstance(data, dict)
            or not isinstance(data.get("users"), dict)
        ):
            raise ValueError("Invalid database structure")

        return data

    except (
        json.JSONDecodeError,
        UnicodeDecodeError,
        ValueError
    ) as exc:

        backup = DB + ".corrupt"

        try:
            if os.path.exists(backup):
                backup = DB + ".corrupt." + str(int(time.time()))

            shutil.copy2(DB, backup)

            app.logger.error(
                "Invalid database backed up to %s: %s",
                backup,
                exc
            )

        except OSError:
            app.logger.exception(
                "Could not back up invalid database"
            )

        return {"users": {}}


def save(data):
    """Save database atomically."""

    temp = DB + ".tmp"

    with open(temp, "w", encoding="utf-8") as f:
        json.dump(
            data,
            f,
            indent=1,
            ensure_ascii=False
        )

        f.flush()
        os.fsync(f.fileno())

    os.replace(temp, DB)


# ==============================
# AI CONFIGURATION
# ==============================

SYS = (
    "You are StudyMate.ai, an accurate, "
    "friendly tutor. Be concise."
)

AI_LAST_ERROR = ""

MODES = {
    "teach": "Explain thoroughly with an example.",
    "hint": "Give only a helpful hint, never the full answer.",
    "exam": "Write a model exam answer with key points.",
    "simplify": "Explain in very simple language for a beginner.",
    "revise": "Give a quick revision summary in short bullets.",
    "steps": "Solve or explain step by step.",
    "connect": "Connect this concept to related concepts.",
    "flashcards": "Write 6 Q/A flashcards.",
    "test": "Ask 3 test questions. Do not give answers."
}


def ai_provider():

    if os.getenv("GEMINI_API_KEY", "").strip():
        return "Google Gemini"

    if os.getenv("ANTHROPIC_API_KEY", "").strip() and client:
        return "Anthropic Claude"

    if os.getenv("OLLAMA_ENABLED", "").lower() in (
        "1", "true", "yes"
    ):
        return "Ollama"

    return None


def ollama(prompt, n):

    import urllib.request

    body = json.dumps({
        "model": os.getenv("OLLAMA_MODEL", "llama3.2"),
        "prompt": prompt,
        "system": SYS,
        "stream": False,
        "options": {"num_predict": n}
    }).encode()

    req = urllib.request.Request(
        os.getenv(
            "OLLAMA_URL",
            "http://localhost:11434"
        ) + "/api/generate",
        body,
        {"Content-Type": "application/json"}
    )

    response = urllib.request.urlopen(
        req,
        timeout=180
    )

    return json.loads(response.read())["response"]


def gemini(prompt, n):

    import urllib.request
    import urllib.error

    body = json.dumps({
        "systemInstruction": {
            "parts": [{"text": SYS}]
        },
        "contents": [{
            "parts": [{"text": prompt}]
        }],
        "generationConfig": {
            "maxOutputTokens": min(
                max(n * 4, 512),
                8192
            )
        }
    }).encode("utf-8")

    model = os.getenv(
        "GEMINI_MODEL",
        "gemini-3.5-flash-lite"
    ).strip()

    url = (
        "https://generativelanguage.googleapis.com/"
        f"v1beta/models/{model}:generateContent"
    )

    req = urllib.request.Request(
        url,
        body,
        {
            "Content-Type": "application/json",
            "x-goog-api-key": os.environ[
                "GEMINI_API_KEY"
            ].strip()
        }
    )

    try:
        with urllib.request.urlopen(
            req,
            timeout=120
        ) as response:

            payload = json.loads(
                response.read().decode("utf-8")
            )

    except urllib.error.HTTPError as exc:

        detail = exc.read().decode(
            "utf-8",
            "replace"
        )[:1200]

        raise RuntimeError(
            f"Gemini API returned HTTP {exc.code}: {detail}"
        ) from exc

    candidates = payload.get("candidates") or []

    if not candidates:
        raise RuntimeError(
            "Gemini returned no response candidates. "
            "Check the model, API key and quota."
        )

    parts = candidates[0].get(
        "content", {}
    ).get("parts", [])

    answer = "\n".join(
        p.get("text", "")
        for p in parts
        if p.get("text")
    )

    if not answer:
        raise RuntimeError(
            "Gemini returned an empty answer."
        )

    return answer


def ai(prompt, n=1500):

    global AI_LAST_ERROR

    AI_LAST_ERROR = ""

    try:

        provider = ai_provider()

        if provider == "Google Gemini":
            return gemini(prompt, n)

        if provider == "Anthropic Claude":

            response = client.messages.create(
                model=os.getenv(
                    "AI_MODEL",
                    "claude-sonnet-4-6"
                ),
                max_tokens=n,
                system=SYS,
                messages=[{
                    "role": "user",
                    "content": prompt
                }]
            )

            return response.content[0].text

        if provider == "Ollama":
            return ollama(prompt, n)

        AI_LAST_ERROR = (
            "No AI provider is configured. "
            "Add GEMINI_API_KEY to your .env file."
        )

        return None

    except Exception as exc:

        AI_LAST_ERROR = str(exc)[:1600]

        app.logger.exception(
            "AI provider request failed"
        )

        return None


# ==============================
# AI FILE EXTRACTION
# ==============================

def extract_tutor_file(upload):

    name = os.path.basename(
        upload.filename or "upload"
    )

    ext = os.path.splitext(name)[1].lower()

    if ext == ".pdf":

        if not PdfReader:
            raise ValueError(
                "PDF support missing. Run: pip install pypdf"
            )

        if upload.stream.read(4) != b"%PDF":
            raise ValueError(
                "Invalid PDF file."
            )

        upload.stream.seek(0)

        try:
            extracted = " ".join(
                page.extract_text() or ""
                for page in PdfReader(
                    upload.stream
                ).pages
            )

        except Exception as exc:
            raise ValueError(
                f"Could not read PDF: {exc}"
            )

    elif ext == ".docx":

        if not DocxDocument:
            raise ValueError(
                "Run: pip install python-docx"
            )

        try:

            doc = DocxDocument(upload)

            extracted = "\n".join(
                p.text for p in doc.paragraphs
            )

            for table in doc.tables:

                extracted += "\n" + "\n".join(
                    " | ".join(
                        cell.text for cell in row.cells
                    )
                    for row in table.rows
                )

        except Exception as exc:
            raise ValueError(
                f"Could not read Word document: {exc}"
            )

    elif ext in (".txt", ".md", ".csv"):

        try:
            extracted = upload.read().decode(
                "utf-8-sig"
            )

        except UnicodeDecodeError:
            raise ValueError(
                "Please save the text file as UTF-8."
            )

    else:

        raise ValueError(
            "Supported files: PDF, DOCX, TXT, MD and CSV."
        )

    extracted = re.sub(
        r"\s+",
        " ",
        extracted
    ).strip()

    if len(extracted) < 10:
        raise ValueError(
            "No readable text found. "
            "Scanned PDFs are not supported."
        )

    return name, extracted[:45000]


# ==============================
# AI JSON HELPER
# ==============================

def jai(prompt):

    text = ai(
        prompt + "\nReply with valid JSON only, no markdown.",
        2500
    )

    match = re.search(
        r"[\[{].*[\]}]",
        text or "",
        re.S
    )

    try:
        return json.loads(match.group(0))
    except Exception:
        return None


# ==============================
# USER PROGRESS
# ==============================

def award(user, points):

    user["xp"] += points

    if user["last"] != today():

        yesterday = (
            dt.date.today() - dt.timedelta(1)
        ).isoformat()

        user["streak"] = (
            user["streak"] + 1
            if user["last"] == yesterday
            else 1
        )

        user["last"] = today()


# ==============================
# AUTHENTICATION DECORATOR
# ==============================

def auth(func):

    @wraps(func)
    def wrapper(*args, **kwargs):

        db = load()

        user = db["users"].get(
            session.get("u")
        )

        if not user:
            return jsonify(
                error="Please log in"
            ), 401

        response = func(
            db,
            user,
            *args,
            **kwargs
        )

        save(db)

        return response

    return wrapper


# ==============================
# ERROR HANDLING
# ==============================

@app.errorhandler(Exception)
def handle_unexpected_error(exc):

    if isinstance(exc, HTTPException):
        return exc

    app.logger.exception(
        "Unhandled StudyMate request error"
    )

    return jsonify(
        error=(
            "A server error occurred. "
            "Check Flask terminal for traceback."
        )
    ), 500


# ==============================
# BASIC ROUTES
# ==============================

@app.get("/favicon.ico")
def favicon():
    return "", 204


@app.get("/")
def index():

    try:
        return render_template("index.html")

    except Exception:

        app.logger.exception(
            "Could not find templates/index.html. Checked: %s",
            existing_template_dirs
        )

        return (
            "StudyMate could not find templates/index.html. "
            "Place index.html in a templates folder "
            "beside app.py or in StudyMate/templates/.",
            500
        )


@app.get("/manifest.json")
def manifest():

    return jsonify(
        name="StudyMate.ai",
        short_name="StudyMate",
        start_url="/",
        display="standalone",
        background_color="#5b5bf0",
        theme_color="#5b5bf0",
        icons=[]
    )


@app.get("/sw.js")
def sw():

    return app.response_class(
        "self.addEventListener('fetch',()=>{});",
        mimetype="text/javascript"
    )


# ==============================
# REGISTER
# ==============================

@app.post("/api/register")
def register():

    data = request.get_json(silent=True) or {}

    email = str(
        data.get("email", "")
    ).strip().lower()

    password = str(
        data.get("password", "")
    )

    name = str(
        data.get("name", "")
    ).strip()

    if (
        "@" not in email
        or "." not in email.rsplit("@", 1)[-1]
    ):

        return jsonify(
            error="Enter a valid email address."
        ), 400

    if len(password) < 6:

        return jsonify(
            error="Password must be at least 6 characters."
        ), 400

    db = load()

    if email in db["users"]:

        return jsonify(
            error="Account already exists. Please log in."
        ), 409

    db["users"][email] = dict(
        name=name or email,
        pw=generate_password_hash(password),
        xp=0,
        streak=0,
        last="",
        tasks=[],
        docs={},
        cards=[],
        mistakes=[],
        sessions=[],
        exams=[]
    )

    save(db)

    session["u"] = email

    return jsonify(ok=True)


# ==============================
# LOGIN
# ==============================

@app.post("/api/login")
def login():

    data = request.get_json(silent=True) or {}

    email = str(
        data.get("email", "")
    ).strip().lower()

    password = str(
        data.get("password", "")
    )

    user = load()["users"].get(email)

    if (
        not user
        or not check_password_hash(
            user["pw"],
            password
        )
    ):

        return jsonify(
            error="Invalid email or password."
        ), 401

    session["u"] = email

    return jsonify(ok=True)


# ==============================
# LOGOUT
# ==============================

@app.post("/api/logout")
def logout():

    session.clear()

    return jsonify(ok=1)


# ==============================
# AI STATUS
# ==============================

@app.get("/api/status")
def status():

    provider = ai_provider()

    return jsonify(
        ai_ready=bool(provider),
        provider=provider or "Not configured",
        setup=(
            None if provider else
            "Add GEMINI_API_KEY to .env beside app.py."
        ),
        env_file=str(ENV_FILE),
        gemini_model=(
            os.getenv(
                "GEMINI_MODEL",
                "gemini-3.5-flash-lite"
            )
            if provider == "Google Gemini"
            else None
        )
    )


# ==============================
# USER PROFILE
# ==============================

@app.get("/api/me")
@auth
def me(db, user):

    weak = Counter(
        m["topic"]
        for m in user["mistakes"]
    ).most_common(5)

    return jsonify(
        name=user["name"],
        xp=user["xp"],
        level=user["xp"] // 100 + 1,
        streak=user["streak"],
        weak=weak,

        minutes=sum(
            s["minutes"]
            for s in user["sessions"]
        ),

        minutes_today=sum(
            s["minutes"]
            for s in user["sessions"]
            if s.get("date") == today()
        ),

        sessions_today=sum(
            1
            for s in user["sessions"]
            if s.get("date") == today()
        ),

        tasks=user["tasks"],
        exams=user["exams"],

        docs=[
            dict(id=i, name=d["name"])
            for i, d in user["docs"].items()
        ],

        due=sum(
            1
            for c in user["cards"]
            if c["due"] <= today()
        )
    )


# ==============================
# AI TUTOR
# ==============================

@app.post("/api/tutor")
@auth
def tutor(db, user):

    if (
        request.content_type
        and request.content_type.startswith(
            "multipart/form-data"
        )
    ):

        question = (
            request.form.get("q") or ""
        ).strip()

        mode = request.form.get(
            "mode",
            "teach"
        )

        upload = request.files.get("file")

    else:

        data = request.get_json(
            silent=True
        ) or {}

        question = str(
            data.get("q", "")
        ).strip()

        mode = data.get(
            "mode",
            "teach"
        )

        upload = None

    file_context = ""
    filename = None

    if upload and upload.filename:

        try:

            filename, file_context = (
                extract_tutor_file(upload)
            )

        except ValueError as exc:

            return jsonify(
                error=str(exc)
            ), 400

    if not question and not file_context:

        return jsonify(
            error="Type a question or attach a study file."
        ), 400

    prompt = MODES.get(
        mode,
        MODES["teach"]
    )

    if file_context:

        prompt += (
            f"\n\nThe student uploaded {filename}. "
            "Use its contents as the primary source. "
            "If the answer is not in the file, say so clearly."
            f"\n\nFILE CONTENTS:\n{file_context}"
        )

    if question:

        prompt += (
            f"\n\nStudent question: {question}"
        )

    else:

        prompt += (
            "\n\nGive the student a structured overview "
            "of this uploaded material."
        )

    answer_text = ai(prompt)

    if not answer_text:

        return jsonify(
            error=(
                "AI request failed. "
                + (AI_LAST_ERROR or NOKEY)
            )
        ), 503

    award(user, 5)

    return jsonify(
        answer=answer_text,
        attached_file=filename
    )


# ==============================
# MIND MAP
# ==============================

@app.post("/api/mindmap")
@auth
def mindmap(db, user):

    question = request.json["q"]

    award(user, 5)

    result = jai(
        f'Mind map for "{question}" as JSON '
        '{"center":str,"branches":[{"name":str,'
        '"children":[str]}]} '
        'with 4-6 branches and 2-3 short children each.'
    )

    if not result:

        return jsonify(
            error=(
                "AI request failed. "
                + (AI_LAST_ERROR or NOKEY)
            )
        ), 503

    return jsonify(result)


# ==============================
# QUIZ GENERATION
# ==============================

def quiz_for(text):

    return jai(
        f'Write 5 multiple-choice questions on:\n{text}\n'
        'JSON list of {"q":str,"options":[4 strings],'
        '"answer":index 0-3,"topic":short topic}'
    )


@app.post("/api/quiz")
@auth
def quiz(db, user):

    result = quiz_for(
        request.json["topic"]
    )

    if not result:

        return jsonify(
            error=(
                "AI request failed. "
                + (AI_LAST_ERROR or NOKEY)
            )
        ), 503

    return jsonify(result=result)


# ==============================
# QUIZ ANSWER
# ==============================

@app.post("/api/answer")
@auth
def answer(db, user):

    data = request.json

    if data["correct"]:

        award(user, 10)

    else:

        user["mistakes"].append(
            dict(
                topic=data["topic"],
                q=data["q"],
                t=today()
            )
        )

    return jsonify(ok=1)


# ==============================
# EXPLAIN MISTAKE
# ==============================

@app.post("/api/explain")
@auth
def explain(db, user):

    data = request.json

    result = ai(
        f"Question: {data['q']}\n"
        f"Student answered: {data['wrong']}\n"
        f"Correct: {data['right']}\n"
        "Explain the likely mistake, correct reasoning, "
        "and give one similar practice question."
    )

    if not result:

        return jsonify(
            error=(
                "AI request failed. "
                + (AI_LAST_ERROR or NOKEY)
            )
        ), 503

    return jsonify(answer=result)


# ==============================
# PDF UPLOAD
# ==============================

@app.post("/api/pdf")
@auth
def pdf_upload(db, user):

    file = request.files.get("file")

    if (
        not file
        or not file.filename.lower().endswith(".pdf")
        or file.stream.read(4) != b"%PDF"
    ):

        return jsonify(
            error="Please upload a valid PDF file."
        ), 400

    file.stream.seek(0)

    if not PdfReader:

        return jsonify(
            error="Install pypdf to enable PDF features."
        ), 400

    try:

        text = " ".join(
            page.extract_text() or ""
            for page in PdfReader(file.stream).pages
        )

    except Exception:

        return jsonify(
            error="Could not read this PDF."
        ), 400

    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    if len(text) < 50:

        return jsonify(
            error="No selectable text found."
        ), 400

    document_id = str(
        int(time.time() * 1000)
    )

    user["docs"][document_id] = dict(
        name=os.path.basename(file.filename),
        text=text[:60000]
    )

    award(user, 10)

    return jsonify(id=document_id)


# ==============================
# PDF OPERATIONS
# ==============================

@app.post("/api/pdf/<i>/<op>")
@auth
def pdf_op(db, user, i, op):

    document = user["docs"].get(i)

    if not document:

        return jsonify(
            error="Document not found."
        ), 404

    text = document["text"][:12000]

    sentences = re.split(
        r"(?<=[.!?]) ",
        text
    )

    if op == "summary":

        result = ai(
            "Summarize with headings and bullets:\n"
            + text
        )

        if not result:
            return jsonify(
                error=AI_LAST_ERROR or NOKEY
            ), 503

    elif op == "ask":

        result = ai(
            f"Answer only from this document.\n{text}\n"
            f"\nQuestion: {(request.json or {}).get('q', '')}"
        )

        if not result:
            return jsonify(
                error=AI_LAST_ERROR or NOKEY
            ), 503

    elif op == "quiz":

        result = quiz_for(text)

        if not result:
            return jsonify(
                error=AI_LAST_ERROR or NOKEY
            ), 503

    elif op == "flashcards":

        result = jai(
            'Make 8 flashcards as JSON list of '
            '{"q":str,"a":str} from:\n' + text
        )

        if not result:

            result = [
                dict(
                    q="Complete: " + sentence,
                    a=""
                )
                for sentence in sentences[:8]
            ]

        user["cards"] += [
            dict(
                q=card["q"],
                a=card["a"],
                box=0,
                due=today()
            )
            for card in result
        ]

    else:

        return jsonify(
            error="Unknown operation."
        ), 400

    award(user, 5)

    return jsonify(result=result)


# ==============================
# FLASHCARDS
# ==============================

BOX = [0, 1, 3, 7, 14, 30]


@app.get("/api/cards")
@auth
def cards_due(db, user):

    return jsonify([
        dict(i=i, **card)
        for i, card in enumerate(user["cards"])
        if card["due"] <= today()
    ])


@app.post("/api/cards/<int:i>")
@auth
def card_review(db, user, i):

    card = user["cards"][i]

    correct = request.json["ok"]

    card["box"] = (
        min(card["box"] + 1, 5)
        if correct
        else 0
    )

    card["due"] = (
        dt.date.today()
        + dt.timedelta(BOX[card["box"]])
    ).isoformat()

    award(user, 2)

    return jsonify(ok=1)


# ==============================
# STUDY TASKS
# ==============================

@app.post("/api/tasks")
@auth
def task_add(db, user):

    user["tasks"].append(
        dict(
            title=request.json["title"][:200],
            done=False
        )
    )

    return jsonify(ok=1)


@app.post("/api/tasks/<int:i>")
@auth
def task_toggle(db, user, i):

    task = user["tasks"][i]

    task["done"] = not task["done"]

    if task["done"]:
        award(user, 15)

    return jsonify(ok=1)


# ==============================
# EXAMS
# ==============================

@app.post("/api/exams")
@auth
def exam_add(db, user):

    user["exams"].append(
        dict(
            name=request.json["name"][:100],
            date=request.json["date"]
        )
    )

    return jsonify(ok=1)


# ==============================
# POMODORO SESSION
# ==============================

@app.post("/api/session")
@auth
def session_add(db, user):

    minutes = int(
        request.json["minutes"]
    )

    user["sessions"].append(
        dict(
            minutes=minutes,
            date=today()
        )
    )

    award(user, minutes * 2)

    return jsonify(ok=1)


# ==============================
# RUN APPLICATION
# ==============================

if __name__ == "__main__":

    app.run(
        debug=os.getenv("DEBUG") == "1"
    )