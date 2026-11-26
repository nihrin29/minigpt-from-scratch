"""
Boop web server (Flask).

    .venv\\Scripts\\python.exe app\\server.py      then open http://localhost:5000

The flow:
  Browser  --(page request / fetch)-->  this file (routes)  -->  db.py (SQLite)
                                                           -->  assistant.py (my GPT + RAG)
Each @app.route below is one "door" into the app: a page (HTML) or an API (JSON).
"""

import os
import secrets
import sys
from functools import wraps

from flask import Flask, redirect, render_template, session, url_for

import db

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)          # D:\MiniGPT (model.py, rag.py, rag_chat.py live here)
sys.path.insert(0, ROOT)

app = Flask(__name__)


def secret_key():
    """The key that signs the login cookie. Made once and kept in a file (not on GitHub)."""
    path = os.path.join(HERE, "secret.key")
    if not os.path.exists(path):
        with open(path, "w") as f:
            f.write(secrets.token_hex(32))
    return open(path).read().strip()


app.secret_key = secret_key()
app.teardown_appcontext(db.close_db)
db.init_db()


def login_required(view):
    """Put @login_required above a page so only logged-in users can open it."""
    @wraps(view)
    def wrapped(*args, **kwargs):
        if "user_id" not in session:
            return redirect(url_for("login"))
        return view(*args, **kwargs)
    return wrapped


@app.context_processor
def current_user():
    """Makes 'user' (the logged-in user, or None) available in every page template."""
    user = None
    if "user_id" in session:
        user = db.get_db().execute("SELECT * FROM users WHERE id = ?", (session["user_id"],)).fetchone()
    return {"user": user}


# ---------- Pages ----------

@app.route("/")
def welcome():
    if "user_id" in session:
        return redirect(url_for("chat"))
    return render_template("welcome.html")


# Sign up and log in are built next; for now these doors lead back to the welcome page.
@app.route("/signup")
def signup():
    return redirect(url_for("welcome"))


@app.route("/login")
def login():
    return redirect(url_for("welcome"))


@app.route("/chat")
def chat():
    return redirect(url_for("welcome"))


if __name__ == "__main__":
    app.run(debug=False, port=5000, threaded=True)
