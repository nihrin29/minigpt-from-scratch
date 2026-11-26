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

from flask import Flask, redirect, render_template, request, session, url_for
from werkzeug.security import check_password_hash, generate_password_hash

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


# ---------- Accounts: sign up -> add pet -> chat, and log in / log out ----------

@app.route("/signup", methods=["GET", "POST"])
def signup():
    """Step 1: create the account. The password is hashed (scrambled one way) before saving."""
    error = None
    form = request.form
    if request.method == "POST":
        name, email, password = form["name"].strip(), form["email"].strip().lower(), form["password"]
        if not name or "@" not in email or "." not in email.split("@")[-1]:
            error = "Please enter your name and a valid email."
        elif len(password) < 8:
            error = "Your password needs at least 8 characters."
        elif db.get_db().execute("SELECT 1 FROM users WHERE email = ?", (email,)).fetchone():
            error = "That email already has an account. Try logging in."
        else:
            con = db.get_db()
            cur = con.execute("INSERT INTO users (name, email, password_hash) VALUES (?, ?, ?)",
                              (name, email, generate_password_hash(password)))
            con.commit()
            session.clear()
            session["user_id"] = cur.lastrowid          # logged in straight away
            return redirect(url_for("add_pet", first=1))
    return render_template("signup.html", error=error, form=form)


HEALTH_TYPES = {"Vaccination": 12, "Deworming": 3, "Flea treatment": 1, "Vet visit": 12, "Other": None}
AVATARS = ["tuxedo", "patches", "midnight", "smokey", "puppy", "bunny"]


@app.route("/pets/new", methods=["GET", "POST"])
@login_required
def add_pet():
    """Step 2 (and later from My pets): add a pet, its avatar and optional health dates."""
    error = None
    form = request.form
    if request.method == "POST":
        name, kind = form.get("name", "").strip(), form.get("kind", "cat")
        try:
            age = float(form["age"]) if form.get("age", "").strip() else None
        except ValueError:
            age = -1
        if not name:
            error = "What's your pet's name?"
        elif age is not None and not 0 <= age <= 40:
            error = "Please enter the age in years (for example 5 or 0.5)."
        else:
            con = db.get_db()
            cur = con.execute("INSERT INTO pets (user_id, name, kind, age_years, avatar) VALUES (?, ?, ?, ?, ?)",
                              (session["user_id"], name, kind, age, form.get("avatar", "tuxedo")))
            pet_id = cur.lastrowid
            for field, kind_name in (("vaccination", "Vaccination"), ("deworming", "Deworming")):
                if form.get(field):
                    con.execute("INSERT INTO health (pet_id, kind, last_date, repeat_months) VALUES (?, ?, ?, ?)",
                                (pet_id, kind_name, form[field], HEALTH_TYPES[kind_name]))
            con.commit()
            session["pet_id"] = pet_id                   # the chat talks about this pet
            return redirect(url_for("chat"))
    return render_template("add_pet.html", error=error, form=form, avatars=AVATARS,
                           first=request.args.get("first"))


@app.route("/login", methods=["GET", "POST"])
def login():
    error = None
    if request.method == "POST":
        email = request.form["email"].strip().lower()
        row = db.get_db().execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
        # check_password_hash scrambles the typed password the same way and compares the results
        if row is None or not check_password_hash(row["password_hash"], request.form["password"]):
            error = "That email and password don't match."
        else:
            session.clear()
            session["user_id"] = row["id"]
            return redirect(url_for("chat"))
    return render_template("login.html", error=error, form=request.form)


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("welcome"))


@app.route("/chat")
@login_required
def chat():
    return "The chat page is coming next. <a href='/logout'>Log out</a>"   # placeholder


if __name__ == "__main__":
    app.run(debug=False, port=5000, threaded=True)
