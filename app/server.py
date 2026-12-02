"""
Boop web server (Flask).

    .venv\\Scripts\\python.exe app\\server.py      then open http://localhost:5000

The flow:
  Browser  --(page request / fetch)-->  this file (routes)  -->  db.py (SQLite)
                                                           -->  assistant.py (my GPT + RAG)
Each @app.route below is one "door" into the app: a page (HTML) or an API (JSON).
"""

import json
import os
import queue
import secrets
import sys
import threading
from datetime import date
from functools import wraps

from flask import Flask, Response, jsonify, redirect, render_template, request, session, stream_with_context, url_for
from werkzeug.security import check_password_hash, generate_password_hash

import compare
import content
import db

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)          # D:\MiniGPT (model.py, rag.py, rag_chat.py live here)
sys.path.insert(0, ROOT)

from assistant import boop  # noqa: E402  (needs ROOT on the path first: it uses rag.py and rag_chat.py)

app = Flask(__name__)


def secret_key():
    """The key that signs the login cookie. On the server it comes from the SECRET_KEY setting (a Space secret);
    on my laptop it is made once and kept in a file. Neither is ever on GitHub."""
    if os.environ.get("SECRET_KEY"):
        return os.environ["SECRET_KEY"]
    path = os.path.join(HERE, "secret.key")
    if not os.path.exists(path):
        with open(path, "w") as f:
            f.write(secrets.token_hex(32))
    return open(path).read().strip()


app.secret_key = secret_key()
ON_SERVER = os.environ.get("BOOP_HTTPS") == "1"     # set on Hugging Face (the site runs over https)
app.config.update(
    MAX_CONTENT_LENGTH=5 * 1024 * 1024,              # uploads (pet photos) at most 5 MB, so nobody can fill the disk
    SESSION_COOKIE_HTTPONLY=True,                    # JavaScript can't read the login cookie
    # On Hugging Face the app is shown inside a frame on huggingface.co, so the cookie must be allowed there
    # ("None" + only over https). Locally "Lax" is safer. The CSRF token below protects in both cases.
    SESSION_COOKIE_SAMESITE="None" if ON_SERVER else "Lax",
    SESSION_COOKIE_SECURE=ON_SERVER,
)
app.teardown_appcontext(db.close_db)
db.init_db()


def csrf_token():
    """A random secret per browser session. Pages put it in every form and fetch() call (static/js/csrf.js)."""
    if "csrf" not in session:
        session["csrf"] = secrets.token_hex(16)
    return session["csrf"]


app.jinja_env.globals["csrf_token"] = csrf_token


@app.before_request
def check_csrf():
    """CSRF protection: a POST without the right token came from somewhere else (another website), so refuse it."""
    if request.method == "POST":
        sent = request.headers.get("X-CSRFToken") or request.form.get("csrf_token", "")
        if not sent or not secrets.compare_digest(sent, session.get("csrf", "")):
            return render_template("not_found.html", heading="This page expired",
                                   message="Please go back, refresh the page and try again."), 400


@app.errorhandler(413)
def too_big(error):
    """Upload bigger than MAX_CONTENT_LENGTH."""
    return render_template("not_found.html", heading="That file is too big",
                           message="Please choose a photo under 5 MB."), 413


def login_required(view):
    """Put @login_required above a page so only logged-in users can open it."""
    @wraps(view)
    def wrapped(*args, **kwargs):
        if "user_id" not in session:
            return redirect(url_for("login"))
        return view(*args, **kwargs)
    return wrapped


@app.template_filter("nice_date")
def nice_date(value):
    """'2026-09-02' -> '2 Sep 2026' (easier to read)."""
    try:
        d = date.fromisoformat(str(value)[:10])
        return f"{d.day} {d.strftime('%b %Y')}"
    except ValueError:
        return value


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


@app.errorhandler(404)
def not_found(error):
    """Wrong address (e.g. a typo, or a deleted pet): show confused Boop instead of Flask's plain page.
    The 404 after the template keeps the correct "not found" status code for the browser."""
    return render_template("not_found.html"), 404


# ---------- Helpers used by the app pages ----------

def user_pets():
    return db.get_db().execute("SELECT * FROM pets WHERE user_id = ? ORDER BY id", (session["user_id"],)).fetchall()


def active_pet(pets):
    """The pet the chat is about: the one picked in the pet switcher, else the first pet."""
    for p in pets:
        if p["id"] == session.get("pet_id"):
            return p
    return pets[0] if pets else None


def reminders(pets):
    """Health records due soon (red or amber) for all of the user's pets -> the bell badge."""
    out = []
    con = db.get_db()
    for p in pets:
        for r in con.execute("SELECT * FROM health WHERE pet_id = ?", (p["id"],)):
            s = content.health_status(r)
            if s["colour"] in ("red", "amber"):
                out.append({"pet": p["name"], "kind": r["kind"], **s})
    return sorted(out, key=lambda r: r["days"])


def chat_history():
    """The sidebar list, grouped into Today / Yesterday / Earlier."""
    rows = db.get_db().execute("SELECT * FROM chats WHERE user_id = ? ORDER BY id DESC",
                               (session["user_id"],)).fetchall()
    today = date.today()
    groups = {"Today": [], "Yesterday": [], "Earlier": []}
    for c in rows:
        d = date.fromisoformat(c["created_at"][:10])
        key = "Today" if d == today else "Yesterday" if (today - d).days == 1 else "Earlier"
        groups[key].append(c)
    return [(k, v) for k, v in groups.items() if v]


def app_page(template, **extra):
    """Every app screen needs the sidebar + top bar data, so it's collected in one place."""
    pets = user_pets()
    pet = active_pet(pets)
    return render_template(template, pets=pets, pet=pet, history=chat_history(), reminders=reminders(pets),
                           human_years=content.human_years(pet["kind"], pet["age_years"]) if pet else None,
                           **extra)


@app.route("/pets/switch/<int:pet_id>")
@login_required
def switch_pet(pet_id):
    if any(p["id"] == pet_id for p in user_pets()):
        session["pet_id"] = pet_id
    return redirect(request.referrer or url_for("chat"))


@app.route("/chat")
@app.route("/chat/<int:chat_id>")
@login_required
def chat(chat_id=None):
    messages, chat_row = [], None
    if chat_id is not None:
        chat_row = db.get_db().execute("SELECT * FROM chats WHERE id = ? AND user_id = ?",
                                       (chat_id, session["user_id"])).fetchone()
        if chat_row is None:
            return redirect(url_for("chat"))
        messages = [message_json(m) for m in db.get_db().execute(
            "SELECT m.*, f.value AS feedback FROM messages m LEFT JOIN feedback f ON f.message_id = m.id "
            "WHERE chat_id = ? ORDER BY m.id", (chat_id,))]
    pets = user_pets()
    pet = active_pet(pets)
    return app_page("chat.html", chat_row=chat_row, messages=messages,
                    greeting=content.greeting(session_user()["name"], pet),
                    tip=content.tip_of_the_day(pet["kind"] if pet else "other"),
                    starters=content.starters(pet))


# ---------- Chat API (the chat page calls these with fetch, they answer in JSON) ----------

@app.route("/api/ask", methods=["POST"])
@login_required
def api_ask():
    """question -> Boop's answer. Saves both messages, and starts a new chat if needed."""
    data = request.get_json()
    question = (data.get("question") or "").strip()[:500]
    if not question:
        return jsonify({"error": "Please type a question."}), 400
    skip = int(data.get("skip") or 0)                 # "show another source" asks again, skipping the best results
    con = db.get_db()
    pets = user_pets()
    pet = active_pet(pets)

    chat_id = data.get("chat_id")
    if chat_id and not con.execute("SELECT 1 FROM chats WHERE id = ? AND user_id = ?", (chat_id, session["user_id"])).fetchone():
        chat_id = None
    if not chat_id:                                    # first question -> new chat, titled with the question
        title = question if len(question) <= 40 else question[:38].rstrip() + "…"
        chat_id = con.execute("INSERT INTO chats (user_id, pet_id, title) VALUES (?, ?, ?)",
                              (session["user_id"], pet["id"] if pet else None, title)).lastrowid
    # Conversation memory: the user's last questions in this chat (newest first). For "show another source" (skip)
    # the newest one IS this question, so the one before it is the previous question.
    earlier = [r["text"] for r in con.execute(
        "SELECT text FROM messages WHERE chat_id = ? AND role = 'user' ORDER BY id DESC LIMIT 2", (chat_id,))]
    previous = (earlier[1] if len(earlier) > 1 else None) if skip else (earlier[0] if earlier else None)
    if not skip:
        con.execute("INSERT INTO messages (chat_id, role, text) VALUES (?, 'user', ?)", (chat_id, question))
    con.commit()

    # The answer is sent as a STREAM: one line of JSON per step ("Checked the safety list", "Asking my GPT"...)
    # as soon as it happens, then one last line with the answer. That's how the chat shows "Boop is thinking" live.
    # boop.answer runs in a helper thread and drops each step into a queue; this function passes them on.
    updates = queue.Queue()

    def work():
        try:
            updates.put(("result", boop.answer(question, pet, skip=skip, previous=previous,
                                               step=lambda label, detail: updates.put(("step", label, detail)))))
        except Exception as err:                       # never leave the browser waiting forever
            updates.put(("error", str(err)))

    def stream():
        threading.Thread(target=work, daemon=True).start()
        while True:
            item = updates.get()
            if item[0] == "step":
                yield json.dumps({"step": item[1], "detail": item[2]}) + "\n"
                continue
            if item[0] == "error":
                yield json.dumps({"error": "Sorry, something went wrong while answering. Please try again."}) + "\n"
                return
            r = item[1]
            # Flask closes the request's database connection when the stream starts, so open a fresh one here
            db.close_db()
            con = db.get_db()
            msg_id = con.execute(
                "INSERT INTO messages (chat_id, role, text, sources, mood, safety, note) VALUES (?, 'boop', ?, ?, ?, ?, ?)",
                (chat_id, r["text"], json.dumps({"list": r["sources"], "used": r["used"], "also": r.get("also"), "emergency": r["emergency"],
                                                 "followups": r["followups"], "question": question, "skip": skip,
                                                 "steps": r.get("steps", []), "seconds": r["seconds"]}),
                 r["mood"], json.dumps(r["safety"]) if r["safety"] else None, r["note"])).lastrowid
            con.commit()
            yield json.dumps({"chat_id": chat_id, "message": message_json(
                con.execute("SELECT * FROM messages WHERE id = ?", (msg_id,)).fetchone())}) + "\n"
            db.close_db()
            return

    return Response(stream_with_context(stream()), mimetype="application/x-ndjson")


@app.route("/api/chats/<int:chat_id>/delete", methods=["POST"])
@login_required
def api_delete_chat(chat_id):
    """✕ next to a chat in the sidebar. Its messages go too (ON DELETE CASCADE)."""
    con = db.get_db()
    con.execute("DELETE FROM chats WHERE id = ? AND user_id = ?", (chat_id, session["user_id"]))
    con.commit()
    return jsonify({"ok": True})


def own_message(message_id):
    """A Boop message, but only if it belongs to the logged-in user."""
    return db.get_db().execute(
        "SELECT m.* FROM messages m JOIN chats c ON c.id = m.chat_id WHERE m.id = ? AND c.user_id = ?",
        (message_id, session["user_id"])).fetchone()


@app.route("/api/feedback", methods=["POST"])
@login_required
def api_feedback():
    data = request.get_json()
    if not own_message(data["message_id"]):
        return jsonify({"error": "not found"}), 404
    con = db.get_db()
    if data["value"] in (1, -1):
        con.execute("INSERT OR REPLACE INTO feedback (message_id, value) VALUES (?, ?)", (data["message_id"], data["value"]))
    else:
        con.execute("DELETE FROM feedback WHERE message_id = ?", (data["message_id"],))
    con.commit()
    return jsonify({"ok": True})


@app.route("/api/notes", methods=["POST"])
@login_required
def api_save_note():
    """📌 Save to Brian's notes: copies Boop's answer into the pet's notes."""
    m = own_message(request.get_json()["message_id"])
    pet = active_pet(user_pets())
    if not m or not pet:
        return jsonify({"error": "Add a pet first to save notes."}), 400
    con = db.get_db()
    con.execute("INSERT INTO notes (pet_id, text) VALUES (?, ?)", (pet["id"], m["text"]))
    con.commit()
    return jsonify({"ok": True, "pet": pet["name"]})


# ---------- My pets: profile, health timeline, notes, vet report ----------

UPLOADS = os.path.join(HERE, "static", "uploads")


def own_pet(pet_id):
    """A pet, but only if it belongs to the logged-in user (so nobody can edit someone else's pet)."""
    return db.get_db().execute("SELECT * FROM pets WHERE id = ? AND user_id = ?", (pet_id, session["user_id"])).fetchone()


def pet_details(pet):
    """Everything the My pets page and the vet report show for one pet."""
    con = db.get_db()
    health = []
    for r in con.execute("SELECT * FROM health WHERE pet_id = ? ORDER BY last_date DESC", (pet["id"],)):
        health.append({**dict(r), **content.health_status(r)})
    health.sort(key=lambda h: h["days"] if h["days"] is not None else 10**6)   # soonest due first
    notes = con.execute("SELECT * FROM notes WHERE pet_id = ? ORDER BY id DESC", (pet["id"],)).fetchall()
    return {"health": health, "notes": notes, "human": content.human_years(pet["kind"], pet["age_years"])}


@app.route("/pets")
@login_required
def my_pets():
    pets = user_pets()
    shown = next((p for p in pets if str(p["id"]) == request.args.get("pet")), None) or active_pet(pets)
    return app_page("pets.html", active="pets", shown=shown, avatars=AVATARS, health_types=HEALTH_TYPES,
                    today=date.today().isoformat(), **(pet_details(shown) if shown else {}))


@app.route("/pets/<int:pet_id>/edit", methods=["POST"])
@login_required
def edit_pet(pet_id):
    pet = own_pet(pet_id)
    f = request.form
    if pet and f.get("name", "").strip():
        try:
            age = float(f["age"]) if f.get("age", "").strip() else None
        except ValueError:
            age = pet["age_years"]
        con = db.get_db()
        con.execute("UPDATE pets SET name = ?, kind = ?, age_years = ?, avatar = ?, notes = ? WHERE id = ?",
                    (f["name"].strip(), f.get("kind", pet["kind"]), age, f.get("avatar", pet["avatar"]),
                     f.get("notes", "").strip()[:300], pet_id))
        con.commit()
    return redirect(url_for("my_pets", pet=pet_id))


@app.route("/pets/<int:pet_id>/photo", methods=["POST"])
@login_required
def pet_photo(pet_id):
    """Saves an uploaded photo with a random name (never the user's file name) in static/uploads."""
    pet = own_pet(pet_id)
    file = request.files.get("photo")
    ext = os.path.splitext(file.filename)[1].lower() if file else ""
    if pet and file and ext in (".jpg", ".jpeg", ".png", ".webp", ".gif"):
        os.makedirs(UPLOADS, exist_ok=True)
        name = secrets.token_hex(8) + ext
        file.save(os.path.join(UPLOADS, name))
        con = db.get_db()
        con.execute("UPDATE pets SET photo = ? WHERE id = ?", (name, pet_id))
        con.commit()
    return redirect(url_for("my_pets", pet=pet_id))


@app.route("/pets/<int:pet_id>/delete", methods=["POST"])
@login_required
def delete_pet(pet_id):
    if own_pet(pet_id):
        con = db.get_db()
        con.execute("DELETE FROM pets WHERE id = ?", (pet_id,))
        con.commit()
        session.pop("pet_id", None)
    return redirect(url_for("my_pets"))


@app.route("/pets/<int:pet_id>/health", methods=["POST"])
@login_required
def add_health(pet_id):
    """+ Add record: one of the fixed types (with its usual repeat time) or Other (own name, no repeat)."""
    f = request.form
    if own_pet(pet_id) and f.get("last_date"):
        kind = f.get("kind", "Other")
        if kind not in HEALTH_TYPES:
            kind = "Other"
        name = (f.get("other_name", "").strip()[:40] or "Other") if kind == "Other" else kind
        con = db.get_db()
        con.execute("INSERT INTO health (pet_id, kind, last_date, repeat_months) VALUES (?, ?, ?, ?)",
                    (pet_id, name, f["last_date"], HEALTH_TYPES[kind]))
        con.commit()
    return redirect(url_for("my_pets", pet=pet_id))


@app.route("/health/<int:record_id>/delete", methods=["POST"])
@login_required
def delete_health(record_id):
    con = db.get_db()
    row = con.execute("SELECT h.pet_id FROM health h JOIN pets p ON p.id = h.pet_id WHERE h.id = ? AND p.user_id = ?",
                      (record_id, session["user_id"])).fetchone()
    if row:
        con.execute("DELETE FROM health WHERE id = ?", (record_id,))
        con.commit()
    return redirect(url_for("my_pets", pet=row["pet_id"] if row else None))


@app.route("/notes/<int:note_id>/delete", methods=["POST"])
@login_required
def delete_note(note_id):
    con = db.get_db()
    row = con.execute("SELECT n.pet_id FROM notes n JOIN pets p ON p.id = n.pet_id WHERE n.id = ? AND p.user_id = ?",
                      (note_id, session["user_id"])).fetchone()
    if row:
        con.execute("DELETE FROM notes WHERE id = ?", (note_id,))
        con.commit()
    return redirect(url_for("my_pets", pet=row["pet_id"] if row else None))


@app.route("/pets/<int:pet_id>/report")
@login_required
def vet_report(pet_id):
    """A clean one-page summary for the vet. The browser's Print -> Save as PDF makes the PDF."""
    pet = own_pet(pet_id)
    if not pet:
        return redirect(url_for("my_pets"))
    return render_template("report.html", shown=pet, owner=session_user(), today=date.today(), **pet_details(pet))


# Pages that are built next (placeholders for now)


@app.route("/vets")
@login_required
def find_vet():
    """The map page. The clinic search happens in the browser (vets.js), straight from OpenStreetMap."""
    return app_page("vets.html", active="vet")


# ---------- Developer page: Inspect, Compare, Stats ----------

@app.route("/developer")
@login_required
def developer():
    con = db.get_db()
    one = lambda sql: con.execute(sql).fetchone()[0]          # noqa: E731  (run a COUNT query)
    up, down = one("SELECT COUNT(*) FROM feedback WHERE value = 1"), one("SELECT COUNT(*) FROM feedback WHERE value = -1")
    stats = {
        "chats": one("SELECT COUNT(*) FROM chats"),
        "questions": one("SELECT COUNT(*) FROM messages WHERE role = 'user'"),
        "up": up, "down": down, "satisfied": round(100 * up / (up + down)) if up + down else None,
        "dont_know": one("SELECT COUNT(*) FROM messages WHERE role = 'boop' AND mood = 'confused'"),
        "safety": one("SELECT COUNT(*) FROM messages WHERE role = 'boop' AND safety IS NOT NULL"),
        "emergency": one("SELECT COUNT(*) FROM messages WHERE role = 'boop' AND sources LIKE '%\"emergency\": true%'"),
        "model_answers": one("SELECT COUNT(*) FROM messages WHERE role = 'boop' AND note = 'model answer'"),
        "safety_net": one("SELECT COUNT(*) FROM messages WHERE role = 'boop' AND note LIKE 'safety%'"),
    }
    return app_page("developer.html", active="dev", stats=stats, compare_models=compare.MODELS)


@app.route("/api/inspect", methods=["POST"])
@login_required
def api_inspect():
    """Runs one question through every step and returns all the details (nothing is saved)."""
    question = (request.get_json().get("question") or "").strip()[:500]
    if not question:
        return jsonify({"error": "Please type a question."}), 400
    r = boop.answer(question, active_pet(user_pets()))
    r["tok_per_s"] = round(r["new_tokens"] / r["seconds"], 1) if r.get("new_tokens") and r["seconds"] else None
    return jsonify(r)


@app.route("/api/compare/<name>", methods=["POST"])
@login_required
def api_compare(name):
    """One model at a time (each is ~400 MB): load it, answer, unload. The page asks for the 3 models in turn."""
    question = (request.get_json().get("question") or "").strip()[:500]
    if name == "rag":
        r = boop.answer(question, None)
        return jsonify({"answer": r["text"], "note": r["note"], "seconds": r["seconds"]})
    with boop.lock:                                    # don't share the GPU with a chat question
        return jsonify(compare.ask(name, question))


# ---------- Settings: account, password, preferences, delete account ----------

@app.route("/settings")
@login_required
def settings():
    return app_page("settings.html", active="settings", msg=request.args.get("msg"), err=request.args.get("err"))


@app.route("/settings/account", methods=["POST"])
@login_required
def settings_account():
    name, email = request.form["name"].strip(), request.form["email"].strip().lower()
    con = db.get_db()
    if not name or "@" not in email:
        return redirect(url_for("settings", err="Please enter your name and a valid email."))
    if con.execute("SELECT 1 FROM users WHERE email = ? AND id != ?", (email, session["user_id"])).fetchone():
        return redirect(url_for("settings", err="Another account already uses that email."))
    con.execute("UPDATE users SET name = ?, email = ? WHERE id = ?", (name, email, session["user_id"]))
    con.commit()
    return redirect(url_for("settings", msg="Saved."))


@app.route("/settings/password", methods=["POST"])
@login_required
def settings_password():
    user = session_user()
    if not check_password_hash(user["password_hash"], request.form["current"]):
        return redirect(url_for("settings", err="Your current password is not right."))
    if len(request.form["new"]) < 8:
        return redirect(url_for("settings", err="The new password needs at least 8 characters."))
    con = db.get_db()
    con.execute("UPDATE users SET password_hash = ? WHERE id = ?", (generate_password_hash(request.form["new"]), user["id"]))
    con.commit()
    return redirect(url_for("settings", msg="Password changed."))


@app.route("/api/prefs", methods=["POST"])
@login_required
def api_prefs():
    """The two switches: read answers aloud, animations (saved per user)."""
    data = request.get_json()
    con = db.get_db()
    for key in ("read_aloud", "animations"):
        if key in data:
            con.execute(f"UPDATE users SET {key} = ? WHERE id = ?", (1 if data[key] else 0, session["user_id"]))
    con.commit()
    return jsonify({"ok": True})


@app.route("/settings/delete", methods=["POST"])
@login_required
def settings_delete():
    """Deletes the account and (through ON DELETE CASCADE) all its pets, chats and notes."""
    con = db.get_db()
    con.execute("DELETE FROM users WHERE id = ?", (session["user_id"],))
    con.commit()
    session.clear()
    return redirect(url_for("welcome"))


def session_user():
    return db.get_db().execute("SELECT * FROM users WHERE id = ?", (session["user_id"],)).fetchone()


def message_json(m):
    """A message row from the database -> a plain dict the browser can use."""
    keys = m.keys()
    extra = json.loads(m["sources"]) if m["sources"] else {}
    return {"id": m["id"], "role": m["role"], "text": m["text"], "mood": m["mood"], "note": m["note"],
            "sources": extra.get("list", []), "used": extra.get("used"), "also": extra.get("also"), "emergency": extra.get("emergency", False),
            "followups": extra.get("followups", []), "question": extra.get("question"), "skip": extra.get("skip", 0),
            "steps": extra.get("steps", []), "seconds": extra.get("seconds"),
            "safety": json.loads(m["safety"]) if m["safety"] else None,
            "feedback": m["feedback"] if "feedback" in keys else None}


def warm_up():
    """Build the search index and load the models in the background, so the first question doesn't wait."""
    with boop.lock:
        boop.load()


if os.environ.get("BOOP_PRELOAD") == "1":            # on the server (gunicorn starts the app without __main__)
    threading.Thread(target=warm_up, daemon=True).start()


if __name__ == "__main__":
    # Warm up: build the search index and load the model in the background,
    # so the first question doesn't have to wait. (WERKZEUG_RUN_MAIN = the real server, not the file watcher.)
    if os.environ.get("WERKZEUG_RUN_MAIN") == "true":
        import threading
        threading.Thread(target=lambda: boop.lock.acquire() and (boop.load(), boop.lock.release()), daemon=True).start()
    # use_reloader: the server restarts by itself when a .py file is saved (handy while building)
    app.run(debug=False, use_reloader=True, port=5000, threaded=True)
