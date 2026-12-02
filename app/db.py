"""
The database: one SQLite file (app/boop.db) that remembers users, pets, chats and notes.

SQLite is built into Python, so there is nothing to install. Each table is like a sheet in Excel:
  users    - who has an account (password is stored HASHED, never as plain text)
  pets     - each user's pets (name, type, age, avatar)
  health   - each pet's health records (vaccination, deworming...) -> used for the timeline + reminders
  chats    - one row per conversation
  messages - every question and answer inside a chat
  notes    - messages pinned with "Save to Brian's notes"
  feedback - thumbs up / down on an answer
"""

import os
import shutil
import sqlite3
import threading
import time

from flask import g

DB_PATH = os.path.join(os.path.dirname(__file__), "boop.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    name          TEXT NOT NULL,
    email         TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    read_aloud    INTEGER NOT NULL DEFAULT 0,
    animations    INTEGER NOT NULL DEFAULT 1,
    created_at    TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
);
CREATE TABLE IF NOT EXISTS pets (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id    INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    name       TEXT NOT NULL,
    kind       TEXT NOT NULL,              -- cat / dog / rabbit / other
    age_years  REAL,
    avatar     TEXT NOT NULL DEFAULT 'tuxedo',
    notes      TEXT NOT NULL DEFAULT '',
    photo      TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
);
CREATE TABLE IF NOT EXISTS health (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    pet_id        INTEGER NOT NULL REFERENCES pets(id) ON DELETE CASCADE,
    kind          TEXT NOT NULL,           -- Vaccination / Deworming / Flea treatment / Vet visit / Other
    last_date     TEXT NOT NULL,           -- YYYY-MM-DD
    repeat_months INTEGER                  -- NULL = does not repeat
);
CREATE TABLE IF NOT EXISTS chats (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id    INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    pet_id     INTEGER REFERENCES pets(id) ON DELETE SET NULL,
    title      TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
);
CREATE TABLE IF NOT EXISTS messages (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    chat_id    INTEGER NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
    role       TEXT NOT NULL,              -- 'user' or 'boop'
    text       TEXT NOT NULL,
    sources    TEXT,                       -- JSON list of the sentences found by the search
    mood       TEXT,                       -- happy / winky / sleepy / confused / worried
    safety     TEXT,                       -- JSON safety-check result (or NULL)
    note       TEXT,                       -- how the answer was made (model answer / safety net / not found)
    created_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
);
CREATE TABLE IF NOT EXISTS notes (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    pet_id     INTEGER NOT NULL REFERENCES pets(id) ON DELETE CASCADE,
    text       TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
);
CREATE TABLE IF NOT EXISTS feedback (
    message_id INTEGER PRIMARY KEY REFERENCES messages(id) ON DELETE CASCADE,
    value      INTEGER NOT NULL            -- 1 = thumbs up, -1 = thumbs down
);
"""


def get_db():
    """One database connection per web request (Flask keeps it in 'g')."""
    if "db" not in g:
        g.db = sqlite3.connect(DB_PATH)
        g.db.row_factory = sqlite3.Row          # rows behave like dicts: row["name"]
        g.db.execute("PRAGMA foreign_keys = ON")  # deleting a user also deletes their pets, chats...
    return g.db


def close_db(_error=None):
    db = g.pop("db", None)
    if db is not None:
        db.close()


def init_db():
    """Create the tables if they don't exist yet (safe to run every time the server starts)."""
    restore_backup()
    con = sqlite3.connect(DB_PATH)
    con.executescript(SCHEMA)
    con.close()
    start_backups()


# ---------- Backup to Hugging Face (only on the server) ----------
# A free Hugging Face Space has a temporary disk: every restart wipes boop.db (all accounts and chats).
# So the server keeps a copy in a PRIVATE Hugging Face dataset (DB_BACKUP_REPO, e.g. "myname/boop-data"):
#   - at start: download the last copy (restore_backup)
#   - every 2 minutes: if the database changed, upload a fresh copy (start_backups)
# On my laptop DB_BACKUP_REPO is not set, so none of this runs.
BACKUP_REPO = os.environ.get("DB_BACKUP_REPO")
BACKUP_EVERY = 120   # seconds


def restore_backup():
    if not BACKUP_REPO or os.path.exists(DB_PATH):
        return
    try:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(BACKUP_REPO, "boop.db", repo_type="dataset", token=os.environ.get("HF_TOKEN"))
        shutil.copy(path, DB_PATH)
        print("database restored from the backup", flush=True)
    except Exception as err:            # first start: there is no backup yet
        print("no database backup yet:", err, flush=True)


def start_backups():
    if not BACKUP_REPO:
        return

    def loop():
        from huggingface_hub import HfApi
        api = HfApi(token=os.environ.get("HF_TOKEN"))
        api.create_repo(BACKUP_REPO, repo_type="dataset", private=True, exist_ok=True)
        last = None
        while True:
            time.sleep(BACKUP_EVERY)
            try:
                changed = os.path.getmtime(DB_PATH)
                if changed == last:
                    continue
                # copy with SQLite's own backup function, so the copy is never half-written
                copy = DB_PATH + ".copy"
                src, dst = sqlite3.connect(DB_PATH), sqlite3.connect(copy)
                src.backup(dst)
                src.close()
                dst.close()
                api.upload_file(path_or_fileobj=copy, path_in_repo="boop.db", repo_id=BACKUP_REPO,
                                repo_type="dataset", commit_message="database backup")
                last = changed
            except Exception as err:     # never crash the app because of a backup problem
                print("backup failed:", err, flush=True)

    threading.Thread(target=loop, daemon=True).start()
