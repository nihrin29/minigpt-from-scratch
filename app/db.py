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
import sqlite3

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
    con = sqlite3.connect(DB_PATH)
    con.executescript(SCHEMA)
    con.close()
