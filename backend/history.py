import json
import sqlite3
from pathlib import Path


def open_history():
    path = Path(__file__).resolve().with_name("chat.sqlite3")
    db = sqlite3.connect(path)
    db.execute(
        "CREATE TABLE IF NOT EXISTS messages (id INTEGER PRIMARY KEY, payload TEXT NOT NULL)"
    )
    return db


def load_messages(db):
    rows = db.execute("SELECT payload FROM messages ORDER BY id")
    return [json.loads(payload) for (payload,) in rows]


def save_turn(db, messages):
    with db:
        db.executemany(
            "INSERT INTO messages (payload) VALUES (?)",
            ((json.dumps(message),) for message in messages),
        )
