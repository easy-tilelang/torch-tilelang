"""Cross-process storage for measured schedule parameters, never executable objects."""

from contextlib import closing, contextmanager
import json
import logging
import os
from pathlib import Path
import sqlite3
import time

logger = logging.getLogger(__name__)
_LIMIT = 128


def cache_path():
    override = os.environ.get("TORCH_TILELANG_AUTOTUNE_CACHE")
    if override is not None:
        return Path(override).expanduser() if override else None
    root = os.environ.get("XDG_CACHE_HOME") or "~/.cache"
    return Path(root).expanduser() / "torch_tilelang" / "autotune.sqlite3"


@contextmanager
def _database(path):
    path.parent.mkdir(mode=0o700, exist_ok=True, parents=True)
    with closing(sqlite3.connect(path, timeout=0.2)) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS schedule_params (
            key TEXT PRIMARY KEY, params TEXT NOT NULL, updated INTEGER
        )""")
        yield db


def lookup(path, key):
    try:
        with _database(path) as db:
            row = db.execute("SELECT params FROM schedule_params WHERE key=?", (key,)).fetchone()
        values = json.loads(row[0]) if row else None
        return tuple(values) if isinstance(values, list) else None
    except (OSError, sqlite3.Error, ValueError, TypeError):
        logger.debug("Schedule cache unavailable", exc_info=True)
        return None


def store(path, key, values):
    try:
        with _database(path) as db:
            db.execute("INSERT OR REPLACE INTO schedule_params VALUES (?, ?, ?)", (key, json.dumps(values), time.time_ns()))
            db.execute("DELETE FROM schedule_params WHERE key IN (SELECT key FROM schedule_params ORDER BY updated DESC LIMIT -1 OFFSET ?)",
                       (_LIMIT,))
    except (OSError, sqlite3.Error):
        logger.debug("Cannot persist schedule", exc_info=True)


def discard(path, key, values):
    try:
        with _database(path) as db:
            db.execute("DELETE FROM schedule_params WHERE key=? AND params=?", (key, json.dumps(values)))
    except (OSError, sqlite3.Error):
        logger.debug("Cannot invalidate schedule", exc_info=True)
