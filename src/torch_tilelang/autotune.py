"""Bounded hints for grouped reductions. A hint must win again on live data."""

from __future__ import annotations

from collections import OrderedDict
from contextlib import closing
from hashlib import sha256
import os
from pathlib import Path
import sqlite3
from threading import Lock

from .device import signature

_LIMIT = 128
_lock = Lock()
_recent = OrderedDict()


def key(groups, context, cores):
    data = context.module.name, str(context.target), cores, tuple(map(signature, groups))
    return sha256(repr(data).encode()).hexdigest()


def _access(identity, winner=None):
    path = os.environ.get("TORCH_TILELANG_AUTOTUNE_CACHE", str(Path.home() / ".cache/torch_tilelang/choices.sqlite3"))
    if not path:
        return None
    address = (path, identity)
    if winner is None and address in _recent:
        _recent.move_to_end(address)
        return _recent[address]
    try:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(path, timeout=0.1)) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS choices (key TEXT UNIQUE, candidate INTEGER)")
            if winner is None:
                row = db.execute("SELECT candidate FROM choices WHERE key=?", (identity,)).fetchone()
                if not row or type(row[0]) is not int:
                    return None
                winner = row[0]
            else:
                db.execute("INSERT OR REPLACE INTO choices VALUES (?,?)", (identity, winner))
                db.execute(
                    "DELETE FROM choices WHERE rowid IN (SELECT rowid FROM choices ORDER BY rowid DESC LIMIT -1 OFFSET ?)", (_LIMIT,)
                )
    except (sqlite3.Error, OSError):
        return None
    _recent[address] = winner
    if len(_recent) > _LIMIT:
        _recent.popitem(last=False)
    return winner


def hint(identity, winner=None):
    with _lock:
        return _access(identity, winner)
