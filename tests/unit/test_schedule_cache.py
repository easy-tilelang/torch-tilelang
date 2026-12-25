"""Tuning hints are bounded, optional and never contain loaded programs."""

from concurrent.futures import ThreadPoolExecutor
import sqlite3

import pytest
from torch_tilelang import autotune


@pytest.fixture
def store(tmp_path, monkeypatch):
    file = tmp_path / "hint" / "choices.sqlite3"
    monkeypatch.setenv("TORCH_TILELANG_AUTOTUNE_CACHE", str(file))
    autotune._recent.clear()
    return file


def test_roundtrip_eviction_and_replacement(store, monkeypatch):
    monkeypatch.setattr(autotune, "_LIMIT", 2)
    for key, choice in (("a", 0), ("b", 1), ("a", 2), ("c", 3)):
        autotune.hint(key, choice)
    assert len(autotune._recent) == 2
    autotune._recent.clear()
    assert autotune.hint("a") == 2
    assert autotune.hint("b") is None
    assert autotune.hint("c") == 3


def test_multiple_compilers_use_same_database(store):
    with ThreadPoolExecutor(4) as workers:
        assert list(workers.map(autotune.hint, map(str, range(16)), range(16))) == list(range(16))
    autotune._recent.clear()
    assert all(autotune.hint(str(i)) == i for i in range(16))


def test_cache_disabled(store, monkeypatch):
    monkeypatch.setenv("TORCH_TILELANG_AUTOTUNE_CACHE", "")
    autotune.hint("a", 1)
    assert autotune.hint("a") is None and not store.exists()


def test_corrupt_and_untyped_hints_do_not_affect_execution(store):
    autotune.hint("k", 0)
    with sqlite3.connect(store) as db:
        db.execute("INSERT INTO choices VALUES (?,?)", ("a", "garbage"))
    assert autotune.hint("a") is None
    store.write_text("invalid")
    assert autotune.hint("b") is None
