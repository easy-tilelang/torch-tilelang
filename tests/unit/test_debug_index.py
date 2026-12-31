"""Search the public command-line index by kernel, graph, or source node."""

import json

import pytest

from torch_tilelang.lookup import main
from torch_tilelang.debug.render import atomic_write, index


def test_owned_index_updates_atomically(tmp_path):
    index(tmp_path, [], "first")
    page = tmp_path / "graphs.html"
    with page.open() as old:
        index(tmp_path, [], "second")
        assert "first" in old.read()
    assert "second" in page.read_text()


def test_existing_link_to_another_index_is_preserved(tmp_path):
    other = tmp_path / "other"
    other.mkdir()
    index(other, [], "existing")
    page = tmp_path / "graphs.html"
    page.symlink_to(other / "graphs.html")
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        index(tmp_path, [], "new")
    assert page.is_symlink() and "existing" in page.read_text()


def test_atomic_write_removes_temporary_on_failure(tmp_path):
    target = tmp_path / "summary.json"
    target.mkdir()
    with pytest.raises(IsADirectoryError):
        atomic_write(target, "new")
    assert list(tmp_path.iterdir()) == [target]


@pytest.mark.parametrize("term", ["AbcD", "relu", "0258", "partition_0", ""])
def test_index_search(tmp_path, capsys, term):
    folder = tmp_path / "graph-abcd"
    folder.mkdir()
    summary = dict(directory=folder.name, rows=[dict(kernel="activate_0258_kernel", fx=["relu"], partition="partition_0", tir="op.tir")])
    (folder / "summary.json").write_text(json.dumps(summary))
    run = tmp_path / "run-a"
    run.mkdir()
    (run / "run.json").write_text(json.dumps(dict(graphs=[summary])))
    for root in (tmp_path, run):
        assert main([term, "--root", str(root)]) == 0
        text = capsys.readouterr().out
        assert str(folder / "op.tir") in text and "activate_0258_kernel" in text
        assert main(["missing", "--root", str(root)]) == 0
        assert not capsys.readouterr().out
