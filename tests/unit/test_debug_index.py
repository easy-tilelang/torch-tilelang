"""Search the public command-line index by kernel, graph, or source node."""

import json

import pytest

from torch_tilelang.lookup import main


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
