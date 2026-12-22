"""Model runs share the offline FX index and the command-line search."""

import json

import pytest

from torch_tilelang.debug import index
from torch_tilelang.lookup import main


def _graph(root, name, *, native=False):
    directory = root / f"graph-{name}"
    directory.mkdir()
    launch = dict(position=1, kernel=dict(name="add_kernel"), fx=["add"], tir="part-0/add.tir")
    part = dict(versions=[dict(directory="part-0", launches=[launch])])
    data = dict(model="FX", graph_hash="cafebabe", graph_digest="cafebabe" * 8, created_at="2026-01-01",
                nodes=[dict(name="add", module="layer")], partitions={} if native else {"part": part})
    return directory, data


def test_publish_run_keeps_duplicate_graphs_and_existing_search(tmp_path, capsys):
    old, data = _graph(tmp_path, "old")
    index.refresh(old, data)
    global_index = tmp_path / "graphs.html"
    before = global_index.read_text()
    run = tmp_path / "run-a b"
    run.mkdir()
    for name in ("first", "second", "native"):
        index.write_summary(*_graph(run, name, native=name == "native"))
    assert not (run / "graphs.html").exists() and global_index.read_text() == before

    metrics = {"设备": "NPU & CPU", "阶段 <1>": "1.200×"}
    page = index.publish_run(run, "A < B", metrics)
    report = json.loads((run / "run.json").read_text())
    assert report["title"] == "A < B" and report["metrics"] == metrics
    assert (report["graph_count"], report["partition_count"], report["native_graph_count"]) == (3, 2, 1)
    assert {g["directory"] for g in report["graphs"]} == {"graph-first", "graph-second", "graph-native"}
    assert all("rows" not in g for g in report["graphs"])
    html = page.read_text()
    assert "A &lt; B" in html and "NPU &amp; CPU" in html and "阶段 &lt;1&gt;" in html and "1.200×" in html
    assert "3 张 FX 图" in html and "份报告" not in html
    assert 'href="graph-first/index.html#part-0-1"' in html and "graph-old" not in html
    assert 'href="graph-native/original.fx.py"' in html

    html = global_index.read_text()
    assert html.count('href="run-a%20b/graphs.html"') == 1 and 'href="graph-old/index.html"' in html
    assert html.count('<details class="run">') == 1 and "<summary><b>A &lt; B</b>" in html
    assert 'href="run-a%20b/graph-second/part-0/add.tir"' in html
    assert main(["add_kernel", "--root", str(tmp_path)]) == 0
    output = capsys.readouterr().out
    assert str(run / "graph-second/part-0/add.tir") in output and str(old / "part-0/add.tir") in output
    assert main(["cafebabe", "--root", str(run)]) == 0
    assert capsys.readouterr().out.count("Graph Hash=") == 3
    assert main(["A < B", "--root", str(tmp_path)]) == 0
    assert capsys.readouterr().out.count("Graph Hash=") == 3


def test_global_index_links_only_published_runs(tmp_path):
    for name in ("run-first", "run-pending", "run-last"):
        run = tmp_path / name
        run.mkdir()
        index.write_summary(*_graph(run, "one"))
        if name != "run-pending":
            index.publish_run(run, "Shared title", {})
    html = (tmp_path / "graphs.html").read_text()
    assert html.count('<details class="run">') == 2
    assert "run-pending" not in html
    assert 'href="run-first/graphs.html"' in html and 'href="run-last/graphs.html"' in html


def test_failed_atomic_replace_removes_temporary_file(tmp_path):
    directory, data = _graph(tmp_path, "single")
    target = directory / "summary.json"
    target.mkdir()
    with pytest.raises(IsADirectoryError):
        index.write_summary(directory, data)
    assert list(directory.iterdir()) == [target]


@pytest.mark.parametrize("global_page", [False, True])
def test_publish_run_protects_unrelated_html(tmp_path, global_page):
    run = tmp_path / "run-test"
    run.mkdir()
    index.write_summary(*_graph(run, "single"))
    page = (tmp_path if global_page else run) / "graphs.html"
    page.write_text("User report")
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        index.publish_run(run, "Example", {})
    assert page.read_text() == "User report"
