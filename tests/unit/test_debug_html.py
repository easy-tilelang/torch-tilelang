"""User-provided graph names, source code and metrics are untrusted text."""

import pytest

from torch_tilelang.debug.render import detail, index


@pytest.mark.parametrize("payload", ["<script>bad()</script>", "</pre><script>bad()</script>", "<img onerror=bad>"])
def test_escaped_text_and_no_invented_speedup(tmp_path, payload):
    raw = dict(status=[], native_nodes=[dict(name=payload, reason=payload)], run={"timings": None}, fx=payload, graph_hash="abc")
    html = detail(raw)
    assert payload not in html and "&lt;" in html and "×" not in html
    index(tmp_path, [], payload, {"user": payload})
    assert payload not in (tmp_path / "graphs.html").read_text()


def test_latency_uses_median_of_invocations():
    raw = dict(
        status=[], native_nodes=[], run={"timings": dict(samples=[[0.005, 0.009, 0.065], [0.003, 0.004, 0.001]])}, fx="", graph_hash="abc"
    )
    text = detail(raw)
    assert "9.000 µs" in text and "3.000 µs" in text and "3.000×" in text
