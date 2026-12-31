"""Render local, self-contained diagnostic reports from graph snapshots."""

import json
from collections import Counter
from functools import cache
from html import escape
from pathlib import Path
from statistics import median
from tempfile import NamedTemporaryFile

_LABEL = {"compiled": "编译", "fused": "融合", "native": "原生", "fallback": "回退", "view": "视图", "unknown": "未知"}
_INDEX_HEADER = "<!doctype html><!-- torch-tilelang graph index -->"


def atomic_write(path, content):
    """Publish a complete file in one rename, even when several processes share a directory."""
    tmp = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    source = Path(tmp.name)
    try:
        with tmp:
            tmp.write(content)
        source.replace(path)
    finally:
        source.unlink(missing_ok=True)


@cache
def _asset(suffix):
    return Path(__file__).with_suffix(suffix).read_text(encoding="utf-8")


def _page(title, actions, body, *, home=None):
    header = _INDEX_HEADER if home is None else "<!doctype html>"
    home = f'<a href="{escape(home)}">计算图总览</a>' if home else "计算图总览"
    return f"""{header}
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(title)} · TileLang</title><style>{_asset(".css")}</style></head>
<body><header><nav><strong><svg viewBox="0 0 32 32" aria-hidden="true">
<path fill="#5eead4" d="M1 9 16 1 31 9 16 17Z"/>
<path fill="#2dd4bf" d="m1 13 15 8 15-8v4l-15 8-15-8Z"/>
<path fill="#14b8a6" d="m1 21 15 8 15-8v3l-15 8-15-8Z"/></svg>TileLang</strong>
<span class="crumb">{home}</span><div class="actions">{actions}</div></nav></header>
<main>{body}</main><script>{_asset(".js")}</script></body></html>"""


def _op(target):
    return target.rsplit(".", 1)[-1] if not target.startswith("torch.ops.") else target


def _operators(p):
    counts = Counter(map(_op, p["targets"]))
    return " + ".join(f"{k} × {n}" if n > 1 else k for k, n in counts.items()) or p["name"]


def _notice(reason):
    return f'<p class="notice">{escape(reason)}</p>' if reason else ""


def _time_bar(p, peak):
    ms = p.get("ms")
    if ms is None:
        return '<span class="muted" title="未单独采集">—</span>'
    width = 100 * ms / peak if peak else 0
    return f'<span class="meter {p["kind"]}"><i style="width:{width:.2f}%"></i></span><b>{ms * 1000:.2f} µs</b>'


def _metrics(metrics):
    rows = []
    for key, value in metrics.items():
        if isinstance(value, float):
            value = f"{value:.6g}"
        elif not isinstance(value, str):
            value = json.dumps(value, ensure_ascii=False, default=str)
        rows.append(f"<dt>{escape(str(key))}</dt><dd>{escape(value)}</dd>")
    return '<section class="panel"><h2>运行指标</h2><dl class="metrics">' + "".join(rows) + "</dl></section>"


def _source(title, source):
    if not source:
        return ""
    return f"""<div class="source"><button type="button" class="toggle">{escape(title)}</button>
        <button class="copy" type="button">复制代码</button>
        <pre tabindex="0"><code>{escape(source)}</code></pre></div>"""


def _links(label, ids, parts):
    if not ids:
        return ""
    anchors = "".join(f'<a href="#p-{j}">{escape(parts[j]["name"])}</a>' for j in sorted(ids))
    return f"<span>{label} {anchors}</span>"


def _diagram(parts, parents, children):
    """Lay out the launches in dependency order, one column per depth."""
    if not any(parents):
        return ""
    depth = []
    for i, upstream in enumerate(parents):
        if any(j >= i for j in upstream):
            return ""
        depth.append(max((depth[j] + 1 for j in upstream), default=0))
    # Keep independent branches close to their first consumer.
    for i in reversed(range(len(parts))):
        if children[i]:
            depth[i] = min(depth[j] for j in children[i]) - 1
    counts = Counter()
    positions, boxes, paths = [], [], []
    for i, (p, col) in enumerate(zip(parts, depth, strict=True)):
        x, y = 16 + 164 * col, 38 + 78 * counts[col]
        counts[col] += 1
        positions.append((x, y))
        op = _operators(p)
        label = op if len(op) <= 17 else op[:16] + "…"
        boxes.append(f"""<a class="{p["kind"]}" href="#p-{i}" transform="translate({x} {y})">
        <title>{escape(op)}</title><rect width="126" height="54" rx="7"/>
        <text x="63" y="20">{escape(p["name"])}</text>
        <text x="63" y="39">{escape(label)}</text></a>""")
        for j in sorted(parents[i]):
            left, top = positions[j]
            a, b = left + 126, top + 27
            if depth[j] + 1 == col:
                route = f"C{a + 20} {b} {x - 20} {y + 27} {x - 2} {y + 27}"
            else:
                route = f"h14 V14 H{x - 16} V{y + 27} H{x - 2}"
            paths.append(f'<path d="M{a} {b} {route}" marker-end="url(#arrow)"/>')
    return f"""<div class="panel raw diagram"><button type="button" class="toggle">FX 依赖图</button>
    <div><svg width="{164 * (max(depth) + 1)}" height="{78 * max(counts.values()) + 38}">
    <defs><marker id="arrow" orient="auto" markerWidth="6" markerHeight="6" refX="5" refY="3">
    <polygon points="0 0 6 3 0 6" fill="#8396ab"/></marker></defs>
    {"".join(paths)}{"".join(boxes)}</svg></div></div>"""


def _targets(graphs):
    return "".join(f'<span class="chip">目标 · {escape(t)}</span>' for t in sorted({t for g in graphs for t in g.get("targets", ())}))


def _stats(graphs, *, overview=False):
    counts = [
        ("计算图", len(graphs)) if overview else ("分区", len(graphs[0]["status"])),
        ("FX 算子", sum(g.get("fx_count", 0) for g in graphs)),
        ("选中 Kernel", sum(g.get("selected_kernels", 0) for g in graphs)),
        ("融合 Kernel", sum(p["kind"] == "fused" for g in graphs for p in g.get("plan", ()))),
        ("分区回退调用", sum(g.get("calls", {}).get("fallback", 0) for g in graphs)),
    ]
    items = "".join(f"<div><dt>{label}</dt><dd>{value}</dd></div>" for label, value in counts)
    return f'<dl class="stats panel">{items}</dl>'


def _partition_timing(data):
    times = data.get("device_summary", {})
    before, after = times.get("baseline_device_ms"), times.get("selected_device_ms")
    if before is None or after is None:
        return ""
    return f'<p class="note">分区选优耗时合计 · 基线 {float(before) * 1000:.2f} µs → 选中方案 {float(after) * 1000:.2f} µs</p>'


def _comparison(data):
    before, after = int(data.get("baseline_kernels", 0)), int(data.get("selected_kernels", 0))
    if not (before or after):
        return "无已记录的分区内核"
    return f"分区基线 {before} → 最终调用 · {after}"


def _graph_card(number, link, data):
    parts = data["plan"]
    strip = "".join(
        f'<a class="{p["kind"]}" href="{link}#p-{i}" style="flex-grow:{max(1, len(p["node_names"]))}" '
        f'title="{escape(_operators(p))} · {_LABEL[p["kind"]]}">{i + 1}</a>'
        for i, p in enumerate(parts)
    )
    counts = Counter(p["kind"] for p in parts)
    legend = "".join(f'<span class="key {kind}">{label} {counts[kind]}</span>' for kind, label in _LABEL.items() if counts[kind])
    ops = Counter(_op(t) for p in parts for t in p["targets"])
    tags = "".join(f"<code>{escape(k)} <b>×{n}</b></code>" for k, n in ops.most_common())
    matches = " ".join(f"{p.get('kernel', '')} {' '.join(p['node_names'])}" for p in parts)
    calls = data["calls"]
    return f"""<article class="panel card" data-search="{escape(matches)}">
    <div class="row"><h3><a href="{link}">计算图 {number:02}</a></h3>
    <code class="muted">{escape(data["graph_hash"])}</code>
    <a class="primary" href="{link}">查看执行计划 <span>→</span></a></div>
    {_notice(data.get("fallback"))}
    <div class="row legend"><b>{_comparison(data)}</b><span class="spacer"></span>{legend}</div>
    <div class="strip">{strip}</div><div class="tags">{tags}</div>
    <p class="note">分区调用　编译 {int(calls["compiled"])}　·　原生 {int(calls["native"])}　·　回退 {int(calls["fallback"])}
    　｜　分区外 FX 节点 {int(data["native_count"])}</p>{_partition_timing(data)}</article>"""


def index(root, reports, title="图编译索引", metrics=None, prefix="", run_link="", error=None):
    path = root / "graphs.html"
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise FileExistsError(f"Refusing to overwrite unrelated {path}")
    if path.exists():
        with path.open("rb") as existing:
            if existing.read(len(_INDEX_HEADER)) != _INDEX_HEADER.encode():
                raise FileExistsError(f"Refusing to overwrite unrelated {path}")
    graphs, cards, timed, others = [], [], [], []
    for data in reports:
        link = escape(prefix + data["directory"] + "/index.html")
        if "plan" not in data:
            others.append(f'<a href="{link}">{escape(data["directory"])}</a>')
            continue
        graphs.append(data)
        number = len(graphs)
        cards.append(_graph_card(number, link, data))
        for i, p in enumerate(data["plan"]):
            if p.get("ms") is not None:
                timed.append((float(p["ms"]), number, f"{link}#p-{i}", p))
    extra = ""
    if timed:
        peak = max(t[0] for t in timed)
        rows = "".join(
            f'<a class="ranking" href="{link}"><code>{num:02} / {escape(p["name"])}</code>'
            f"<span>{escape(_operators(p))}</span>{_time_bar(p, peak)}</a>"
            for _, num, link, p in sorted(timed, key=lambda t: -t[0])[:5]
        )
        extra = f'<section class="panel"><h2>已采集的 Kernel 耗时 · 前 {min(len(timed), 5)}</h2>{rows}</section>'
    if metrics:
        extra += _metrics(metrics)
    body = f"""<div class="row heading"><h1>{escape(title)}</h1>{_targets(graphs)}
        <input id="search" type="search" aria-label="搜索计算图" placeholder="搜索图、节点或 Kernel"></div>
        {_notice(error)}{_stats(graphs, overview=True)}
        <p class="guide">色块按计划顺序排列，点击查看 FX 来源。Kernel 数按各图最后一次选择统计，分区外操作单列。
        整网加速比请运行 <code>--benchmark</code>。</p>
        {"".join(cards)}<p id="empty" hidden>没有匹配的计算图</p><div class="extras">{extra}</div>"""
    if others:
        body += f'<section class="panel card others"><h2>同目录的历史报告</h2>{"".join(others)}</section>'
    actions = f'<a href="{escape(run_link)}">运行 JSON ↗</a>' if run_link else ""
    atomic_write(path, _page(title, actions, body))


def _timing(values):
    return f"{1000 * median(values):.3f} µs" if values else "未测量"


def _graph_time(run):
    if run["timings"]:
        a, b = run["timings"]["samples"]
        if a and b and median(b) > 0:
            return f"FX 图实测 · Eager {_timing(a)} · TileLang {_timing(b)} · {median(a) / median(b):.3f}×"
    return "本页展示执行计划。整网加速比请运行 <code>--benchmark</code>。"


def _kernel(kernel, row, directory):
    buffers = "".join(
        f"<code>#{i} · {escape(dtype)} [{escape(' × '.join(map(str, shape)))}]</code>"
        for i, (shape, dtype) in enumerate(zip(kernel["buffer_shapes"], kernel["buffer_dtypes"], strict=True))
    )
    html = f'<h4>Kernel · <code>{escape(kernel["name"])}</code></h4><div class="tags">{buffers}</div>'
    for field, title in (("source", "设备源码"), ("tir", "TIR")):
        if row[field] and directory:
            try:
                html += _source(title, (directory / row[field]).read_text(encoding="utf-8"))
            except OSError as exc:
                html += _notice(str(exc))
    return html


def _region(i, p, peak, neighbors, data, directory):
    kind = p["kind"]
    nodes = "".join(
        f'<code title="{escape(t)}">{escape(n)} · {escape(_op(t))}</code>' for n, t in zip(p["node_names"], p["targets"], strict=True)
    )
    info = source = ""
    if "partition" in p:
        name = p["partition"]
        part = next(s for s in data["status"] if s["name"] == name)
        info = f"""<div class="counts"><a href="#{escape(name)}">{escape(name)} · 查看选优</a>
            <span>执行后端 <b>{escape(part["execution_backend"] or "—")}</b></span>
            <span>编译调用 <b>{part["compiled_calls"]}</b></span><span>原生调用 <b>{part["native_calls"]}</b></span>
            <span>回退调用 <b>{part["fallback_calls"]}</b></span></div>"""
        if "launch" in p:
            record = data["partitions"][name]
            launch = p["launch"]
            row = record["versions"][record["current"]]["launches"][launch]
            source = _kernel(part["kernels"][launch], row, directory)
        elif kind == "native":
            source = f'<h4>Torch · {p["count"]} 次启动</h4><p class="note">{escape(p["kernel"])}</p>'
    sort_key = p.get("ms") if p.get("ms") is not None else -1
    return f"""<div class="part" id="p-{i}" data-kind="{kind}" data-value="{sort_key}">
    <button type="button" class="toggle grid"><code>{escape(p["name"])}</code>
    <strong title="{escape(_operators(p))}">{escape(_operators(p))}</strong><span class="badge {kind}">{_LABEL[kind]}</span>
    <code>{escape(p.get("kernel", "")) or "—"}</code><span class="time">{_time_bar(p, peak)}</span></button>
    <div class="inside">{info}{_notice(p.get("reason"))}{neighbors}
    <h4>FX 节点 · {len(p["node_names"])}</h4><div class="tags nodes">{nodes}</div>{source}</div></div>"""


def _decisions(part, record):
    blocks = [_notice(part["fallback_reason"])]
    for i, version in enumerate(record.get("versions", ())):
        times = version["device"]
        folder = escape(version["folder"])
        current = " · 当前" if record.get("current") == i else ""
        events = []
        for event in version["events"]:
            choice = event.get("decision", event)
            action = "采用" if choice["accepted"] else "未采用"
            label = escape(event["stage"])
            if "index" in event:
                label += f" #{event['index']} · {event['kernels']} 个 Kernel"
            latency = ""
            if choice["baseline_device_ms"] and choice["candidate_device_ms"]:
                latency = f" · {_timing(choice['baseline_device_ms'])} → {_timing(choice['candidate_device_ms'])}"
            events.append(f"<p>{label} · {action}{latency} · {escape(event['reason'])}</p>")
        links = "".join(
            f"<li><code>{escape(r['kernel'])}</code> · {escape(', '.join(r['fx']))} "
            + (f'<a href="{escape(r["tir"])}">TIR</a> ' if r["tir"] else "Torch ")
            + (f'<a href="{escape(r["source"])}">设备源码</a>' if r["source"] else "")
            + "</li>"
            for r in version["launches"]
        )
        blocks.append(f"""<h4>规格 {i + 1}{current} · 启动 {times["baseline_kernels"]} → {times["selected_kernels"]}</h4>
            <p>分区基线 {_timing(times["baseline_device_ms"])} → 选中方案 {_timing(times["selected_device_ms"])}</p>
            <a href="{folder}/baseline.py">融合前 Relax</a> · <a href="{folder}/selected.py">候选后端 Relax</a>
            {"".join(events)}{"".join(_notice(w) for w in version["warnings"])}<ol>{links}</ol>""")
    name = escape(part["name"])
    selected = ""
    if record.get("current") is not None:
        device = record["versions"][record["current"]]["device"]
        selected = f" · 启动 {device['baseline_kernels']} → {device['selected_kernels']}"
        if device["selected_device_ms"]:
            selected += " · " + _timing(device["selected_device_ms"])
    return f"""<div class="panel raw decision" id="{name}"><button type="button" class="toggle">{name} · {len(record.get("versions", ()))} 个规格
        · {len(part["node_names"])} 个 FX 节点{selected}</button><div class="inside">{"".join(blocks)}</div></div>"""


def detail(data, directory=None, home="../graphs.html"):
    parts = data.get("plan", ())
    peak = max((p.get("ms") or 0 for p in parts), default=0)
    parents, children = [set() for _ in parts], [set() for _ in parts]
    for a, b in data.get("edges", ()):
        parents[b].add(a)
        children[a].add(b)
    regions = []
    for i, p in enumerate(parts):
        links = _links("上游", parents[i], parts) + _links("下游", children[i], parts)
        neighbors = f'<div class="neighbors">{links}</div>' if links else ""
        regions.append(_region(i, p, peak, neighbors, data, directory))
    filters = "".join(
        f'<button aria-pressed="false" data-filter="{k}">{label}</button>'
        for k, label in _LABEL.items()
        if any(p["kind"] == k for p in parts)
    )
    decisions = "".join(_decisions(s, data["partitions"].get(s["name"], {})) for s in data["status"])
    if decisions:
        decisions = '<h2 class="subhead" id="decisions">分区选优与规格</h2>' + decisions
    seen = {n for p in parts for n in p["node_names"]}
    remaining = [
        f"<code>{escape(n)} · {escape(_op(t))}</code>"
        for s in data["status"]
        for n, t in zip(s["node_names"], s["targets"], strict=True)
        if n not in seen
    ]
    other = ""
    if remaining:
        other = f'<div class="panel raw"><button type="button" class="toggle">未单独归属内核的 FX 节点 · {len(remaining)}</button><div class="tags inside">{"".join(remaining)}</div></div>'
    title = data["graph_hash"]
    body = f"""<div class="row heading"><h1>计算图 <code>{escape(title)}</code></h1>
    {_targets([data])}<span class="state">{_comparison(data)}</span></div>
    {_stats([data])}{_notice(data.get("fallback"))}<p class="guide">{_graph_time(data["run"])}</p>
    {_diagram(parts, parents, children)}
    <section class="panel report">
    <div class="row tools"><h2>执行计划</h2><div class="filters">
    <button aria-pressed="true" data-filter="all">全部</button>{filters}</div>
    <input type="search" aria-label="搜索执行计划" placeholder="搜索分区、节点或 Kernel"></div>
    <div class="grid columns"><span>顺序</span><span>FX 算子</span><span>路径</span><span>Kernel</span>
    <button class="sort">设备耗时 ↕</button></div>
    <div id="parts">{"".join(regions)}</div><p id="empty" {"hidden" if parts else ""}>没有匹配的记录</p>
    {_partition_timing(data)}<p class="note">融合表示多个 FX 节点合并为一次内核启动。Torch 原生分区按整体展示。条形长度表示各次启动的 MSPTI 设备耗时中位数，按本图最慢的内核缩放。未采集时显示 —。</p></section>
    {other}{decisions}<div class="panel fx" id="fx">{_source("FX 源码", data["fx"])}</div>"""
    actions = '<a href="#decisions">分区选优</a>' if decisions else ""
    actions += '<a href="#fx">FX 源码</a><a href="report.json">报告 JSON ↗</a><a href="run.log">日志 ↗</a>'
    return _page("计算图 " + title, actions, body, home=home)
