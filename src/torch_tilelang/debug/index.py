"""Small searchable projections of selected launches, shared by HTML and CLI."""

import fcntl
from html import escape
import json
import logging
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import quote

MARKER = "<!doctype html><!-- torch-tilelang graph index -->"


def summarize(data):
    modules = {n["name"]: n["module"] for n in data["nodes"]}
    rows = []
    for name, part in data["partitions"].items():
        for version in part["versions"]:
            native = "native_kernels" in version
            for launch in version["launches"]:
                kernel = launch["kernel"] or {}
                fx = version["fx"] if native else launch["fx"]
                paths = dict.fromkeys(modules[n] for n in fx if modules.get(n))
                rows.append(dict(partition=name, anchor=f'{version["directory"]}-{launch["position"]}',
                                 kernel=kernel.get("name") or launch["primitive"], kernel_id=kernel.get("kernel_id") or "",
                                 fx=("所属分区 · " if native else "") + ", ".join(fx),
                                 modules=", ".join(paths), tir=launch.get("tir", ""),
                                 strategy=version.get("strategy", "")))
    return dict(graph_hash=data["graph_hash"], graph_digest=data["graph_digest"],
                created_at=data["created_at"], model=data["model"], rows=rows,
                partition_count=len(data["partitions"]), native=not data["partitions"] and not data.get("error"))


def reports(root):
    entries = []
    for folder in (root, *root.glob("run-*")):
        title = None
        # The run manifest is published last. A concurrent refresh can see
        # individual graphs before their run has a page to link to.
        if folder != root:
            manifest = folder / "run.json"
            if not manifest.is_file() or not (folder / "graphs.html").is_file():
                continue
            try:
                title = str(json.loads(manifest.read_text(encoding="utf-8"))["title"])
            except (OSError, ValueError, KeyError, TypeError) as exc:
                logging.getLogger(__name__).warning("Skipping %s: %s", manifest, exc)
                continue
        for path in folder.glob("graph-*/summary.json"):
            try:
                item = json.loads(path.read_text(encoding="utf-8"))
                item["directory"] = path.parent.relative_to(root).as_posix()
                if title is not None:
                    item["run_title"] = title
                entries.append(item)
            except (OSError, ValueError) as exc:
                logging.getLogger(__name__).warning("Skipping %s: %s", path, exc)
    return sorted(entries, key=lambda item: item["created_at"], reverse=True)


def graph_text(item):
    return " ".join(item.get(k, "") for k in ("directory", "model", "graph_hash", "graph_digest", "created_at", "run_title"))


def row_text(row):
    return " ".join(row.values())


def _html(items, run=None):
    yield MARKER + """
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">"""
    yield f'<title>Torch · TileLang | {escape(run["title"]) if run else "FX 图索引"}</title>'
    yield """
<style>
body{background:#f3f6fa;color:#182f45;font:15px/1.6 system-ui;margin:3% auto;width:94%;max-width:1250px}
header{position:sticky;top:0;background:#f3f6fa;padding:12px 0}input{width:72%;padding:12px;border:1px solid #aec1d2;border-radius:8px}
section,article,.run{background:white;margin:16px 0;border:1px solid #d8e1eb;padding:16px;border-radius:12px}
.run>summary{overflow-wrap:anywhere}.run>section{margin-bottom:0;background:#fafbfd}
article{border-top:4px solid #07675e;overflow-wrap:anywhere}article h1{margin:0 0 8px}
dl{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,320px),1fr));gap:12px;margin-bottom:0}
dl div{padding:12px;background:#eff7f6;border-radius:8px}dt{color:#07675e}dd{margin:4px 0 0;font-weight:600}
a,b{color:#07675e}table{width:100%;table-layout:fixed}td,th{text-align:left;vertical-align:top;overflow-wrap:anywhere;
border-top:1px solid #dee6ef;padding:8px}summary{cursor:pointer}small{color:#536882}
</style>"""
    if run:
        yield (f'<article><a href="../graphs.html">← 搜索全部报告</a>　<a href="run.json">JSON</a>'
               f'<h1>{escape(run["title"])}</h1><b>{run["graph_count"]} 张 FX 图</b>　'
               f'{run["partition_count"]} 个分区　{run["native_graph_count"]} 张纯原生图<dl>')
        for key, value in run["metrics"].items():
            yield f'<div><dt>{escape(key)}</dt><dd>{escape(value)}</dd></div>'
        yield '</dl></article><h2>FX 图与 Kernel 索引</h2>'
    else:
        yield '<h1>FX 图与 Kernel 索引</h1>'
    yield """
<header><input type="search" autofocus aria-label="搜索" placeholder="Graph Hash、msprof Kernel 名称或 Hash、FX 节点、模块、分区">　
<output></output></header>"""
    groups = {}
    for item in items:
        groups.setdefault(item["directory"].partition("/")[0], []).append(item)
    for name, graphs in groups.items():
        title = graphs[0].get("run_title")
        if title is None:
            yield from _graphs(graphs)
        else:
            yield (f'<details class="run"><summary><b>{escape(title)}</b>　'
                   f'<a href="{quote(name)}/graphs.html">本次运行汇总</a>　{len(graphs)} 张 FX 图　'
                   f'<small>{escape(name)}</small></summary>')
            yield from _graphs(graphs)
            yield '</details>'
    yield """
<script>
const box=document.querySelector('input');
function filter(){
 const q=box.value.trim().toLowerCase();
 let graphs=0, launches=0;
 for(const section of document.querySelectorAll('section')){
   const all=section.dataset.key.toLowerCase().includes(q);
   let hits=0;
   for(const row of section.querySelectorAll('tr[data-key]')){
     row.hidden=!all && !row.dataset.key.toLowerCase().includes(q);
     if(!row.hidden) hits++;
   }
   section.hidden=!all && !hits;
   section.querySelector('details').open=!!q && !!hits;
   if(!section.hidden) graphs++;
   launches+=hits;
 }
 for(const run of document.querySelectorAll('details.run')){
   run.hidden=!run.querySelector('section:not([hidden])');
   run.open=!!q && !run.hidden;
 }
 document.querySelector('output').textContent=graphs+' 张 FX 图 · '+launches+' 次调用';
}
box.oninput=filter;
filter();
</script>"""


def _graphs(items):
    for item in items:
        folder = quote(item["directory"])
        yield f'<section data-key="{escape(graph_text(item))}"><b>{escape(item["model"])}　{escape(item["graph_hash"])}</b>　'
        if "partition_count" in item:
            yield "纯原生图　" if item["native"] else f'{escape(str(item["partition_count"]))} 个分区　'
        yield (f'<a href="{folder}/index.html">调试报告</a>　<a href="{folder}/original.fx.py">原始 FX</a>　'
               f'<small>{escape(item["directory"])}</small>'
               f'<details><summary>最终调用 · {len(item["rows"])}</summary><table>'
               '<tr><th>Kernel / TIR</th><th>FX 节点 / 模块</th><th>分区版本与序号 / 策略</th></tr>')
        for row in item["rows"]:
            tir = f'　<a href="{folder}/{quote(row["tir"])}">TIR</a>' if row["tir"] else ""
            yield (f'<tr data-key="{escape(row_text(row))}"><td>'
                   f'<a href="{folder}/index.html#{quote(row["anchor"])}">{escape(row["kernel"])}</a>{tir}'
                   f'<br><small>{escape(row["kernel_id"])}</small></td><td>{escape(row["fx"])}'
                   f'<br><small>{escape(row["modules"])}</small></td><td>{escape(row["anchor"])}'
                   f'<br>{escape(row["strategy"])}</td></tr>')
        yield '</table></details></section>'


def _write(path, content):
    tmp = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    source = Path(tmp.name)
    try:
        with tmp:
            tmp.write(content)
        source.replace(path)
    finally:
        source.unlink(missing_ok=True)


def write_summary(directory, data):
    _write(directory / "summary.json", json.dumps(summarize(data), ensure_ascii=False))


def _write_index(root, items, run=None):
    index = root / "graphs.html"
    if index.exists():
        with index.open("rb") as f:
            if f.read(len(MARKER)) != MARKER.encode():
                raise FileExistsError(f"Refusing to overwrite unrelated {index}")
    _write(index, "\n".join(_html(items, run)))


def _refresh_root(root):
    # Multiple compiler processes may finish partitions in a different order.
    with (root / ".graphs.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _write_index(root, reports(root))


def refresh(directory, data):
    write_summary(directory, data)
    _refresh_root(directory.parent)


def publish_run(directory, title, metrics):
    """Publish one searchable run and update the cross-run index once."""
    # Both the page and the manifest use the same textual snapshot.
    metrics = {str(key): str(value) for key, value in metrics.items()}
    items = reports(directory)
    graphs = []
    for item in items:
        graph = item.copy()
        graph["launch_count"] = len(graph.pop("rows"))
        graphs.append(graph)
    run = dict(title=title, metrics=metrics, graphs=graphs, graph_count=len(graphs),
               partition_count=sum(g["partition_count"] for g in graphs),
               native_graph_count=sum(g["native"] for g in graphs))
    _write_index(directory, items, run)
    _write(directory / "run.json", json.dumps(run, ensure_ascii=False, indent=2))
    _refresh_root(directory.parent)
    return directory / "graphs.html"
