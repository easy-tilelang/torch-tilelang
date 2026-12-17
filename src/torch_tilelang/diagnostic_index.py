"""Small searchable projections of selected launches, shared by HTML and CLI."""

import fcntl
from html import escape
import json
import logging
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
                created_at=data["created_at"], model=data["model"], rows=rows)


def reports(root):
    entries = []
    for path in root.glob("graph-*/summary.json"):
        try:
            item = json.loads(path.read_text(encoding="utf-8"))
            item["directory"] = path.parent.name
            entries.append(item)
        except (OSError, ValueError) as exc:
            logging.getLogger(__name__).warning("Skipping %s: %s", path, exc)
    return sorted(entries, key=lambda item: item["created_at"], reverse=True)


def graph_text(item):
    return " ".join(item[k] for k in ("directory", "model", "graph_hash", "graph_digest", "created_at"))


def row_text(row):
    return " ".join(row.values())


def _html(items):
    yield MARKER + """
<meta charset="utf-8"><title>Torch · TileLang | FX 图索引</title>
<style>
body{background:#f3f6fa;color:#182f45;font:15px/1.6 system-ui;margin:3% auto;width:94%;max-width:1250px}
header{position:sticky;top:0;background:#f3f6fa;padding:12px 0}input{width:72%;padding:12px;border:1px solid #aec1d2;border-radius:8px}
section{background:white;margin:16px 0;border:1px solid #d8e1eb;padding:16px;border-radius:12px}
a,b{color:#07675e}table{width:100%;table-layout:fixed}td,th{text-align:left;vertical-align:top;overflow-wrap:anywhere;
border-top:1px solid #dee6ef;padding:8px}summary{cursor:pointer}small{color:#536882}
</style>
<h1>FX 图与 Kernel 索引</h1>
<header><input type="search" autofocus aria-label="搜索" placeholder="Graph Hash、msprof Kernel 名称或 Hash、FX 节点、模块、分区">　
<output></output></header>"""
    for item in items:
        folder = quote(item["directory"])
        yield (f'<section data-key="{escape(graph_text(item))}"><b>{escape(item["model"])}　{escape(item["graph_hash"])}</b>　'
               f'<a href="{folder}/index.html">编译报告</a>　<a href="{folder}/original.fx.py">原始 FX</a>　'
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
 document.querySelector('output').textContent=graphs+' 份报告 · '+launches+' 次调用';
}
box.oninput=filter;
filter();
</script>"""


def refresh(directory, data):
    root = directory.parent
    index = root / "graphs.html"
    # Multiple compiler processes may finish partitions in a different order.
    with (root / ".graphs.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        tmp = directory / "summary.json.tmp"
        tmp.write_text(json.dumps(summarize(data), ensure_ascii=False), encoding="utf-8")
        tmp.replace(directory / "summary.json")
        if index.exists():
            with index.open("rb") as f:
                if f.read(len(MARKER)) != MARKER.encode():
                    raise FileExistsError(f"Refusing to overwrite unrelated {index}")
        tmp = directory / "graphs.html.tmp"
        tmp.write_text("\n".join(_html(reports(root))), encoding="utf-8")
        tmp.replace(index)
