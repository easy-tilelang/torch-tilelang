"""Portable, self-contained graph reports. All dynamic text is HTML escaped."""

from html import escape
import json
from statistics import median


def _page(title, body):
    return f"""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>{escape(title)}</title><style>
body{{font:15px/1.6 system-ui;color:#172b40;background:#f5f8fb;margin:3rem auto;max-width:1150px;padding:0 1rem}}
section,pre{{background:white;border:1px solid #dfebf2;border-radius:10px;padding:1rem;overflow:auto}}
section{{margin:1rem 0}}a{{color:#006d74}}table{{width:100%;border-collapse:collapse}}
td,th{{vertical-align:top;text-align:left;padding:9px;border-bottom:1px solid #dbe5ee;overflow-wrap:anywhere}}
input{{padding:.6rem;min-width:18rem}}small{{color:#536d81}}summary{{cursor:pointer}}
</style><h1>{escape(title)}</h1><input placeholder="搜索内核、FX 节点或图" oninput="for(let r of document.querySelectorAll('section'))r.hidden=!r.innerText.toLowerCase().includes(this.value.toLowerCase())">
{body}</html>"""


def index(root, reports, title="图编译索引", metrics=None, prefix=""):
    sections = []
    for graph in reports:
        href = escape(prefix + graph["directory"] + "/index.html")
        rows = graph["rows"]
        links = "".join(
            f'<li><a href="{href}#{escape(r["partition"])}">{escape(r["kernel"])}</a> · {escape(", ".join(r["fx"]))}</li>' for r in rows
        )
        sections.append(
            f'<section><a href="{href}">{escape(graph["graph_hash"])}</a> · {graph["partition_count"]} 个分区'
            f" · 最终调用 · {len(rows)}<ol>{links}</ol></section>"
        )
    extra = f"<pre>{escape(json.dumps(metrics, ensure_ascii=False, default=str, indent=2))}</pre>" if metrics else ""
    (root / "graphs.html").write_text(_page(title, extra + "".join(sections)))


def _timing(values):
    return f"{1000 * median(values):.3f} µs" if values else "未测量"


def detail(data):
    count = sum(len(r["node_names"]) for r in data["status"])
    native = len(data["native_nodes"])
    body = [
        f"<p>{count + native} 个 FX 调用 · {len(data['status'])} 个分区 · {native} 个分区外调用</p>",
        '<a href="report.json">完整数据</a> · <a href="run.log">运行日志</a> · <a href="fx.txt">原始 FX</a>',
    ]
    timings = data["run"]["timings"]
    if timings:
        a, b = timings["samples"]
        body.append(f"<section>FX 图实测 · Eager {_timing(a)} · TileLang {_timing(b)} · {median(a) / median(b):.3f}×</section>")
    else:
        body.append("<p>未单独重放整图，或设备采集不可用。</p>")
    body.append(f"<details><summary>FX 与断点</summary><pre>{escape(data['fx'])}</pre></details>")
    for node in data["native_nodes"]:
        body.append(f"<p>{escape(node['name'])} · 原生调用 · {escape(node['reason'])}</p>")
    for status in data["status"]:
        name = status["name"]
        body.append(f'<section id="{name}"><h2>{name}</h2>')
        if status["fallback_reason"]:
            body.append(escape(status["fallback_reason"]))
        for n, version in enumerate(data["partitions"].get(name, {}).get("versions", ()), start=1):
            times = version["device"]
            path = version["folder"]
            body.append(
                f"<h3>规格 {n} · 启动 {times['baseline_kernels']} → {times['selected_kernels']}</h3>"
                f"<p>设备计算耗时 {_timing(times['baseline_device_ms'])} → {_timing(times['selected_device_ms'])}</p>"
                f'<a href="{path}/baseline.py">融合前 Relax</a> · <a href="{path}/selected.py">选中方案 Relax</a>'
            )
            for event in version["events"]:
                body.append(f"<p>{escape(event['stage'])} · {escape(event['reason'])}</p>")
            for warning in version["warnings"]:
                body.append(f"<pre>{escape(warning)}</pre>")
            body.append("<table><tr><th>启动</th><th>内核</th><th>FX 来源</th><th>代码</th></tr>")
            for row in version["launches"]:
                links = f'<a href="{row["tir"]}">TIR</a> · <a href="{row["source"]}">设备源码</a>' if row["tir"] else "Torch"
                body.append(
                    f"<tr><td>{row['launch']}</td><td>{escape(row['kernel'])}</td>"
                    f"<td>{escape(', '.join(row['fx']))}</td><td>{links}</td></tr>"
                )
            body.append("</table>")
        body.append("</section>")
    return _page("设备执行报告 · " + data["graph_hash"], "".join(body))
