"""Offline HTML view of the JSON snapshot. All model-derived text is escaped."""

from html import escape
import json
from statistics import median


def _e(value):
    return escape(str(value))


def _details(title, value):
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2, default=str)
    return f'<details><summary>{_e(title)}</summary><pre>{_e(text)}</pre></details>'


def _link(path, title):
    return f'<a href="{_e(path)}">{_e(title)}</a>'


def _events(events):
    yield '<h3>候选与调优记录</h3><p>时间为整分区设备样本的中位数。通过阈值的候选仍需参加择优。展开可查原始毫秒样本。</p>'
    yield '<table><tr><th>阶段</th><th>组宽 / 核 / 线程 / 向量</th><th>基线 → 候选 μs</th><th>结果与原因</th></tr>'
    for event in events:
        d = event.get("decision") or {}
        times = [d.get(k + "_device_ms") for k in ("baseline", "candidate")]
        timing = " → ".join(f"{median(v)*1000:.3f}" for v in times) if all(times) else "—"
        schedule = event.get("schedule")
        label = " / ".join(map(str, schedule.values())) if schedule else event.get("applied", "")
        if "plan" in event:
            label = f'方案 {event["plan"]}　{label}'
        reason = (event.get("error") or event.get("fallback") or event.get("validation") or event.get("result")
                  or d.get("reason") or "—")
        status = ("通过" if d["accepted"] else "未通过") if d else event["stage"]
        yield (f'<tr class="item"><td>{_e(event["stage"])}</td><td>{_e(label)}</td><td>{timing}</td>'
               f'<td>{_details(status, event)}{_e(reason)}</td></tr>')
    yield '</table>'


def _version(v, nodes):
    yield f'<h3>{_e(v.get("strategy", "未生成执行计划"))}</h3>'
    yield _details("输入规格", v["inputs"])
    for key, path in v["files"].items():
        yield _link(path, {"baseline": "融合前 Relax", "selected": "最终 Relax", "lowered": "调度前 IR"}[key])
    for msg in [v.get("error"), *v["warnings"]]:
        if msg:
            yield f'<p class="warn">{_e(msg)}</p>'
    if v["launches"]:
        native = "native_kernels" in v
        scope = ""
        if native:
            scope = " ".join(f'{n} {nodes[n]["module"]}' for n in v["fx"] if n in nodes)
            yield f'<p>所属分区的 FX 节点 · {_e(", ".join(v["fx"]))}。采集结果只提供分区内的启动顺序。</p>'
        yield f'<table data-scope="{_e(scope)}"><tr><th>启动</th><th>FX 来源 / 模块</th><th>Kernel · 调度后 TIR</th></tr>'
        for launch in v["launches"]:
            k = launch["kernel"] or {}
            label = k.get("name", launch["primitive"])
            if native:
                badge, fx = "Torch", _link("#" + v["directory"], "所属分区")
            else:
                fx = "<br>".join(f'{_e(n)} · {_e(nodes[n]["target"])} {_e(nodes[n]["module"])}' for n in launch["fx"] if n in nodes)
                badge = "融合 / 折叠" if len(launch["fx"]) > 1 else "单节点" if fx else "未解析"
            anchor = f'{v["directory"]}-{launch["position"]}'
            yield (f'<tr id="{_e(anchor)}" class="item"><td>#{launch["position"]}<br>{badge}</td><td>{fx}</td>'
                   f'<td><b>{_e(label)}</b> {_e(launch.get("schedule", ""))}')
            if k and not native:
                yield _details("缓冲区形状与类型", k)
            if "tir" in launch:
                yield _link(launch["tir"], "完整 TIR 文件")
                yield _details("展开调度后 TIR", launch["script"])
            yield "</td></tr>"
        yield "</table>"
    if v.get("views"):
        yield f'<p>共享存储视图 · {_e(", ".join(v["views"]))}</p>'
    if v.get("unmapped"):
        yield f'<p class="warn">无独立启动或映射未解析 · {_e(", ".join(v["unmapped"]))}</p>'
    for plan in v.get("plans", ()):
        state = "选中" if plan["id"] == v.get("selected_plan") else "构建失败" if plan.get("error") else "备选"
        title = f'{state} · 方案 {plan["id"]} · {plan["strategy"]} · {len(plan["operations"])} 个调用'
        yield '<div class="item">' + _details(title, plan["operations"])
        if plan.get("error"):
            failed = [", ".join(op["fx"]) for op in plan["operations"] if op["primitive"] == plan["failed_primitive"]]
            yield f'<p class="warn">{_e(plan["failed_primitive"])} · {_e(" / ".join(failed))} · {_e(plan["error"])}</p>'
            if plan.get("ir"):
                yield _link(plan["ir"], "失败方案 IR")
        yield "</div>"
    if "device" in v:
        yield _details("原始基线与最终方案 · 设备样本（毫秒）", v["device"])
    yield from _events(v["events"])


def _device_summary(summary):
    if not summary["partitions"]:
        return
    yield '<h2>设备计算耗时</h2><p>各分区最新规格的 NPU 计算内核累计耗时中位数。合计包括实测选用 Torch 的分区，排除分区外调用，缺少样本时不计算合计。</p>'
    yield ('<table><tr><th>分区</th><th>基线 Kernel 数</th><th>最终 Kernel 数</th>'
           '<th>原始基线 μs</th><th>最终方案 μs</th><th>加速比</th></tr>')
    rows = list(summary["partitions"].items())
    if summary["total"]:
        rows.append(("合计", summary["total"]))
    for name, row in rows:
        title = _link("#" + name, name) if name in summary["partitions"] else name
        yield (f'<tr><td>{title}</td><td>{row.get("baseline_kernels", "—")}</td>'
               f'<td>{row.get("selected_kernels", "—")}</td>')
        if "reason" in row:
            yield f'<td colspan="3">未测量 · {_e(row["reason"])}</td></tr>'
        else:
            yield (f'<td>{row["baseline_us"]:.3f}</td><td>{row["selected_us"]:.3f}</td>'
                   f'<td>{row["speedup"]:.2f}×</td></tr>')
    yield '</table>'


def _sections(data):
    parts = data["partitions"]
    nodes = {n["name"]: n for n in data["nodes"]}
    owners = {n: name for name, p in parts.items() for names in p["nodes"].values() for n in names}
    native = {n["name"]: n["reason"] for n in data["native_nodes"]}
    reverse = {}
    for part in parts.values():
        for version in part["versions"]:
            if "native_kernels" in version:
                for source in version["fx"]:
                    reverse.setdefault(source, []).append(_link("#" + version["directory"], version["strategy"]))
            for launch in version["launches"]:
                for source in launch["fx"]:
                    url = f'#{version["directory"]}-{launch["position"]}'
                    reverse.setdefault(source, []).append(_link(url, (launch["kernel"] or {}).get("name", launch["primitive"])))
            for name in version.get("views", ()):
                reverse.setdefault(name, []).append("共享存储视图")
    config = data["config"]
    calls = [n for n in nodes.values() if n["op"].startswith("call_")]
    yield (f'<p><a href="../graphs.html">← 搜索全部报告</a>　{_e(data["model"])}　'
           f'Graph Hash <b title="{_e(data["graph_digest"])}">{_e(data["graph_hash"])}</b>　'
           f'{_e(data["created_at"])}</p>')
    yield '<header>TORCH · TILELANG　 /　 ASCEND</header><h1>编译诊断</h1>'
    yield (f'<p>{len(calls)} 个 FX 调用　{len(parts)} 个分区　{len(calls)-len(owners)} 个分区外调用　'
           f'{_e(config["target"])}</p>')
    yield '<nav><input placeholder="搜索节点、模块、Kernel、原因…" aria-label="搜索">'
    yield _link("#fx", "FX 与断点") + _link("#plans", "执行计划") + _link("report.json", "JSON") + "</nav>"
    for msg in (data.get("error"), data.get("fallback_reason")):
        if msg:
            yield f'<p class="warn">{_e(msg)}</p>'
    yield _details("编译配置", config)
    yield from _device_summary(data["device_summary"])
    yield '<h2 id="plans">执行计划</h2>'
    for name, p in parts.items():
        yield f'<section id="{_e(name)}"><h2>{_e(name)}</h2>'
        yield _link(name+".original.fx.py", "原始分区") + _link(name+".rewritten.fx.py", "改写后分区")
        yield _details("分区边界与改写", {k: v for k, v in p.items() if k != "versions"})
        if not p["versions"]:
            yield "<p>等待首次执行</p>"
        for i, v in enumerate(p["versions"]):
            yield f'<h3 id="{_e(v["directory"])}">规格 {i+1} · {len(v["launches"])} 次 Kernel 启动</h3>'
            yield from _version(v, nodes)
        yield "</section>"
    yield '<h2 id="fx">Dynamo FX 与分区断点</h2>'
    yield _link("original.fx.py", "原始 FX")
    if parts:
        yield _link("partitioned.fx.py", "分区后 FX")
    yield '<table><tr><th>节点 / 源码</th><th>模块与目标</th><th>上游与规格</th><th>分区 / 原生边界</th></tr>'
    for n in nodes.values():
        name = n["name"]
        owner = owners.get(name)
        region = _link("#"+owner, owner) if owner else _e(native.get(name, "分区外 · 未提供原因") if n in calls else n["op"])
        if name in reverse:
            region += "<br>" + "<br>".join(reverse[name])
        style = 'item warn' if not owner and n in calls else 'item'
        yield (f'<tr class="{style}"><td>{_details(name, n["source"] or n["op"])}</td>'
               f'<td>{_e(n["module"])}<br>{_e(n["target"])}</td>'
               f'<td>{_details(", ".join(n["inputs"]) or "输入", n["tensor"])}</td><td>{region}</td></tr>')
    yield "</table>"


def render(data):
    return _HEAD + "".join(_sections(data)) + _END


_HEAD = """<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>TileLang · 编译诊断</title><style>
*{box-sizing:border-box}body{margin:auto;padding:32px 4%;max-width:1550px;background:#f5f7fa;color:#182f45;font:14px/1.6 system-ui}
header,b{color:#07675e}header{letter-spacing:2px;font-weight:700}section{background:white;padding:18px 24px;border:1px solid #d8e1eb;
border-radius:12px;margin-bottom:24px}nav{position:sticky;top:0;background:#182f45;padding:12px;border-radius:8px;z-index:1}
nav a{color:#b1f6e6}a,summary{cursor:pointer;color:#08649a}a{margin-right:16px}input{width:42%;padding:9px;border:0;border-radius:4px;margin-right:16px}
table{border-collapse:collapse;table-layout:fixed;width:100%;margin:16px 0}td,th{padding:10px;border-bottom:1px solid #dae4ef;text-align:left;
vertical-align:top;overflow-wrap:anywhere}th{background:#eaf0f6}th:first-child{width:16%}th:last-child{width:42%}tr:hover{background:#f1faf8}tr:target{background:#cefae7}
pre{background:#102235;color:#d0f6ee;padding:12px;overflow:auto;max-height:60vh;font-size:13px}
.warn{color:#893e08;background:#fff4de}details{margin:4px 0}[id]{scroll-margin-top:85px}
</style><body>"""

_END = """<script>
const filter = document.querySelector('input');
document.querySelectorAll('a[href^="#"]').forEach(a => a.onclick = () => {
 if (filter.value) { filter.value = ''; filter.dispatchEvent(new Event('input')); }
});
filter.oninput = event => {
 const q = event.target.value.toLowerCase().trim();
 for(const row of document.querySelectorAll('.item')) {
   const scope = row.closest('table')?.dataset.scope || '';
   const partition = row.closest('section')?.id || '';
   row.hidden = !(partition+' '+scope+' '+row.textContent).toLowerCase().includes(q);
 }
};
</script></body></html>"""
