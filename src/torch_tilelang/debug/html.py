"""Offline HTML view of the JSON snapshot. All model-derived text is escaped."""

from html import escape
import json
from statistics import median
from urllib.parse import quote


def _e(value):
    return escape(str(value))


def _details(title, value):
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2, default=str)
    return f'<details><summary>{_e(title)}</summary><pre>{_e(text)}</pre></details>'


def _link(path, title):
    return f'<a href="{quote(path, safe="/#")}">{_e(title)}</a>'


def _run(run):
    yield '<section id="run"><h2>运行信息</h2><dl>'
    labels = {"backend": "执行后端", "device": "设备", "dtype": "数据类型", "batch_size": "批大小"}
    fields = [(label, run[key]) for key, label in labels.items() if key in run]
    for name, value in (*fields, *run.get("metrics", {}).items()):
        yield f'<div><dt>{_e(name)}</dt><dd>{_e(value)}</dd></div>'
    yield '</dl>'
    if run.get("timing_error"):
        yield f'<p class="warn">计时未完成 · {_e(run["timing_error"])}</p>'
    if run.get("timings"):
        yield from _timings(run)
    yield '</section>'


def _timings(run):
    timings = run["timings"]
    comparison = " 与 ".join(_e(name) for name in timings)
    yield f'<h3 id="timings">FX 图实测 · {comparison}</h3>'
    if warning := run.get("timing_warning"):
        yield f'<p class="warn">{_e(warning)}</p>'
    if "speedup" in run:
        ratio = run["speedup"]
        yield (f'<p class="speedup">TileLang 相对 Eager 加速比　<b>{ratio:.3f}×</b>'
               f'　内核耗时变化　<b>{1 / ratio - 1:+.2%}</b></p>')
    if "calls_per_round" in run:
        rounds = len(next(iter(timings.values()))["samples_ms"])
        yield (f'<p>每种实现预热 {_e(run["warmup_calls"])} 次，测量 {rounds} 轮，每轮 {_e(run["calls_per_round"])} 次。'
               '每轮先计算单次执行的平均 NPU 内核累计耗时，再取各轮中位数。耗时不含主机调度间隙。</p>')
    yield ('<table class="comparison"><tr><th>后端</th><th>内核启动次数</th><th>整图中位数 μs</th>'
           '<th>累计耗时 · 越短越好</th></tr>')
    longest = max(row["median_us"] for row in timings.values())
    for backend, row in timings.items():
        yield (f'<tr><td>{_e(backend)}</td><td>{len(row["kernels"])}</td><td><b>{row["median_us"]:.3f}</b></td>'
               f'<td><meter value="{row["median_us"]:f}" max="{longest:f}" aria-label="整图内核累计耗时"></meter></td></tr>')
    yield '</table><h3>算子耗时</h3>'
    yield ('<p>每行对应一次内核启动。各行中位数之和可能与整图中位数不同。'
           '融合内核的耗时无法拆分到各个 FX 节点。</p>')
    for backend, row in timings.items():
        yield f'<h4>{_e(backend)}</h4>'
        yield _details(f'整图耗时 · {len(row["samples_ms"])} 轮样本（毫秒）', row["samples_ms"])
        yield ('<table class="timings"><tr><th>启动</th><th>内核</th><th>分区 / FX 来源</th>'
               '<th class="num">中位数 μs</th><th>样本</th></tr>')
        for i, kernel in enumerate(row["kernels"], 1):
            name = _link("#" + kernel["anchor"], kernel["name"]) if kernel.get("anchor") else _e(kernel["name"])
            origin = "<br>".join(_e(s) for s in (kernel.get("partition"), ", ".join(kernel.get("fx", ()))) if s)
            yield (f'<tr class="item"><td>#{i}</td><td>{name}</td><td>{origin or "—"}</td>'
                   f'<td class="num">{kernel["median_us"]:.3f}</td><td>{_details("毫秒", kernel["samples_ms"])}</td></tr>')
        yield '</table>'


def _strategy(version):
    if version.get("error"):
        return f'<span class="warn">执行计划失败 · {_e(version["error"])}</span>'
    final = next((e for e in version["events"] if e["stage"] == "final"), {})
    if final.get("fallback"):
        return f'<span class="warn">回退到 PyTorch · {_e(final["fallback"])}</span>'
    strategy = _e(version.get("strategy", "未生成执行计划"))
    decision = final.get("decision")
    if decision and not decision["accepted"]:
        strategy += '<br><small>' + _e(decision["reason"]) + '</small>'
    return strategy


def _launch_count(version):
    """A selected plan can have zero launches. Fallback has no measured count."""
    if "selected_plan" in version or "native_kernels" in version:
        return len(version["launches"])
    return None


def _partition_summary(parts):
    yield ('<h2 id="fusion">分区融合</h2><p>每个输入规格单独列出。基线为融合前的 TileLang 方案，'
           '最终启动数按选中的 TileLang 或 Torch 方案统计。融合组列出一次启动所对应的多个 FX 调用，包含被折叠的算子。</p>')
    yield ('<table class="fusion"><tr><th>分区 / 规格</th><th>FX 节点数</th><th>基线启动数</th>'
           '<th>最终启动数</th><th>融合组</th><th>策略与回退原因</th></tr>')
    for name, part in parts.items():
        count = len({n for names in part["nodes"].values() for n in names})
        if not part["versions"]:
            yield f'<tr class="item"><td>{_link("#" + name, name)}</td><td>{count}</td><td colspan="4">等待首次执行</td></tr>'
        for index, v in enumerate(part["versions"], 1):
            device = v.get("device", {})
            events = v["events"]
            baseline = next((e.get("kernels") for e in events if e["stage"] == "baseline"), None)
            baseline = device.get("baseline_kernels", baseline)
            selected = device.get("selected_kernels", _launch_count(v))
            groups = []
            for launch in v["launches"]:
                sources = dict.fromkeys(launch["fx"])
                if len(sources) > 1:
                    pos = launch["position"]
                    groups.append(_link(f'#{v["directory"]}-{pos}', f'#{pos} · {" + ".join(sources)}'))
            title = _link("#" + v["directory"], f"{name} · 规格 {index}")
            yield (f'<tr class="item"><td>{title}{_details("输入规格", v["inputs"])}</td><td>{count}</td>'
                   f'<td>{_e(baseline) if baseline is not None else "—"}</td><td>{_e(selected) if selected is not None else "—"}</td>'
                   f'<td>{"<br>".join(groups) or "—"}</td><td>{_strategy(v)}</td></tr>')
    yield '</table>'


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


def _launches(v, nodes):
    native = "native_kernels" in v
    scope = ""
    if native:
        scope = " ".join(f'{n} {nodes[n]["module"]}' for n in v["fx"] if n in nodes)
        heading = "内核名称"
        yield '<h4>Torch 原生内核</h4>'
        yield f'<p>所属分区的 FX 节点 · {_e(", ".join(v["fx"]))}。采集结果只提供分区内的启动顺序。</p>'
    else:
        heading = "内核 · 设备源码与调度后 TIR"
        yield '<h4>算子融合</h4>'
    yield (f'<table class="launches" data-scope="{_e(scope)}"><tr><th>启动</th><th>FX 来源 / 算子 / 模块</th>'
           f'<th class="num">中位数 μs</th><th>{heading}</th></tr>')
    for launch in v["launches"]:
        kernel = launch["kernel"] or {}
        label = kernel.get("name", launch["primitive"])
        if native:
            badge, fx = "Torch", [_link("#" + v["directory"], "所属分区")]
        else:
            fx = []
            for n in dict.fromkeys(launch["fx"]):
                node = nodes.get(n, {})
                fx.append(" · ".join(_e(s) for s in (n, node.get("target"), node.get("module")) if s))
            badge = "融合 / 折叠" if len(fx) > 1 else "单节点" if fx else "未解析"
        anchor = f'{v["directory"]}-{launch["position"]}'
        time = f'{launch["median_us"]:.3f}' if "median_us" in launch else "—"
        yield (f'<tr id="{_e(anchor)}" class="item"><td>#{_e(launch["position"])}<br><small>{badge}</small></td>'
               f'<td>{"<br>".join(fx) or "—"}</td><td class="num">{time}</td>'
               f'<td><b>{_e(label)}</b> {_e(launch.get("schedule", ""))}<br>')
        if kernel and not native:
            yield _details("缓冲区形状与类型", kernel)
        if launch.get("source"):
            yield _link(launch["source"], "设备源码文件")
        if launch.get("tir"):
            yield _link(launch["tir"], "完整 TIR 文件")
        if launch.get("source_error"):
            yield f'<p class="warn">无法获取设备源码 · {_e(launch["source_error"])}</p>'
        if launch.get("source_text"):
            yield _details("展开设备源码", launch["source_text"])
        if launch.get("script"):
            yield _details("展开调度后 TIR", launch["script"])
        yield "</td></tr>"
    yield "</table>"


def _version(v, nodes):
    yield f'<p>{_strategy(v)}</p>'
    yield _details("输入规格", v["inputs"])
    labels = {"baseline": "融合前 Relax", "baseline_ir": "融合前完整 IR", "selected": "最终 Relax", "lowered": "调度前 IR"}
    for key, path in v["files"].items():
        yield _link(path, labels.get(key, key))
    for msg in v["warnings"]:
        if msg:
            yield f'<p class="warn">{_e(msg)}</p>'
    if v["launches"]:
        yield from _launches(v, nodes)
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
    yield ('<h2>编译阶段设备计算耗时 · 分区基线与最终方案</h2>'
           '<p>原始基线为融合前的 TileLang 方案。各分区按最新规格取 NPU 内核累计耗时中位数。'
           '合计包括实测选用 Torch 的分区，排除分区外调用，缺少样本时不计算合计。</p>')
    yield ('<table class="device"><tr><th>分区</th><th>基线 Kernel 数</th><th>最终 Kernel 数</th>'
           '<th>原始基线 μs</th><th>最终方案 μs</th><th>加速比</th></tr>')
    rows = list(summary["partitions"].items())
    if summary["total"]:
        rows.append(("合计", summary["total"]))
    for name, row in rows:
        title = _link("#" + name, name) if name in summary["partitions"] else name
        yield (f'<tr><td>{title}</td><td>{_e(row.get("baseline_kernels", "—"))}</td>'
               f'<td>{_e(row.get("selected_kernels", "—"))}</td>')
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
    yield '<header>TORCH · TILELANG　 /　 ASCEND</header><h1>调试报告</h1>'
    versions = [f'{name} {_e(data[key])}' for key, name in
                (("torch_version", "PyTorch"), ("torch_npu_version", "torch_npu"), ("tilelang_version", "TileLang")) if data.get(key)]
    if versions:
        yield '<p>' + '　·　'.join(versions) + '</p>'
    yield (f'<p>{len(calls)} 个 FX 调用　{len(parts)} 个分区　{len(calls)-len(owners)} 个分区外调用　'
           f'{_e(config["target"])}</p>')
    yield '<nav><input type="search" placeholder="搜索节点、模块、Kernel、原因、日志…" aria-label="搜索">'
    if data.get("run"):
        yield _link("#run", "运行信息")
        if data["run"].get("timings"):
            yield _link("#timings", "算子耗时")
    if parts:
        yield _link("#fusion", "分区融合")
    if data.get("log"):
        yield _link("#log", "运行日志")
    yield _link("#fx", "FX 与断点") + _link("#plans", "执行计划") + _link("report.json", "JSON") + "</nav>"
    for msg in (data.get("error"), data.get("fallback_reason")):
        if msg:
            yield f'<p class="warn">{_e(msg)}</p>'
    yield _details("编译配置", config)
    if data.get("run"):
        yield from _run(data["run"])
    if parts:
        yield from _partition_summary(parts)
    yield from _device_summary(data["device_summary"])
    yield '<h2 id="plans">执行计划</h2>'
    for name, p in parts.items():
        yield f'<section id="{_e(name)}"><h2>{_e(name)}</h2>'
        yield _link(name+".original.fx.py", "原始分区") + _link(name+".rewritten.fx.py", "改写后分区")
        yield _details("分区边界与改写", {k: v for k, v in p.items() if k != "versions"})
        if not p["versions"]:
            yield "<p>等待首次执行</p>"
        for i, v in enumerate(p["versions"]):
            count = _launch_count(v)
            launches = f' · {count} 次 Kernel 启动' if count is not None else ""
            yield f'<h3 id="{_e(v["directory"])}">规格 {i+1}{launches}</h3>'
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
    if data.get("log"):
        yield '<section id="log"><h2>运行日志</h2>'
        yield _link("run.log", "打开 run.log")
        yield '<pre>'
        for line in data["log"].splitlines(keepends=True):
            yield f'<span class="item">{_e(line)}</span>'
        yield '</pre></section>'


def render(data):
    return _HEAD + "".join(_sections(data)) + _END


_HEAD = """<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>TileLang · 调试报告</title><style>
*{box-sizing:border-box}body{margin:auto;padding:32px 4%;max-width:1550px;background:#f5f7fa;color:#182f45;font:14px/1.6 system-ui}
header,b{color:#07675e}header{letter-spacing:2px;font-weight:700}section{background:white;padding:18px 24px;border:1px solid #d8e1eb;
border-radius:12px;margin-bottom:24px}nav{position:sticky;top:0;background:#182f45;padding:12px;border-radius:8px;z-index:1}
nav a{color:#b1f6e6}a,summary{cursor:pointer;color:#08649a}a{margin-right:16px}input{width:42%;padding:9px;border:0;border-radius:4px;margin-right:16px}
table{border-collapse:collapse;table-layout:fixed;width:100%;margin:16px 0}td,th{padding:10px;border-bottom:1px solid #dae4ef;text-align:left;
vertical-align:top;overflow-wrap:anywhere}th{background:#eaf0f6}th:first-child{width:16%}th:last-child{width:42%}tr:hover{background:#f1faf8}tr:target{background:#cefae7}
pre{background:#102235;color:#d0f6ee;padding:12px;overflow:auto;max-height:60vh;font-size:13px}
#log pre{white-space:pre-wrap}
.warn{color:#893e08;background:#fff4de}details{margin:4px 0}[id]{scroll-margin-top:85px}
body{font-variant-numeric:tabular-nums;overflow-wrap:anywhere}nav{display:flex;align-items:center;white-space:nowrap;overflow-x:auto}
nav input{flex:1;min-width:210px}section{margin-top:16px}section h2:first-child{margin-top:0}
dl{display:grid;grid-template-columns:repeat(auto-fit,minmax(145px,1fr));gap:8px}
dl div{border-left:3px solid #39a798;background:#f1faf8;padding:8px 12px}dt,small{color:#536882}
dd{margin:0;font-size:17px;font-weight:600}h4{font-size:16px;margin:20px 0 6px}meter{width:100%;height:22px}
.speedup{font-size:16px}.speedup b{font-size:21px}
td.num,th.num{text-align:right}table{background:white}.device th:last-child{width:14%}
.fusion th:nth-child(5){width:24%}.fusion th:last-child{width:30%}.launches th:first-child{width:11%}
.launches th:nth-child(2){width:32%}.timings th:first-child{width:9%}.timings th:nth-child(2){width:32%}
.timings th:nth-child(3){width:27%}.timings th:last-child{width:18%}
@media(max-width:850px){body{padding:16px}section{padding:12px}table{display:block;overflow-x:auto}
td,th{min-width:96px;padding:7px}td:last-child{min-width:180px}td pre{max-width:65vw}}
</style><body>"""

_END = """<script>
const filter = document.querySelector('input');
document.querySelectorAll('a[href^="#"]').forEach(a => a.onclick = () => {
 if (a.hash !== '#log' && filter.value) { filter.value = ''; filter.dispatchEvent(new Event('input')); }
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
