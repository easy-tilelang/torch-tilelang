"""Offline reports keep measured launches separate from partition details."""

from torch_tilelang.debug.html import render


def _report(*versions):
    nodes = [dict(name=n, op="call_function", target=f"torch.{n}", module="", inputs=[], tensor=None, source="")
             for n in ("add", "relu")]
    part = dict(nodes={"add": ["add"], "relu": ["relu"]}, versions=versions)
    return dict(model="example", graph_hash="1234", graph_digest="123456", created_at="", config={"target": "ascend"},
                partitions={"p": part}, nodes=nodes, native_nodes=[], device_summary={"partitions": {}, "total": None})


def _version(index, **fields):
    return dict(dict(directory=f"p-{index}", inputs=[], events=[], warnings=[], files={}, launches=[]), **fields)


def _run(**fields):
    return dict(backend="tilelang", device="npu:0", batch_size=32, dtype="float32", metrics={"校验": "通过 <&>"}, **fields)


def test_fused_launch_links_timing_source_and_ir_without_splitting_time():
    launch = dict(position=1, primitive="fused", fx=["add", "relu"], kernel={"name": "fused_01"}, median_us=4.25,
                  source="p-0/launch.asc", source_text='x < y && "</pre><script>bad()</script>"',
                  tir="p-0/launch.tir.txt", script="T.evaluate(x < 3)")
    version = _version(0, launches=[launch], strategy="FuseOps + FuseTIR", selected_plan=2,
                       files={"baseline_ir": "p-0/baseline.ir.txt"}, device=dict(baseline_kernels=2, selected_kernels=1))
    data = _report(version)
    eager = [dict(name="same", median_us=t, samples_ms=[t / 1000]) for t in (4.0, 4.5)]
    compiled = dict(name="fused_01", median_us=4.25, samples_ms=[0.00425], partition="p", anchor="p-0-1", fx=launch["fx"])
    data["device_summary"]["partitions"]["p"] = dict(baseline_kernels=2, selected_kernels=1, baseline_us=6.0,
                                                     selected_us=4.0, speedup=1.5)
    data["run"] = _run(speedup=2.0, timings={
        "Eager": dict(median_us=8.5, samples_ms=[0.0085], kernels=eager),
        "TileLang": dict(median_us=4.25, samples_ms=[0.00425], kernels=[compiled]),
    })
    html = render(data)
    assert "通过 &lt;&amp;&gt;" in html
    assert "<h1>调试报告</h1>" in html
    assert "FX 图实测 · Eager 与 TileLang" in html and "2.000×" in html
    assert "编译阶段设备计算耗时 · 分区基线与最终方案" in html and "1.50×" in html
    assert html.count("<td>same</td>") == 2
    assert 'href="#p-0-1">fused_01' in html and 'id="p-0-1"' in html
    assert '<td>2</td><td>2</td><td>1</td>' in html and 'href="#p-0-1">#1 · add + relu' in html
    assert 'href="p-0/baseline.ir.txt"' in html and 'href="p-0/launch.asc"' in html and 'href="p-0/launch.tir.txt"' in html
    assert "x &lt; y &amp;&amp;" in html and "<script>bad()" not in html and "T.evaluate(x &lt; 3)" in html
    assert "无法拆分" in html and html.count('class="num">4.250</td>') == 2


def test_native_partition_shows_measured_count_without_claiming_fusion_or_source():
    native = _version(0, fx=["add", "relu"], strategy="Torch 原生分区", native_kernels=1,
                      launches=[dict(position=1, primitive=None, fx=[], kernel={"name": "activation"})],
                      device=dict(baseline_kernels=2, selected_kernels=1))
    data = _report(native)
    data["device_summary"]["partitions"]["p"] = dict(baseline_kernels=2, selected_kernels=1, baseline_us=6.0,
                                                     selected_us=4.0, speedup=1.5)
    html = render(data)
    assert "包括实测选用 Torch 的分区" in html
    assert "<td>2</td><td>2</td><td>1</td><td>—</td><td>Torch 原生分区" in html
    assert "规格 1 · 1 次 Kernel 启动" in html and 'href="#p-0">所属分区' in html
    assert "缓冲区形状与类型" not in html and "设备源码文件" not in html and "完整 TIR 文件" not in html


def test_no_run_keeps_old_launches_and_distinguishes_zero_launch_plan_from_fallback():
    old = _version(0, events=[dict(stage="baseline", kernels=1)], selected_plan=1,
                   launches=[dict(position=1, primitive="add_relu", kernel=None, fx=["add", "relu"])])
    empty = _version(1, events=[dict(stage="baseline", kernels=0)], selected_plan=1, views=["relu"])
    fallback = _version(2, events=[dict(stage="final", fallback="layout <unknown>")])
    html = render(_report(old, empty, fallback))
    assert 'id="run"' not in html and 'id="timings"' not in html
    assert 'href="#p-0-1">add_relu' in html and 'href="#p-1"' in html and 'id="p-1"' in html
    assert '<td>2</td><td>0</td><td>0</td>' in html and '<td>2</td><td>—</td><td>—</td>' in html
    assert "回退到 PyTorch · layout &lt;unknown&gt;" in html
    assert "等待首次执行" in render(_report())


def test_unavailable_source_and_timings_show_reasons_without_speedup():
    launch = dict(position=1, primitive="fused", kernel=None, fx=["add", "relu"], source_error="tool <error>")
    data = _report(_version(0, launches=[launch], selected_plan=1))
    data["run"] = _run(timings={}, timing_error="missing <kernel>")
    html = render(data)
    assert "tool &lt;error&gt;" in html and "missing &lt;kernel&gt;" in html
    assert "加速比" not in html and "设备源码文件" not in html
    data["run"] = _run()
    assert "未启用性能测量" not in render(data)


def test_log_links_to_file_and_filters_escaped_lines_independently():
    data = _report()
    html = render(data)
    assert 'href="#log"' not in html and 'href="run.log"' not in html
    data["log"] = "编译 <add> & relu\n</pre><script>bad()</script>"
    html = render(data)
    assert 'href="#log">运行日志</a>' in html and 'id="log"' in html and 'href="run.log"' in html
    assert '<span class="item">编译 &lt;add&gt; &amp; relu\n</span>' in html
    assert '<span class="item">&lt;/pre&gt;&lt;script&gt;bad()&lt;/script&gt;</span>' in html
    assert "<script>bad()" not in html
