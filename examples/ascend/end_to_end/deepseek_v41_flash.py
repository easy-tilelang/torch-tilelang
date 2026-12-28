"""在单张昇腾卡上运行微缩图文生成，逐步对照主模型和草稿模型。

    python examples/ascend/end_to_end/deepseek_v41_flash.py
    python examples/ascend/end_to_end/deepseek_v41_flash.py --debug
    python examples/ascend/end_to_end/deepseek_v41_flash.py --benchmark
"""

from collections import Counter

import torch

if __package__:
    from . import _common, _request_benchmark
    from ._deepseek_v41_flash.inputs import make_model, make_prompt
else:
    import _common
    import _request_benchmark
    from _deepseek_v41_flash.inputs import make_model, make_prompt


def capture_reports(options):
    """保留实际提交给 TileLang 的各张 FX 图的执行报告。"""
    if options["backend"] != "tilelang":
        return options, None
    from torch_tilelang import make_backend

    backend = make_backend()
    reports = []

    def capture(graph, inputs, **kwargs):
        run = backend(graph, inputs, **kwargs)
        reports.append(run.graph_report)
        return run

    return dict(options, backend=capture), reports


def compile_decode(model, options):
    """预填充完成后，只编译两种解码路径中反复执行的无状态计算。"""
    options, reports = capture_reports(options)
    for layer in (*model.layers, *model.mtp):
        layer.prepare.compile(**options)
    return reports


def kernel_calls(reports):
    # 纯视图计划也会增加 compiled_calls。只统计实际执行内核的分区调用。
    return sum(p.compiled_calls for graph in reports for p in graph.partitions if p.kernel_count)


def report_coverage(reports):
    parts = [part for graph in reports for part in graph.partitions]
    targets = sorted({p.target_backend for p in parts if p.compiled_calls and p.kernel_count})
    print(
        f"TileLang {', '.join(targets)}  |  图 {len(reports)}  |  分区 {len(parts)}"
        f"  |  计划内核数 {sum(p.kernel_count for p in parts)}  |  启动内核的分区调用 {kernel_calls(reports)}"
        f"  |  分区外节点 {sum(len(g.native_nodes) for g in reports)}  |  分区回退次数 {sum(p.fallback_calls for p in parts)}"
    )
    for reason, count in Counter(g.fallback_reason for g in reports if g.fallback_reason).items():
        print(f"整图回退 {count} 张  |  {reason}")
    for part in parts:
        if part.fallback_reason:
            print(f"{part.name} 回退  {part.fallback_reason}")


def active_cache(model, length):
    """仅取当前请求已写入且后续会读取的缓存，排除未用页和已完成的压缩组。"""
    cache = {"engram": model.engram_hash.cache[:, :length]}
    for name, layers in (("main", model.layers), ("draft", model.mtp)):
        for i, layer in enumerate(layers):
            attn = layer.attn
            key = f"{name}.{i}"
            cache[f"{key}.window"] = attn.window_kv_cache[:, :length]
            if attn.is_kv_source:
                groups, tail = divmod(length, attn.compress_ratio)
                cache[f"{key}.kv"] = attn.compress_kv_cache[:, :groups]
                cache[f"{key}.index"] = attn.indexer.k_cache[:, :groups]
                if tail:
                    cache[f"{key}.pending_kv"] = attn.compressor.kv_state[:, :tail]
                    cache[f"{key}.pending_score"] = attn.compressor.score_state[:, :tail]
    return cache


def check_execution(reports, previous, pos, role):
    calls = kernel_calls(reports)
    if calls == previous:
        report_coverage(reports)
        raise RuntimeError(f"位置 {pos} {role}未执行 TileLang 内核")
    return calls


def _prefill(model, prompt):
    token, logits, hidden = model(**prompt)
    model.forward_spec(token, hidden, 0)  # 草稿模型预填充只写入缓存。
    return {"token": token, "logits": logits, **active_cache(model, prompt["input_ids"].size(1))}


def _decode(model, token, pos, reports):
    calls = kernel_calls(reports) if reports is not None else 0
    token, logits, hidden = model(token[:, None], pos)
    if reports is not None:
        calls = check_execution(reports, calls, pos, "主模型")
    ids, draft_logits, confidence = model.forward_spec(token, hidden, pos)
    if reports is not None:
        check_execution(reports, calls, pos, "草稿模型")
    return {"token": token, "logits": logits, "draft_ids": ids, "draft_logits": draft_logits, "confidence": confidence}


def generate(model, prompt, options=None):
    """每路从自身生成的 token 继续解码。返回的缓存视图在下一步前有效。"""
    length = prompt["input_ids"].size(1)
    result = _prefill(model, prompt)
    yield 0, result

    reports = compile_decode(model, options) if options else None
    for pos in (length, length + 1):
        result = _decode(model, result["token"], pos, reports)
        yield pos, {**result, **active_cache(model, pos + 1)}

    if reports is not None:
        report_coverage(reports)


def _check_outputs(pos, result):
    logits = result["logits"]
    if not torch.isfinite(logits).all() or not logits.any():
        raise AssertionError(f"位置 {pos} 的 logits 非有限或全零")
    if pos and not (torch.isfinite(result["draft_logits"]).all() and torch.isfinite(result["confidence"]).all()):
        raise AssertionError(f"位置 {pos} 的草稿输出含非有限值")


@torch.inference_mode()
def run(device, args):
    if getattr(args, "benchmark", False):
        return _benchmark_decode(device, args)
    with _common.model_report(args, "图文生成") as metrics, _common.tuning_scope(args.backend):
        metrics["设备"] = f"{torch.npu.get_device_name(device)} ({device})"
        run_generation(device, args, metrics)


def run_generation(device, args, metrics):
    options = _common.compile_options(args)
    # 两个实例从同一 CPU 随机序列初始化，各自拥有独立的 KV 和 Engram 状态。
    torch.manual_seed(41)
    model = make_model(device)
    prompt = make_prompt(device)
    if options:
        torch.manual_seed(41)
        reference = generate(make_model(device), prompt)

    max_error = 0.0
    for pos, result in generate(model, prompt, options):
        _check_outputs(pos, result)
        logits = result["logits"]
        if options:
            _, expected = next(reference)
            torch.testing.assert_close(
                result, expected, rtol=1e-4, atol=1e-5,
                msg=lambda detail: f"位置 {pos} 数值校验失败\n{detail}",
            )
            max_error = max(max_error, (logits - expected["logits"]).abs().max().item())
        draft = f"  |  草稿 {result['draft_ids'][0, 1:].tolist()}" if pos else ""
        print(f"位置 {pos}  |  logits {tuple(logits.shape)}  |  生成 token {result['token'].item()}{draft}", flush=True)

    if options:
        metrics["数值校验"] = f"主模型 logits 最大绝对误差 {max_error:.2e}  |  数值校验通过"
        print(f"{args.backend}  |  {metrics['数值校验']}")


def _benchmark_decode(device, args):
    """先各自执行原生预填充，再从相同状态开始每轮解码。"""
    torch.manual_seed(41)
    eager = make_model(device)
    prompt = make_prompt(device)
    length = prompt["input_ids"].size(1)
    torch.manual_seed(41)
    model = make_model(device)
    runners = {"eager": eager, "compiled": model}
    initial = {mode: _prefill(runner, prompt) for mode, runner in runners.items()}
    _check_outputs(0, initial["eager"])
    torch.testing.assert_close(initial["compiled"], initial["eager"], rtol=1e-4, atol=1e-5)
    # 包括非持久的 KV、压缩器待处理状态、索引和 Engram 缓存，均在采集外恢复。
    snapshots = {mode: [(b, b.clone()) for b in runner.buffers()] for mode, runner in runners.items()}
    expected = {}
    token = initial["eager"]["token"]
    for pos in (length, length + 1):
        result = _decode(eager, token, pos, None)
        _check_outputs(pos, result)
        token = result["token"]
        expected[pos] = {**result, **{k: v.clone() for k, v in active_cache(eager, pos + 1).items()}}

    reports = compile_decode(model, _common.compile_options(args))

    def request(mode, invoke):
        for buf, saved in snapshots[mode]:
            buf.copy_(saved)
        runner = runners[mode]
        token = initial[mode]["token"]
        for pos, reference in expected.items():
            result = invoke(_decode, runner, token, pos, reports if mode == "compiled" else None)
            token = result["token"]
            torch.testing.assert_close({**result, **active_cache(runner, pos + 1)}, reference, rtol=1e-4, atol=1e-5)

    print("仅测两步解码，每步包含主模型和草稿模型，不含图文预填充。", flush=True)
    _request_benchmark.benchmark(args, request, reports, prefill=length, decode_steps=len(expected), include_prefill=False)
    report_coverage(reports)


if __name__ == "__main__":
    parser = _common.inference_parser("在昇腾上运行微缩图文生成。--benchmark 仅测主模型和草稿模型的两步解码，不含预填充。")
    args = _common.resolve_modes(parser, parser.parse_args())
    device = _common.init_device(args.device)
    print(f"{torch.npu.get_device_name(device)} ({device})  |  batch_size=1  |  {args.backend or 'Eager'}", flush=True)
    run(device, args)
