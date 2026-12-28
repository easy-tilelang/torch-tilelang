"""独立测量三层 DSpark 草稿网络，主模型仅用于准备输入。

    python examples/ascend/end_to_end/deepseek_v41_draft.py --backend=tilelang
    python examples/ascend/end_to_end/deepseek_v41_draft.py --backend=tilelang --decode-steps 16
    python examples/ascend/end_to_end/deepseek_v41_draft.py --debug
    python examples/ascend/end_to_end/deepseek_v41_draft.py --benchmark
"""

from functools import partial
from statistics import median

import torch

if __package__:
    from . import _common, _request_benchmark, deepseek_v41_flash as flash
else:
    import _common
    import _request_benchmark
    import deepseek_v41_flash as flash


WARMUP = _request_benchmark.WARMUPS
ROUNDS = 9


def make_request(device, decode_steps=2):
    """保留草稿网络和主模型逐步产生的输入，释放视觉编码器和主干。"""
    model = flash.make_model(device)
    prompt = flash.make_prompt(device)
    length = prompt["input_ids"].size(1)
    limit = model.max_seq_len - length - model.mtp[0].block_size
    if not 1 <= decode_steps <= limit:
        raise ValueError(f"当前提示和草稿块长度要求 --decode-steps 在 1 到 {limit} 之间")
    token, _, hidden = model(**prompt)
    steps = [(token, hidden, 0)]
    for pos in range(length, length + decode_steps):
        token, _, hidden = model(token[:, None], pos)
        steps.append((token, hidden, pos))
    return model.mtp, steps


def _prepare_decode(draft, steps):
    """在计时前准备位置和窗口索引，让两条路径复用相同张量。"""
    window = draft[0].attn.window_size
    indices = {}
    inputs = {}
    for ids, _, pos in steps[1:]:
        # 窗口填满后，所有位置都使用同一组注意力索引。
        valid = min(window, pos + 1)
        if valid not in indices:
            indices[valid] = draft.decode_indices(ids, pos)
        positions = torch.arange(pos, pos + 1 + draft[0].block_size, device=ids.device)
        inputs[pos] = positions, indices[valid]
    return inputs


def _runner(prefill, decode, inputs):
    def run(ids, hidden, pos):
        if pos == 0:
            return prefill(ids, hidden, pos)
        return decode(ids, hidden, *inputs[pos])

    return run


def compile_draft(draft, steps, options, *, prepared=None):
    """分开捕获预填充和解码。专家路由依赖运行时的 token，允许解码分图。"""
    prefill = torch.compile(draft, **options)
    decode = torch.compile(draft.run_layers, **dict(options, fullgraph=False))
    return _runner(prefill, decode, _prepare_decode(draft, steps) if prepared is None else prepared)


def measure_step(run, inputs):
    """保留按后端直接测速和跨版本脚本使用的返回格式。"""
    output, record = _request_benchmark.measure_step(run, inputs)
    return output, _request_benchmark.kernel_names(record), record["compute_ms"]


def replay(draft, steps, run, *, sequences=None, reports=None):
    """每次从空缓存开始。快照、清零和校验都在采集区间外。"""
    windows = [layer.attn.window_kv_cache for layer in draft]
    for window in windows:
        window.zero_()
    results, times = [], []
    calls = flash.kernel_calls(reports) if reports is not None else 0
    for inputs in steps:
        if sequences is None:
            output = run(*inputs)
        else:
            output, names, ms = measure_step(run, inputs)
            pos = inputs[-1]
            if sequences.setdefault(pos, names) != names:
                raise RuntimeError(f"位置 {pos} 的内核启动序列发生变化，无法比较耗时")
            times.append(ms)
        if reports is not None:
            calls = flash.check_execution(reports, calls, inputs[-1], "草稿模型")
        results.append((output, tuple(window.clone() for window in windows)))
    return results, times


def print_timings(backend, samples, sequences):
    method = f"各预热 {WARMUP} 次，交替采集 {ROUNDS} 轮，取计算内核累计耗时中位数"
    print(f"Draft 整网 Device  |  {method}")
    metrics = {"设备计时": method}
    steps = len(samples[0][0]) - 1
    decode_label = "两步解码" if steps == 2 else f"{steps} 步解码"
    for label, stages in [("预填充", slice(1)), (decode_label, slice(1, None)), ("整网合计", slice(None))]:
        times = [median(sum(row[stages]) for row in rows) for rows in samples]
        counts = [sum(len(names) for names in list(seq.values())[stages]) for seq in sequences]
        metrics[label] = (
            f"Eager {times[0]:.3f} ms ({counts[0]} 次启动)"
            f"  |  {backend} {times[1]:.3f} ms ({counts[1]} 次启动)  |  加速比 {times[0] / times[1]:.3f}×"
        )
        print(f"{label}  |  {metrics[label]}")
    return metrics


@torch.inference_mode()
def run(device, args):
    torch.manual_seed(41)
    draft, steps = make_request(device, args.decode_steps)
    expected, _ = replay(draft, steps, draft)
    for (_, _, pos), (output, _) in zip(steps, expected):
        if pos:
            ids, logits, confidence = output
            if not (torch.isfinite(logits).all() and torch.isfinite(confidence).all()):
                raise AssertionError(f"位置 {pos} 的草稿输出含非有限值")
            print(f"位置 {pos}  |  草稿 {ids[0, 1:].tolist()}  |  logits {tuple(logits.shape)}", flush=True)

    options = _common.compile_options(args)
    if not options:
        return
    if getattr(args, "benchmark", False):
        return _paired_benchmark(draft, steps, expected, options, args)
    with _common.model_report(args, "Draft 草稿网络") as metrics:
        metrics["设备"] = f"{torch.npu.get_device_name(device)} ({device})"
        metrics["输入"] = f"batch_size=1，预填充 {steps[0][1].size(1)} 个位置，连续解码 {len(steps) - 1} 步"
        metrics.update(benchmark(draft, steps, expected, options, args.backend))
        metrics["数值校验"] = "草稿 token、logits、置信度和逐层 KV 缓存校验通过"


def _paired_benchmark(draft, steps, expected, options, args):
    options, reports = flash.capture_reports(options)
    prepared = _prepare_decode(draft, steps)
    runners = {
        "eager": _runner(draft, draft.run_layers, prepared),
        "compiled": compile_draft(draft, steps, options, prepared=prepared),
    }

    def request(mode, invoke):
        run = partial(invoke, runners[mode])
        actual, _ = replay(draft, steps, run, reports=reports if mode == "compiled" else None)
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)

    _request_benchmark.benchmark(
        args, request, reports, prefill=steps[0][1].size(1), decode_steps=len(steps) - 1, include_prefill=True,
    )
    flash.report_coverage(reports)


def benchmark(draft, steps, expected, options, backend):
    from torch_tilelang.compat.profiler import profiling_active

    debug = (options.get("options") or {}).get("debug")
    if not debug and profiling_active():
        raise RuntimeError("已有性能采集器正在运行，请关闭后再测量 Draft 整网")
    options, reports = flash.capture_reports(options)
    compiled = compile_draft(draft, steps, options)
    runners = (draft, compiled)
    with _common.tuning_scope(backend):
        for i in range(1 if debug else WARMUP):
            if i:
                replay(draft, steps, draft)
            actual, _ = replay(draft, steps, compiled, reports=reports)
            torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
    print(f"{backend}  |  草稿 token、logits、置信度和逐层 KV 缓存校验通过", flush=True)
    if debug:
        flash.report_coverage(reports)
        return {}

    samples = ([], [])
    sequences = ({}, {})
    graphs = len(reports) if reports is not None else 0
    for i in range(ROUNDS):
        for index in (i % 2, 1 - i % 2):
            actual, times = replay(draft, steps, runners[index], sequences=sequences[index], reports=reports if index else None)
            torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
            samples[index].append(times)
    if reports is not None:
        flash.report_coverage(reports)
        if len(reports) != graphs:
            raise RuntimeError("测量期间发生了新的图编译，无法比较耗时")
    return print_timings(backend, samples, sequences)


if __name__ == "__main__":
    parser = _common.inference_parser("独立测量草稿模型相对 Eager 的整网 Device 加速比")
    parser.add_argument("--decode-steps", type=int, default=2, help="连续解码步数，默认为 2")
    args = _common.resolve_modes(parser, parser.parse_args())
    device = _common.init_device(args.device)
    print(f"{torch.npu.get_device_name(device)} ({device})  |  batch_size=1  |  {args.backend or 'Eager'}", flush=True)
    run(device, args)
