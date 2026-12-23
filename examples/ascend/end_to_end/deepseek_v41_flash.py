"""在单张昇腾卡上运行微缩图文生成，逐步对照主模型和草稿模型。

    python examples/ascend/end_to_end/deepseek_v41_flash.py
    python examples/ascend/end_to_end/deepseek_v41_flash.py --backend=tilelang --debug
"""

from collections import Counter

import torch

if __package__:
    from . import _common
    from ._deepseek_v41_flash.inputs import make_model, make_prompt
else:
    import _common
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


def generate(model, prompt, options=None):
    """每路从自身生成的 token 继续解码。返回的缓存视图在下一步前有效。"""
    length = prompt["input_ids"].size(1)
    token, logits, hidden = model(**prompt)
    model.forward_spec(token, hidden, 0)  # 草稿模型预填充只写入缓存。
    yield 0, {"token": token, "logits": logits, **active_cache(model, length)}

    reports = compile_decode(model, options) if options else None
    calls = 0
    for pos in (length, length + 1):
        token, logits, hidden = model(token[:, None], pos)
        if reports is not None:
            calls = check_execution(reports, calls, pos, "主模型")
        ids, draft_logits, confidence = model.forward_spec(token, hidden, pos)
        if reports is not None:
            calls = check_execution(reports, calls, pos, "草稿模型")
        yield pos, {
            "token": token, "logits": logits, "draft_ids": ids,
            "draft_logits": draft_logits, "confidence": confidence,
            **active_cache(model, pos + 1),
        }

    if reports is not None:
        report_coverage(reports)


@torch.inference_mode()
def run(device, args):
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
        logits = result["logits"]
        if not torch.isfinite(logits).all() or not logits.any():
            raise AssertionError(f"位置 {pos} 的 logits 非有限或全零")
        if pos and not (torch.isfinite(result["draft_logits"]).all() and torch.isfinite(result["confidence"]).all()):
            raise AssertionError(f"位置 {pos} 的草稿输出含非有限值")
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


if __name__ == "__main__":
    args = _common.inference_parser("在昇腾上运行微缩图文预填充、两步解码和草稿前向").parse_args()
    device = _common.init_device(args.device)
    print(f"{torch.npu.get_device_name(device)} ({device})  |  batch_size=1  |  {args.backend or 'Eager'}", flush=True)
    run(device, args)
