"""昇腾整网示例共用的推理、逐批校验和结果汇总。"""

import argparse
from contextlib import nullcontext

import torch


def _positive_int(value):
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("需要是正整数") from None
    if number < 1:
        raise argparse.ArgumentTypeError("需要是正整数")
    return number


def inference_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--device", default="npu:0", help="可见的逻辑设备，默认 npu:0")
    parser.add_argument("--backend", nargs="?", const="", default="", type=str.strip, metavar="NAME",
                        help="torch.compile 后端，如 tilelang、npugraph_ex，省略或留空时使用 Eager")
    parser.add_argument("--debug", nargs="?", const=True, default=False, metavar="DIR",
                        help="生成 TileLang 调试报告，默认目录为 torch_tilelang_debug")
    return parser


def parse_args(description, argv=None):
    parser = inference_parser(description)
    parser.add_argument("--batch-size", type=_positive_int, default=256, help="每批推理样本数，默认 256")
    parser.add_argument("--num-batches", type=_positive_int, default=4, help="推理批次数，默认 4")
    return parser.parse_args(argv)


def init_device(name):
    import torch_npu  # noqa: F401 - 注册 NPU 设备

    if not torch.npu.is_available():
        raise SystemExit("未检测到可用的昇腾 NPU，请检查 torch_npu 和设备可见性。")
    device = torch.device(name)
    if device.type != "npu":
        raise SystemExit("--device 需要指定 NPU，例如 npu:0")
    torch.npu.set_device(device)
    torch.npu.matmul.allow_hf32 = False  # 使用 FP32 精度对照推理结果
    torch.set_num_threads(2)
    return device


def setup_device(args):
    device = init_device(args.device)
    print(
        f"{torch.npu.get_device_name(device)} ({device})  |  batch_size={args.batch_size}"
        f"  |  batches={args.num_batches}  |  samples={args.batch_size * args.num_batches}",
        flush=True,
    )
    return device


def compile_options(args):
    """选择 Eager 时返回 None，调用方只需计算一次原生结果。"""
    backend = args.backend or "eager"
    options = None
    if args.debug:
        if backend == "tilelang":
            options = {"debug": args.debug}
        else:
            print(f"--debug 仅适用于 TileLang，继续使用 {backend}，跳过调试报告。")
    if backend == "eager":
        return None
    return dict(backend=backend, fullgraph=True, dynamic=False, options=options)


def tuning_scope(backend):
    """同一轮推理按需复用选优采集器，在独立测速前退出。"""
    if backend == "tilelang":
        from torch_tilelang import tuning_session

        return tuning_session()
    return nullcontext()


def model_report(args, title):
    """多图推理只生成一个整网入口，其他运行方式无需加载编译后端。"""
    if args.backend == "tilelang" and args.debug:
        from torch_tilelang.debug import model_report

        return model_report(title)
    return nullcontext({})


@torch.inference_mode()
def run_inference(model, batches, args, evaluate, *, atol):
    """每批提供一组位置参数。逐批校验，将 CPU 输出交给示例计算整体指标。"""
    options = compile_options(args)
    compiled = torch.compile(model, **options) if options else None
    outputs, references = [], []
    max_error = 0.0
    with tuning_scope(args.backend):
        for batch, inputs in enumerate(batches, 1):
            expected = model(*inputs).cpu()
            if compiled is None:
                outputs.append(expected)
                continue
            actual = compiled(*inputs).cpu()
            torch.testing.assert_close(
                actual, expected, rtol=1e-4, atol=atol,
                msg=lambda detail: f"第 {batch} 批数值校验失败\n{detail}",
            )
            max_error = max(max_error, (actual - expected).abs().max().item())
            outputs.append(actual)
            references.append(expected)

    metrics = evaluate(torch.cat(outputs), torch.cat(references) if references else None)
    fields = [args.backend if compiled is not None else "Eager"]
    fields.extend(f"{key} {value}" for key, value in metrics.items())
    if compiled is not None:
        fields.extend((f"最大绝对误差 {max_error:.2e}", "数值校验通过"))
    print("  |  ".join(fields))
