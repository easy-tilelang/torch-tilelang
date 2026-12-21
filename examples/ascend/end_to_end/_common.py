"""昇腾整网推理示例共用的命令行参数、设备设置和编译入口。"""

import argparse

import torch


def inference_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--device", default="npu:0", help="可见的逻辑设备，默认 npu:0")
    parser.add_argument("--backend", nargs="?", const="", default="", type=str.strip, metavar="NAME",
                        help="torch.compile 后端，如 tilelang、npugraph_ex，省略或留空时使用 Eager")
    parser.add_argument("--debug", nargs="?", const=True, default=False, metavar="DIR",
                        help="生成 TileLang 调试报告，默认目录为 torch_tilelang_debug")
    return parser


def setup_device(name, batch_size):
    import torch_npu  # noqa: F401 - 注册 NPU 设备

    if not torch.npu.is_available():
        raise SystemExit("未检测到可用的昇腾 NPU，请检查 torch_npu 和设备可见性。")
    device = torch.device(name)
    if device.type != "npu":
        raise SystemExit("--device 需要指定 NPU，例如 npu:0")
    torch.npu.set_device(device)
    torch.npu.matmul.allow_hf32 = False  # 使用 FP32 精度对照推理结果
    torch.set_num_threads(2)
    print(f"{torch.npu.get_device_name(device)} ({device})  |  batch={batch_size}  |  正在准备推理数据和权重…", flush=True)
    return device


def compile_model(model, args):
    """选择 Eager 时返回 None，调用方只需计算一次原生结果。"""
    backend = args.backend or "eager"
    options = None
    if args.debug:
        if backend in ("tilelang", "torch_tilelang_ascend"):
            options = {"debug": args.debug}
        else:
            print(f"--debug 仅适用于 TileLang，继续使用 {backend}，跳过调试报告。")
    if backend == "eager":
        return None
    return torch.compile(model, backend=backend, fullgraph=True, dynamic=False, options=options)
