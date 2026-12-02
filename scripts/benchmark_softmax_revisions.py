"""Measure compiled BF16 attention and Softmax in two revisions on one NPU.

    ASCEND_RT_VISIBLE_DEVICES=7 OMP_NUM_THREADS=1 taskset -c 112-115 \
        python scripts/benchmark_softmax_revisions.py --before c348d13 --output result.json
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from functools import partial
import hashlib
from importlib.metadata import version
from importlib.util import find_spec
import json
import multiprocessing
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
_CALLS = {}


def prepare(source, target):
    # Import the selected backend before Torch/Dynamo discovers installed plugins.
    sys.path.insert(0, str(source))
    import torch_tilelang
    import torch
    from transformer_workloads import compile_and_validate, make_workload

    if Path(torch_tilelang.__file__).resolve().parent != source / "torch_tilelang":
        raise RuntimeError("The worker did not load the requested source")
    torch.npu.set_device(0)
    torch.set_grad_enabled(False)
    config = torch_tilelang.GraphConfig(target=target, partition_policy="ordered", strict=True, fusion="off")
    workload = make_workload("attention", device="npu:0", dtype=torch.bfloat16, seed=0)
    reports = {}
    for scope, inputs in (("attention", workload.inputs), ("softmax", workload.probe_inputs)):
        compiled, reports[scope] = compile_and_validate(workload, config, probe=scope == "softmax")
        _CALLS[scope] = partial(compiled, *inputs)
    return torch.npu.get_device_name(0), reports


def measure(scope, method):
    from transformer_timing import _measure_round

    return _measure_round(_CALLS[scope], "npu:0", method)


def compare(target, sources, rounds):
    from transformer_timing import _paired_ratio, benchmark_callables

    cases = {"attention": {}, "softmax": {}}
    reports = {}
    with ExitStack() as stack:
        for name, source in sources.items():
            worker = stack.enter_context(ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")))
            device_name, reports[name] = worker.submit(prepare, source, target).result()
            for scope in cases:
                cases[scope][name] = (worker, scope)

        def timer(case, device, method):
            worker, scope = case
            return worker.submit(measure, scope, method).result()

        timing = benchmark_callables(cases, "npu:0", rounds, timer=timer)
    for scope in timing["scopes"].values():
        variants = scope["variants"]
        del scope["eager_over_compiled"]
        scope["before_over_after"] = {method: _paired_ratio(variants["before"], variants["after"], method) for method in ("event", "wall")}
    return device_name, {"graphs": reports, "timing": timing}


def source_hash(source):
    digest = hashlib.sha256()
    for path in sorted((source / "torch_tilelang").rglob("*.py")):
        digest.update(path.relative_to(source).as_posix().encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


def software_versions():
    versions = {name: version(name) for name in ("torch", "torch-npu", "tilelang")}
    cann = os.environ.get("ASCEND_TOOLKIT_HOME")
    manifests = {"driver": (Path("/usr/local/Ascend/driver/version.info"), "Version=")}
    if cann:
        manifests["cann_toolkit"] = (Path(cann) / (platform.machine() + "-linux") / "ascend_toolkit_install.info", "version=")
    for name, (path, prefix) in manifests.items():
        if path.is_file():
            versions[name] = next((line[len(prefix):] for line in path.read_text().splitlines() if line.startswith(prefix)), None)
    tilelang = Path(find_spec("tilelang").origin).resolve().parents[1]
    for name, path in (("tilelang_git", tilelang), ("tvm_git", tilelang / "3rdparty/tvm")):
        if (path / ".git").exists():
            versions[name] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=path, text=True).strip()
    return versions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", default="c348d13", help="Git baseline to compare with this working tree")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        baseline = subprocess.check_output(["git", "rev-parse", "--verify", args.before + "^{commit}"], cwd=ROOT, text=True).strip()
        archive = Path(directory) / "baseline.tar"
        subprocess.run(["git", "archive", "-o", str(archive), baseline, "src/torch_tilelang"], cwd=ROOT, check=True)
        shutil.unpack_archive(archive, directory)
        sources = {"before": Path(directory) / "src", "after": ROOT / "src"}
        result = {
            "baseline": baseline, "package_source_sha256": {name: source_hash(path) for name, path in sources.items()},
            "dtype": "bfloat16", "seed": 0, "attention_inputs": [[4, 128, 64], [4, 64, 128], [4, 128, 64]],
            "softmax_input": [4, 128, 128], "partition_policy": "ordered", "fusion": "off",
            "device": "npu:0", "visible_devices": os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
            "cpu_affinity": sorted(os.sched_getaffinity(0)), "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
            "python": platform.python_version(), "versions": software_versions(),
            "backends": {},
        }
        for target in ("ascendc", "pto"):
            result["device_name"], result["backends"][target] = compare(target, sources, args.rounds)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
