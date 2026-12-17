"""Measure a BF16 Transformer subgraph and its activation in two revisions on one NPU.

    ASCEND_RT_VISIBLE_DEVICES=7 OMP_NUM_THREADS=1 taskset -c 112-115 \
        python scripts/benchmark_transformer_revisions.py --workload ffn --before 9386f7e --output result.json
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from functools import partial
import hashlib
from importlib.metadata import version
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


def _worker_config(config_type, target):
    # Older revisions need ordered partitioning to populate the FX targets checked before timing.
    if hasattr(config_type, "partition_policy"):
        policy = {"partition_policy": "ordered", "strict": True, "fusion": "off"}
        return config_type(target=target, **policy), policy
    # Both workers must exercise compiled kernels for attribution.
    options = {"compare_native": False} if hasattr(config_type, "compare_native") else {}
    return config_type(target=target, **options), {"partition_policy": "ordered", "fusion": "auto", **options}


def prepare(source, target, workload_name, revision):
    # Import the selected backend before Torch/Dynamo discovers installed plugins.
    sys.path.insert(0, str(source))
    import torch_tilelang
    import torch
    from transformer_workloads import compile_and_validate, make_workload

    if Path(torch_tilelang.__file__).resolve().parent != source / "torch_tilelang":
        raise RuntimeError("The worker did not load the requested source")
    torch.npu.set_device(0)
    torch.set_grad_enabled(False)
    config, policy = _worker_config(torch_tilelang.GraphConfig, target)
    workload = make_workload(workload_name, device="npu:0", dtype=torch.bfloat16, seed=0)
    native_gelu = workload_name == "ffn" and revision == "before"
    reports = {}
    compiled, reports[workload_name] = compile_and_validate(workload, config, native_gelu=native_gelu)
    _CALLS[workload_name] = partial(compiled, *workload.inputs)
    if native_gelu:
        # The old FFN runs Torch GELU directly between the two compiled projections.
        probe = workload.probe_model
        reports[workload.probe_name] = {"execution": "torch_eager", "graphs": []}
    else:
        probe, reports[workload.probe_name] = compile_and_validate(workload, config, probe=True)
    _CALLS[workload.probe_name] = partial(probe, *workload.probe_inputs)
    shapes = {
        workload_name + "_inputs": [list(value.shape) for value in workload.inputs],
        workload.probe_name + "_input": list(workload.probe_inputs[0].shape),
    }
    return torch.npu.get_device_name(0), shapes, reports, software_versions(), policy


def measure(scope, method):
    from transformer_timing import _measure_round

    return _measure_round(_CALLS[scope], "npu:0", method)


def compare(target, sources, rounds, workload_name, *, versions):
    from transformer_timing import _paired_ratio, benchmark_callables

    cases = {}
    reports = {}
    policies = {}
    with ExitStack() as stack:
        for name, source in sources.items():
            print(f"{target}: validating {name} {workload_name}", flush=True)
            worker = stack.enter_context(ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")))
            prepared = worker.submit(prepare, source, target, workload_name, name).result()
            device_name, shapes, reports[name], loaded, policies[name] = prepared
            # The report has one environment for both revisions and both backends.
            if not versions:
                versions.update(loaded)
            elif versions != loaded:
                raise RuntimeError(f"Inconsistent software versions for {target}/{name}: expected {versions}, got {loaded}")
            for scope in reports[name]:
                cases.setdefault(scope, {})[name] = (worker, scope)

        def timer(case, device, method):
            worker, scope = case
            return worker.submit(measure, scope, method).result()

        print(f"{target}: starting {rounds} paired timing rounds", flush=True)
        timing = benchmark_callables(cases, "npu:0", rounds, timer=timer)
    for scope in timing["scopes"].values():
        variants = scope["variants"]
        del scope["eager_over_compiled"]
        scope["before_over_after"] = {method: _paired_ratio(variants["before"], variants["after"], method) for method in ("event", "wall")}
    return device_name, shapes, {"policies": policies, "graphs": reports, "timing": timing}


def source_hash(source):
    digest = hashlib.sha256()
    for path in sorted((source / "torch_tilelang").rglob("*.py")):
        digest.update(path.relative_to(source).as_posix().encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


def software_versions():
    import tilelang

    versions = {name: version(name) for name in ("torch", "torch-npu", "tilelang")}
    # A source checkout on PYTHONPATH can override the installed distribution.
    versions["tilelang_runtime"] = tilelang.__version__
    cann = os.environ.get("ASCEND_TOOLKIT_HOME")
    manifests = {"driver": (Path("/usr/local/Ascend/driver/version.info"), "Version=")}
    if cann:
        manifests["cann_toolkit"] = (Path(cann) / (platform.machine() + "-linux") / "ascend_toolkit_install.info", "version=")
    for name, (path, prefix) in manifests.items():
        if path.is_file():
            versions[name] = next((line[len(prefix):] for line in path.read_text().splitlines() if line.startswith(prefix)), None)
    checkout = Path(tilelang.__file__).resolve().parents[1]
    for name, path in (("tilelang_git", checkout), ("tvm_git", checkout / "3rdparty/tvm")):
        if (path / ".git").exists():
            versions[name] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=path, text=True).strip()
    return versions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workload", choices=("attention", "ffn"), default="attention")
    parser.add_argument(
        "--before",
        help="Git baseline. FFN requires a revision that executes GELU in Torch (default 9386f7e). Attention defaults to c348d13.",
    )
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    before = args.before or ("9386f7e" if args.workload == "ffn" else "c348d13")
    with tempfile.TemporaryDirectory() as directory:
        baseline = subprocess.check_output(["git", "rev-parse", "--verify", before + "^{commit}"], cwd=ROOT, text=True).strip()
        archive = Path(directory) / "baseline.tar"
        subprocess.run(["git", "archive", "-o", str(archive), baseline, "src/torch_tilelang"], cwd=ROOT, check=True)
        shutil.unpack_archive(archive, directory)
        sources = {"before": Path(directory) / "src", "after": ROOT / "src"}
        result = {
            "baseline": baseline, "package_source_sha256": {name: source_hash(path) for name, path in sources.items()},
            "workload": args.workload, "dtype": "bfloat16", "seed": 0,
            "device": "npu:0", "visible_devices": os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
            "cpu_affinity": sorted(os.sched_getaffinity(0)), "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
            "python": platform.python_version(), "versions": {},
            "backends": {},
        }
        for target in ("ascendc", "pto"):
            result["device_name"], shapes, result["backends"][target] = compare(
                target, sources, args.rounds, args.workload, versions=result["versions"],
            )
        result.update(shapes)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
