"""Acceptance reporting must not turn noisy or incomplete timing into a win."""

import json
from pathlib import Path
import sys

import pytest

from scripts import verify_npu
from scripts.verify_npu import run_command, summarize_benchmarks


def test_hardware_checks_run_with_their_own_target(tmp_path, monkeypatch):
    monkeypatch.setenv("TILELANG_DEFAULT_TARGET", "cuda")
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "2")
    command = [sys.executable, "-c", "import os; assert 'TILELANG_DEFAULT_TARGET' not in os.environ"]
    assert run_command(tmp_path, "target", command)["exit_code"] == 0


@pytest.mark.parametrize("fault", [None, "noise", "nonfinite", "missing"])
def test_benchmark_evidence_requires_three_complete_stable_processes(tmp_path, fault):
    for workload in ("elementwise", "gemm_epilogue"):
        for index in range(3):
            if fault == "missing" and index == 2:
                continue
            variants = {name: {"event_ms": [latency] * 5, "wall_ms": [latency] * 5} for name, latency in (
                ("A_default_unfused", 2), ("B_candidate_tile_unfused", 2),
                ("C_candidate_tile_fused", 1), ("Torch_NPU_eager", 0.5),
            )}
            if fault == "noise" and index == 2:
                variants["C_candidate_tile_fused"]["event_ms"] = [1.1] * 5
            if fault == "nonfinite":
                variants["C_candidate_tile_fused"]["event_ms"][0] = float("nan")
            (tmp_path / f"{workload}-{index}.json").write_text(json.dumps({"variants": variants}))
    summary = summarize_benchmarks(tmp_path)
    for workload, row in summary.items():
        if fault == "missing":
            assert row["status"] == "incomplete"
            continue
        assert row["fusion_isolated"] == (workload == "elementwise")
        event = row["comparisons"]["event"]
        if fault is None:
            assert event["baseline_over_fused"] == 2
            # A fusion win still loses to Torch in this fixture.
            assert event["fused_over_torch_latency"] == 2
        else:
            assert event["baseline_over_fused"] is None
            assert event["fused_over_torch_latency"] is None


@pytest.mark.parametrize("scenario,accepted", [("hardware_skip", False), ("unit_skip", True), ("failure", False), ("empty", False)])
def test_command_acceptance_does_not_hide_hardware_skips(tmp_path, monkeypatch, scenario, accepted):
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "6")
    if scenario == "empty":
        xml = '<testsuites><testsuite tests="0" failures="0" errors="0" skipped="0" /></testsuites>'
    elif scenario == "failure":
        xml = '<testsuites><testsuite tests="1" failures="1" errors="0" skipped="0" /></testsuites>'
    else:
        module = "tests.ascend.test_backend" if scenario == "hardware_skip" else "tests.unit.test_compat"
        xml = (f'<testsuites><testsuite tests="2" failures="0" errors="0" skipped="1">'
               f'<testcase classname="{module}" name="optional"><skipped message="unavailable" /></testcase>'
               '<testcase name="executed" /></testsuite></testsuites>')
    (tmp_path / "probe.xml").write_text(xml)
    result = run_command(tmp_path, "probe", [sys.executable, "-c", "print('completed')"])
    assert result["exit_code"] == 0
    assert result["acceptance_passed"] is accepted


@pytest.mark.parametrize(("selection", "device_count"), [("cpu or codegen", 0), ("cpu or device", 1)])
def test_regression_requires_a_passing_runtime_case(tmp_path, monkeypatch, selection, device_count):
    checkout = tmp_path / "checkout"
    unit = checkout / "tests/unit"
    ascend = checkout / "tests/ascend"
    unit.mkdir(parents=True)
    ascend.mkdir()
    (checkout / "scripts").symlink_to(Path(verify_npu.__file__).resolve().parent)
    (unit / "test_cpu.py").write_text("def test_cpu(): pass\n")
    (ascend / "test_schedule.py").write_text(
        "import pytest\ndef test_codegen(): pass\n@pytest.mark.ascend\ndef test_device(): pass\n"
    )
    output = tmp_path / "result"
    monkeypatch.setattr(verify_npu, "ROOT", checkout)
    monkeypatch.setattr(verify_npu, "environment", lambda *args: None)
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "2")
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    monkeypatch.setenv("PYTEST_ADDOPTS", f'-k "{selection}"')
    monkeypatch.setattr(sys, "argv", ["verify_npu.py", "--stage", "regression", "--physical-device", "2", "--output", str(output)])
    with pytest.raises(SystemExit) as result:
        verify_npu.main()
    (command,) = json.loads((output / "regression-commands.json").read_text())
    assert command["exit_code"] == 0 and command["pytest"]["passed"] == 2
    assert command["pytest"]["runtime_passed"] == device_count
    assert result.value.code == (0 if device_count else 1)
    report = json.loads((output / "report.json").read_text())
    assert report["backends"]["ascendc"]["correctness"] == ("passed" if device_count else "failed")


def test_default_device_stays_in_allocation_and_skips_busy_cards(monkeypatch):
    queries = []

    def capture(command):
        queries.append(command)
        kind, device = command[3], command[-1]
        text = "Health Status : OK" if kind == "health" else (
            "Process id:123 Process name:python" if device == "5" else "No process in device."
        )
        return {"exit_code": 0, "stdout": text}

    monkeypatch.setattr(verify_npu, "capture", capture)
    assert verify_npu.select_device(None, "5, 6,7") == 6
    assert all(command[-1] in ("5", "6") for command in queries)


def test_default_device_discovers_cards_when_visibility_is_unset(monkeypatch):
    def capture(command):
        if command[-1] == "-m":
            text = "NPU ID Slot ID Chip ID Chip Phy-ID Chip Name\n2 3 0 2 Ascend950PR\n5 14 0 5 Ascend950PR\n"
        elif command[3] == "health":
            text = "Health Status : Alarm" if command[-1] == "2" else "Health Status : OK"
        else:
            text = "No process in device."
        return {"exit_code": 0, "stdout": text}

    monkeypatch.setattr(verify_npu, "capture", capture)
    assert verify_npu.select_device(None, None) == 5


@pytest.mark.parametrize("probe", [
    {"exit_code": 0, "stdout": "Health Status : Alarm"},
    {"exit_code": 1, "stdout": ""},
    {"error": "npu-smi unavailable"},
])
def test_default_device_requires_confirmed_availability(monkeypatch, probe):
    monkeypatch.setattr(verify_npu, "capture", lambda command: probe)
    with pytest.raises(ValueError, match="No idle, healthy NPU"):
        verify_npu.select_device(None, "5,6")


def test_explicit_device_preserves_override_and_allocation(monkeypatch):
    monkeypatch.setattr(verify_npu, "capture", lambda command: pytest.fail("Explicit device should bypass auto-selection"))
    assert verify_npu.select_device(6, "5,6,7") == 6
    with pytest.raises(ValueError, match="inherited"):
        verify_npu.select_device(0, "5,6,7")


def test_default_output_is_unique_under_debug_directory(tmp_path, monkeypatch):
    monkeypatch.setattr(verify_npu, "ROOT", tmp_path / "torch-tilelang")
    monkeypatch.delenv("TMPDIR", raising=False)
    first, second = verify_npu.prepare_output(None), verify_npu.prepare_output(None)
    assert first != second
    assert first.parent == second.parent == verify_npu.ROOT / "torch_tilelang_debug"
    assert first.name.startswith("npu-")
    assert (first / "tmp").is_dir()


def test_output_cannot_escape_debug_directory_into_source(tmp_path, monkeypatch):
    monkeypatch.setattr(verify_npu, "ROOT", tmp_path)
    with pytest.raises(ValueError, match="under torch_tilelang_debug/"):
        verify_npu.prepare_output(tmp_path / "torch_tilelang_debug" / ".." / "src")
    assert not (tmp_path / "src").exists()


@pytest.fixture
def example(tmp_path, monkeypatch):
    checkout = tmp_path / "torch-tilelang"
    script = checkout / "examples/ascend/operators/demo.py"
    script.parent.mkdir(parents=True)
    script.touch()
    monkeypatch.setattr(verify_npu, "ROOT", checkout)
    return script


def test_examples_run_standalone_and_propagate_failures(monkeypatch, example):
    example.write_text("raise SystemExit(3)\n")
    example.with_name("_helper.py").write_text("raise AssertionError\n")
    end_to_end = example.parents[1] / "end_to_end"
    end_to_end.mkdir()
    (end_to_end / "_common.py").write_text("raise AssertionError\n")
    classifier = end_to_end / "classification.py"
    recommendation = end_to_end / "recommendation_dlrm.py"
    classifier.touch()
    recommendation.touch()
    output = verify_npu.ROOT / "torch_tilelang_debug" / "reports"
    monkeypatch.setattr(verify_npu, "environment", lambda *args: None)
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(sys, "argv", ["verify_npu.py", "--stage", "examples", "--physical-device", "0", "--output", str(output)])
    with pytest.raises(SystemExit) as result:
        verify_npu.main()
    assert result.value.code == 1
    report = json.loads((output / "report.json").read_text())["backends"]["ascendc"]
    assert report["correctness"] == "failed"
    assert {tuple(r["command"][1:]): r["exit_code"] for r in report["commands"]} == {
        (str(classifier), "--backend=tilelang"): 0,
        (str(recommendation), "--backend=tilelang"): 0,
        (str(example),): 3,
    }
    assert all(r["cwd"] == str(output / "ascendc") for r in report["commands"])


def test_no_arguments_runs_complete_default_workflow(monkeypatch, example):
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "6")
    monkeypatch.delenv("TMPDIR", raising=False)
    monkeypatch.setattr(sys, "argv", ["verify_npu.py"])
    monkeypatch.setattr(verify_npu, "capture", lambda command: {
        "exit_code": 0, "stdout": "Health Status : OK" if command[3] == "health" else "No process in device.",
    })
    phases = []
    monkeypatch.setattr(verify_npu, "environment", lambda output, device: phases.append(("environment", device)))

    def run_command(output, name, command, **kwargs):
        phases.append((name, command))
        return {"name": name, "exit_code": 0}

    monkeypatch.setattr(verify_npu, "run_command", run_command)
    monkeypatch.setattr(verify_npu, "summarize_benchmarks", lambda output: None)
    with pytest.raises(SystemExit) as result:
        verify_npu.main()
    assert result.value.code == 0
    assert [name for name, _ in phases] == [
        "environment", "ascendc", "example-operators-demo", "soak", "elementwise-0", "elementwise-1", "elementwise-2",
        "gemm_epilogue-0", "gemm_epilogue-1", "gemm_epilogue-2",
    ]
    assert phases[2][1] == [sys.executable, str(example)]
    soak = phases[3][1]
    assert float(soak[soak.index("--seconds") + 1]) == 1800
    assert int(soak[soak.index("--min-calls") + 1]) == 10000
    output, = (verify_npu.ROOT / "torch_tilelang_debug").glob("npu-*")
    assert len(json.loads((output / "all-commands.json").read_text())) == 9


@pytest.fixture
def driver(monkeypatch, tmp_path, example):
    output = tmp_path / "results"
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "2")
    monkeypatch.setattr(verify_npu, "select_device", lambda requested, allocated: 2)
    monkeypatch.setattr(verify_npu, "environment", lambda *args: None)
    monkeypatch.setattr(verify_npu, "summarize_benchmarks", lambda *args: {})
    calls = []

    def invoke(stage, fail=None, include_pto=False):
        def command(directory, name, argv, **kwargs):
            if name.startswith("pto-example-"):
                assert kwargs["target"] == "pto"
            calls.append((name, argv, directory))
            return {"name": name, "exit_code": int(name == fail), "acceptance_passed": name != fail}
        monkeypatch.setattr(verify_npu, "run_command", command)
        monkeypatch.setattr(sys, "argv", ["verify_npu.py", "--stage", stage, "--output", str(output),
                                         *(["--include-pto"] if include_pto else [])])
        with pytest.raises(SystemExit) as exit:
            verify_npu.main()
        return exit.value.code, json.loads((output / "report.json").read_text()), calls
    return invoke


def test_complete_pto_workflow_uses_pto_for_soak_and_six_benchmarks(driver):
    code, report, calls = driver("pto")
    names = [name for name, _, _ in calls]
    assert code == 0
    assert names[:5] == ["pto-codegen", "pto-runtime", "pto-cache", "pto-example-operators-demo", "pto-soak"]
    runtime = calls[1][1]
    assert "examples/ascend" not in runtime and runtime[runtime.index("-m", 2) + 1] == "pto and ascend"
    assert names[5:] == [f"pto-{work}-{i}" for work in ("elementwise", "gemm_epilogue") for i in range(3)]
    assert report["backends"]["pto"]["scope"] == "full"
    assert "ascendc" not in report["backends"]
    for _, argv, directory in calls[4:]:
        assert directory.name == "pto"
        assert argv[argv.index("--target") + 1] == "pto"
        assert argv.count("pto") == 1
    soak = calls[4][1]
    assert soak[soak.index("--seconds") + 1] == "1800"
    assert soak[soak.index("--min-calls") + 1] == "10000"


@pytest.mark.parametrize("failed", ["pto-codegen", "pto-runtime", "pto-cache", "pto-example-operators-demo", "pto-soak"])
def test_failed_pto_stage_blocks_every_dependent_stage(driver, failed):
    code, report, calls = driver("pto", fail=failed)
    names = [name for name, _, _ in calls]
    assert code == 1 and names[-1] == failed
    records = report["backends"]["pto"]["commands"]
    assert not report["backends"]["pto"]["execution_passed"]
    assert all(r["status"] == "blocked" for r in records[len(calls):])
    assert records[-1]["name"] == "pto-benchmarks"


@pytest.mark.parametrize("stage,count", [("pto-soak", 1), ("pto-benchmarks", 6)])
def test_partial_pto_runs_never_claim_complete_gate(driver, stage, count):
    code, report, calls = driver(stage)
    assert code == 0 and len(calls) == count
    assert report["backends"]["pto"]["scope"] == "partial"
    assert report["backends"]["pto"]["correctness"] == "not_run"


def test_optional_pto_failure_does_not_change_ascendc_exit_status(driver):
    code, report, calls = driver("all", fail="pto-runtime", include_pto=True)
    assert code == 0
    assert report["backends"]["ascendc"]["execution_passed"]
    assert not report["backends"]["pto"]["execution_passed"]
    assert {directory.name for _, _, directory in calls} == {"ascendc", "pto"}


@pytest.fixture
def soak_result(tmp_path):
    cases = []
    for model in ("elementwise", "softmax", "rmsnorm", "gemm"):
        for dtype in ("float16", "bfloat16", "float32"):
            cases.append({"name": f"{model}_torch.{dtype}", "calls_including_warmup": 1010, "partitions": [{
                "compiled": True, "kernel_count": 1, "fallback_calls": 0, "compiled_calls": 1010, "target_backend": "pto",
            }]})
    partitions = cases[0]["partitions"]
    partitions.append(partitions[0].copy())
    data = {"status": "passed", "target_backend": "pto", "calls": 12000,
            "elapsed_seconds": 1800, "cases": cases, "memory_samples": [{"allocated_bytes": 128}, {"allocated_bytes": 128}]}
    return tmp_path / "soak.json", data


@pytest.mark.parametrize("fault", [
    None, "backend", "partition", "no_kernel", "fallback", "count", "uneven", "memory", "duration", "cases", "warmup", "status",
])
def test_soak_artifact_requires_real_backend_full_coverage_and_bounded_memory(soak_result, fault):
    path, data = soak_result
    if fault == "backend":
        data["target_backend"] = "ascend"
    elif fault == "partition":
        data["cases"][0]["partitions"][0]["target_backend"] = "ascend"
    elif fault == "no_kernel":
        data["cases"][0]["partitions"][0]["kernel_count"] = 0
    elif fault == "fallback":
        data["cases"][0]["partitions"][0]["fallback_calls"] = 1
    elif fault == "count":
        data["cases"][0]["partitions"][0]["compiled_calls"] -= 1
    elif fault == "uneven":
        first, second = data["cases"][0]["partitions"]
        first["compiled_calls"] -= 1
        second["compiled_calls"] += 1
    elif fault == "memory":
        data["memory_samples"][1]["allocated_bytes"] += 1024 * 1024 + 1
    elif fault == "duration":
        data["elapsed_seconds"] = 1799
    elif fault == "cases":
        data["cases"].pop()
    elif fault == "warmup":
        data["calls"] += 1
    elif fault == "status":
        data["status"] = "failed"
    path.write_text(json.dumps(data))
    if fault:
        with pytest.raises(AssertionError):
            verify_npu.validate_soak(path, "pto", 1800, 10000)
    else:
        assert verify_npu.validate_soak(path, "pto", 1800, 10000)["soak"]["long_soak_accepted"]


def test_short_soak_is_not_accepted_as_thirty_minutes(soak_result):
    path, data = soak_result
    data["elapsed_seconds"] = 5
    path.write_text(json.dumps(data))
    result = verify_npu.validate_soak(path, "pto", 5, 100)
    assert result["acceptance_passed"] and not result["soak"]["long_soak_accepted"]


def test_missing_soak_artifact_fails_even_when_command_exits_zero(tmp_path, monkeypatch):
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "2")
    result = run_command(tmp_path, "soak", [sys.executable, "-c", "pass"],
                         validator=lambda: verify_npu.validate_soak(tmp_path / "missing.json", "pto", 1800, 10000))
    assert result["exit_code"] == 0 and not result["acceptance_passed"]


@pytest.mark.parametrize("when", ["before", "after"])
def test_benchmark_device_interference_invalidates_command(tmp_path, monkeypatch, when):
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "2")
    queries = []
    sentinel = tmp_path / "launched"

    def capture(command):
        if command[3] == "health":
            return {"exit_code": 0, "stdout": "Health Status : OK"}
        queries.append(command)
        busy = len(queries) == (1 if when == "before" else 2)
        return {"exit_code": 0, "stdout": "Process id:999999999" if busy else "No process in device."}

    monkeypatch.setattr(verify_npu, "capture", capture)
    result = run_command(tmp_path, "benchmark", [sys.executable, "-c", f"open({str(sentinel)!r},'w').close()"], device_snapshots=True)
    assert not verify_npu.command_passed(result)
    assert sentinel.exists() == (when == "after")


@pytest.mark.parametrize("fault", [None, "target", "partition", "no_launch", "fallback", "empty", "numeric"])
def test_benchmark_artifact_requires_pto_kernels_and_actual_execution(tmp_path, fault):
    import copy

    kernel = {"target_backend": "pto"}
    variant = {"correct": True, "kernel_calls": 1, "kernels": {"main": kernel}}
    data = {"torch_compile_correct": True, "variants": {name: copy.deepcopy(variant) for name in (
        "A_default_unfused", "B_candidate_tile_unfused", "C_candidate_tile_fused",
    )}, "dynamo_partitions": [{"compiled": True, "kernel_count": 1, "compiled_calls": 1, "fallback_calls": 0,
                              "target_backend": "pto"}]}
    data["variants"]["Torch_NPU_eager"] = {"correct": True}
    if fault == "target":
        data["variants"]["C_candidate_tile_fused"]["kernels"]["main"]["target_backend"] = "ascend"
    elif fault == "partition":
        data["dynamo_partitions"][0]["target_backend"] = "ascend"
    elif fault == "no_launch":
        data["variants"]["C_candidate_tile_fused"]["kernel_calls"] = 0
    elif fault == "fallback":
        data["dynamo_partitions"][0]["fallback_calls"] = 1
    elif fault == "empty":
        data["variants"]["C_candidate_tile_fused"]["kernels"] = {}
    elif fault == "numeric":
        data["variants"]["Torch_NPU_eager"]["correct"] = False
    path = tmp_path / "benchmark.json"
    path.write_text(json.dumps(data))
    if fault:
        with pytest.raises(AssertionError):
            verify_npu.validate_benchmark(path, "pto")
    else:
        assert verify_npu.validate_benchmark(path, "pto")["acceptance_passed"]


def test_benchmark_failure_stops_sampling_and_rejects_stale_summary(driver):
    code, report, calls = driver("pto-benchmarks", fail="pto-elementwise-0")
    assert code == 1 and len(calls) == 1
    row = report["backends"]["pto"]
    assert row["timing_comparisons"] == "inconclusive"
    assert all(work["status"] == "incomplete" for work in row["benchmarks"].values())


@pytest.mark.parametrize("stage", ["pto", "pto-soak", "pto-benchmarks"])
@pytest.mark.parametrize("seconds", ["nan", "inf", "-1"])
def test_invalid_duration_fails_before_environment_probe(monkeypatch, stage, seconds):
    monkeypatch.setattr(sys, "argv", ["verify_npu.py", "--stage", stage, "--soak-seconds", seconds])
    monkeypatch.setattr(verify_npu, "select_device", lambda *args: pytest.fail("must validate arguments first"))
    with pytest.raises(SystemExit) as result:
        verify_npu.main()
    assert result.value.code == 2


def test_soak_case_checks_resolved_backend_and_memory():
    from scripts import npu_soak
    from torch_tilelang.backend import GraphReport, PartitionReport

    partitions = [
        PartitionReport(name, compiled=True, kernel_count=1, compiled_calls=11, target_backend="pto")
        for name in ("first", "second")
    ]
    case = {"name": "elementwise", "calls": 11, "reports": [GraphReport(partitions=partitions)]}
    snapshot = npu_soak.validate_case(case, "pto")
    assert snapshot["calls_including_warmup"] == 11
    assert [p["compiled_calls"] for p in snapshot["partitions"]] == [11, 11]
    with pytest.raises(AssertionError, match="consistently"):
        npu_soak.validate_case(case, "ascend")
    partitions[0].fallback_calls = 1
    with pytest.raises(AssertionError, match="consistently"):
        npu_soak.validate_case(case, "pto")
    partitions[0].fallback_calls = 0
    partitions[0].compiled_calls, partitions[1].compiled_calls = 5, 6
    with pytest.raises(AssertionError, match="per partition"):
        npu_soak.validate_case(case, "pto")
    npu_soak.validate_memory_samples([{"allocated_bytes": 0}, {"allocated_bytes": 1024 * 1024}])
    with pytest.raises(AssertionError, match="grew"):
        npu_soak.validate_memory_samples([{"allocated_bytes": 0}, {"allocated_bytes": 1024 * 1024 + 1}])
