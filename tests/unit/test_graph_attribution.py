"""The attribution report must use complete repeated device task sequences."""

import pytest

from scripts.benchmark_graph_attribution import summarize_marked_tasks, summarize_tasks


def test_profile_summary_uses_the_median_of_per_call_device_sums():
    rows = [
        {"Name": name, "Duration(us)": duration}
        for name, duration in (("gemm", 1), ("add", 10), ("gemm", 10), ("add", 1), ("gemm", 3), ("add", 2))
    ]
    result = summarize_tasks(rows, 3)
    assert result["names_in_launch_order"] == ["gemm", "add"]
    assert result["task_us_per_call"] == [[1, 10], [10, 1], [3, 2]]
    assert result["median_summed_task_us"] == 11


@pytest.mark.parametrize("rows", [
    [],
    [("add", 1)],
    [("add", 1), ("relu", 1)],
    [("add", 1), ("add", float("nan"))],
])
def test_incomplete_or_changed_device_trace_is_rejected(rows):
    with pytest.raises(ValueError):
        summarize_tasks([{"Name": name, "Duration(us)": value} for name, value in rows], 2)


def test_markers_are_excluded_from_task_names_and_durations():
    rows = [
        {"Name": name, "Duration(us)": duration}
        for name, duration in (("actual/add", 3), ("step/aclnnNeg", 51), ("actual/add", 5), ("step/aclnnNeg", 97))
    ]
    result = summarize_marked_tasks(rows, 2)
    assert result["names_in_launch_order"] == ["actual/add"]
    assert result["task_us_per_call"] == [[3], [5]]
    assert result["median_summed_task_us"] == 4


@pytest.mark.parametrize("names", [
    ["add", "aclnnNeg", "add"],
    ["add", "aclnnNeg", "aclnnNeg"],
    ["add", "aclnnNeg", "add", "aclnnNeg", "add"],
])
def test_incomplete_profiler_step_is_rejected(names):
    with pytest.raises(ValueError):
        summarize_marked_tasks([{"Name": name, "Duration(us)": 1} for name in names], 2)
