"""Shared Ascend target cases and checks for compiled kernels."""

import pytest
import tilelang


TARGETS = ("ascend", pytest.param("pto", marks=pytest.mark.pto))
runtime_targets = pytest.mark.parametrize("target", TARGETS, ids=("ascendc", "pto"))


def assert_kernel_backends(kernels, target):
    kernels = tuple(kernels)
    assert kernels
    expected = "ascend" if target == "ascendc" else target
    for kernel in kernels:
        assert kernel.target.kind.name == "ascend"
        assert kernel.backend.name == expected


def compile_kernel(program, target, *, out_idx=-1):
    kernel = tilelang.compile(program, target=target, out_idx=out_idx)
    assert_kernel_backends((kernel,), target)
    return kernel
