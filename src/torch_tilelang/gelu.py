"""Pointwise BF16 GELU for PyTorch's exact mode on Ascend."""

from tilelang import tvm
from tvm import tirx


def _polynomial(z2, leading, coefficients):
    # All terms are nonnegative. fabs preserves each rounded FP32 product
    # before the next add. Contracting these operations into FMAs changes
    # eager's negative tail, including which inputs produce signed zero.
    result = leading
    for coefficient in coefficients:
        result = tirx.abs(z2 * result) + coefficient
    return result


def gelu_exact_bf16(x):
    # Ascend GeluV2 uses the FP32 Padé approximation in AscendC's
    # erf_3510_impl.h. Evaluating the same clipped ratio preserves eager's
    # cancellation to negative zero in the tail of (1 + erf) / 2.
    def compute(*indices):
        value = x[indices].astype("float32")
        z = value * 0.7071067811865476
        z = tirx.Select(z < -3.92, -3.92, tirx.Select(z > 3.92, 3.92, z))
        z2 = z * z
        p = _polynomial(z2, 0.053443748819, (7.5517016694, 101.62808918, 1393.8061484, 5063.7915060, 29639.384698))
        q = _polynomial(z2, 1.0, (31.212858877, 398.56963806, 3023.1248150, 13243.365831, 26267.224157))
        erf = (z * p) / q
        return ((value * 0.5) * (1.0 + erf)).astype(x.dtype)

    return tvm.te.compute(x.shape, compute, name="gelu")
