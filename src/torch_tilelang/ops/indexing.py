"""Canonical TE for x[:, i, j] and the single-use batched product rewrite."""

from tvm import te, tirx


def gather(z, ii, jj):
    batch, count = int(z.shape[0]), int(ii.shape[0])

    def compute(b, t):
        return z[b, ii[t], jj[t]]

    return te.compute((batch, count), compute, name="getitem")


def indexed_dot(a, b, ii, jj):
    batch, rows, width = map(int, a.shape)
    cols, count = int(b.shape[1]), int(ii.shape[0])
    k = te.reduce_axis((0, width), "k")

    def compute(row, t):
        i = tirx.floormod(ii[t], rows)
        j = tirx.floormod(jj[t], cols)
        return te.sum(a[row, i, k] * b[row, j, k], axis=k)

    return te.compute((batch, count), compute, name="indexed_dot")
