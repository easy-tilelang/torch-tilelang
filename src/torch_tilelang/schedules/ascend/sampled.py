"""Compute only requested dot products. No dense batched output allocation."""

from tvm import tirx as T

from .horizontal import Domain, schedule_domains


def schedule_sampled_product(buffers, config):
    a, b, rows, cols = buffers
    batch, m, k = map(int, a.shape)
    n = int(b.shape[1])
    count = int(rows.shape[0])
    out = T.decl_buffer((batch, count), a.dtype, name="result")
    errors = T.decl_buffer((count,), "uint8", name="errors")
    total = T.decl_buffer((1,), "float32", name="total", scope="local")
    coords = T.decl_buffer((2,), "int64", name="coords", scope="local")
    address = T.decl_buffer((2,), "int32", name="address", scope="local")

    loop = T.ForKind.UNROLLED if getattr(config, "unroll_reduction", False) else T.ForKind.SERIAL

    def emit(index):
        sample, item = index // count, index % count
        valid = T.all(coords[0] >= -m, coords[0] < m, coords[1] >= -n, coords[1] < n)

        def normalize(i, extent):
            x = coords[i]
            wrapped = T.Select(x < 0, x + extent, x)
            return T.Cast("int32", T.Select(valid, wrapped, T.const(0, "int64")))

        j = T.Var("j", "int32")
        lhs = T.Cast("float32", a[sample, address[0], j])
        rhs = T.Cast("float32", b[sample, address[1], j])
        return T.SeqStmt([
            T.BufferStore(coords, rows[item], [0]),
            T.BufferStore(coords, cols[item], [1]),
            T.BufferStore(address, normalize(0, m), [0]),
            T.BufferStore(address, normalize(1, n), [1]),
            T.IfThenElse(sample == 0, T.BufferStore(errors, T.Cast("uint8", T.Select(valid, 0, 1)), [item]), None),
            T.BufferStore(total, T.const(0, "float32"), [0]),
            T.For(j, 0, k, loop, T.BufferStore(total, total[0] + lhs * rhs, [0])),
            T.BufferStore(out, T.Cast(out.dtype, total[0]), [sample, item]),
        ])

    domain = Domain(batch * count, emit, (total, coords, address))
    return schedule_domains("sampled_product", [*buffers, out, errors], [domain], config)
