"""Indirect row reads followed by segmented FP32 accumulation."""

from tvm import tirx as T

from .horizontal import Domain, schedule_domains


def _sum_domain(weight, indices, offsets, output, errors, base, vector_width):
    rows, width = map(int, weight.shape)
    segments = int(offsets.shape[0])
    size = int(indices.shape[0])
    lanes = 4 if vector_width != 1 and width % 4 == 0 else 1
    chunks = width // lanes
    values = T.decl_buffer((lanes,), weight.dtype, name="values", scope="local")
    total = T.decl_buffer((lanes,), "float32", name="total", scope="local")
    invalid = T.decl_buffer((1,), "int32", name="invalid", scope="local")

    bounds = T.decl_buffer((2,), offsets.dtype, name="bounds", scope="local")
    position = T.decl_buffer((1,), indices.dtype, name="position", scope="local")
    span = T.decl_buffer((2,), "int32", name="span", scope="local")

    def emit(index):
        row, col = index // chunks, (index % chunks) * lanes

        def loop(body, *, vector=False):
            lane = T.Var("lane", "int32")
            kind = T.ForKind.VECTORIZED if vector and lanes > 1 else T.ForKind.SERIAL
            return T.For(lane, 0, lanes, kind, body(lane))

        # Clamp before narrowing or dereferencing. The final segment ends at
        # len(indices). Never assume a uniform segment size from example data.
        start = bounds[0]
        end = bounds[1]
        valid = T.all(start >= 0, start <= end, end <= size, T.any(row != 0, start == 0))
        k = T.Var("k", "int32")
        begin = T.Cast("int32", T.Select(valid, start, T.const(0, offsets.dtype)))
        length = T.Cast("int32", T.Select(valid, end - start, T.const(0, offsets.dtype)))
        lookup = position[0]
        in_bounds = T.all(lookup >= 0, lookup < rows)
        safe = T.Cast("int32", T.Select(in_bounds, lookup, T.const(0, indices.dtype)))
        update = T.SeqStmt([
            T.BufferStore(position, indices[span[0] + k], [0]),
            T.BufferStore(invalid, T.Select(in_bounds, invalid[0], 1), [0]),
            loop(lambda j: T.BufferStore(values, weight[safe, col + j], [j]), vector=True),
            loop(lambda j: T.BufferStore(total, total[j] + T.Cast("float32", values[j]), [j])),
        ])
        return T.SeqStmt([
            T.BufferStore(bounds, offsets[row], [0]),
            T.BufferStore(bounds, T.const(size, offsets.dtype), [1]),
            T.IfThenElse(row + 1 < segments, T.BufferStore(bounds, offsets[row + 1], [1]), None),
            T.BufferStore(span, begin, [0]),
            T.BufferStore(span, length, [1]),
            loop(lambda j: T.BufferStore(total, T.const(0, "float32"), [j])),
            T.BufferStore(invalid, T.Select(valid, 0, 1), [0]),
            T.For(k, 0, span[1], T.ForKind.SERIAL, update),
            loop(lambda j: T.BufferStore(values, T.Cast(output.dtype, total[j]), [j])),
            loop(lambda j: T.BufferStore(output, values[j], [row, col + j]), vector=True),
            T.IfThenElse(col == 0, T.BufferStore(errors, T.Cast("uint8", invalid[0]), [base + row]), None),
        ])

    return Domain(segments * chunks, emit, (values, total, invalid, bounds, position, span))


def schedule_indexed_sums(inputs, groups, config):
    """Each group refers to (table, indices, offsets) by input slot."""
    outputs, domains = [], []
    errors = T.decl_buffer((sum(int(inputs[o].shape[0]) for _, _, o in groups),), "uint8", name="errors")
    base = 0
    for w, i, o in groups:
        table, ids, offsets = inputs[w], inputs[i], inputs[o]
        out = T.decl_buffer((offsets.shape[0], table.shape[1]), table.dtype, name=f"result{len(outputs)}")
        outputs.append(out)
        domains.append(_sum_domain(table, ids, offsets, out, errors, base, config.vector_width))
        base += int(offsets.shape[0])
    return schedule_domains("indexed_segment_sum", [*inputs, *outputs, errors], domains, config)
