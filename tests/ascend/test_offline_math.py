"""Independent execution of static FX exports on real device targets."""

import torch
from torch.nn import functional as F

import tilelang.testing
from tests.ascend._targets import assert_kernel_backends, runtime_targets
from torch_tilelang import GraphConfig, build_runner, fx_to_relax


@tilelang.testing.requires_ascend
@runtime_targets
def test_exported_module_reads_snapshot_on_device(target):
    class Projection(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(8, 4)
            self.register_buffer("offset", torch.tensor([-1.0, 0.5, 0.25, 2.0]))
            self.activation = torch.nn.Sequential(torch.nn.LeakyReLU(0.25), torch.nn.Hardtanh(-0.5, 1.5))
            self.clip = torch.nn.ReLU6()

        def forward(self, x):
            y = self.linear(x) + self.offset
            return self.activation(y), self.clip(y)

    with torch.no_grad():
        model = Projection().eval()
        model.linear.weight.copy_(torch.arange(-16, 16).reshape(4, 8) / 16)
        model.linear.bias.fill_(0.25)
        x = torch.arange(-32, 32, dtype=torch.float32).reshape(8, 8) / 16
        expected = [model(a) for a in (x, -x)]
        mod = fx_to_relax(torch.fx.symbolic_trace(model), (x,))
        model.linear.weight.zero_()
        model.offset.fill_(123)
        runner = build_runner(mod, GraphConfig(target=target))
        assert_kernel_backends(runner.kernels.values(), target)
        for a, want in zip((x, -x), expected, strict=True):
            got = runner(a.npu())
            torch.testing.assert_close(tuple(y.cpu() for y in got), want, rtol=0, atol=0, check_stride=True)


@tilelang.testing.requires_ascend
@runtime_targets
def test_frozen_table_transfers_once_across_streams_and_rebind(target):
    class Lookup(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.table = torch.nn.EmbeddingBag(1024, 16, mode="sum")

        def forward(self, ids, offsets):
            return self.table(ids, offsets)

    with torch.no_grad():
        model = Lookup()
        model.table.weight.copy_(torch.arange(1024 * 16).reshape(1024, 16))
        ids, offsets = torch.arange(8), torch.tensor([0, 4])
        expected = model(ids, offsets), model(ids + 8, offsets)
        mod = fx_to_relax(torch.fx.symbolic_trace(model), (ids, offsets))
        runner = build_runner(mod, GraphConfig(target=target))
        trial = runner.rebind(lambda kernel, fn: kernel)
        first, second, offsets = ids.npu(), (ids + 8).npu(), offsets.npu()
        consumer = torch.npu.Stream()
        # Only the index inputs have been produced at this point.
        consumer.wait_stream(torch.npu.current_stream())
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], record_shapes=True) as prof:
            a = runner(first, offsets)
            with torch.npu.stream(consumer):
                b = trial(second, offsets)
                c = runner(first, offsets)
        torch.npu.current_stream().wait_stream(consumer)
        torch.testing.assert_close((a, b, c), (expected[0].npu(), expected[1].npu(), expected[0].npu()), rtol=0, atol=0)
        copies = [event for event in prof.events() if event.name == "aten::copy_" and event.input_shapes[0] == [1024, 16]]
        assert len(copies) == 1


@tilelang.testing.requires_ascend
def test_returned_constant_and_view_do_not_expose_cached_storage():
    from tvm import relax

    builder = relax.BlockBuilder()
    x = relax.Var("x", relax.TensorStructInfo((1,), "float32"))
    constant = relax.const([[1.0, 2.0]], dtype="float32")
    with builder.function("main", [x]):
        view = builder.emit(relax.op.reshape(constant, (2,)))
        builder.emit_func_output(relax.Tuple([constant, view]))
    runner = build_runner(builder.get())
    arg = torch.ones(1, device="npu")
    value, flat = runner(arg)
    assert value.data_ptr() == flat.data_ptr()
    flat.zero_()
    fresh, _ = runner(arg)
    assert fresh.data_ptr() != value.data_ptr()
    torch.testing.assert_close(fresh.cpu(), torch.tensor([[1.0, 2.0]]))


@tilelang.testing.requires_ascend
@runtime_targets
def test_exported_math_repeat_and_scalar_reductions(target):
    def compute(x, y):
        return (
            x.abs(),
            x.sign(),
            x.reciprocal(),
            torch.min(x, y),
            torch.max(x, y),
            x.clamp(-0.5, 0.75),
            F.hardsigmoid(x),
            F.hardswish(x),
            F.relu6(x),
            F.leaky_relu(x, 0.125),
            F.elu(x, 2),
            F.selu(x),
            x.repeat(2, 4),
            x.sum(),
            x.mean(),
        )

    x = torch.linspace(-6, 6, 51, device="npu").view(3, 17)
    graph = fx_to_relax(torch.fx.symbolic_trace(compute), (x, -x))
    runner = build_runner(graph, GraphConfig(target=target))
    assert_kernel_backends(runner.kernels.values(), target)
    for args in [(x, -x), (x + 1, x - 2)]:
        torch.testing.assert_close(runner(*args), compute(*args), rtol=1e-5, atol=1e-5, check_stride=True)


@tilelang.testing.requires_ascend
@runtime_targets
def test_exported_column_sum_uses_target_pairing(target):
    def compute(x):
        return x.sum(1)

    x = torch.zeros((2, 32, 4), dtype=torch.float32)
    x[:, 0], x[:, 1], x[:, 16] = 3e38, 3e38, -3e38
    x = x.npu()
    warmup = torch.ones_like(x)
    mod = fx_to_relax(torch.fx.symbolic_trace(compute), (warmup,))
    runner = build_runner(mod, GraphConfig(target=target))
    for value in (warmup, x):
        torch.testing.assert_close(runner(value), compute(value), rtol=0, atol=0)
