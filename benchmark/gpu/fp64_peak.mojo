"""Register-resident FP64 FMA throughput for an optimistic compute estimate."""

from max.gpu import block_idx, thread_idx
from max.gpu.host import DeviceContext
from std.math import fma
from std.time import perf_counter_ns

comptime BLOCKS = 1024
comptime LANES = 256
comptime ROUNDS = 4096
comptime ACCUMULATORS = 16


def fma_probe(sums: Pointer[Float64, MutAnyOrigin], rounds_arg: Int32, multiplier: Float64):
    var rounds = Int(rounds_arg)
    var index = block_idx.x * LANES + thread_idx.x
    var values = Array[Float64, ACCUMULATORS](fill=0.0)

    comptime for i in range(ACCUMULATORS):
        values[i] = 1.0 + 0.001 * Float64(index + i)
    for _ in range(rounds):
        comptime for i in range(ACCUMULATORS):
            values[i] = fma(values[i], multiplier, Float64(i) + 0.25)
    var total = 0.0

    comptime for i in range(ACCUMULATORS):
        total += values[i]
    sums[unsafe_offset=index] = total


def main() raises:
    var ctx = DeviceContext()
    var sums = ctx.enqueue_create_buffer[DType.float64](BLOCKS * LANES)
    var best = 0.0
    for run in range(5):
        var start = perf_counter_ns()
        ctx.enqueue_function[fma_probe](
            sums, Int32(ROUNDS), 1.000001, grid_dim=BLOCKS, block_dim=LANES
        )
        ctx.synchronize()
        var elapsed_ns = perf_counter_ns() - start
        if run > 0:
            best = max(
                best, 2e-3 * Float64(BLOCKS * LANES * ROUNDS * ACCUMULATORS) / Float64(elapsed_ns)
            )
    print(best)
