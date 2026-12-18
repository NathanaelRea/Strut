"""Time sparse factor/solve cycles and sustained CPU memory copies."""

from calibration_defaults import (
    BANDWIDTH_CALIBRATION_STEPS,
    HYBRID_CALIBRATION_STEPS,
)
from tuning.calibration import (
    HYBRID_RESIDUAL_TOLERANCE,
    BANDWIDTH_CALIBRATION_ALIGNMENT,
    BANDWIDTH_CALIBRATION_COUNT,
    HYBRID_CALIBRATION_WARMUP,
)
from std.memory import unsafe_memcpy
from std.memory.alloc import unsafe_alloc
from std.os import getenv
from std.time import perf_counter_ns
from solver.parallel import bulk_begin, strut_parallelize
from solver.sparse_ldlt import SparseLDLT
from solver.threads import solver_thread_count
from sparse_ldlt_bench import make_lattice, make_rhs, relative_residual
from strut_gpu import require_gpu_backend


def calibrate_hybrid(shape: Tuple[Int, Int, Int, Int], diaphragms: Bool = False) raises:
    var gpu_requested = getenv("STRUT_GPU_TUNED_PREFIX") != "0"
    if gpu_requested:
        require_gpu_backend()
    var workers = solver_thread_count()
    var matrix = make_lattice(shape[0], shape[1], shape[2], shape[3], diaphragms)
    var rhs = make_rhs(matrix.n)
    var x = rhs.copy()
    var solver = SparseLDLT(workers)
    solver.gpu_requested = gpu_requested
    solver.analyze(matrix.n, matrix.col_ptr, matrix.rows)
    var has_gpu_split = solver.uses_gpu() and 0 < solver._gpu_end < solver.supernode_count()
    if gpu_requested and not has_gpu_split:
        raise Error("Calibration requires independent CPU and GPU subtrees")
    # Exclude setup and first-touch costs. Time through solve completion so
    # launches, transfers, worker synchronization and both solves count.
    for step in range(HYBRID_CALIBRATION_WARMUP + HYBRID_CALIBRATION_STEPS):
        matrix.values[0] += 0.125
        var start = perf_counter_ns()
        if not solver.factorize(matrix.values):
            raise Error("Hybrid calibration factorization failed")
        solver.solve(rhs, x)
        var elapsed = perf_counter_ns() - start
        if step >= HYBRID_CALIBRATION_WARMUP:
            print("hybrid", workers, solver._gpu_end, elapsed)
    if not relative_residual(matrix, x, rhs) < HYBRID_RESIDUAL_TOLERANCE:
        raise Error("Hybrid calibration residual exceeded tolerance")


def calibrate_solve(shape: Tuple[Int, Int, Int, Int], diaphragms: Bool = False) raises:
    var workers = solver_thread_count()
    var matrix = make_lattice(shape[0], shape[1], shape[2], shape[3], diaphragms)
    var rhs = make_rhs(matrix.n)
    var x = rhs.copy()
    var solver = SparseLDLT(workers)
    solver.analyze(matrix.n, matrix.col_ptr, matrix.rows)
    if not solver.factorize(matrix.values):
        raise Error("Solve calibration factorization failed")
    for step in range(HYBRID_CALIBRATION_WARMUP + HYBRID_CALIBRATION_STEPS):
        var start = perf_counter_ns()
        solver.solve(rhs, x)
        var elapsed = perf_counter_ns() - start
        if step >= HYBRID_CALIBRATION_WARMUP:
            print("solve", workers, elapsed)
    if not relative_residual(matrix, x, rhs) < HYBRID_RESIDUAL_TOLERANCE:
        raise Error("Solve calibration residual exceeded tolerance")


def calibrate_bandwidth():
    comptime count = BANDWIDTH_CALIBRATION_COUNT
    # Count the source read and destination write for each Float64.
    comptime traffic = 2 * count * 8
    var workers = solver_thread_count()
    var src = unsafe_alloc[Float64](count)
    var dest = unsafe_alloc[Float64](count)

    def initialize(worker: Int) {imm}:
        var begin = bulk_begin(count, worker, workers, align=BANDWIDTH_CALIBRATION_ALIGNMENT)
        var end = bulk_begin(count, worker + 1, workers, align=BANDWIDTH_CALIBRATION_ALIGNMENT)
        for index in range(begin, end):
            src[unsafe_offset=index] = 1.0

    def copy(worker: Int) {imm}:
        var begin = bulk_begin(count, worker, workers, align=BANDWIDTH_CALIBRATION_ALIGNMENT)
        var end = bulk_begin(count, worker + 1, workers, align=BANDWIDTH_CALIBRATION_ALIGNMENT)
        unsafe_memcpy(
            dest=dest.unsafe_offset(begin), src=src.unsafe_offset(begin), count=end - begin
        )

    # First-touch the source and destination on the workers that will stream them.
    strut_parallelize(initialize, workers)
    strut_parallelize(copy, workers)
    for _ in range(BANDWIDTH_CALIBRATION_STEPS):
        var start = perf_counter_ns()
        strut_parallelize(copy, workers)
        var elapsed = perf_counter_ns() - start
        print("bandwidth", workers, traffic, elapsed)
    dest.unsafe_free()
    src.unsafe_free()


def calibrate_dispatch():
    """Measure pool dispatch and the two-worker crossover for memory copies."""
    comptime capacity = 1 << 21
    var source = unsafe_alloc[Float64](capacity)
    var target = unsafe_alloc[Float64](capacity)
    for i in range(capacity):
        source[unsafe_offset=i] = Float64(i)
    for exponent in [1, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]:
        var size = 1 << exponent
        for step in range(HYBRID_CALIBRATION_WARMUP + BANDWIDTH_CALIBRATION_STEPS):
            for turn in range(2):
                var team = 1 + ((step + turn) % 2)
                var length = size // team

                def copy(worker: Int) {imm}:
                    var offset = worker * length
                    unsafe_memcpy(
                        dest=target.unsafe_offset(offset),
                        src=source.unsafe_offset(offset),
                        count=length,
                    )

                var start = perf_counter_ns()
                strut_parallelize(copy, team)
                var elapsed = perf_counter_ns() - start
                if step >= HYBRID_CALIBRATION_WARMUP:
                    if size == 2:
                        print("dispatch", team, elapsed)
                    else:
                        print("copy", size, team, elapsed)
    source.unsafe_free()
    target.unsafe_free()
