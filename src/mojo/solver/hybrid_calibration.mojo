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
