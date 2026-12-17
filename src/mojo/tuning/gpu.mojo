"""Device dispatch, buffer budgets and kernel geometry."""

from std.os import getenv

comptime GPU_SHELL_BUDGET_BYTES = 384 * 1024 * 1024
comptime GPU_FIBER_MAX_GROUP_STRIDE = 256

# Minimum problem size for the GPU sparse backend.
comptime GPU_SPARSE_MIN_DOFS = 256

# GPU kernels. Tile dimensions must agree with shared memory indexing.
comptime GPU_LDLT_THREADS = 128
comptime GPU_LDLT_UPDATE_COLUMNS = 4
comptime GPU_LDLT_PIVOTS = 16
comptime GPU_LDLT_TILE_ROWS = 32
comptime GPU_LDLT_TILE_COLS = 16
comptime GPU_LDLT_SCATTER_ROWS = 32
# A source update uses shared-memory tiles only when it fills them well.
comptime GPU_LDLT_DENSE_MIN_PIVOTS = 16
comptime GPU_LDLT_DENSE_MIN_COLUMNS = 12
comptime GPU_LDLT_DENSE_MIN_ROWS = 64
# Route larger panels through the tiled factorization kernels.
comptime GPU_LDLT_TILED_MIN_PIVOTS = 32
comptime GPU_LDLT_TILED_MIN_ROWS = 96

comptime GPU_FIBER_THREADS = 128
comptime GPU_FIBER_LANES = 8

comptime GPU_SHELL_THREADS = 128


def gpu_pool_bytes() -> Int:
    """Read the VRAM pool set by the guard or the Python GPU lease."""
    try:
        var pool = atol(StringSpan(getenv("MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE")))
        if pool > 0:
            return pool
    except:
        pass
    return 0


def gpu_material_budget_bytes() -> Optional[Int]:
    # Budget each material plan independently. Leave at least half the pool
    # for the sparse solver and allocation overhead when both are resident.
    var pool = gpu_pool_bytes()
    if pool > 0:
        return pool // 4
    return None
