"""Sparse solver selection, reuse, ordering and parallel factorization."""

from std.os import getenv
from std.sys import simd_width_of

from tuning.native import NATIVE_CPU_TUNING, native_hint

# Below this size the dense solver costs milliseconds and its mode-shape
# signs are the ones existing results were captured with.
comptime SPARSE_EIGEN_MIN_DOFS = 64

comptime SPARSE_REUSE_MIN_NNZ = 524_288
comptime SPARSE_LOAD_MIN_VALUES = 262_144
comptime TRANSIENT_NNZ_PER_WORKER = 131_072

# A factored matrix of up to this many values (512 KiB) is kept for the exact
# comparison. A larger one keeps only its hash until a second matrix with the
# same hash arrives, so a large model whose matrix always changes stores no copy.
comptime FACTOR_REUSE_KEEP_LIMIT: Int = 65536

# After this many misses without a hit, a path stops hashing for 8
# factorizations. Each probe that misses after a pause doubles it, up to 64.
comptime FACTOR_REUSE_MISS_LIMIT: Int = 4

comptime FACTOR_REUSE_BACKOFF_MIN: Int = 8

comptime FACTOR_REUSE_BACKOFF_MAX: Int = 64

comptime BOUNDED_LU_MAX_DOFS = 16384
comptime BOUNDED_LU_MAX_ENTRIES = 1 << 20
comptime BOUNDED_LU_MIN_ENTRIES = 65536
comptime BOUNDED_LU_FILL_FACTOR = 8

# Sparse LDLT ordering, factorization, and solves
# The scalar update path applies up to this many source columns per pass
# over a target run, keeping the run's vectors in registers between them.
comptime LDLT_RUN_CHUNK = 8
# Each microtile keeps all of its output in SIMD registers across the rank
# dimension. Packed left tiles and the packed right panel fit together in L2.
comptime LDLT_TILE_ROWS = 2 * simd_width_of[DType.float64]()
comptime LDLT_TILE_COLS = 6
# The wide path needs two accumulator vectors per column. Only double
# the columns on targets with the larger AVX-512 register file.
comptime LDLT_WIDE_TILE_COLS = (2 if simd_width_of[DType.float64]() >= 8 else 1) * LDLT_TILE_COLS
comptime LDLT_CACHE_ROWS = 192
comptime LDLT_NATIVE_CACHE_ROWS = (
    native_hint["STRUT_LDLT_CACHE_ROWS", LDLT_TILE_ROWS, LDLT_CACHE_ROWS, LDLT_CACHE_ROWS]()
    // LDLT_TILE_ROWS
    * LDLT_TILE_ROWS
)
comptime _NATIVE_WORK_PERCENT = native_hint["STRUT_LDLT_WORK_PERCENT", 25, 400, 100]()
comptime _NATIVE_WAIT_PERCENT = native_hint["STRUT_LDLT_WAIT_PERCENT", 25, 400, 100]()
comptime _NATIVE_SOLVE_PERCENT = native_hint["STRUT_LDLT_SOLVE_PERCENT", 25, 400, 100]()
comptime _NATIVE_DAG_PERCENT = native_hint["STRUT_LDLT_DAG_PERCENT", 25, 400, 100]()
comptime LDLT_MAX_PANEL_COLS = 192
comptime LDLT_PIVOT_BLOCK = 16
# A full pivot block solves this many vectors of rows at once. Two strips
# hide each other's FMA latency but need 32 vector registers.
comptime LDLT_SOLVE_STRIPS = 2 if simd_width_of[DType.float64]() >= 8 else 1
# Binary work budgets are starting points for the machine's calibrated
# work multiplier. Keep the smaller solve and trailing tasks independently
# adjustable since they do less arithmetic per memory access.
comptime LDLT_MIN_PARALLEL_WORK = 1 << 18
comptime LDLT_ROWS_PER_LANE = 64
comptime LDLT_CRITICAL_PATH_NUMERATOR = 3
comptime LDLT_CRITICAL_PATH_DENOMINATOR = 4
comptime LDLT_WORK_PER_LANE = 1 << 19
comptime LDLT_SOLVE_WORK_PER_LANE = 1 << 16
comptime LDLT_TRAILING_WORK_PER_LANE = 1 << 17
# Row-block fronts need this many external rows. Each external row block
# keeps at least this many rows and, when a front has several, about
# LDLT_BLOCK_MIN_WORK of update and solve work.
comptime LDLT_BLOCK_MIN_ROWS = 16
comptime LDLT_BLOCK_MIN_WORK = 1 << 19
# A row block waiting for the next pivot block spins this long before it
# parks on a futex, so a descheduled diagonal worker does not burn the
# time slices of every waiting block when threads outnumber cores.
# The calibrated wait multiplier scales both fractions of 100 microseconds.
comptime LDLT_PROGRESS_SPIN_NS = 100_000 // 2
# The backward solve wakes the workers only when it reads at least this many
# factor entries, this many per DAG node on average, and no path from a root
# holds three quarters of them. Below that, waking and handing out nodes
# costs more than the serial pass.
comptime LDLT_PARALLEL_SOLVE_ENTRIES = 1_000_000
comptime LDLT_PARALLEL_SOLVE_NODE_ENTRIES = 8_192
# The forward solve wakes the workers only when it applies at least this many
# multiply-adds, this many per DAG node on average, and no path to a root
# holds three quarters of them.
comptime LDLT_PARALLEL_FORWARD_WORK = 500_000
comptime LDLT_PARALLEL_FORWARD_NODE_WORK = 4_096
# A panel's deferred updates split by target row once every part has this
# many multiply-adds on average.
comptime LDLT_FORWARD_CHUNK_WORK = 131_072
comptime LDLT_RCM_INSERTION_SORT_LIMIT = 32
comptime LDLT_AMD_SQRT_MULTIPLIER = 10.0
comptime LDLT_AMD_SQRT_FLOOR = 16
comptime LDLT_AMD_MEAN_FLOOR = 64
comptime LDLT_PARK_SPINS = 64
comptime LDLT_CLOCK_CHECK_SPINS = 64
comptime LDLT_AMD_DENSE_MULTIPLIER = 8
comptime LDLT_AUTO_MIN_ORDER = 8192
comptime LDLT_AUTO_DISSECTION_MIN_FLOPS = 50_000_000
comptime LDLT_AUTO_DISSECTION_MIN_ADJACENCIES = 200_000
comptime LDLT_AUTO_DEFER_LARGEST_MIN_ORDER = 32_768
comptime LDLT_CHOLMOD_MIN_ORDER = 256
comptime LDLT_PARALLEL_FACTOR_MIN_ORDER = 256
comptime LDLT_INIT_ENTRIES_PER_LANE = 32_768
comptime LDLT_SOLVE_ROWS_PER_LANE = 128
comptime LDLT_BLOCKED_PANEL_MIN_WIDTH = 24
comptime LDLT_BLOCKED_PANEL_MIN_HEIGHT = 48

comptime LDLT_SEPARATOR_MIN_ORDER = 1024
comptime LDLT_AUTO_MIN_FLOP_REDUCTION_PERCENT = 15
comptime LDLT_AMD_RELAXED_DENSE_MULTIPLIER = 64
comptime LDLT_AUTO_HUB_DEGREE_MULTIPLIER = 16
comptime LDLT_DAG_LEAF_MIN_WORK = 200_000
comptime LDLT_DAG_LEAF_MAX_WORK = 8_000_000
comptime LDLT_DAG_LEAVES_PER_THREAD = 32
comptime LDLT_GPU_PREFIX_MIN_FLOPS = 1_000_000_000
comptime LDLT_MAILBOX_SPINS = 256
comptime LDLT_MAILBOX_POLL_NS = 100_000 // 4
comptime LDLT_WIDE_UPDATE_MIN_RANK = 24
comptime LDLT_PACKED_UPDATE_MIN_RANK = 6

# Sparse pattern construction and assembly
# Deferred batch scatter (`SparseAssembler.begin_scatter_batch`). A batch is
# split into at most this many slot blocks per worker; workers claim blocks
# from a counter, so more blocks even out blocks of unequal work.
comptime SCATTER_BLOCKS_PER_WORKER = 4
# Each worker of a batch scatter gets at least this many element matrices.
comptime SCATTER_BATCH_ELEMENTS_PER_WORKER = 32
# Smaller matrices scatter on the caller as before.
comptime SCATTER_BATCH_MINIMUM_VALUES = 262_144
comptime PATTERN_PARALLEL_MIN_ROWS = 4096
comptime PATTERN_ROWS_PER_WORKER = 1024
comptime PATTERN_PARALLEL_MIN_ELEMENTS = 1024
comptime PATTERN_ELEMENTS_PER_WORKER = 256
comptime PATTERN_PARALLEL_MIN_SLOTS = 65_536

# Sparse eigensolver basis sizing
comptime SPARSE_EIGEN_BLOCK_MAX = 16
comptime SPARSE_EIGEN_EXTRA_BLOCKS = 6
comptime SPARSE_EIGEN_MIN_CAPACITY = 24

# Nested dissection
comptime ND_HUB_MIN_DEGREE = 64
comptime ND_HUB_MEAN_MULTIPLIER = 8
comptime ND_MATCH_WEIGHT_DIVISOR = 40
comptime ND_LAYER_TRIALS = 4
# Keep each side between two and three fifths of the total weight.
comptime ND_BALANCE_PARTS = 5
comptime ND_MIN_SIDE_PARTS = 2
comptime ND_MAX_SIDE_PARTS = ND_BALANCE_PARTS - ND_MIN_SIDE_PARTS
# Stop coarsening when at least four fifths of the vertices remain.
comptime ND_COARSEN_RETAINED = 4
comptime ND_COARSEN_TOTAL = 5
comptime ND_MATCH_DEGREE_LIMIT = 64
comptime ND_GREEDY_IMBALANCE_PERCENT = 55
comptime ND_GREEDY_SWEEPS = 6
comptime ND_FM_PATIENCE = 128
comptime ND_BFS_TRIALS = 8
comptime ND_COARSEN_MIN_VERTICES = 160
comptime ND_LARGE_SPLIT_MIN_VERTICES = 1024
comptime ND_SPLIT_MIN_VERTICES = 128
comptime ND_PARALLEL_MIN_VERTICES = 256


# Runtime controls are sampled once per SparseLDLT instance. Limit calibration
# multipliers so an invalid override cannot make a scheduler wait indefinitely.
struct LDLTRuntimeTuning(ImplicitlyCopyable):
    var l2_bytes: Int
    var cache_rows_override: Int
    var min_parallel_work: Int
    var work_per_lane: Int
    var solve_work_per_lane: Int
    var trailing_work_per_lane: Int
    var block_min_work: Int
    var progress_spin_ns: Int
    var mailbox_poll_ns: Int
    var solve_percent: Int
    var dag_percent: Int

    def __init__(
        out self,
        l2_bytes: Int = 0,
        cache_rows_override: Int = 0,
        work_percent: Int = 100,
        wait_percent: Int = 100,
        solve_percent: Int = 100,
        dag_percent: Int = 100,
    ):
        self.l2_bytes = l2_bytes
        self.cache_rows_override = cache_rows_override
        self.min_parallel_work = LDLT_MIN_PARALLEL_WORK * work_percent // 100
        self.work_per_lane = LDLT_WORK_PER_LANE * work_percent // 100
        self.solve_work_per_lane = LDLT_SOLVE_WORK_PER_LANE * work_percent // 100
        self.trailing_work_per_lane = LDLT_TRAILING_WORK_PER_LANE * work_percent // 100
        self.block_min_work = LDLT_BLOCK_MIN_WORK * work_percent // 100
        self.progress_spin_ns = LDLT_PROGRESS_SPIN_NS * wait_percent // 100
        self.mailbox_poll_ns = LDLT_MAILBOX_POLL_NS * wait_percent // 100
        self.solve_percent = solve_percent
        self.dag_percent = dag_percent

    @staticmethod
    def from_environment() -> Self:
        comptime if NATIVE_CPU_TUNING:
            return Self()
        return Self(
            _ldlt_env_int("STRUT_L2_BYTES", 0, 1, 1 << 30),
            _ldlt_env_int("STRUT_LDLT_CACHE_ROWS", 0, LDLT_TILE_ROWS, LDLT_CACHE_ROWS),
            _ldlt_env_int("STRUT_LDLT_WORK_PERCENT", 100, 25, 400),
            _ldlt_env_int("STRUT_LDLT_WAIT_PERCENT", 100, 25, 400),
            _ldlt_env_int("STRUT_LDLT_SOLVE_PERCENT", 100, 25, 400),
            _ldlt_env_int("STRUT_LDLT_DAG_PERCENT", 100, 25, 400),
        )

    @always_inline
    def solve_threshold[baseline: Int](self) -> Int:
        comptime if NATIVE_CPU_TUNING:
            return baseline * _NATIVE_SOLVE_PERCENT // 100
        return baseline * self.solve_percent // 100

    def dag_leaf_budget(self, total: Int, threads: Int) -> Int:
        var budget = max(
            LDLT_DAG_LEAF_MIN_WORK,
            min(LDLT_DAG_LEAF_MAX_WORK, total // (threads * LDLT_DAG_LEAVES_PER_THREAD)),
        )
        comptime if NATIVE_CPU_TUNING:
            return budget * _NATIVE_DAG_PERCENT // 100
        return budget * self.dag_percent // 100

    def cache_rows(self, rank: Int, packed_right_bytes: Int = 0) -> Int:
        if self.cache_rows_override > 0:
            return self.cache_rows_override // LDLT_TILE_ROWS * LDLT_TILE_ROWS
        if self.l2_bytes == 0:
            return LDLT_CACHE_ROWS
        # Leave half of the private L2 available for the factor entries and
        # indices streamed by the microkernel. Account for left tile padding.
        var bytes_per_tile = 8 * (rank * LDLT_TILE_ROWS + 8)
        var tiles = (self.l2_bytes // 2 - packed_right_bytes) // bytes_per_tile
        return max(1, min(LDLT_CACHE_ROWS // LDLT_TILE_ROWS, tiles)) * LDLT_TILE_ROWS


def _ldlt_env_int(name: String, fallback: Int, lower: Int, upper: Int) -> Int:
    var setting = getenv(name)
    if setting == "":
        return fallback
    try:
        var value = atol(StringSpan(setting))
        if lower <= value <= upper:
            return value
    except:
        pass
    return fallback


@always_inline
def ldlt_work[baseline: Int](runtime_value: Int) -> Int:
    comptime if NATIVE_CPU_TUNING:
        return baseline * _NATIVE_WORK_PERCENT // 100
    return runtime_value


@always_inline
def ldlt_wait[baseline: Int](runtime_value: Int) -> Int:
    comptime if NATIVE_CPU_TUNING:
        return baseline * _NATIVE_WAIT_PERCENT // 100
    return runtime_value
