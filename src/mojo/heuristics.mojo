"""Strut's compile-time tuning choices, grouped by the work they control.

Keep model coefficients, OpenSees defaults and format limits at their definitions.
The Python launcher reads the marked block of single-line literal defaults below.
Measured calibration results belong in the per-machine cache.
"""

from std.collections import List
from std.sys import simd_width_of

# Memory and scheduling. Below these sizes the worker wakeup or system call
# costs more than the work it saves.
comptime BULK_MIN_ELEMENTS = 262_144
comptime BULK_ELEMENTS_PER_WORKER = 65_536
comptime HUGE_PAGE_THRESHOLD_BYTES = 4 * 1024 * 1024
comptime SESSION_POLL_DELAY_NS = 25_000

# Count smaller solves without timing them to avoid two clock reads.
comptime LINEAR_TIMING_MIN_EQUATIONS: Int = 16

# Sections. Defer history updates at this fraction of L3 capacity.
# The RC frame sweep crossed over at 64–90 MiB on a 96 MiB L3.
comptime FIBER_HISTORY_CACHE_FRACTION_NUMERATOR = 2
comptime FIBER_HISTORY_CACHE_FRACTION_DENOMINATOR = 3
comptime DEFAULT_FIBER_HISTORY_CACHE_BYTES = 32 * 1024 * 1024
comptime FIBER3D_WORK_PER_WORKER = 8192
comptime SHELL_REBAR_SLOTS_PER_WORKER = 16384
comptime FIBER_MEMCPY_MIN_ELEMENTS = 1024

# Tcl retry loops. Cache sizes are embedded directly in the parser script.
comptime TCL_RETRY_MAX_STEPS = 500
comptime TCL_RETRY_STEP_MARGIN = 2
comptime TCL_RETRY_BODY_CACHE_LIMIT = "4096"
comptime TCL_RETRY_BRANCH_CACHE_LIMIT = "256"

# Element assembly and GPU fiber dispatch

# Chunks per worker in an overlapped batch. The caller joins after its
# scatter, so workers claim chunks as they finish them; more chunks shorten
# the tail at the join.
comptime PIPELINE_CHUNKS_PER_WORKER = 8

comptime FRAME2D_BATCH = 2048

comptime FRAME2D_MINIMUM_WORK = 384

# Elements computed per parallel batch; bounds the result buffers to about
# 2.5 MB per batch. A sweep of several batches keeps two, so it can scatter one
# while the next computes.
comptime FRAME3D_BATCH: Int = 2048

# A fiber trial is the unit of work. Elastic elements contribute a small fixed
# equivalent for their geometry and global response.
comptime FRAME3D_MINIMUM_WORK: Int = 512

comptime GPU_SHELL_BUDGET_BYTES = 384 * 1024 * 1024
comptime GPU_FIBER_MAX_GROUP_STRIDE = 256

comptime FRAME3D_BASE_WORK = 16

# Bound result storage to about 2.5 MB per batch, even for very large models.
# A sweep of several batches keeps two, so it can scatter one while the next
# computes.
comptime SHELL_BATCH_SIZE = 512

# The estimate charges for each Gauss point and its nonlinear layers, plus
# the force and tangent work. Cached elastic shells only apply a matrix.
comptime SHELL_MINIMUM_WORK = 1024

comptime SHELL_ELASTIC_FORCE_MINIMUM_WORK = 16384
comptime SHELL_ASD_TRIANGLE_WORK = 256
comptime SHELL_MITC9_WORK = 512
comptime SHELL_LAYERED_BASE_WORK = 32
comptime SHELL_LAYER_WORK = 8
comptime SHELL_NONLINEAR_WORK = 128
comptime SHELL_ELASTIC_WORK = 8

comptime CONTINUUM_BATCH_SIZE = 512
comptime CONTINUUM_MINIMUM_WORK = 4096
comptime CONTINUUM_NONLINEAR_POINT_WORK = 6

comptime SURFACE_BATCH_SIZE = 256
# Bound a batch of u-p matrices to about 2 MB. A sweep of several
# batches keeps two, so it can scatter one while the next computes.
comptime SURFACE_BATCH_MATRIX_ENTRIES = 262144
comptime SURFACE_MINIMUM_WORK = 512
comptime SURFACE_MATRIX_WORK_DIVISOR = 4
comptime SURFACE_NONLINEAR_POINT_WORK = 256

# Case execution and solver dispatch

# Below this size the dense solver costs milliseconds and its mode-shape
# signs are the ones existing results were captured with.
comptime SPARSE_EIGEN_MIN_DOFS = 64

# Step and stage progress is advisory, and one write costs more than a whole step of a
# small model, so it is rate limited by wall time. Model size needs no special case:
# steps slower than the interval still report every step.
comptime RUN_PROGRESS_MIN_INTERVAL_NS: Int = 100_000_000

# Automatic fallback for nonlinear force-based beams.
comptime FALLBACK_MIN_ITERATIONS = 100
comptime FALLBACK_ITERATION_MULTIPLIER = 5
comptime FALLBACK_MIN_TOLERANCE = 1.0e-10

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

# Minimum problem size for the GPU sparse backend.
comptime GPU_SPARSE_MIN_DOFS = 256

# Sparse LDLT ordering, factorization, and solves
# The scalar update path applies up to this many source columns per pass
# over a target run, keeping the run's vectors in registers between them.
comptime LDLT_RUN_CHUNK = 8
# Each microtile keeps all of its output in SIMD registers across the rank
# dimension. Packed left tiles and the packed right panel fit together in L2.
comptime LDLT_TILE_ROWS = 2 * simd_width_of[DType.float64]()
comptime LDLT_TILE_COLS = 6
comptime LDLT_WIDE_TILE_COLS = 12
comptime LDLT_CACHE_ROWS = 192
comptime LDLT_MAX_PANEL_COLS = 192
comptime LDLT_PIVOT_BLOCK = 16
# A full pivot block solves this many vectors of rows at once. Two strips
# hide each other's FMA latency but need 32 vector registers.
comptime LDLT_SOLVE_STRIPS = 2 if simd_width_of[DType.float64]() >= 8 else 1
comptime LDLT_MIN_PARALLEL_WORK = 320_000
comptime LDLT_ROWS_PER_LANE = 64
comptime LDLT_CRITICAL_PATH_NUMERATOR = 3
comptime LDLT_CRITICAL_PATH_DENOMINATOR = 4
comptime LDLT_WORK_PER_LANE = 600_000
comptime LDLT_SOLVE_WORK_PER_LANE = 48_000
comptime LDLT_TRAILING_WORK_PER_LANE = 160_000
# Row-block fronts need this many external rows. Each external row block
# keeps at least this many rows and, when a front has several, about
# LDLT_BLOCK_MIN_WORK of update and solve work.
comptime LDLT_BLOCK_MIN_ROWS = 16
comptime LDLT_BLOCK_MIN_WORK = 400_000
# A row block waiting for the next pivot block spins this long before it
# parks on a futex, so a descheduled diagonal worker does not burn the
# time slices of every waiting block when threads outnumber cores.
comptime LDLT_PROGRESS_SPIN_NS = 50_000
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
comptime LDLT_MAILBOX_POLL_NS = 25_000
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

# GPU crossover samples
comptime SHELL_CALIBRATION_POINTS_PER_WORKER = 16_384
comptime SHELL_CALIBRATION_WARMUP = 2
comptime SHELL_CALIBRATION_STEPS = 6
comptime FIBER_CALIBRATION_WARMUP = 3
comptime FIBER_CALIBRATION_STEPS = 8
comptime FIBER_CALIBRATION_SECTION_SIZE = 48


def fiber_calibration_slots() -> List[Int]:
    return [250_000, 500_000, 1_000_000, 2_000_000, 4_000_000]


def shell_calibration_points() -> List[Int]:
    return [16_384, 32_768, 65_536, 131_072]


# Sampling settings for hybrid factor/solve and CPU bandwidth calibration.
comptime HYBRID_CALIBRATION_WARMUP = 2
comptime BANDWIDTH_CALIBRATION_COUNT = 16 * 1024 * 1024
comptime BANDWIDTH_CALIBRATION_ALIGNMENT = 8

# Hybrid calibration lattices (nx, ny, nz, DOFs per node).
comptime HYBRID_TALL = (9, 9, 60, 6)
comptime HYBRID_WIDE = (14, 14, 15, 6)
comptime HYBRID_SHELL = (144, 112, 1, 6)
comptime HYBRID_SOLID = (24, 20, 20, 3)
comptime HYBRID_BRIDGE = (10, 7, 180, 6)

# Above this many cut/team pairs, staged calibration can screen candidates.
comptime HYBRID_FULL_SEARCH_LIMIT = 4
comptime HYBRID_TRIAL_WARMUP = 1

# Shared calibration settings (also exported to Python).
# BEGIN PYTHON EXPORT
# The cap is shared by all batches. Steel02 needs 76 bytes per padded slot.
comptime GPU_FIBER_MAX_SLOTS = 8_000_000
comptime HYBRID_CALIBRATION_STEPS = 5
comptime BANDWIDTH_CALIBRATION_STEPS = 5
comptime HYBRID_PREFIX_PERCENTAGES = (10, 18, 30, 45)
# Probe 75% to 200% of physical cores in quarter-core-count increments.
comptime HYBRID_WORKER_RATIOS = (0.75, 1.0, 1.25, 1.5, 1.75, 2.0)
# Prefer the smallest team within this factor of the best score.
comptime HYBRID_WORKER_SLACK = 1.02
comptime HYBRID_PROBE_TIMEOUT_SECONDS = 60
comptime GPU_CALIBRATION_TIMEOUT_SECONDS = 600
comptime GPU_MIN_SPEEDUP = 1.1
# Shell timings omit two geometry passes, so require more headroom.
comptime GPU_SHELL_MIN_SPEEDUP = 1.5
# END PYTHON EXPORT
