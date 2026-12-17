"""Calibration workloads and acceptance criteria."""

from std.collections import List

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

# Relative error limits for CPU/device agreement and the hybrid solve residual.
comptime FIBER_CALIBRATION_TOLERANCE = 1e-9
comptime SHELL_CALIBRATION_TOLERANCE = 1e-9
comptime HYBRID_RESIDUAL_TOLERANCE = 1e-10
