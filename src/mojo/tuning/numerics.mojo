"""Strut-specific convergence criteria and recovery limits."""

# Automatic fallback for nonlinear force-based beams.
comptime FALLBACK_MIN_ITERATIONS = 100
comptime FALLBACK_ITERATION_MULTIPLIER = 5
comptime FALLBACK_MIN_TOLERANCE = 1.0e-10

# A Ritz pair is accepted when its residual estimate is this small relative
# to its own value, or reaches the rounding floor of the operator.
comptime SPARSE_EIGEN_RESIDUAL_RELATIVE = 1.0e-13
comptime SPARSE_EIGEN_RESIDUAL_ABSOLUTE = 2.0e-15
# Modes this far below the largest `theta` count as infinite, as in the dense
# solver.
comptime SPARSE_EIGEN_FINITE_RATIO = 1.0e-12
# A candidate basis vector that loses this much of its norm to the existing
# basis carries no new direction.
comptime SPARSE_EIGEN_DROP_RATIO = 1.0e-10
comptime SPARSE_EIGEN_MAX_EXPANSIONS = 500
comptime SPARSE_EIGEN_INERTIA_MARGIN = 1.0e-6

# A mode this far above the first one has too little of `K^-1 M` left for
# shift-and-invert to resolve its eigenvalue.
comptime SPARSE_EIGEN_MAX_SPREAD = 1.0e9
