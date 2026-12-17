"""Allocation and fiber history storage."""

comptime HUGE_PAGE_THRESHOLD_BYTES = 4 * 1024 * 1024

# Sections. Defer history updates at this fraction of L3 capacity.
# The RC frame sweep crossed over at 64–90 MiB on a 96 MiB L3.
comptime FIBER_HISTORY_CACHE_FRACTION_NUMERATOR = 2
comptime FIBER_HISTORY_CACHE_FRACTION_DENOMINATOR = 3
comptime DEFAULT_FIBER_HISTORY_CACHE_BYTES = 32 * 1024 * 1024

comptime FIBER_MEMCPY_MIN_ELEMENTS = 1024
