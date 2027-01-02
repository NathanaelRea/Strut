"""Sparse symmetric LDLᵀ with reusable symbolic analysis.

Input is zero-based CSC of the lower triangle, including every diagonal.
Column pointers have length n+1 and each column's row indices are strictly
increasing. The values passed to factorize use this exact input layout.
Row labels fit in signed 32 bits. CSC pointers and factor offsets can be wider.
Analyze owns its resulting permutation and pattern. Call it again if the
dimension, pattern, ordering, or factorization mode changes. An optional
permutation maps each new column to its original index and is used as given.

The factor stores D on the diagonal of L's packed, column-major panels.
Unit diagonals of L are implicit. Each panel shares one sorted list of row
indices below its diagonal block. All numeric and solve storage is allocated
in analyze. Use solve with pre-sized vectors after a successful factorization.
Both vectors are in the original ordering. Solve uses instance scratch space.
A failed factorization invalidates the factor until the next successful one.
A pivot must be finite and exceed both 1e-300 in magnitude and 1e-14 times
the maximum magnitude in the corresponding original matrix row.

SparseLDLT(0) uses the physical performance-core count. SparseLDLT(1) uses
the caller thread. Large supernodal factors reuse native workers and scratch
space created in analyze, and so does the backward solve of a large factor.
CPU results do not depend on the thread count. GPU updates can sum in a different order. Each instance supports one call
at a time.
"""

from calibration_defaults import HYBRID_PREFIX_PERCENTAGES
from tuning.calibration import (
    HYBRID_FULL_SEARCH_LIMIT,
    HYBRID_TRIAL_WARMUP,
)
from tuning.native import NATIVE_CPU_TUNING
from tuning.sparse import (
    LDLTRuntimeTuning,
    LDLT_NATIVE_CACHE_ROWS,
    LDLT_MIN_PARALLEL_WORK,
    LDLT_WORK_PER_LANE,
    LDLT_SOLVE_WORK_PER_LANE,
    LDLT_TRAILING_WORK_PER_LANE,
    LDLT_BLOCK_MIN_WORK,
    LDLT_PROGRESS_SPIN_NS,
    LDLT_MAILBOX_POLL_NS,
    ldlt_work,
    ldlt_wait,
    LDLT_RCM_INSERTION_SORT_LIMIT,
    LDLT_AMD_SQRT_MULTIPLIER,
    LDLT_AMD_SQRT_FLOOR,
    LDLT_AMD_MEAN_FLOOR,
    LDLT_PARK_SPINS,
    LDLT_CLOCK_CHECK_SPINS,
    LDLT_ROWS_PER_LANE,
    LDLT_CRITICAL_PATH_NUMERATOR,
    LDLT_CRITICAL_PATH_DENOMINATOR,
    LDLT_SEPARATOR_MIN_ORDER,
    LDLT_AUTO_MIN_FLOP_REDUCTION_PERCENT,
    LDLT_AMD_RELAXED_DENSE_MULTIPLIER,
    LDLT_AUTO_HUB_DEGREE_MULTIPLIER,
    LDLT_GPU_PREFIX_MIN_FLOPS,
    LDLT_MAILBOX_SPINS,
    LDLT_WIDE_UPDATE_MIN_RANK,
    LDLT_PACKED_UPDATE_MIN_RANK,
    LDLT_RUN_CHUNK,
    LDLT_TILE_ROWS,
    LDLT_TILE_COLS,
    LDLT_WIDE_TILE_COLS,
    LDLT_CACHE_ROWS,
    LDLT_MAX_PANEL_COLS,
    LDLT_PIVOT_BLOCK,
    LDLT_SOLVE_STRIPS,
    LDLT_BLOCK_MIN_ROWS,
    LDLT_PARALLEL_SOLVE_ENTRIES,
    LDLT_PARALLEL_SOLVE_NODE_ENTRIES,
    LDLT_PARALLEL_FORWARD_WORK,
    LDLT_PARALLEL_FORWARD_NODE_WORK,
    LDLT_FORWARD_CHUNK_WORK,
    LDLT_AMD_DENSE_MULTIPLIER,
    LDLT_AUTO_MIN_ORDER,
    LDLT_AUTO_DISSECTION_MIN_FLOPS,
    LDLT_AUTO_DISSECTION_MIN_ADJACENCIES,
    LDLT_AUTO_DEFER_LARGEST_MIN_ORDER,
    LDLT_CHOLMOD_MIN_ORDER,
    LDLT_PARALLEL_FACTOR_MIN_ORDER,
    LDLT_INIT_ENTRIES_PER_LANE,
    LDLT_SOLVE_ROWS_PER_LANE,
    LDLT_BLOCKED_PANEL_MIN_WIDTH,
    LDLT_BLOCKED_PANEL_MIN_HEIGHT,
)
from solver.huge_pages import copy_huge, make_huge_list, reserve_huge_growth, resize_huge
from solver.parallel import (
    bulk_begin,
    bulk_workers,
    parallel_memset_zero,
    strut_parallelize,
    unsafe_untrack,
)
from std.collections import Array, List
from std.math import fma, iota, isfinite, sqrt
from std.memory import unsafe_memset_zero
from std.memory.alloc import unsafe_alloc
from std.atomic import Atomic, Ordering
from std.os import abort, getenv
from std.pathlib import Path
from solver.cholmod_order import nested_dissection_order
from solver.sparse_nd import nested_dissection_regions
from solver.linear_trace import LinearTrace
from solver.panel_update import PanelUpdate
from solver.simd_contiguous import FLOAT64_REDUCTION_WIDTH, FLOAT64_SIMD_WIDTH
from std.sys import CompilationTarget, num_performance_cores, simd_width_of
from std.sys.intrinsics import (
    PrefetchOptions,
    llvm_intrinsic,
    masked_load,
    masked_store,
    prefetch,
)
from std.ffi import external_call
from std.time import perf_counter_ns
from strut_gpu import GpuLdlt, GpuStartup, gpu_build_enabled, require_gpu_backend


def use_staged_calibration(cuts: Int, teams: Int, enabled: Bool) -> Bool:
    return enabled and cuts >= 2 and teams >= 2 and cuts * teams > HYBRID_FULL_SEARCH_LIMIT


struct GpuTrialLeaders:
    """Stable ranking of distinct candidates measured once per round."""

    var best: Int
    var second: Int
    var best_ns: Int
    var second_ns: Int

    def __init__(out self):
        self.best = -1
        self.second = -1
        self.best_ns = Int.MAX
        self.second_ns = Int.MAX

    def record(mut self, candidate: Int, ns: Int):
        if ns < self.best_ns:
            self.second = self.best
            self.second_ns = self.best_ns
            self.best = candidate
            self.best_ns = ns
        elif ns < self.second_ns:
            self.second = candidate
            self.second_ns = ns


trait GpuTrialTimer(Deinitable):
    def _gpu_trial_ns(
        mut self,
        values: List[Float64],
        cut: Int,
        team: Int,
        mut expected_negative: Int,
        screen: Bool,
    ) -> Int:
        ...


def staged_gpu_plan[
    T: GpuTrialTimer
](
    mut timer: T,
    values: List[Float64],
    candidates: List[Int],
    workers: List[Int],
    mut expected_negative: Int,
) -> Tuple[Int, Int]:
    # GPU cuts precede CPU. Any failure returns to the full search so
    # the CPU cannot win without a valid device reference.
    var base = workers[0]
    var cuts = GpuTrialLeaders()
    for cut in candidates:
        var ns = timer._gpu_trial_ns(values, cut, base, expected_negative, True)
        if ns == Int.MAX:
            return -1, -1
        cuts.record(cut, ns)

    # Recheck both finalists even when the first sample looks decisive.
    var confirmed = GpuTrialLeaders()
    for cut in [cuts.best, cuts.second]:
        var ns = timer._gpu_trial_ns(values, cut, base, expected_negative, False)
        if ns == Int.MAX:
            return -1, -1
        confirmed.record(cut, ns)

    var winner = confirmed.best
    var teams = GpuTrialLeaders()
    for i in range(1, len(workers)):
        var team = workers[i]
        var ns = timer._gpu_trial_ns(values, winner, team, expected_negative, True)
        if ns == Int.MAX:
            return -1, -1
        teams.record(team, ns)
    var challenger = timer._gpu_trial_ns(values, winner, teams.best, expected_negative, False)
    if challenger == Int.MAX:
        return -1, -1
    return winner, (teams.best if challenger < confirmed.best_ns else base)


struct SparseOrdering:
    """Auto compares fill, and considers nested dissection on large patterns."""

    comptime AMD = 0
    comptime RCM = 1
    comptime Auto = 2
    comptime NestedDissection = 3
    comptime MultilevelDissection = 4


struct SparseFactorMode:
    comptime Supernodal = 0
    comptime Simplicial = 1


def _ints(n: Int, value: Int = 0) -> List[Int]:
    return make_huge_list(n, value)


def _floats(n: Int) -> List[Float64]:
    return make_huge_list(n, 0.0)


# Labels are 32-bit. Offsets use the compact representation when their
# address range fits, with wide storage for exceptionally large factors.
struct _Offsets(Movable):
    var narrow: List[UInt32]
    var wide: List[Int]
    var compact: Bool

    def __init__(out self, count: Int = 0, limit: Int = 0):
        self.narrow = []
        self.wide = []
        self.compact = limit <= 4_294_967_295
        if self.compact:
            resize_huge(self.narrow, count, UInt32(0))
        else:
            resize_huge(self.wide, count, 0)

    @always_inline
    def __getitem__(self, p: Int) -> Int:
        if self.compact:
            return Int(self.narrow.unsafe_ptr()[unsafe_offset=p])
        return self.wide.unsafe_ptr()[unsafe_offset=p]

    @always_inline
    def set(mut self, p: Int, value: Int):
        if self.compact:
            self.narrow.unsafe_ptr()[unsafe_offset=p] = UInt32(value)
        else:
            self.wide.unsafe_ptr()[unsafe_offset=p] = value

    def copy(self) -> Self:
        var result = Self()
        result.compact = self.compact
        result.narrow = copy_huge(self.narrow)
        result.wide = copy_huge(self.wide)
        return result^


struct _Graph(Movable):
    var ptr: List[Int]
    var rows: List[Int32]

    def __init__(out self, n: Int, nnz: Int):
        self.ptr = _ints(n + 1)
        self.rows = make_huge_list(nnz, Int32(0))

    def allocate_columns(mut self, mut counts: List[Int]):
        for j in range(len(counts)):
            self.ptr[j + 1] = self.ptr[j] + counts[j]
            counts[j] = self.ptr[j]


def _adjacency(n: Int, col_ptr: List[Int], row_idx: List[Int]) -> _Graph:
    var graph = _Graph(n, 2 * (len(row_idx) - n))
    var cursor = _ints(n)
    for j in range(n):
        cursor[j] += col_ptr[j + 1] - col_ptr[j] - 1
        for p in range(col_ptr[j] + 1, col_ptr[j + 1]):
            cursor[row_idx[p]] += 1
    graph.allocate_columns(cursor)
    for j in range(n):
        for p in range(col_ptr[j] + 1, col_ptr[j + 1]):
            var i = row_idx[p]
            graph.rows[cursor[i]] = Int32(j)
            graph.rows[cursor[j]] = Int32(i)
            cursor[i] += 1
            cursor[j] += 1
    return graph^


struct _DegreeBuckets(Movable):
    var head: List[Int]
    var next: List[Int]
    var prev: List[Int]
    var degree: List[Int]
    var minimum: Int

    def __init__(out self, n: Int):
        self.head = _ints(n, -1)
        self.next = _ints(n, -1)
        self.prev = _ints(n, -1)
        self.degree = _ints(n)
        self.minimum = n

    @always_inline
    def insert(mut self, i: Int, degree: Int):
        var head = self.head.unsafe_ptr()
        var next = self.next.unsafe_ptr()
        var prev = self.prev.unsafe_ptr()
        var first = head[unsafe_offset=degree]
        next[unsafe_offset=i] = first
        prev[unsafe_offset=i] = -1
        if first >= 0:
            prev[unsafe_offset=first] = i
        head[unsafe_offset=degree] = i
        self.degree.unsafe_ptr()[unsafe_offset=i] = degree
        self.minimum = min(self.minimum, degree)

    @always_inline
    def remove(mut self, i: Int):
        var next = self.next.unsafe_ptr()
        var prev = self.prev.unsafe_ptr()
        var before = prev[unsafe_offset=i]
        var after = next[unsafe_offset=i]
        if before >= 0:
            next[unsafe_offset=before] = after
        else:
            self.head.unsafe_ptr()[unsafe_offset=self.degree.unsafe_ptr()[unsafe_offset=i]] = after
        if after >= 0:
            prev[unsafe_offset=after] = before

    def pop_min(mut self) -> Int:
        while self.head.unsafe_ptr()[unsafe_offset=self.minimum] < 0:
            self.minimum += 1
        var i = self.head.unsafe_ptr()[unsafe_offset=self.minimum]
        self.remove(i)
        return i


def _rcm(graph: _Graph) -> List[Int]:
    var n = len(graph.ptr) - 1
    var buckets = _DegreeBuckets(n)
    var seen = _ints(n)
    var order = _ints(n)
    var ptr = graph.ptr.unsafe_ptr()
    var rows = graph.rows.unsafe_ptr()
    var degrees = buckets.degree.unsafe_ptr()
    var queue = order.unsafe_ptr()

    def degree_order(a: Int, b: Int) {imm} -> Bool:
        return degrees[unsafe_offset=a] < degrees[unsafe_offset=b] or (
            degrees[unsafe_offset=a] == degrees[unsafe_offset=b] and a < b
        )

    for i in range(n - 1, -1, -1):
        buckets.insert(i, ptr[unsafe_offset=i + 1] - ptr[unsafe_offset=i])

    var tail = 0
    while tail < n:
        var seed = buckets.pop_min()
        var head = tail
        order[tail] = seed
        tail += 1
        seen[seed] = 1
        while head < tail:
            var i = order[head]
            head += 1
            var first = tail
            for p in range(ptr[unsafe_offset=i], ptr[unsafe_offset=i + 1]):
                var j = Int(rows[unsafe_offset=p])
                if seen[j] == 0:
                    seen[j] = 1
                    buckets.remove(j)
                    queue[unsafe_offset=tail] = j
                    tail += 1
            # Keep insertion sort for short queues. Large neighborhoods
            # use the library sort to avoid quadratic work at dense hubs.
            if tail - first > LDLT_RCM_INSERTION_SORT_LIMIT:
                sort(Span(unsafe_ptr=queue.unsafe_offset(first), length=tail - first), degree_order)
            else:
                for p in range(first + 1, tail):
                    var j = queue[unsafe_offset=p]
                    var k = p
                    while (
                        k > first
                        and degrees[unsafe_offset=queue[unsafe_offset=k - 1]]
                        > degrees[unsafe_offset=j]
                    ):
                        queue[unsafe_offset=k] = queue[unsafe_offset=k - 1]
                        k -= 1
                    queue[unsafe_offset=k] = j
    for i in range(n // 2):
        var j = n - 1 - i
        var saved = order[i]
        order[i] = order[j]
        order[j] = saved
    return order^


def _amd[
    partitioned: Bool = False
](
    graph: _Graph,
    dense_multiplier: Int = LDLT_AMD_DENSE_MULTIPLIER,
    partitions: List[Int] = [],
    regions: List[Int] = [],
    dense_limit_override: Int = 0,
) -> List[Int]:
    # In the quotient graph, a live variable references direct neighbors
    # (>= 0) and incident elements (< 0). An element represents a clique of its
    # remaining variables. A pivot reuses its variable ID as an element.
    var n = len(graph.ptr) - 1
    var ptr = graph.ptr.unsafe_ptr()
    var rows = graph.rows.unsafe_ptr()
    var buckets = _DegreeBuckets(n)
    # Lists hold 32-bit labels, which halves their memory traffic.
    var links: List[List[Int32]] = List[List[Int32]](capacity=n)
    var live_list = _ints(n, 1)
    var size_list = _ints(n, -1)
    var stamp_list = _ints(n, -1)
    var external_list = _ints(n)
    var element_stamp_list = _ints(n, -1)
    var dense: List[Int] = []
    var order: List[Int] = List[Int](capacity=n)
    var frontier = _ints(n)
    var live = live_list.unsafe_ptr()
    var size = size_list.unsafe_ptr()
    var stamp = stamp_list.unsafe_ptr()
    var external = external_list.unsafe_ptr()
    var element_stamp = element_stamp_list.unsafe_ptr()
    # Include a degree-relative cutoff so floor masters are detected in
    # large low-degree meshes even when they fall below the sqrt(n) bound.
    var mean_degree = len(graph.rows) // max(1, n)
    var dense_limit = min(
        max(LDLT_AMD_SQRT_FLOOR, Int(LDLT_AMD_SQRT_MULTIPLIER * sqrt(Float64(n)))),
        max(LDLT_AMD_MEAN_FLOOR, dense_multiplier * mean_degree),
    )
    if dense_limit_override > 0:
        dense_limit = dense_limit_override

    for i in range(n):
        if ptr[unsafe_offset=i + 1] - ptr[unsafe_offset=i] > dense_limit:
            live[unsafe_offset=i] = 0
            dense.append(i)
    for i in range(n):
        var neighbors: List[Int32] = []
        if live[unsafe_offset=i] != 0:
            neighbors.reserve(ptr[unsafe_offset=i + 1] - ptr[unsafe_offset=i])
            for p in range(ptr[unsafe_offset=i], ptr[unsafe_offset=i + 1]):
                var j = Int(rows[unsafe_offset=p])
                if live[unsafe_offset=j] != 0:
                    neighbors.append(Int32(j))

            comptime if partitioned:
                buckets.degree[i] = len(neighbors)
            else:
                buckets.insert(i, len(neighbors))
        links.append(neighbors^)

    var remaining = n - len(dense)
    var lists = links.unsafe_ptr()
    var next_partition = 0
    var active_region = -1
    var active_count = 0
    var group = regions.unsafe_ptr()
    while remaining > 0:
        comptime if partitioned:
            while active_count == 0:
                active_region = group[unsafe_offset=partitions[next_partition]]
                buckets.minimum = n
                while (
                    next_partition < n
                    and group[unsafe_offset=partitions[next_partition]] == active_region
                ):
                    var i = partitions[next_partition]
                    if live[unsafe_offset=i] != 0:
                        buckets.insert(i, buckets.degree[i])
                        active_count += 1
                    next_partition += 1
            active_count -= 1

        var pivot = buckets.pop_min()
        live[unsafe_offset=pivot] = 0
        order.append(pivot)
        remaining -= 1

        # Form the new frontier and absorb elements incident on the pivot.
        var count = 0
        for p in range(len(lists[unsafe_offset=pivot])):
            var entry = Int(lists[unsafe_offset=pivot].unsafe_ptr()[unsafe_offset=p])
            if entry >= 0:
                if live[unsafe_offset=entry] != 0 and stamp[unsafe_offset=entry] != pivot:
                    stamp[unsafe_offset=entry] = pivot
                    frontier.unsafe_ptr()[unsafe_offset=count] = entry
                    count += 1
            else:
                var element = -entry - 1
                if size[unsafe_offset=element] < 0:
                    continue
                var members = lists[unsafe_offset=element].unsafe_ptr()
                for k in range(len(lists[unsafe_offset=element])):
                    var j = Int(members[unsafe_offset=k])
                    if live[unsafe_offset=j] != 0 and stamp[unsafe_offset=j] != pivot:
                        stamp[unsafe_offset=j] = pivot
                        frontier.unsafe_ptr()[unsafe_offset=count] = j
                        count += 1
                size[unsafe_offset=element] = -1
                lists[unsafe_offset=element] = List[Int32]()

        # Count E \ frontier once per old element. Update each degree using
        # the sum of its external element sizes, without forming their union.
        var members = frontier.unsafe_ptr()
        for k in range(count):
            var i = members[unsafe_offset=k]

            comptime if partitioned:
                if group[unsafe_offset=i] == active_region:
                    buckets.remove(i)
            else:
                buckets.remove(i)
            var neighbors = lists[unsafe_offset=i].unsafe_ptr()
            for q in range(len(lists[unsafe_offset=i])):
                var entry = Int(neighbors[unsafe_offset=q])
                if entry < 0:
                    var element = -entry - 1
                    if size[unsafe_offset=element] >= 0:
                        if element_stamp[unsafe_offset=element] != pivot:
                            element_stamp[unsafe_offset=element] = pivot
                            external[unsafe_offset=element] = size[unsafe_offset=element]
                        external[unsafe_offset=element] -= 1

        var kept = 0
        for k in range(count):
            var i = members[unsafe_offset=k]
            var neighbors = lists[unsafe_offset=i].unsafe_ptr()
            var length = 0
            var degree = 0
            for q in range(len(lists[unsafe_offset=i])):
                var entry = Int(neighbors[unsafe_offset=q])
                if entry >= 0:
                    if live[unsafe_offset=entry] == 0 or stamp[unsafe_offset=entry] == pivot:
                        continue
                    degree += 1
                else:
                    var element = -entry - 1
                    if size[unsafe_offset=element] < 0:
                        continue
                    if external[unsafe_offset=element] == 0:
                        # The new element subsumes this old one.
                        size[unsafe_offset=element] = -1
                        lists[unsafe_offset=element] = List[Int32]()
                        continue
                    degree += external[unsafe_offset=element]
                neighbors[unsafe_offset=length] = Int32(entry)
                length += 1

            if length == 0 and (not partitioned or group[unsafe_offset=i] == active_region):
                # All its neighbors are already in the pivot's clique.
                order.append(i)
                live[unsafe_offset=i] = 0
                remaining -= 1

                comptime if partitioned:
                    active_count -= 1
                lists[unsafe_offset=i] = List[Int32]()
            else:
                lists[unsafe_offset=i].resize(length, Int32(0))
                lists[unsafe_offset=i].append(Int32(-pivot - 1))
                buckets.degree.unsafe_ptr()[unsafe_offset=i] = min(
                    degree, buckets.degree.unsafe_ptr()[unsafe_offset=i]
                )
                members[unsafe_offset=kept] = i
                kept += 1

        lists[unsafe_offset=pivot] = List[Int32](capacity=kept)
        for k in range(kept):
            var i = members[unsafe_offset=k]
            lists[unsafe_offset=pivot].append(Int32(i))
            var degree = min(remaining - 1, buckets.degree.unsafe_ptr()[unsafe_offset=i] + kept - 1)

            comptime if partitioned:
                if group[unsafe_offset=i] == active_region:
                    buckets.insert(i, degree)
                else:
                    buckets.degree[i] = degree
            else:
                buckets.insert(i, degree)
        size[unsafe_offset=pivot] = kept
    for i in range(len(dense)):
        order.append(dense[i])
    return order^


struct _SeparatorSearch(Movable):
    var region: List[Int]
    var seen: List[Int]
    var distance: List[Int]
    var queue: List[Int]
    var scratch: List[Int]
    var visit: Int
    var next_region: Int

    def __init__(out self, n: Int):
        self.region = _ints(n)
        self.seen = _ints(n, -1)
        self.distance = _ints(n)
        self.queue = _ints(n)
        self.scratch = _ints(n)
        self.visit = -1
        self.next_region = 1

    def bfs(mut self, graph: _Graph, seed: Int, region_id: Int) -> Int:
        self.visit += 1
        var visit = self.visit
        var seen = self.seen.unsafe_ptr()
        var distance = self.distance.unsafe_ptr()
        var queue = self.queue.unsafe_ptr()
        var region = self.region.unsafe_ptr()
        var ptr = graph.ptr.unsafe_ptr()
        var rows = graph.rows.unsafe_ptr()
        queue[unsafe_offset=0] = seed
        seen[unsafe_offset=seed] = visit
        distance[unsafe_offset=seed] = 0
        var head = 0
        var end = 1
        while head < end:
            var vertex = queue[unsafe_offset=head]
            head += 1
            var next_depth = distance[unsafe_offset=vertex] + 1
            for p in range(ptr[unsafe_offset=vertex], ptr[unsafe_offset=vertex + 1]):
                var neighbor = Int(rows[unsafe_offset=p])
                if (
                    region[unsafe_offset=neighbor] == region_id
                    and seen[unsafe_offset=neighbor] != visit
                ):
                    seen[unsafe_offset=neighbor] = visit
                    distance[unsafe_offset=neighbor] = next_depth
                    queue[unsafe_offset=end] = neighbor
                    end += 1
        return end

    def split(
        mut self,
        graph: _Graph,
        order: Pointer[Int, MutUntrackedOrigin],
        start: Int,
        end: Int,
        region_id: Int,
    ):
        var count = end - start
        if count < LDLT_SEPARATOR_MIN_ORDER:
            return

        var reached = self.bfs(graph, order[unsafe_offset=start], region_id)
        if reached == count:
            # A low-degree vertex in the final layer approximates a
            # peripheral start without relying on coordinates or numbering.
            var seed = self.queue[reached - 1]
            var final_level = self.distance[seed]
            for k in range(reached - 2, -1, -1):
                var vertex = self.queue[k]
                if self.distance[vertex] < final_level:
                    break
                if (
                    graph.ptr[vertex + 1] - graph.ptr[vertex]
                    < graph.ptr[seed + 1] - graph.ptr[seed]
                ):
                    seed = vertex
            _ = self.bfs(graph, seed, region_id)

        var cutoff = -1
        var left = reached
        var right = count - reached
        if reached == count:
            var best_size = count
            var k = 0
            while k < count:
                var level = self.distance[self.queue[k]]
                var first = k
                k += 1
                while k < count and self.distance[self.queue[k]] == level:
                    k += 1
                var size = k - first
                if min(first, count - k) >= count // 3 and size < best_size:
                    cutoff = level
                    best_size = size
                    left = first
                    right = count - k
            if cutoff < 0 or best_size > count // 5:
                return
        elif min(left, right) < count // 4:
            # AMD already handles disconnected components. Avoid repeatedly
            # stripping tiny components from a large region.
            return

        var left_region = self.next_region
        var right_region = left_region + 1
        var separator_region = left_region + 2
        self.next_region += 3
        var scratch = self.scratch.unsafe_ptr()
        var region = self.region.unsafe_ptr()
        var visit = self.visit
        for i in range(start, end):
            var vertex = order[unsafe_offset=i]
            var distance = self.distance[vertex]
            if self.seen[vertex] == visit and (cutoff < 0 or distance < cutoff):
                region[unsafe_offset=vertex] = left_region
            elif cutoff >= 0 and distance == cutoff:
                region[unsafe_offset=vertex] = separator_region
            else:
                region[unsafe_offset=vertex] = right_region

        # A BFS layer includes vertices that only touch one interior.
        # Move those across the boundary whenever the cut still separates
        # the two subgraphs. Read the updated side of every neighbor.
        for i in range(start, end):
            var vertex = order[unsafe_offset=i]
            if region[unsafe_offset=vertex] != separator_region:
                continue
            var touches_left = False
            var touches_right = False
            for p in range(graph.ptr[vertex], graph.ptr[vertex + 1]):
                var neighbor = Int(graph.rows[p])
                touches_left |= region[unsafe_offset=neighbor] == left_region
                touches_right |= region[unsafe_offset=neighbor] == right_region
            if not touches_right and (touches_left or left <= right):
                region[unsafe_offset=vertex] = left_region
                left += 1
            elif not touches_left:
                region[unsafe_offset=vertex] = right_region
                right += 1

        var left_at = start
        var right_at = start + left
        var separator_at = right_at + right
        for i in range(start, end):
            var vertex = order[unsafe_offset=i]
            if region[unsafe_offset=vertex] == left_region:
                scratch[unsafe_offset=left_at] = vertex
                left_at += 1
            elif region[unsafe_offset=vertex] == right_region:
                scratch[unsafe_offset=right_at] = vertex
                right_at += 1
            else:
                scratch[unsafe_offset=separator_at] = vertex
                separator_at += 1
        for i in range(start, end):
            order[unsafe_offset=i] = scratch[unsafe_offset=i]
        self.split(graph, order, start, start + left, left_region)
        self.split(graph, order, start + left, start + left + right, right_region)


def _bfs_nested_dissection(graph: _Graph, amd_order: List[Int]) -> List[Int]:
    # Constrain AMD to eliminate each interior before its separator.
    var order = amd_order.copy()
    var search = _SeparatorSearch(len(order))
    search.split(graph, unsafe_untrack(order.unsafe_ptr()), 0, len(order), 0)
    if search.next_region == 1:
        return order^
    # Keep the same relaxed hub cutoff used by the Auto candidate. The
    # quotient graph can then account for these edges when ordering a cut.
    return _amd[True](graph, LDLT_AMD_RELAXED_DENSE_MULTIPLIER, order, search.region)


struct _PermutedTriangle(Movable):
    var graph: _Graph
    var input: _Offsets

    def __init__(
        out self,
        inverse: List[Int],
        col_ptr: List[Int],
        row_idx: List[Int],
        upper: Bool,
    ):
        var n = len(inverse)
        var nnz = len(row_idx)
        self.graph = _Graph(n, nnz)
        self.input = _Offsets(nnz, nnz)
        var cursor = _ints(n)
        var perm = inverse.unsafe_ptr()
        var starts = col_ptr.unsafe_ptr()
        var rows = row_idx.unsafe_ptr()
        for j in range(n):
            var k = perm[unsafe_offset=j]
            for p in range(starts[unsafe_offset=j], starts[unsafe_offset=j + 1]):
                var i = perm[unsafe_offset=rows[unsafe_offset=p]]
                cursor[max(i, k) if upper else min(i, k)] += 1
        self.graph.allocate_columns(cursor)
        for j in range(n):
            var k = perm[unsafe_offset=j]
            for p in range(starts[unsafe_offset=j], starts[unsafe_offset=j + 1]):
                var i = perm[unsafe_offset=rows[unsafe_offset=p]]
                var col = max(i, k) if upper else min(i, k)
                self.graph.rows[cursor[col]] = Int32(min(i, k) if upper else max(i, k))
                self.input.set(cursor[col], p)
                cursor[col] += 1


def _etree(graph: _Graph, order: List[Int], inverse: List[Int]) -> List[Int]:
    var n = len(order)
    var parent = _ints(n, -1)
    var ancestor = _ints(n, -1)
    var starts = graph.ptr.unsafe_ptr()
    var rows = graph.rows.unsafe_ptr()
    var path = ancestor.unsafe_ptr()
    var perm = inverse.unsafe_ptr()
    for k in range(n):
        var col = order[k]
        for p in range(starts[unsafe_offset=col], starts[unsafe_offset=col + 1]):
            var i = perm[unsafe_offset=Int(rows[unsafe_offset=p])]
            while i >= 0 and i < k:
                var next = path[unsafe_offset=i]
                path[unsafe_offset=i] = k
                if next < 0:
                    parent.unsafe_ptr()[unsafe_offset=i] = k
                i = next
    return parent^


def _postorder(parent: List[Int]) -> List[Int]:
    var n = len(parent)
    var child = _ints(n, -1)
    var sibling = _ints(n)
    var stack = _ints(n)
    var post = _ints(n)
    for i in range(n - 1, -1, -1):
        var p = parent[i]
        if p >= 0:
            sibling[i] = child[p]
            child[p] = i
    var written = 0
    for root in range(n):
        if parent[root] >= 0:
            continue
        var top = 0
        stack[top] = root
        while top >= 0:
            var i = stack[top]
            var j = child[i]
            if j < 0:
                post[written] = i
                written += 1
                top -= 1
            else:
                child[i] = sibling[j]
                top += 1
                stack[top] = j
    return post^


def _column_counts(
    graph: _Graph,
    order: List[Int],
    inverse: List[Int],
    parent: List[Int],
    post: List[Int],
) -> List[Int]:
    # Gilbert–Ng–Peyton column counts use the union of etree paths
    # contributing to each L row. Skeleton leaves and their least common
    # ancestors determine the deltas to accumulate along the tree.
    var n = len(parent)
    var count = _ints(n)
    var first = _ints(n, -1)
    var last_first = _ints(n, -1)
    var last_leaf = _ints(n, -1)
    var ancestor = _ints(n)
    var starts = graph.ptr.unsafe_ptr()
    var rows = graph.rows.unsafe_ptr()
    for k in range(n):
        var j = post[k]
        count[j] = Int(first[j] < 0)
        while j >= 0 and first[j] < 0:
            first[j] = k
            j = parent[j]
        ancestor[k] = k
    for k in range(n):
        var j = post[k]
        var up = parent[j]
        if up >= 0:
            count[up] -= 1
        var col = order[j]
        for p in range(starts[unsafe_offset=col], starts[unsafe_offset=col + 1]):
            var i = inverse.unsafe_ptr()[unsafe_offset=Int(rows[unsafe_offset=p])]
            if i <= j or first[j] <= last_first[i]:
                continue
            last_first[i] = first[j]
            var previous = last_leaf[i]
            last_leaf[i] = j
            count[j] += 1
            if previous >= 0:
                var root = previous
                while root != ancestor[root]:
                    root = ancestor[root]
                while previous != root:
                    var next = ancestor[previous]
                    ancestor[previous] = root
                    previous = next
                count[root] -= 1
        if up >= 0:
            ancestor[j] = up
    for j in range(n):
        if parent[j] >= 0:
            count[parent[j]] += count[j]
    return count^


struct _SymbolicOrder(Movable):
    var kind: Int
    var order: List[Int]
    var parent: List[Int]
    var post: List[Int]
    var counts: List[Int]
    var nnz: Int
    var flops: Int

    def __init__(
        out self,
        graph: _Graph,
        kind: Int,
        permutation: List[Int] = [],
        dense_multiplier: Int = LDLT_AMD_DENSE_MULTIPLIER,
        dense_limit_override: Int = 0,
    ):
        self.kind = kind
        if len(permutation) > 0:
            self.order = permutation.copy()
        elif kind == SparseOrdering.RCM:
            self.order = _rcm(graph)
        else:
            self.order = _amd(graph, dense_multiplier, dense_limit_override=dense_limit_override)
        var inverse = _ints(len(self.order))
        for j in range(len(self.order)):
            inverse[self.order[j]] = j
        self.parent = _etree(graph, self.order, inverse)
        self.post = _postorder(self.parent)
        self.counts = _column_counts(graph, self.order, inverse, self.parent, self.post)
        self.nnz = 0
        self.flops = 0
        for i in range(len(self.counts)):
            var count = self.counts[i]
            self.nnz += count
            self.flops += count * count - 1

    def apply_postorder(mut self):
        # Tree postordering improves locality without changing fill.
        # Keep the RCM numbering intact to preserve its bandwidth.
        if self.kind == SparseOrdering.RCM:
            return
        var n = len(self.order)
        var old_to_new = _ints(n)
        var ordered = _ints(n)
        var changed = False
        for j in range(n):
            var old = self.post[j]
            changed |= old != j
            old_to_new[old] = j
            ordered[j] = self.order[old]
        if not changed:
            return
        var parent = _ints(n, -1)
        var counts = _ints(n)
        for j in range(n):
            var old = self.post[j]
            var p = self.parent[old]
            if p >= 0:
                parent[j] = old_to_new[p]
            counts[j] = self.counts[old]
        self.order = ordered^
        self.parent = parent^
        self.counts = counts^


def _validate_symbolic_input(
    n: Int, col_ptr: List[Int], row_idx: List[Int], ordering: Int, dense_multiplier: Int
) raises:
    if dense_multiplier < 1 or dense_multiplier > 128:
        raise Error("sparse LDLT dense degree multiplier must be from 1 to 128")
    if (
        ordering != SparseOrdering.AMD
        and ordering != SparseOrdering.RCM
        and ordering != SparseOrdering.Auto
        and ordering != SparseOrdering.NestedDissection
        and ordering != SparseOrdering.MultilevelDissection
    ):
        raise Error("unknown sparse LDLT ordering")
    if n < 0 or n > 2_147_483_647:
        raise Error("sparse LDLT dimension exceeds the supported 32-bit row range")
    if len(col_ptr) != n + 1 or col_ptr[0] != 0:
        raise Error("invalid sparse LDLT column pointers")
    if col_ptr[n] != len(row_idx):
        raise Error("sparse LDLT column pointers do not cover the row indices")
    for j in range(n):
        var start = col_ptr[j]
        var end = col_ptr[j + 1]
        if end <= start or end > len(row_idx) or row_idx[start] != j:
            raise Error("sparse LDLT columns must start with the diagonal")
        var previous = j
        for p in range(start + 1, end):
            var i = row_idx[p]
            if i <= previous or i >= n:
                raise Error("sparse LDLT row indices must be sorted and unique")
            previous = i


def _nested_symbolic(graph: _Graph, amd_order: List[Int]) -> _SymbolicOrder:
    var order = _bfs_nested_dissection(graph, amd_order)
    return _SymbolicOrder(graph, SparseOrdering.NestedDissection, order)


def _multilevel_symbolic(graph: _Graph, threads: Int = 1, first_worker: Int = 0) -> _SymbolicOrder:
    var partition = nested_dissection_regions(graph.ptr, graph.rows, threads, first_worker)
    var order = _amd[True](graph, LDLT_AMD_RELAXED_DENSE_MULTIPLIER, partition[0], partition[1])
    return _SymbolicOrder(graph, SparseOrdering.MultilevelDissection, order)


def _reduces_factor_work(current: _SymbolicOrder, trial: _SymbolicOrder) -> Bool:
    return trial.nnz <= current.nnz and trial.flops <= current.flops - (
        current.flops // 100 * LDLT_AUTO_MIN_FLOP_REDUCTION_PERCENT
    )


# The orderings Auto can compare, numbered by `_auto_candidate`.
comptime _RCM_CANDIDATE = 0
comptime _AMD_CANDIDATE = 1
comptime _HUB_AMD_CANDIDATE = 2
comptime _DEFERRED_AMD_CANDIDATE = 3
comptime _MULTILEVEL_CANDIDATE = 4
comptime _AUTO_CANDIDATES = 5


@fieldwise_init
struct _AutoPlan(ImplicitlyCopyable):
    """Which hub-aware AMD variants suit an Auto pattern."""

    # High-degree hubs can benefit from the looser, sqrt(n)-limited AMD
    # cutoff. Test it only for larger patterns with degree outliers.
    var hub_cutoffs: Bool
    # The wide cutoff keeps every hub. Also try postponing only the
    # highest-degree class, while keeping other hubs in the quotient graph.
    var defer_largest: Bool
    var defer_limit: Int


def _auto_plan(graph: _Graph, dense_multiplier: Int) -> _AutoPlan:
    var plan = _AutoPlan(False, False, 0)
    var n = len(graph.ptr) - 1
    if dense_multiplier != LDLT_AMD_DENSE_MULTIPLIER or n < LDLT_AUTO_MIN_ORDER:
        return plan
    var threshold = LDLT_AUTO_HUB_DEGREE_MULTIPLIER * max(1, len(graph.rows) // n)
    var max_degree = 0
    for j in range(n):
        max_degree = max(max_degree, graph.ptr[j + 1] - graph.ptr[j])
    if max_degree > threshold:
        plan.hub_cutoffs = True
        var broad_limit = min(
            Int(LDLT_AMD_SQRT_MULTIPLIER * sqrt(Float64(n))),
            LDLT_AMD_RELAXED_DENSE_MULTIPLIER * (len(graph.rows) // n),
        )
        if n >= LDLT_AUTO_DEFER_LARGEST_MIN_ORDER and max_degree <= broad_limit:
            plan.defer_largest = True
            plan.defer_limit = max_degree - 1
    return plan


def _auto_candidate(
    graph: _Graph,
    candidate: Int,
    dense_multiplier: Int,
    plan: _AutoPlan,
    threads: Int = 1,
    first_worker: Int = 0,
) -> _SymbolicOrder:
    if candidate == _RCM_CANDIDATE:
        return _SymbolicOrder(graph, SparseOrdering.RCM)
    if candidate == _AMD_CANDIDATE:
        return _SymbolicOrder(graph, SparseOrdering.AMD, dense_multiplier=dense_multiplier)
    if candidate == _HUB_AMD_CANDIDATE:
        return _SymbolicOrder(
            graph, SparseOrdering.AMD, dense_multiplier=LDLT_AMD_RELAXED_DENSE_MULTIPLIER
        )
    if candidate == _DEFERRED_AMD_CANDIDATE:
        return _SymbolicOrder(graph, SparseOrdering.AMD, dense_limit_override=plan.defer_limit)
    return _multilevel_symbolic(graph, threads, first_worker)


struct _AutoCandidates(Movable):
    """Candidate orderings by number. `take` hands over one computed ahead of
    time, or computes it now."""

    var found: List[Optional[_SymbolicOrder]]

    def __init__(out self):
        self.found = List[Optional[_SymbolicOrder]](capacity=_AUTO_CANDIDATES)
        for _ in range(_AUTO_CANDIDATES):
            self.found.append(None)

    def take(
        mut self,
        graph: _Graph,
        candidate: Int,
        dense_multiplier: Int,
        plan: _AutoPlan,
        threads: Int,
    ) -> _SymbolicOrder:
        if self.found[candidate]:
            return self.found[candidate].take()
        return _auto_candidate(graph, candidate, dense_multiplier, plan, threads)


def _choose_auto(
    graph: _Graph,
    matrix_nnz: Int,
    dense_multiplier: Int,
    plan: _AutoPlan,
    mut candidates: _AutoCandidates,
    threads: Int,
) -> _SymbolicOrder:
    """Pick the Auto ordering. Candidates missing from `candidates` are
    computed when a rule first needs them, so the choice never depends on
    which ones were computed ahead of time."""
    var n = len(graph.ptr) - 1
    var symbolic = candidates.take(graph, _RCM_CANDIDATE, dense_multiplier, plan, threads)
    # RCM can preserve a band without any fill. That is optimal, so
    # skip the more expensive quotient-graph search in that case.
    if symbolic.nnz > matrix_nnz:
        var amd = candidates.take(graph, _AMD_CANDIDATE, dense_multiplier, plan, threads)
        if amd.nnz <= symbolic.nnz:
            symbolic = amd^
    if plan.hub_cutoffs and symbolic.nnz > matrix_nnz:
        var alternate = candidates.take(graph, _HUB_AMD_CANDIDATE, dense_multiplier, plan, threads)
        if alternate.nnz < symbolic.nnz and alternate.flops < symbolic.flops:
            symbolic = alternate^
        if plan.defer_largest:
            var defer_largest = candidates.take(
                graph, _DEFERRED_AMD_CANDIDATE, dense_multiplier, plan, threads
            )
            if _reduces_factor_work(symbolic, defer_largest):
                symbolic = defer_largest^
    # Symbolic work must be large enough to repay a second ordering.
    # Require at least a 15% predicted FLOP reduction with no fill increase.
    if (
        symbolic.kind == SparseOrdering.AMD
        and n >= LDLT_AUTO_MIN_ORDER
        and symbolic.flops >= LDLT_AUTO_DISSECTION_MIN_FLOPS
    ):
        # The multilevel cut beat the breadth-first one on every measured
        # pattern. Try it first and keep the layered cut as the fallback.
        var multilevel = candidates.take(
            graph, _MULTILEVEL_CANDIDATE, dense_multiplier, plan, threads
        )
        if _reduces_factor_work(symbolic, multilevel):
            return multilevel^
        var nd = _nested_symbolic(graph, symbolic.order)
        if _reduces_factor_work(symbolic, nd):
            symbolic = nd^
    return symbolic^


def _compute_auto_candidates(
    graph: _Graph,
    dense_multiplier: Int,
    plan: _AutoPlan,
    mut candidates: _AutoCandidates,
    threads: Int,
    multilevel: Bool,
):
    """Compute, side by side, the candidates `_choose_auto` will probably
    need once RCM leaves fill. Each candidate is computed exactly as on its
    own, so the choice stays the same at every thread count."""
    # The longest first: the caller runs task 0, and only the caller may
    # start the nested batch that splits the multilevel partition.
    var tasks = List[Int](capacity=_AUTO_CANDIDATES)
    if multilevel:
        tasks.append(_MULTILEVEL_CANDIDATE)
    if plan.hub_cutoffs:
        tasks.append(_HUB_AMD_CANDIDATE)
    if plan.defer_largest:
        tasks.append(_DEFERRED_AMD_CANDIDATE)
    tasks.append(_AMD_CANDIDATE)
    var lanes = min(threads, len(tasks))
    if lanes < 2:
        return
    # Lane k starts with task k, then each lane takes the next unstarted
    # task. The multilevel partition uses the threads the lanes leave.
    var nested_threads = max(1, threads - (lanes - 1))
    var next_task = Int32(lanes)
    var next_ptr = unsafe_untrack(Pointer(to=next_task))
    var found = unsafe_untrack(candidates.found.unsafe_ptr())
    var task_codes = unsafe_untrack(tasks.unsafe_ptr())
    var task_count = len(tasks)

    def run_lane(lane: Int) {imm}:
        var task = lane
        while task < task_count:
            var candidate = task_codes[unsafe_offset=task]
            found[unsafe_offset=candidate] = _auto_candidate(
                graph,
                candidate,
                dense_multiplier,
                plan,
                nested_threads if lane == 0 else 1,
                lanes - 1,
            )
            task = Int(Atomic[Int32].fetch_add[ordering=Ordering.RELAXED](next_ptr, Int32(1)))

    strut_parallelize(run_lane, lanes)
    # Workers reach these only through untracked pointers.
    _ = len(tasks)
    _ = next_task


def _choose_symbolic(
    graph: _Graph,
    matrix_nnz: Int,
    ordering: Int,
    permutation: List[Int],
    dense_multiplier: Int,
    threads: Int = 1,
) -> _SymbolicOrder:
    var custom_order = len(permutation) > 0
    if not custom_order and ordering == SparseOrdering.NestedDissection:
        return _nested_symbolic(graph, _amd(graph, dense_multiplier))
    if not custom_order and ordering == SparseOrdering.MultilevelDissection:
        return _multilevel_symbolic(graph, threads)
    if custom_order or ordering != SparseOrdering.Auto:
        var kind = SparseOrdering.AMD if (
            not custom_order and ordering == SparseOrdering.AMD
        ) else SparseOrdering.RCM
        return _SymbolicOrder(graph, kind, permutation, dense_multiplier)
    var plan = _auto_plan(graph, dense_multiplier)
    var candidates = _AutoCandidates()
    # RCM alone decides whether any other candidate is needed. The multilevel
    # one is only worth computing ahead for a large pattern whose factor work
    # already passes the bar `_choose_auto` sets for it.
    var rcm = _auto_candidate(graph, _RCM_CANDIDATE, dense_multiplier, plan)
    if threads > 1 and rcm.nnz > matrix_nnz:
        var n = len(graph.ptr) - 1
        var multilevel = (
            n >= LDLT_AUTO_MIN_ORDER
            and len(graph.rows) >= LDLT_AUTO_DISSECTION_MIN_ADJACENCIES
            and rcm.flops >= LDLT_AUTO_DISSECTION_MIN_FLOPS
        )
        _compute_auto_candidates(graph, dense_multiplier, plan, candidates, threads, multilevel)
    candidates.found[_RCM_CANDIDATE] = rcm^
    return _choose_auto(graph, matrix_nnz, dense_multiplier, plan, candidates, threads)


def _resize_zeroed(mut values: List[Float64], length: Int, threads: Int):
    """`resize_huge(values, length, 0.0)` that zeroes new elements in parallel,
    which also spreads their first-touch page faults over the workers."""
    var old = len(values)
    reserve_huge_growth(values, length)
    values.resize(unsafe_uninit_length=length)
    if length > old:
        parallel_memset_zero(
            unsafe_untrack(values.unsafe_ptr()).unsafe_offset(old), length - old, threads
        )


@fieldwise_init
struct SparseOrderingEstimate(ImplicitlyCopyable):
    var nnz: Int
    var flops: Int


def estimate_sparse_ldlt_ordering(
    n: Int,
    col_ptr: List[Int],
    row_idx: List[Int],
    ordering: Int = SparseOrdering.Auto,
    dense_multiplier: Int = LDLT_AMD_DENSE_MULTIPLIER,
    order_library: String = "",
) raises -> SparseOrderingEstimate:
    """Count structural factor entries and operations with no panel or factor allocation."""
    _validate_symbolic_input(n, col_ptr, row_idx, ordering, dense_multiplier)
    var graph = _adjacency(n, col_ptr, row_idx)
    var permutation: List[Int] = []
    if order_library != "" and n >= LDLT_CHOLMOD_MIN_ORDER:
        permutation = nested_dissection_order(order_library, n, col_ptr, row_idx)
    var symbolic = _choose_symbolic(graph, len(row_idx), ordering, permutation, dense_multiplier)
    return SparseOrderingEstimate(symbolic.nnz, symbolic.flops)


@always_inline
def _scale_column(column: Pointer[Float64, MutUntrackedOrigin], count: Int, alpha: Float64):
    comptime width = FLOAT64_SIMD_WIDTH
    var i = 0
    while i + width <= count:
        column.unsafe_store[width=width, alignment=1](
            i, column.unsafe_load[width=width, alignment=1](i) * alpha
        )
        i += width
    for k in range(i, count):
        column[unsafe_offset=k] *= alpha


@always_inline
def _dot_tail[
    T: DType = DType.float64
](
    lhs: Pointer[Scalar[T], MutUntrackedOrigin],
    rhs: Pointer[Scalar[T], MutUntrackedOrigin],
    count: Int,
) -> Scalar[T]:
    comptime lanes = FLOAT64_REDUCTION_WIDTH if T == DType.float64 else simd_width_of[T]()
    var total = SIMD[T, lanes](0)
    var i = 0
    while i + lanes <= count:
        total = fma(
            lhs.unsafe_load[width=lanes, alignment=1](i),
            rhs.unsafe_load[width=lanes, alignment=1](i),
            total,
        )
        i += lanes
    var value = total.reduce_add()
    for j in range(i, count):
        value += lhs[unsafe_offset=j] * rhs[unsafe_offset=j]
    return value


@always_inline
def _dot_tail4[
    T: DType = DType.float64
](
    a: Pointer[Scalar[T], MutUntrackedOrigin],
    b: Pointer[Scalar[T], MutUntrackedOrigin],
    c: Pointer[Scalar[T], MutUntrackedOrigin],
    d: Pointer[Scalar[T], MutUntrackedOrigin],
    rhs: Pointer[Scalar[T], MutUntrackedOrigin],
    count: Int,
) -> SIMD[T, 4]:
    comptime lanes = FLOAT64_REDUCTION_WIDTH if T == DType.float64 else simd_width_of[T]()
    var t0 = SIMD[T, lanes](0)
    var t1 = SIMD[T, lanes](0)
    var t2 = SIMD[T, lanes](0)
    var t3 = SIMD[T, lanes](0)
    var i = 0
    while i + lanes <= count:
        var r = rhs.unsafe_load[width=lanes, alignment=1](i)
        t0 = fma(a.unsafe_load[width=lanes, alignment=1](i), r, t0)
        t1 = fma(b.unsafe_load[width=lanes, alignment=1](i), r, t1)
        t2 = fma(c.unsafe_load[width=lanes, alignment=1](i), r, t2)
        t3 = fma(d.unsafe_load[width=lanes, alignment=1](i), r, t3)
        i += lanes
    var v0 = t0.reduce_add()
    var v1 = t1.reduce_add()
    var v2 = t2.reduce_add()
    var v3 = t3.reduce_add()
    for j in range(i, count):
        var r = rhs[unsafe_offset=j]
        v0 += a[unsafe_offset=j] * r
        v1 += b[unsafe_offset=j] * r
        v2 += c[unsafe_offset=j] * r
        v3 += d[unsafe_offset=j] * r
    return SIMD[T, 4](v0, v1, v2, v3)


@always_inline
def _update_columns[
    rank: Int, T: DType = DType.float64
](
    dst: Pointer[Scalar[T], MutUntrackedOrigin],
    a: Pointer[Scalar[T], MutUntrackedOrigin],
    b: Pointer[Scalar[T], MutUntrackedOrigin],
    c: Pointer[Scalar[T], MutUntrackedOrigin],
    d: Pointer[Scalar[T], MutUntrackedOrigin],
    count: Int,
    alpha: Scalar[T],
    beta: Scalar[T],
    gamma: Scalar[T],
    delta: Scalar[T],
):
    comptime width = FLOAT64_SIMD_WIDTH if T == DType.float64 else simd_width_of[T]()
    var i = 0
    while i + width <= count:
        var value = fma(
            a.unsafe_load[width=width, alignment=1](i),
            SIMD[T, width](alpha),
            dst.unsafe_load[width=width, alignment=1](i),
        )

        comptime if rank == 4:
            value = fma(
                b.unsafe_load[width=width, alignment=1](i),
                SIMD[T, width](beta),
                value,
            )
            value = fma(
                c.unsafe_load[width=width, alignment=1](i),
                SIMD[T, width](gamma),
                value,
            )
            value = fma(
                d.unsafe_load[width=width, alignment=1](i),
                SIMD[T, width](delta),
                value,
            )
        dst.unsafe_store[width=width, alignment=1](i, value)
        i += width
    for k in range(i, count):
        var value = fma(a[unsafe_offset=k], alpha, dst[unsafe_offset=k])

        comptime if rank == 4:
            value = fma(b[unsafe_offset=k], beta, value)
            value = fma(c[unsafe_offset=k], gamma, value)
            value = fma(d[unsafe_offset=k], delta, value)
        dst[unsafe_offset=k] = value


@always_inline
def _dot_tail_q16(
    lhs: Pointer[Int16, MutUntrackedOrigin],
    rhs: Pointer[Float32, MutUntrackedOrigin],
    count: Int,
) -> Float32:
    comptime lanes = simd_width_of[DType.float32]()
    var value = Float32(0.0)
    var i = 0
    if count >= lanes:
        var total = SIMD[DType.float32, lanes](0.0)
        while i + lanes <= count:
            var l_f32 = lhs.unsafe_load[width=lanes, alignment=1](i).cast[DType.float32]()
            total = fma(l_f32, rhs.unsafe_load[width=lanes, alignment=1](i), total)
            i += lanes
        value += total.reduce_add()
    comptime if lanes > 8:
        if i + 8 <= count:
            var l8 = lhs.unsafe_load[width=8, alignment=1](i).cast[DType.float32]()
            value += (l8 * rhs.unsafe_load[width=8, alignment=1](i)).reduce_add()
            i += 8
    comptime if lanes > 4:
        if i + 4 <= count:
            var l4 = lhs.unsafe_load[width=4, alignment=1](i).cast[DType.float32]()
            value += (l4 * rhs.unsafe_load[width=4, alignment=1](i)).reduce_add()
            i += 4
    for j in range(i, count):
        value += Float32(lhs[unsafe_offset=j]) * rhs[unsafe_offset=j]
    return value


@always_inline
def _dot_tail4_q16(
    a: Pointer[Int16, MutUntrackedOrigin],
    b: Pointer[Int16, MutUntrackedOrigin],
    c: Pointer[Int16, MutUntrackedOrigin],
    d: Pointer[Int16, MutUntrackedOrigin],
    rhs: Pointer[Float32, MutUntrackedOrigin],
    count: Int,
) -> SIMD[DType.float32, 4]:
    comptime lanes = simd_width_of[DType.float32]()
    var v0 = Float32(0.0)
    var v1 = Float32(0.0)
    var v2 = Float32(0.0)
    var v3 = Float32(0.0)
    var i = 0
    if count >= lanes:
        var t0 = SIMD[DType.float32, lanes](0.0)
        var t1 = SIMD[DType.float32, lanes](0.0)
        var t2 = SIMD[DType.float32, lanes](0.0)
        var t3 = SIMD[DType.float32, lanes](0.0)
        while i + lanes <= count:
            var r = rhs.unsafe_load[width=lanes, alignment=1](i)
            t0 = fma(a.unsafe_load[width=lanes, alignment=1](i).cast[DType.float32](), r, t0)
            t1 = fma(b.unsafe_load[width=lanes, alignment=1](i).cast[DType.float32](), r, t1)
            t2 = fma(c.unsafe_load[width=lanes, alignment=1](i).cast[DType.float32](), r, t2)
            t3 = fma(d.unsafe_load[width=lanes, alignment=1](i).cast[DType.float32](), r, t3)
            i += lanes
        v0 += t0.reduce_add()
        v1 += t1.reduce_add()
        v2 += t2.reduce_add()
        v3 += t3.reduce_add()
    comptime if lanes > 8:
        if i + 8 <= count:
            var r8 = rhs.unsafe_load[width=8, alignment=1](i)
            v0 += (a.unsafe_load[width=8, alignment=1](i).cast[DType.float32]() * r8).reduce_add()
            v1 += (b.unsafe_load[width=8, alignment=1](i).cast[DType.float32]() * r8).reduce_add()
            v2 += (c.unsafe_load[width=8, alignment=1](i).cast[DType.float32]() * r8).reduce_add()
            v3 += (d.unsafe_load[width=8, alignment=1](i).cast[DType.float32]() * r8).reduce_add()
            i += 8
    comptime if lanes > 4:
        if i + 4 <= count:
            var r4 = rhs.unsafe_load[width=4, alignment=1](i)
            v0 += (a.unsafe_load[width=4, alignment=1](i).cast[DType.float32]() * r4).reduce_add()
            v1 += (b.unsafe_load[width=4, alignment=1](i).cast[DType.float32]() * r4).reduce_add()
            v2 += (c.unsafe_load[width=4, alignment=1](i).cast[DType.float32]() * r4).reduce_add()
            v3 += (d.unsafe_load[width=4, alignment=1](i).cast[DType.float32]() * r4).reduce_add()
            i += 4
    for j in range(i, count):
        var r = rhs[unsafe_offset=j]
        v0 += Float32(a[unsafe_offset=j]) * r
        v1 += Float32(b[unsafe_offset=j]) * r
        v2 += Float32(c[unsafe_offset=j]) * r
        v3 += Float32(d[unsafe_offset=j]) * r
    return SIMD[DType.float32, 4](v0, v1, v2, v3)


@always_inline
def _update_columns_q16_step[
    rank: Int, width: Int
](
    dst: Pointer[Float32, MutUntrackedOrigin],
    a: Pointer[Int16, MutUntrackedOrigin],
    b: Pointer[Int16, MutUntrackedOrigin],
    c: Pointer[Int16, MutUntrackedOrigin],
    d: Pointer[Int16, MutUntrackedOrigin],
    i: Int,
    alpha: Float32,
    beta: Float32,
    gamma: Float32,
    delta: Float32,
):
    var value = fma(
        a.unsafe_load[width=width, alignment=1](i).cast[DType.float32](),
        SIMD[DType.float32, width](alpha),
        dst.unsafe_load[width=width, alignment=1](i),
    )

    comptime if rank == 4:
        value = fma(
            b.unsafe_load[width=width, alignment=1](i).cast[DType.float32](),
            SIMD[DType.float32, width](beta),
            value,
        )
        value = fma(
            c.unsafe_load[width=width, alignment=1](i).cast[DType.float32](),
            SIMD[DType.float32, width](gamma),
            value,
        )
        value = fma(
            d.unsafe_load[width=width, alignment=1](i).cast[DType.float32](),
            SIMD[DType.float32, width](delta),
            value,
        )
    dst.unsafe_store[width=width, alignment=1](i, value)


@always_inline
def _update_columns_q16[
    rank: Int
](
    dst: Pointer[Float32, MutUntrackedOrigin],
    a: Pointer[Int16, MutUntrackedOrigin],
    b: Pointer[Int16, MutUntrackedOrigin],
    c: Pointer[Int16, MutUntrackedOrigin],
    d: Pointer[Int16, MutUntrackedOrigin],
    count: Int,
    alpha: Float32,
    beta: Float32,
    gamma: Float32,
    delta: Float32,
):
    comptime width = simd_width_of[DType.float32]()
    var i = 0
    while i + width <= count:
        _update_columns_q16_step[rank, width](dst, a, b, c, d, i, alpha, beta, gamma, delta)
        i += width
    comptime if width > 8:
        if i + 8 <= count:
            _update_columns_q16_step[rank, 8](dst, a, b, c, d, i, alpha, beta, gamma, delta)
            i += 8
    comptime if width > 4:
        if i + 4 <= count:
            _update_columns_q16_step[rank, 4](dst, a, b, c, d, i, alpha, beta, gamma, delta)
            i += 4
    for k in range(i, count):
        var value = fma(Float32(a[unsafe_offset=k]), alpha, dst[unsafe_offset=k])

        comptime if rank == 4:
            value = fma(Float32(b[unsafe_offset=k]), beta, value)
            value = fma(Float32(c[unsafe_offset=k]), gamma, value)
            value = fma(Float32(d[unsafe_offset=k]), delta, value)
        dst[unsafe_offset=k] = value


@always_inline
def _update_columns_block[
    rank: Int, nrhs: Int
](
    dst: Pointer[Float64, MutUntrackedOrigin],
    a: Pointer[Float64, MutUntrackedOrigin],
    b: Pointer[Float64, MutUntrackedOrigin],
    c: Pointer[Float64, MutUntrackedOrigin],
    d: Pointer[Float64, MutUntrackedOrigin],
    count: Int,
    alpha: SIMD[DType.float64, nrhs],
    beta: SIMD[DType.float64, nrhs],
    gamma: SIMD[DType.float64, nrhs],
    delta: SIMD[DType.float64, nrhs],
):
    comptime Vec = SIMD[DType.float64, nrhs]
    var i = 0
    while i + 2 <= count:
        var v0 = dst.unsafe_load[width=nrhs, alignment=1](i * nrhs)
        var v1 = dst.unsafe_load[width=nrhs, alignment=1]((i + 1) * nrhs)
        v0 = fma(Vec(a[unsafe_offset=i]), alpha, v0)
        v1 = fma(Vec(a[unsafe_offset=i + 1]), alpha, v1)

        comptime if rank == 4:
            v0 = fma(Vec(b[unsafe_offset=i]), beta, v0)
            v1 = fma(Vec(b[unsafe_offset=i + 1]), beta, v1)
            v0 = fma(Vec(c[unsafe_offset=i]), gamma, v0)
            v1 = fma(Vec(c[unsafe_offset=i + 1]), gamma, v1)
            v0 = fma(Vec(d[unsafe_offset=i]), delta, v0)
            v1 = fma(Vec(d[unsafe_offset=i + 1]), delta, v1)
        dst.unsafe_store[width=nrhs, alignment=1](i * nrhs, v0)
        dst.unsafe_store[width=nrhs, alignment=1]((i + 1) * nrhs, v1)
        i += 2
    if i < count:
        var v0 = dst.unsafe_load[width=nrhs, alignment=1](i * nrhs)
        v0 = fma(Vec(a[unsafe_offset=i]), alpha, v0)

        comptime if rank == 4:
            v0 = fma(Vec(b[unsafe_offset=i]), beta, v0)
            v0 = fma(Vec(c[unsafe_offset=i]), gamma, v0)
            v0 = fma(Vec(d[unsafe_offset=i]), delta, v0)
        dst.unsafe_store[width=nrhs, alignment=1](i * nrhs, v0)


@always_inline
def _dot_tail_block[
    nrhs: Int
](
    lhs: Pointer[Float64, MutUntrackedOrigin],
    rhs: Pointer[Float64, MutUntrackedOrigin],
    count: Int,
) -> SIMD[DType.float64, nrhs]:
    # Eight striped accumulators with split-half tree reduction match _dot_tail bit-for-bit.
    comptime Vec = SIMD[DType.float64, nrhs]
    var s0 = Vec(0.0)
    var s1 = Vec(0.0)
    var s2 = Vec(0.0)
    var s3 = Vec(0.0)
    var s4 = Vec(0.0)
    var s5 = Vec(0.0)
    var s6 = Vec(0.0)
    var s7 = Vec(0.0)
    var i = 0
    while i + 8 <= count:
        s0 = fma(Vec(lhs[unsafe_offset=i]), rhs.unsafe_load[width=nrhs, alignment=1](i * nrhs), s0)
        s1 = fma(
            Vec(lhs[unsafe_offset=i + 1]),
            rhs.unsafe_load[width=nrhs, alignment=1]((i + 1) * nrhs),
            s1,
        )
        s2 = fma(
            Vec(lhs[unsafe_offset=i + 2]),
            rhs.unsafe_load[width=nrhs, alignment=1]((i + 2) * nrhs),
            s2,
        )
        s3 = fma(
            Vec(lhs[unsafe_offset=i + 3]),
            rhs.unsafe_load[width=nrhs, alignment=1]((i + 3) * nrhs),
            s3,
        )
        s4 = fma(
            Vec(lhs[unsafe_offset=i + 4]),
            rhs.unsafe_load[width=nrhs, alignment=1]((i + 4) * nrhs),
            s4,
        )
        s5 = fma(
            Vec(lhs[unsafe_offset=i + 5]),
            rhs.unsafe_load[width=nrhs, alignment=1]((i + 5) * nrhs),
            s5,
        )
        s6 = fma(
            Vec(lhs[unsafe_offset=i + 6]),
            rhs.unsafe_load[width=nrhs, alignment=1]((i + 6) * nrhs),
            s6,
        )
        s7 = fma(
            Vec(lhs[unsafe_offset=i + 7]),
            rhs.unsafe_load[width=nrhs, alignment=1]((i + 7) * nrhs),
            s7,
        )
        i += 8
    var value = ((s0 + s4) + (s2 + s6)) + ((s1 + s5) + (s3 + s7))
    for j in range(i, count):
        value += Vec(lhs[unsafe_offset=j]) * rhs.unsafe_load[width=nrhs, alignment=1](j * nrhs)
    return value


@always_inline
def _dot_tail2_block[
    nrhs: Int
](
    a: Pointer[Float64, MutUntrackedOrigin],
    b: Pointer[Float64, MutUntrackedOrigin],
    rhs: Pointer[Float64, MutUntrackedOrigin],
    count: Int,
) -> Tuple[SIMD[DType.float64, nrhs], SIMD[DType.float64, nrhs]]:
    comptime Vec = SIMD[DType.float64, nrhs]
    var a0 = Vec(0.0)
    var a1 = Vec(0.0)
    var a2 = Vec(0.0)
    var a3 = Vec(0.0)
    var a4 = Vec(0.0)
    var a5 = Vec(0.0)
    var a6 = Vec(0.0)
    var a7 = Vec(0.0)
    var b0 = Vec(0.0)
    var b1 = Vec(0.0)
    var b2 = Vec(0.0)
    var b3 = Vec(0.0)
    var b4 = Vec(0.0)
    var b5 = Vec(0.0)
    var b6 = Vec(0.0)
    var b7 = Vec(0.0)
    var i = 0
    while i + 8 <= count:
        var r0 = rhs.unsafe_load[width=nrhs, alignment=1](i * nrhs)
        a0 = fma(Vec(a[unsafe_offset=i]), r0, a0)
        b0 = fma(Vec(b[unsafe_offset=i]), r0, b0)
        var r1 = rhs.unsafe_load[width=nrhs, alignment=1]((i + 1) * nrhs)
        a1 = fma(Vec(a[unsafe_offset=i + 1]), r1, a1)
        b1 = fma(Vec(b[unsafe_offset=i + 1]), r1, b1)
        var r2 = rhs.unsafe_load[width=nrhs, alignment=1]((i + 2) * nrhs)
        a2 = fma(Vec(a[unsafe_offset=i + 2]), r2, a2)
        b2 = fma(Vec(b[unsafe_offset=i + 2]), r2, b2)
        var r3 = rhs.unsafe_load[width=nrhs, alignment=1]((i + 3) * nrhs)
        a3 = fma(Vec(a[unsafe_offset=i + 3]), r3, a3)
        b3 = fma(Vec(b[unsafe_offset=i + 3]), r3, b3)
        var r4 = rhs.unsafe_load[width=nrhs, alignment=1]((i + 4) * nrhs)
        a4 = fma(Vec(a[unsafe_offset=i + 4]), r4, a4)
        b4 = fma(Vec(b[unsafe_offset=i + 4]), r4, b4)
        var r5 = rhs.unsafe_load[width=nrhs, alignment=1]((i + 5) * nrhs)
        a5 = fma(Vec(a[unsafe_offset=i + 5]), r5, a5)
        b5 = fma(Vec(b[unsafe_offset=i + 5]), r5, b5)
        var r6 = rhs.unsafe_load[width=nrhs, alignment=1]((i + 6) * nrhs)
        a6 = fma(Vec(a[unsafe_offset=i + 6]), r6, a6)
        b6 = fma(Vec(b[unsafe_offset=i + 6]), r6, b6)
        var r7 = rhs.unsafe_load[width=nrhs, alignment=1]((i + 7) * nrhs)
        a7 = fma(Vec(a[unsafe_offset=i + 7]), r7, a7)
        b7 = fma(Vec(b[unsafe_offset=i + 7]), r7, b7)
        i += 8
    var va = ((a0 + a4) + (a2 + a6)) + ((a1 + a5) + (a3 + a7))
    var vb = ((b0 + b4) + (b2 + b6)) + ((b1 + b5) + (b3 + b7))
    for j in range(i, count):
        var r = rhs.unsafe_load[width=nrhs, alignment=1](j * nrhs)
        va += Vec(a[unsafe_offset=j]) * r
        vb += Vec(b[unsafe_offset=j]) * r
    return (va, vb)


@always_inline
def _lane_mask(count: Int) -> SIMD[DType.bool, FLOAT64_SIMD_WIDTH]:
    # The lanes below `count`.
    comptime Lane = SIMD[DType.int64, FLOAT64_SIMD_WIDTH]
    return iota[DType.int64, FLOAT64_SIMD_WIDTH]().lt(Lane(count))


@always_inline
def _update_runs(
    dst: Pointer[Float64, MutUntrackedOrigin],
    factor: Pointer[Float64, MutUntrackedOrigin],
    sources: Pointer[Int, MutUntrackedOrigin],
    weights: Pointer[Float64, MutUntrackedOrigin],
    rank: Int,
    mapped: Pointer[Int32, MutUntrackedOrigin],
    runs: Pointer[Int32, MutUntrackedOrigin],
    first: Int,
    count: Int,
):
    # Add weights[k] times source column k, whose row i is at
    # factor[sources[k] + i], to rows first..count-1 of one target column,
    # whose row i is at dst[mapped[i]]. runs[i] ends the contiguous run of
    # target rows that holds row i. Every entry gets one FMA per source
    # column in ascending order, as a pass per column gives it; storing
    # between chunks of columns is exact. Short runs use masked lanes.
    comptime lanes = FLOAT64_SIMD_WIDTH
    comptime Vec = SIMD[DType.float64, lanes]
    for chunk in range(0, rank, LDLT_RUN_CHUNK):
        var chunk_end = min(rank, chunk + LDLT_RUN_CHUNK)
        var i = first
        while i < count:
            var end = Int(runs[unsafe_offset=i])
            var target = dst.unsafe_offset(Int(mapped[unsafe_offset=i]))
            var length = end - i
            var q = 0
            while q + lanes <= length:
                var value = target.unsafe_load[width=lanes, alignment=1](q)
                for k in range(chunk, chunk_end):
                    var source = factor.unsafe_offset(sources[unsafe_offset=k] + i + q)
                    value = fma(
                        source.unsafe_load[width=lanes, alignment=1](0),
                        Vec(weights[unsafe_offset=k]),
                        value,
                    )
                target.unsafe_store[width=lanes, alignment=1](q, value)
                q += lanes
            if q < length:
                var mask = _lane_mask(length - q)
                var value = masked_load[lanes](target.unsafe_offset(q), mask, Vec(0))
                for k in range(chunk, chunk_end):
                    var source = factor.unsafe_offset(sources[unsafe_offset=k] + i + q)
                    value = fma(
                        masked_load[lanes](source, mask, Vec(0)),
                        Vec(weights[unsafe_offset=k]),
                        value,
                    )
                masked_store[lanes](value, target.unsafe_offset(q), mask)
            i = end


comptime _PACK_LEFT = (LDLT_CACHE_ROWS // LDLT_TILE_ROWS) * (
    LDLT_TILE_ROWS * LDLT_MAX_PANEL_COLS + 8
)
comptime _PACK_RIGHT = ((LDLT_MAX_PANEL_COLS + LDLT_TILE_COLS - 1) // LDLT_TILE_COLS) * (
    LDLT_TILE_COLS * LDLT_MAX_PANEL_COLS + 8
)
comptime _PACK_WORK = _PACK_LEFT + _PACK_RIGHT
comptime _TileVec = SIMD[DType.float64, FLOAT64_SIMD_WIDTH]
comptime _LaneMask = SIMD[DType.bool, FLOAT64_SIMD_WIDTH]


@always_inline
def _tile_products[
    tile_cols: Int
](
    lhs: Pointer[Float64, MutUntrackedOrigin],
    rhs: Pointer[Float64, MutUntrackedOrigin],
    rank: Int,
    mut top: Array[_TileVec, tile_cols],
    mut bottom: Array[_TileVec, tile_cols],
):
    # Add the packed products of each source column in ascending order to a
    # tile held in registers: one FMA per entry and source column.
    comptime lanes = FLOAT64_SIMD_WIDTH
    for k in range(rank):
        var a = lhs.unsafe_offset(k * LDLT_TILE_ROWS)
        var b = rhs.unsafe_offset(k * tile_cols)
        var lo = a.unsafe_load[width=lanes, alignment=1](0)
        var hi = a.unsafe_load[width=lanes, alignment=1](lanes)

        comptime for j in range(tile_cols):
            var weight = _TileVec(b[unsafe_offset=j])
            top[j] = fma(lo, weight, top[j])
            bottom[j] = fma(hi, weight, bottom[j])


def _gemm_tile[
    indirect: Bool, tile_cols: Int
](
    lhs: Pointer[Float64, MutUntrackedOrigin],
    rhs: Pointer[Float64, MutUntrackedOrigin],
    dst: Pointer[Float64, MutUntrackedOrigin],
    offsets: Pointer[Int, _],
    rank: Int,
    row_offsets: Pointer[Int32, MutUntrackedOrigin],
):
    comptime lanes = FLOAT64_SIMD_WIDTH
    var top = Array[_TileVec, tile_cols](fill=_TileVec(0))
    var bottom = Array[_TileVec, tile_cols](fill=_TileVec(0))
    var gather_lo = SIMD[DType.int32, lanes](0)
    var gather_hi = SIMD[DType.int32, lanes](0)

    comptime if indirect:
        gather_lo = row_offsets.unsafe_load[width=lanes, alignment=1](0)
        gather_hi = row_offsets.unsafe_load[width=lanes, alignment=1](lanes)

    comptime for j in range(tile_cols):
        var ptr = dst.unsafe_offset(offsets[unsafe_offset=j])

        comptime if indirect:
            top[j] = ptr.unsafe_gather[alignment=8](gather_lo)
            bottom[j] = ptr.unsafe_gather[alignment=8](gather_hi)
        else:
            top[j] = ptr.unsafe_load[width=lanes, alignment=1](0)
            bottom[j] = ptr.unsafe_load[width=lanes, alignment=1](lanes)
    _tile_products[tile_cols](lhs, rhs, rank, top, bottom)

    comptime for j in range(tile_cols):
        var ptr = dst.unsafe_offset(offsets[unsafe_offset=j])

        comptime if indirect:
            ptr.unsafe_scatter[alignment=8](gather_lo, top[j])
            ptr.unsafe_scatter[alignment=8](gather_hi, bottom[j])
        else:
            ptr.unsafe_store[width=lanes, alignment=1](0, top[j])
            ptr.unsafe_store[width=lanes, alignment=1](lanes, bottom[j])


def _gemm_tile_masked[
    indirect: Bool, tile_cols: Int
](
    lhs: Pointer[Float64, MutUntrackedOrigin],
    rhs: Pointer[Float64, MutUntrackedOrigin],
    dst: Pointer[Float64, MutUntrackedOrigin],
    offsets: Pointer[Int, _],
    rank: Int,
    row_offsets: Pointer[Int32, MutUntrackedOrigin],
    cols: Int,
    rows: Int,
    diag: Int,
):
    # An edge tile: only columns j < cols, and in column j only rows
    # diag + j <= i < rows, exist. Other lanes are neither loaded nor stored,
    # so each stored entry gets a full tile's FMAs in order. An indirect tile
    # reads all row offsets; the run lengths follow the row map in memory.
    comptime lanes = FLOAT64_SIMD_WIDTH
    comptime Lane = SIMD[DType.int64, lanes]
    var lane = iota[DType.int64, lanes]()
    var top = Array[_TileVec, tile_cols](fill=_TileVec(0))
    var bottom = Array[_TileVec, tile_cols](fill=_TileVec(0))
    var gather_lo = SIMD[DType.int32, lanes](0)
    var gather_hi = SIMD[DType.int32, lanes](0)

    comptime if indirect:
        gather_lo = row_offsets.unsafe_load[width=lanes, alignment=1](0)
        gather_hi = row_offsets.unsafe_load[width=lanes, alignment=1](lanes)

    comptime for j in range(tile_cols):
        if j < cols:
            var ptr = dst.unsafe_offset(offsets[unsafe_offset=j])
            var low = Lane(diag + j)
            var mask_top = lane.ge(low) & lane.lt(Lane(rows))
            var mask_bottom = (lane + Lane(lanes)).ge(low) & (lane + Lane(lanes)).lt(Lane(rows))

            comptime if indirect:
                top[j] = ptr.unsafe_gather[alignment=8](gather_lo, mask_top)
                bottom[j] = ptr.unsafe_gather[alignment=8](gather_hi, mask_bottom)
            else:
                top[j] = masked_load[lanes](ptr, mask_top, _TileVec(0))
                bottom[j] = masked_load[lanes](ptr.unsafe_offset(lanes), mask_bottom, _TileVec(0))
    _tile_products[tile_cols](lhs, rhs, rank, top, bottom)

    comptime for j in range(tile_cols):
        if j < cols:
            var ptr = dst.unsafe_offset(offsets[unsafe_offset=j])
            var low = Lane(diag + j)
            var mask_top = lane.ge(low) & lane.lt(Lane(rows))
            var mask_bottom = (lane + Lane(lanes)).ge(low) & (lane + Lane(lanes)).lt(Lane(rows))

            comptime if indirect:
                ptr.unsafe_scatter[alignment=8](gather_lo, top[j], mask_top)
                ptr.unsafe_scatter[alignment=8](gather_hi, bottom[j], mask_bottom)
            else:
                masked_store[lanes](top[j], ptr, mask_top)
                masked_store[lanes](bottom[j], ptr.unsafe_offset(lanes), mask_bottom)


@always_inline
def _half_runs(
    row_offsets: Pointer[Int32, MutUntrackedOrigin],
) -> Tuple[SIMD[DType.int32, 4], _LaneMask, _LaneMask, _LaneMask]:
    # Split half a tile, the FLOAT64_SIMD_WIDTH rows whose targets are
    # row_offsets[i], into at most three runs of contiguous target rows.
    # Lane i of run m targets row bases[m] + i. bases[3] is 0 when the half
    # has four or more runs.
    comptime lanes = FLOAT64_SIMD_WIDTH
    comptime Lane = SIMD[DType.int32, lanes]
    var bases = row_offsets.unsafe_load[width=lanes, alignment=1](0) - iota[DType.int32, lanes]()
    var first = bases[0]
    var last = bases[lanes - 1]
    var head = bases.eq(Lane(first))
    var tail = bases.eq(Lane(last)) & ~head
    var rest = ~(head | tail)
    var middle = first
    var inner = rest
    var whole = Int32(1)
    if rest.reduce_or():
        middle = rest.select(bases, Lane(Int32.MAX)).reduce_min()
        inner = bases.eq(Lane(middle))
        if not (head | inner | tail).reduce_and():
            whole = 0
    return (SIMD[DType.int32, 4](first, middle, last, whole), head, inner, tail)


def _gemm_tile_runs[
    tile_cols: Int
](
    lhs: Pointer[Float64, MutUntrackedOrigin],
    rhs: Pointer[Float64, MutUntrackedOrigin],
    dst: Pointer[Float64, MutUntrackedOrigin],
    offsets: Pointer[Int, _],
    rank: Int,
    row_offsets: Pointer[Int32, MutUntrackedOrigin],
) -> Bool:
    # A full tile whose target rows are not contiguous, loaded and stored as
    # up to three masked runs per half instead of a gather and a scatter.
    # Runs of 6-DOF nodes fit. Returns False, touching nothing, when a half
    # has four or more runs.
    comptime lanes = FLOAT64_SIMD_WIDTH
    var lo = _half_runs(row_offsets)
    var hi = _half_runs(row_offsets.unsafe_offset(lanes))
    if lo[0][3] == 0 or hi[0][3] == 0:
        return False
    var lo_base = lo[0]
    var hi_base = hi[0]
    var lo_inner = lo[2].reduce_or()
    var lo_tail = lo[3].reduce_or()
    var hi_inner = hi[2].reduce_or()
    var hi_tail = hi[3].reduce_or()
    var top = Array[_TileVec, tile_cols](fill=_TileVec(0))
    var bottom = Array[_TileVec, tile_cols](fill=_TileVec(0))
    comptime for j in range(tile_cols):
        var ptr = dst.unsafe_offset(offsets[unsafe_offset=j])
        top[j] = masked_load[lanes](ptr.unsafe_offset(Int(lo_base[0])), lo[1], _TileVec(0))
        if lo_inner:
            top[j] = masked_load[lanes](ptr.unsafe_offset(Int(lo_base[1])), lo[2], top[j])
        if lo_tail:
            top[j] = masked_load[lanes](ptr.unsafe_offset(Int(lo_base[2])), lo[3], top[j])
        bottom[j] = masked_load[lanes](ptr.unsafe_offset(Int(hi_base[0])), hi[1], _TileVec(0))
        if hi_inner:
            bottom[j] = masked_load[lanes](ptr.unsafe_offset(Int(hi_base[1])), hi[2], bottom[j])
        if hi_tail:
            bottom[j] = masked_load[lanes](ptr.unsafe_offset(Int(hi_base[2])), hi[3], bottom[j])
    _tile_products[tile_cols](lhs, rhs, rank, top, bottom)

    comptime for j in range(tile_cols):
        var ptr = dst.unsafe_offset(offsets[unsafe_offset=j])
        masked_store[lanes](top[j], ptr.unsafe_offset(Int(lo_base[0])), lo[1])
        if lo_inner:
            masked_store[lanes](top[j], ptr.unsafe_offset(Int(lo_base[1])), lo[2])
        if lo_tail:
            masked_store[lanes](top[j], ptr.unsafe_offset(Int(lo_base[2])), lo[3])
        masked_store[lanes](bottom[j], ptr.unsafe_offset(Int(hi_base[0])), hi[1])
        if hi_inner:
            masked_store[lanes](bottom[j], ptr.unsafe_offset(Int(hi_base[1])), hi[2])
        if hi_tail:
            masked_store[lanes](bottom[j], ptr.unsafe_offset(Int(hi_base[2])), hi[3])
    return True


@always_inline
def _target_column[
    sparse: Bool
](rows: Pointer[Int32, MutUntrackedOrigin], start: Int, i: Int) -> Int:
    comptime if sparse:
        return Int(rows[unsafe_offset=i])
    else:
        return start + i


@always_inline
def _target_row[
    sparse: Bool
](mapped: Pointer[Int32, MutUntrackedOrigin], start: Int, i: Int) -> Int:
    comptime if sparse:
        return start + Int(mapped[unsafe_offset=i])
    else:
        return start + i


def _blocked_update_layout[
    sparse: Bool, tile_cols: Int
](
    factor: Pointer[Float64, MutUntrackedOrigin],
    col_start: Pointer[Int, MutUntrackedOrigin],
    first_pivot: Int,
    end_pivot: Int,
    source_row: Int,
    target_row: Int,
    target_cols: Pointer[Int32, MutUntrackedOrigin],
    mapped: Pointer[Int32, MutUntrackedOrigin],
    first_col: Int,
    end_col: Int,
    first_row: Int,
    end_row: Int,
    scratch: Pointer[Float64, MutUntrackedOrigin],
    tuning: LDLTRuntimeTuning,
):
    # Apply C -= A D Bᵀ, including only the lower triangle. For a sparse
    # update, source rows and target columns use the same index sequence.
    # Every tile updates the target in place. A full tile moves contiguous
    # target rows as vectors, up to three runs per half with masks, and
    # other rows by gather and scatter. An edge tile masks the lanes it
    # does not own.
    comptime lanes = FLOAT64_SIMD_WIDTH
    var rank = end_pivot - first_pivot
    var b_pack = scratch.unsafe_offset(_PACK_LEFT)
    var slots = Array[Int, LDLT_MAX_PANEL_COLS](fill=0)
    var offsets = Array[Int, tile_cols](fill=0)
    var off = Pointer(to=offsets[0])
    for k in range(rank):
        var j = first_pivot + k
        slots[k] = col_start[unsafe_offset=j] + source_row - j

    var b_stride = tile_cols * rank + 8
    var col_count = end_col - first_col
    if col_count > 0:
        var full_col_end = first_col + (col_count // tile_cols) * tile_cols
        var tail_cols = end_col - full_col_end
        for k in range(rank):
            var src_col = factor.unsafe_offset(slots[k])
            var weight = -factor[unsafe_offset=col_start[unsafe_offset=first_pivot + k]]
            var dst = b_pack.unsafe_offset(k * tile_cols)
            var p = first_col
            while p < full_col_end:
                var src = src_col.unsafe_offset(p)

                comptime if tile_cols == 12 and lanes == 8:
                    dst.unsafe_store[width=8, alignment=1](
                        0, SIMD[DType.float64, 8](weight) * src.unsafe_load[width=8, alignment=1](0)
                    )
                    dst.unsafe_store[width=4, alignment=1](
                        8, SIMD[DType.float64, 4](weight) * src.unsafe_load[width=4, alignment=1](8)
                    )
                elif tile_cols == 6:
                    dst.unsafe_store[width=4, alignment=1](
                        0, SIMD[DType.float64, 4](weight) * src.unsafe_load[width=4, alignment=1](0)
                    )
                    dst.unsafe_store[width=2, alignment=1](
                        4, SIMD[DType.float64, 2](weight) * src.unsafe_load[width=2, alignment=1](4)
                    )
                else:
                    comptime for j in range(tile_cols):
                        dst[unsafe_offset=j] = weight * src[unsafe_offset=j]
                p += tile_cols
                dst = dst.unsafe_offset(b_stride)
            if tail_cols > 0:
                var src = src_col.unsafe_offset(full_col_end)
                for j in range(tail_cols):
                    dst[unsafe_offset=j] = weight * src[unsafe_offset=j]
                for j in range(tail_cols, tile_cols):
                    dst[unsafe_offset=j] = 0.0

    var cache_rows: Int
    comptime if NATIVE_CPU_TUNING:
        cache_rows = LDLT_NATIVE_CACHE_ROWS
    else:
        cache_rows = tuning.cache_rows(
            rank, 8 * ((col_count + tile_cols - 1) // tile_cols) * b_stride
        )
    var a_stride = LDLT_TILE_ROWS * rank + 8
    for base in range(max(first_row, first_col), end_row, cache_rows):
        var limit = min(end_row, base + cache_rows)
        var full_row_end = base + ((limit - base) // LDLT_TILE_ROWS) * LDLT_TILE_ROWS
        var tail_rows = limit - full_row_end
        for k in range(rank):
            var src_col = factor.unsafe_offset(slots[k])
            var dst = scratch.unsafe_offset(k * LDLT_TILE_ROWS)
            var r = base
            while r < full_row_end:
                var src = src_col.unsafe_offset(r)
                dst.unsafe_store[width=lanes, alignment=1](
                    0, src.unsafe_load[width=lanes, alignment=1](0)
                )
                dst.unsafe_store[width=lanes, alignment=1](
                    lanes, src.unsafe_load[width=lanes, alignment=1](lanes)
                )
                r += LDLT_TILE_ROWS
                dst = dst.unsafe_offset(a_stride)
            if tail_rows > 0:
                var src = src_col.unsafe_offset(full_row_end)
                for i in range(tail_rows):
                    dst[unsafe_offset=i] = src[unsafe_offset=i]
                for i in range(tail_rows, LDLT_TILE_ROWS):
                    dst[unsafe_offset=i] = 0.0

        var col_tile = 0
        for p in range(first_col, min(end_col, limit), tile_cols):
            var packed_b = b_pack.unsafe_offset(col_tile * b_stride)
            col_tile += 1
            var cols = min(tile_cols, end_col - p)
            var col_base = Array[Int, tile_cols](fill=0)
            for j in range(cols):
                var column = _target_column[sparse](target_cols, target_row, p + j)
                col_base[j] = col_start[unsafe_offset=column] - column
            var first_tile = max(0, p - base) // LDLT_TILE_ROWS
            var row_tile = first_tile
            for r in range(base + first_tile * LDLT_TILE_ROWS, limit, LDLT_TILE_ROWS):
                var packed_a = scratch.unsafe_offset(row_tile * a_stride)
                row_tile += 1
                var rows = min(LDLT_TILE_ROWS, limit - r)
                var start = _target_row[sparse](mapped, target_row, r)
                var last = _target_row[sparse](mapped, target_row, r + rows - 1)
                if cols == tile_cols and rows == LDLT_TILE_ROWS and r >= p + cols - 1:
                    if last - start == rows - 1:
                        for j in range(tile_cols):
                            off[unsafe_offset=j] = col_base[j] + start
                        _gemm_tile[False, tile_cols](packed_a, packed_b, factor, off, rank, mapped)
                    else:
                        for j in range(tile_cols):
                            off[unsafe_offset=j] = col_base[j] + target_row
                        var row_offsets = mapped.unsafe_offset(r)
                        if not _gemm_tile_runs[tile_cols](
                            packed_a, packed_b, factor, off, rank, row_offsets
                        ):
                            _gemm_tile[True, tile_cols](
                                packed_a, packed_b, factor, off, rank, row_offsets
                            )
                else:
                    # An edge tile. It stores only rows low..rows-1, so it can
                    # move them in place when they are contiguous.
                    var low = max(0, p - r)
                    var head = _target_row[sparse](mapped, target_row, r + low)
                    if last - head == rows - 1 - low:
                        for j in range(cols):
                            off[unsafe_offset=j] = col_base[j] + head - low
                        _gemm_tile_masked[False, tile_cols](
                            packed_a, packed_b, factor, off, rank, mapped, cols, rows, p - r
                        )
                    else:
                        for j in range(cols):
                            off[unsafe_offset=j] = col_base[j] + target_row
                        _gemm_tile_masked[True, tile_cols](
                            packed_a,
                            packed_b,
                            factor,
                            off,
                            rank,
                            mapped.unsafe_offset(r),
                            cols,
                            rows,
                            p - r,
                        )


def _blocked_update[
    sparse: Bool
](
    factor: Pointer[Float64, MutUntrackedOrigin],
    col_start: Pointer[Int, MutUntrackedOrigin],
    first_pivot: Int,
    end_pivot: Int,
    source_row: Int,
    target_row: Int,
    target_cols: Pointer[Int32, MutUntrackedOrigin],
    mapped: Pointer[Int32, MutUntrackedOrigin],
    first_col: Int,
    end_col: Int,
    first_row: Int,
    end_row: Int,
    scratch: Pointer[Float64, MutUntrackedOrigin],
    tuning: LDLTRuntimeTuning,
):
    var columns = end_col - first_col
    var wide_cols = (columns + LDLT_WIDE_TILE_COLS - 1) // LDLT_WIDE_TILE_COLS * LDLT_WIDE_TILE_COLS
    var narrow_cols = (columns + LDLT_TILE_COLS - 1) // LDLT_TILE_COLS * LDLT_TILE_COLS
    if (
        columns >= LDLT_WIDE_TILE_COLS
        and end_pivot - first_pivot >= LDLT_WIDE_UPDATE_MIN_RANK
        and wide_cols <= narrow_cols
    ):
        _blocked_update_layout[sparse, LDLT_WIDE_TILE_COLS](
            factor,
            col_start,
            first_pivot,
            end_pivot,
            source_row,
            target_row,
            target_cols,
            mapped,
            first_col,
            end_col,
            first_row,
            end_row,
            scratch,
            tuning,
        )
    else:
        _blocked_update_layout[sparse, LDLT_TILE_COLS](
            factor,
            col_start,
            first_pivot,
            end_pivot,
            source_row,
            target_row,
            target_cols,
            mapped,
            first_col,
            end_col,
            first_row,
            end_row,
            scratch,
            tuning,
        )


@always_inline
def _usable_pivot(pivot: Float64, scale: Float64) -> Bool:
    return isfinite(pivot) and abs(pivot) > max(1.0e-300, 1.0e-14 * scale)


# Mailboxes park workers and the dispatcher when the other side has not
# finished. The state transition publishes the job or its result before
# waking the waiter. Threads and scratch are created only in analyze.
comptime _TaskFn = def(Pointer[UInt8, MutUntrackedOrigin], Int) thin -> None
comptime _Mailbox = Atomic[Int32]
comptime _IDLE = Int32(0)
comptime _READY = Int32(1)
comptime _STOP = Int32(2)
comptime _JOINING = Int32(3)
comptime _PARKED = Int32(4)


@always_inline
def _mailbox_replace(state: Pointer[Int32, MutUntrackedOrigin], value: Int32) -> Int32:
    var before = _Mailbox.load[ordering=Ordering.ACQUIRE](state)
    while not _Mailbox.compare_exchange(state, before, value):
        before = _Mailbox.load[ordering=Ordering.ACQUIRE](state)
    return before


@always_inline
def _mailbox_wait(state: Pointer[Int32, MutUntrackedOrigin], expected: Int32, poll_ns: Int):
    comptime if CompilationTarget.is_linux() and CompilationTarget.is_x86():
        _ = poll_ns
        # Linux x86-64 SYS_futex with FUTEX_WAIT_PRIVATE.
        _ = external_call["syscall", Int](Int(202), state, Int(128), Int(expected), Int(0))
    else:
        var delay = Array[Int, 2](fill=0)
        delay[1] = poll_ns
        _ = external_call["nanosleep", Int32](Pointer(to=delay[0]), Int(0))


@always_inline
def _mailbox_wake(state: Pointer[Int32, MutUntrackedOrigin]):
    comptime if CompilationTarget.is_linux() and CompilationTarget.is_x86():
        _ = external_call["syscall", Int](Int(202), state, Int(129), Int(1), Int(0))


@always_inline
def _mailbox_wake_all(state: Pointer[Int32, MutUntrackedOrigin]):
    comptime if CompilationTarget.is_linux() and CompilationTarget.is_x86():
        _ = external_call["syscall", Int](Int(202), state, Int(129), Int(2_147_483_647), Int(0))


def _empty_task(context: Pointer[UInt8, MutUntrackedOrigin], lane: Int):
    _ = context
    _ = lane


struct _WorkerSlot(Movable):
    var signal: Int32
    var fn_ptr: _TaskFn
    var argument: Pointer[UInt8, MutUntrackedOrigin]
    var lane: Int
    var poll_ns: Int
    var padding: Array[Int, 7]

    def __init__(out self, lane: Int, poll_ns: Int):
        self.signal = _IDLE
        self.fn_ptr = _empty_task
        self.argument = Pointer[UInt8, MutUntrackedOrigin].unsafe_dangling()
        self.lane = lane
        self.poll_ns = poll_ns
        self.padding = Array[Int, 7](fill=0)


def _worker_loop(context: Pointer[UInt8, MutUntrackedOrigin]) -> Pointer[UInt8, MutUntrackedOrigin]:
    var slot = context.unsafe_bitcast[_WorkerSlot]()
    var state = Pointer(to=slot[].signal)
    while True:
        var signal = _Mailbox.load[ordering=Ordering.ACQUIRE](state)
        if signal == _READY or signal == _JOINING:
            slot[].fn_ptr(slot[].argument, slot[].lane)
            if _mailbox_replace(state, _IDLE) == _JOINING:
                _mailbox_wake(state)
        elif signal == _STOP:
            return context
        elif signal == _PARKED or _Mailbox.compare_exchange(state, signal, _PARKED):
            _mailbox_wait(state, _PARKED, slot[].poll_ns)


struct _WorkerPool(Movable):
    var slots: Pointer[_WorkerSlot, MutUntrackedOrigin]
    var handles: List[UInt]
    var poll_ns: Int

    def __init__(out self, poll_ns: Int):
        self.poll_ns = poll_ns
        self.slots = Pointer[_WorkerSlot, MutUntrackedOrigin].unsafe_dangling()
        self.handles = []

    def __deinit__(deinit self):
        self._shutdown()

    def _shutdown(self):
        for i in range(len(self.handles)):
            var state = Pointer(to=(self.slots.unsafe_offset(i))[].signal)
            if _mailbox_replace(state, _STOP) == _PARKED:
                _mailbox_wake(state)
        for i in range(len(self.handles)):
            var handle = self.handles[i]
            if handle != 0:
                _ = external_call["pthread_join", Int32](handle, Int(0))
            (self.slots.unsafe_offset(i)).unsafe_deinit_pointee()
        if len(self.handles) > 0:
            self.slots.unsafe_free()

    def start(mut self, threads: Int) raises:
        if threads <= 1 or len(self.handles) >= threads - 1:
            return
        if len(self.handles) > 0:
            self._shutdown()
            self.handles.clear()
        var count = threads - 1
        self.slots = unsafe_alloc[_WorkerSlot](count)
        self.handles.resize(count, UInt(0))
        var slots = self.slots
        var handles = self.handles.unsafe_ptr()
        for i in range(count):
            (slots.unsafe_offset(i)).unsafe_write(_WorkerSlot(i + 1, self.poll_ns))

        var worker: def(Pointer[UInt8, MutUntrackedOrigin]) thin -> Pointer[
            UInt8, MutUntrackedOrigin
        ] = _worker_loop

        def launch(i: Int) {imm}:
            var code = external_call["pthread_create", Int32](
                handles.unsafe_offset(i),
                Int(0),
                worker,
                (slots.unsafe_offset(i)).unsafe_bitcast[UInt8](),
            )
            if code != 0:
                handles[unsafe_offset=i] = 0

        strut_parallelize(launch, count)
        for i in range(count):
            if handles[unsafe_offset=i] == 0:
                self._shutdown()
                self.handles.clear()
                self.slots = Pointer[_WorkerSlot, MutUntrackedOrigin].unsafe_dangling()
                raise Error("could not start sparse LDLT worker thread")


def _dispatch(
    slots: Pointer[_WorkerSlot, MutUntrackedOrigin],
    workers: Int,
    work: _TaskFn,
    argument: MutPointer[UInt8, _],
):
    # Keep the caller-owned work context borrowed until all workers finish.
    var raw_argument = unsafe_untrack(argument)
    _launch_workers(slots, workers - 1, work, raw_argument, 1)
    work(raw_argument, 0)
    _join_workers(slots, workers - 1)


def _launch_workers(
    slots: Pointer[_WorkerSlot, MutUntrackedOrigin],
    count: Int,
    work: _TaskFn,
    raw_argument: Pointer[UInt8, MutUntrackedOrigin],
    first: Int,
):
    for i in range(count):
        var slot = slots.unsafe_offset(i)
        # Tasks receive indices relative to the dispatched team.
        slot[].lane = i + first
        slot[].fn_ptr = work
        slot[].argument = raw_argument
        var state = Pointer(to=slot[].signal)
        if _mailbox_replace(state, _READY) == _PARKED:
            _mailbox_wake(state)


def _join_workers(slots: Pointer[_WorkerSlot, MutUntrackedOrigin], count: Int):
    for i in range(count):
        var state = Pointer(to=(slots.unsafe_offset(i))[].signal)
        var expected = _READY
        if _Mailbox.compare_exchange(state, expected, _JOINING):
            while _Mailbox.load[ordering=Ordering.ACQUIRE](state) == _JOINING:
                _mailbox_wait(state, _JOINING, slots[unsafe_offset=i].poll_ns)


@always_inline
def _solve_strips[
    strips: Int, masked: Bool
](
    columns: Pointer[Int, _],
    weights: Pointer[Float64, _],
    factor: Pointer[Float64, MutUntrackedOrigin],
    row: Int,
    count: Int,
):
    # Solve `strips` vectors of rows, from `row` on, of a full pivot block in
    # registers. Each entry gets the column loop's operations in the same
    # order: an FMA for each earlier column of the block, in column order,
    # then the scaling by its reciprocal pivot. A masked strip holds the
    # last count < FLOAT64_SIMD_WIDTH rows.
    comptime lanes = FLOAT64_SIMD_WIDTH
    var mask = _lane_mask(count)
    var c = Array[_TileVec, strips * LDLT_PIVOT_BLOCK](fill=_TileVec(0))
    comptime for j in range(LDLT_PIVOT_BLOCK):
        var ptr = factor.unsafe_offset(columns[unsafe_offset=j] + row)

        comptime for s in range(strips):
            comptime if masked:
                c[s * LDLT_PIVOT_BLOCK + j] = masked_load[lanes](
                    ptr.unsafe_offset(s * lanes), mask, _TileVec(0)
                )
            else:
                c[s * LDLT_PIVOT_BLOCK + j] = ptr.unsafe_load[width=lanes, alignment=1](s * lanes)
    comptime for j in range(LDLT_PIVOT_BLOCK):
        var scale = _TileVec(weights[unsafe_offset=j * LDLT_PIVOT_BLOCK + j])

        comptime for s in range(strips):
            c[s * LDLT_PIVOT_BLOCK + j] = c[s * LDLT_PIVOT_BLOCK + j] * scale

        comptime for k in range(j + 1, LDLT_PIVOT_BLOCK):
            var weight = _TileVec(weights[unsafe_offset=j * LDLT_PIVOT_BLOCK + k])

            comptime for s in range(strips):
                c[s * LDLT_PIVOT_BLOCK + k] = fma(
                    c[s * LDLT_PIVOT_BLOCK + j], weight, c[s * LDLT_PIVOT_BLOCK + k]
                )
        var ptr = factor.unsafe_offset(columns[unsafe_offset=j] + row)

        comptime for s in range(strips):
            comptime if masked:
                masked_store[lanes](c[s * LDLT_PIVOT_BLOCK + j], ptr.unsafe_offset(s * lanes), mask)
            else:
                ptr.unsafe_store[width=lanes, alignment=1](s * lanes, c[s * LDLT_PIVOT_BLOCK + j])


def _solve_panel_rows(
    factor: Pointer[Float64, MutUntrackedOrigin],
    col_start: Pointer[Int, MutUntrackedOrigin],
    first: Int,
    stop: Int,
    row_begin: Int,
    row_end: Int,
):
    # Solve rows row_begin..row_end-1 of pivot columns first..stop-1 with
    # their factored diagonal block. A full block keeps strips of rows in
    # registers; a narrower one runs the column loop.
    if stop - first == LDLT_PIVOT_BLOCK:
        _solve_block_strips(factor, col_start, first, row_begin, row_end)
    else:
        _solve_columns(factor, col_start, first, stop, row_begin, row_end)


def _solve_block_strips(
    factor: Pointer[Float64, MutUntrackedOrigin],
    col_start: Pointer[Int, MutUntrackedOrigin],
    first: Int,
    row_begin: Int,
    row_end: Int,
):
    # weights[j][j] is 1/pivot_j and weights[j][k] the factor that scales
    # column j into column k, both as _solve_columns computes them.
    comptime lanes = FLOAT64_SIMD_WIDTH
    var weights = Array[Float64, LDLT_PIVOT_BLOCK * LDLT_PIVOT_BLOCK](fill=0.0)
    var columns = Array[Int, LDLT_PIVOT_BLOCK](fill=0)
    for j in range(LDLT_PIVOT_BLOCK):
        var diag = col_start[unsafe_offset=first + j]
        var pivot = factor[unsafe_offset=diag]
        columns[j] = diag - (first + j)
        weights[j * LDLT_PIVOT_BLOCK + j] = 1.0 / pivot
        for k in range(j + 1, LDLT_PIVOT_BLOCK):
            weights[j * LDLT_PIVOT_BLOCK + k] = -pivot * factor[unsafe_offset=diag + k - j]
    var column_ptr = Pointer(to=columns[0])
    var weight_ptr = Pointer(to=weights[0])
    var row = row_begin
    while row + LDLT_SOLVE_STRIPS * lanes <= row_end:
        _solve_strips[LDLT_SOLVE_STRIPS, False](column_ptr, weight_ptr, factor, row, lanes)
        row += LDLT_SOLVE_STRIPS * lanes
    while row + lanes <= row_end:
        _solve_strips[1, False](column_ptr, weight_ptr, factor, row, lanes)
        row += lanes
    if row < row_end:
        _solve_strips[1, True](column_ptr, weight_ptr, factor, row, row_end - row)


def _solve_columns(
    factor: Pointer[Float64, MutUntrackedOrigin],
    col_start: Pointer[Int, MutUntrackedOrigin],
    first: Int,
    stop: Int,
    row_begin: Int,
    row_end: Int,
):
    comptime cache_rows = LDLT_NATIVE_CACHE_ROWS if NATIVE_CPU_TUNING else LDLT_CACHE_ROWS
    for row in range(row_begin, row_end, cache_rows):
        var height = min(cache_rows, row_end - row)
        for j in range(first, stop):
            var diag = col_start[unsafe_offset=j]
            var pivot = factor[unsafe_offset=diag]
            var a = factor.unsafe_offset(diag).unsafe_offset(row).unsafe_offset(-(j))
            _scale_column(a, height, 1.0 / pivot)
            for k in range(j + 1, stop):
                var b = (
                    factor.unsafe_offset(col_start[unsafe_offset=k])
                    .unsafe_offset(row)
                    .unsafe_offset(-(k))
                )
                _update_columns[1](
                    b,
                    a,
                    a,
                    a,
                    a,
                    height,
                    -pivot * factor[unsafe_offset=diag + k - j],
                    0.0,
                    0.0,
                    0.0,
                )


def _factor_dense_columns(
    factor: Pointer[Float64, MutUntrackedOrigin],
    col_start: Pointer[Int, MutUntrackedOrigin],
    scale: Pointer[Float64, MutUntrackedOrigin],
    first: Int,
    stop: Int,
    row_stop: Int,
) -> Int:
    # Right-looking LDLT of columns first..stop over rows up to row_stop.
    # Encode a failed pivot as -(negatives+1).
    var negative = 0
    for j in range(first, stop):
        var diag = col_start[unsafe_offset=j]
        var pivot = factor[unsafe_offset=diag]
        if not _usable_pivot(pivot, scale[unsafe_offset=j]):
            return -negative - 1
        negative += Int(pivot < 0.0)
        _scale_column(factor.unsafe_offset(diag).unsafe_offset(1), row_stop - j - 1, 1.0 / pivot)
        for k in range(j + 1, stop):
            var a = factor.unsafe_offset(diag).unsafe_offset(k).unsafe_offset(-(j))
            _update_columns[1](
                factor.unsafe_offset(col_start[unsafe_offset=k]),
                a,
                a,
                a,
                a,
                row_stop - k,
                -pivot * a[unsafe_offset=0],
                0.0,
                0.0,
                0.0,
            )
    return negative


@always_inline
def _uses_blocked_panel(width: Int, height: Int) -> Bool:
    return width >= LDLT_BLOCKED_PANEL_MIN_WIDTH and height >= LDLT_BLOCKED_PANEL_MIN_HEIGHT


@always_inline
def _init_chunks(threads: Int, width: Int, entries: Int) -> Int:
    return min(threads, min(width, entries // LDLT_INIT_ENTRIES_PER_LANE))


@always_inline
def _solve_chunks(threads: Int, rows: Int, width: Int, work_per_lane: Int) -> Int:
    return min(
        threads,
        min(rows // LDLT_SOLVE_ROWS_PER_LANE, rows * width * width // work_per_lane),
    )


@always_inline
def _trailing_chunks(threads: Int, rows: Int, width: Int, trailing: Int, work_per_lane: Int) -> Int:
    return min(
        threads,
        min(
            (trailing + LDLT_TILE_COLS - 1) // LDLT_TILE_COLS,
            2 * rows * width * trailing // work_per_lane,
        ),
    )


@always_inline
def _trailing_update(
    factor: Pointer[Float64, MutUntrackedOrigin],
    col_start: Pointer[Int, MutUntrackedOrigin],
    first: Int,
    stop: Int,
    col_begin: Int,
    col_end: Int,
    rows: Int,
    scratch: Pointer[Float64, MutUntrackedOrigin],
    tuning: LDLTRuntimeTuning,
):
    _blocked_update[False](
        factor,
        col_start,
        first,
        stop,
        stop,
        stop,
        col_start.unsafe_bitcast[Int32](),
        col_start.unsafe_bitcast[Int32](),
        col_begin,
        col_end,
        0,
        rows,
        scratch,
        tuning,
    )


def _factor_blocked_panel(
    factor: Pointer[Float64, MutUntrackedOrigin],
    col_start: Pointer[Int, MutUntrackedOrigin],
    scale: Pointer[Float64, MutUntrackedOrigin],
    start: Int,
    end: Int,
    row_end: Int,
    scratch: Pointer[Float64, MutUntrackedOrigin],
    tuning: LDLTRuntimeTuning,
) -> Int:
    # Factor a small diagonal block, solve its rectangular panel in row
    # tiles, then update the remaining columns with the same GEMM kernel
    # used between supernodes. Encode a failed pivot as -(negatives+1).
    var negative = 0
    for first in range(start, end, LDLT_PIVOT_BLOCK):
        var stop = min(end, first + LDLT_PIVOT_BLOCK)
        var result = _factor_dense_columns(factor, col_start, scale, first, stop, stop)
        if result < 0:
            return result - negative
        negative += result
        _solve_panel_rows(factor, col_start, first, stop, stop, row_end)
        if stop < end:
            _trailing_update(
                factor, col_start, first, stop, 0, end - stop, row_end - stop, scratch, tuning
            )
    return negative


@always_inline
def _row_bound(
    rows: Pointer[Int32, MutUntrackedOrigin],
    local: Pointer[Int32, _],
    first: Int,
    end: Int,
    row: Int,
) -> Int:
    var lo = first
    var hi = end
    var target = Int32(row)
    while lo < hi:
        var mid = (lo + hi) // 2
        if local[unsafe_offset=Int(rows[unsafe_offset=mid])] < target:
            lo = mid + 1
        else:
            hi = mid
    return lo


@always_inline
def _incoming_lanes(threads: Int, height: Int, work: Int, work_per_lane: Int) -> Int:
    return max(1, min(threads, min(height // LDLT_ROWS_PER_LANE, work // work_per_lane)))


@fieldwise_init
struct LDLTFirstRHS:
    """Borrow one RHS for the duration of factorization.

    Only a successful fused factorization sets `forwarded`. The caller must
    consume that result with the very next solve of the same RHS. Subsequent
    solves use the ordinary forward pass, which overwrites the scratch.
    """

    var rhs: Pointer[Float64, ImmUntrackedOrigin]
    var size: Int
    var forwarded: Bool


comptime LDLTFirstRHSRequest = Optional[Pointer[LDLTFirstRHS, MutUntrackedOrigin]]


@fieldwise_init
struct _NumericPanels(ImplicitlyCopyable):
    # These borrowed pointers live for the duration of factorize. A task
    # writes only its panel or columns, plus its worker's scratch lane.
    var panels: Pointer[Int, MutUntrackedOrigin]
    var row_ptr: Pointer[Int, MutUntrackedOrigin]
    var rows: Pointer[Int32, MutUntrackedOrigin]
    var col_start: Pointer[Int, MutUntrackedOrigin]
    var matrix_ptr: Pointer[Int, MutUntrackedOrigin]
    var matrix_input: Pointer[UInt32, MutUntrackedOrigin]
    var wide_matrix_input: Pointer[Int, MutUntrackedOrigin]
    var scatter: Pointer[UInt32, MutUntrackedOrigin]
    var wide_scatter: Pointer[Int, MutUntrackedOrigin]
    var compact_input: Bool
    var compact_scatter: Bool
    var updates_ptr: Pointer[Int, MutUntrackedOrigin]
    var updates: Pointer[PanelUpdate, MutUntrackedOrigin]
    var work: Pointer[Int, MutUntrackedOrigin]
    var cuts: Pointer[Int32, MutUntrackedOrigin]
    var lane_stride: Int
    var block_ptr: Pointer[Int, MutUntrackedOrigin]
    var block_cuts: Pointer[Int32, MutUntrackedOrigin]
    var factor: Pointer[Float64, MutUntrackedOrigin]
    var scale: Pointer[Float64, MutUntrackedOrigin]
    var values: Pointer[Float64, ImmUntrackedOrigin]
    var indices: Pointer[Int32, MutUntrackedOrigin]
    var pack: Pointer[Float64, MutUntrackedOrigin]
    var n: Int
    var max_front: Int
    var tuning: LDLTRuntimeTuning

    var forward_rhs: Optional[Pointer[Float64, MutUntrackedOrigin]]
    var forward_tail: Pointer[Float64, MutUntrackedOrigin]
    var forward_local: Pointer[Int32, MutUntrackedOrigin]

    def pull_rhs(self, panel: Int, lane: Int, lo: Int, hi: Int, whole: Bool):
        if self.forward_rhs:
            _forward_pull(
                self.factor,
                self.col_start,
                self.panels,
                self.row_ptr,
                self.rows,
                self.updates,
                self.updates_ptr[unsafe_offset=panel],
                self.updates_ptr[unsafe_offset=panel + 1],
                self.forward_rhs.value(),
                self.forward_tail.unsafe_offset(lane * self.max_front),
                lo,
                hi,
                whole,
            )

    def eliminate_rhs(self, panel: Int, lane: Int, local: Int):
        if self.forward_rhs:
            _forward_panel(
                self.factor,
                self.col_start,
                self.panels,
                self.row_ptr,
                self.rows,
                self.forward_rhs.value(),
                self.forward_tail.unsafe_offset(lane * self.max_front),
                panel,
                local,
            )

    def _init_panel_columns(self, col_begin: Int, col_end: Int):
        if col_begin >= col_end:
            return
        var factor = self.factor
        var col_start = self.col_start
        unsafe_memset_zero(
            factor.unsafe_offset(col_start[unsafe_offset=col_begin]),
            col_start[unsafe_offset=col_end] - col_start[unsafe_offset=col_begin],
        )
        if self.compact_input and self.compact_scatter:
            for p in range(
                self.matrix_ptr[unsafe_offset=col_begin], self.matrix_ptr[unsafe_offset=col_end]
            ):
                factor[unsafe_offset=Int(self.scatter[unsafe_offset=p])] = self.values[
                    unsafe_offset=Int(self.matrix_input[unsafe_offset=p])
                ]
        else:
            for p in range(
                self.matrix_ptr[unsafe_offset=col_begin], self.matrix_ptr[unsafe_offset=col_end]
            ):
                var dst = Int(
                    self.scatter[unsafe_offset=p]
                ) if self.compact_scatter else self.wide_scatter[unsafe_offset=p]
                var src = Int(
                    self.matrix_input[unsafe_offset=p]
                ) if self.compact_input else self.wide_matrix_input[unsafe_offset=p]
                factor[unsafe_offset=dst] = self.values[unsafe_offset=src]

    def _init_panel_rows(self, col_begin: Int, col_end: Int, lo: Int, hi: Int):
        # Zero and scatter local rows lo..hi of the panel's columns. Every
        # entry ends with the value _init_panel_columns would give it.
        var factor = self.factor
        var col_start = self.col_start
        for j in range(col_begin, col_end):
            var diagonal = j - col_begin
            var base = col_start[unsafe_offset=j] - diagonal
            var first = max(lo, diagonal)
            if first < hi:
                unsafe_memset_zero(factor.unsafe_offset(base + first), hi - first)
            for p in range(self.matrix_ptr[unsafe_offset=j], self.matrix_ptr[unsafe_offset=j + 1]):
                var dst = Int(
                    self.scatter[unsafe_offset=p]
                ) if self.compact_scatter else self.wide_scatter[unsafe_offset=p]
                var row = dst - base
                if row >= lo and row < hi:
                    var src = Int(
                        self.matrix_input[unsafe_offset=p]
                    ) if self.compact_input else self.wide_matrix_input[unsafe_offset=p]
                    factor[unsafe_offset=dst] = self.values[unsafe_offset=src]

    def build_local(self, panel: Int, local: Pointer[Int32, MutUntrackedOrigin]):
        # Map each global row of the panel's front to its local row.
        var start = self.panels[unsafe_offset=panel]
        var end = self.panels[unsafe_offset=panel + 1]
        var row_begin = self.row_ptr[unsafe_offset=panel]
        var row_end = self.row_ptr[unsafe_offset=panel + 1]
        for j in range(start, end):
            local[unsafe_offset=j] = Int32(j - start)
        for p in range(row_begin, row_end):
            local[unsafe_offset=Int(self.rows[unsafe_offset=p])] = Int32(
                end - start + p - row_begin
            )

    def factor_panel(self, panel: Int, lane: Int) -> Int:
        # Factor one panel on one worker. Larger fronts run in phases on
        # several workers through the DAG scheduler with the same kernels.
        var start = self.panels[unsafe_offset=panel]
        var end = self.panels[unsafe_offset=panel + 1]
        var height = (
            end - start + self.row_ptr[unsafe_offset=panel + 1] - self.row_ptr[unsafe_offset=panel]
        )
        self._init_panel_columns(start, end)
        var local = self.indices.unsafe_offset(lane * (self.n + 2 * self.max_front))
        self.build_local(panel, local)
        self.apply_updates(panel, start, 0, height, local, lane)
        if _uses_blocked_panel(end - start, height):
            return _factor_blocked_panel(
                self.factor,
                self.col_start,
                self.scale,
                start,
                end,
                start + height,
                self.pack.unsafe_offset(lane * _PACK_WORK),
                self.tuning,
            )
        return _factor_dense_columns(
            self.factor, self.col_start, self.scale, start, end, start + height
        )

    def apply_updates(
        self,
        panel: Int,
        target_start: Int,
        lo: Int,
        hi: Int,
        local: Pointer[Int32, MutUntrackedOrigin],
        lane: Int,
    ):
        var mapped = self.indices.unsafe_offset(lane * (self.n + 2 * self.max_front)).unsafe_offset(
            self.n
        )
        var runs = mapped.unsafe_offset(self.max_front)
        var scratch = self.pack.unsafe_offset(lane * _PACK_WORK)
        var lo32 = Int32(lo)
        var hi32 = Int32(hi)
        for i in range(
            self.updates_ptr[unsafe_offset=panel], self.updates_ptr[unsafe_offset=panel + 1]
        ):
            var update = self.updates[unsafe_offset=i]
            var first = update.first
            var limit = self.row_ptr[unsafe_offset=update.source + 1]
            if (
                local[unsafe_offset=Int(self.rows[unsafe_offset=first])] >= hi32
                or local[unsafe_offset=Int(self.rows[unsafe_offset=limit - 1])] < lo32
            ):
                continue
            var row_begin = first
            var row_end = limit
            if local[unsafe_offset=Int(self.rows[unsafe_offset=first])] < lo32:
                row_begin = _row_bound(self.rows, local, first, limit, lo)
            if local[unsafe_offset=Int(self.rows[unsafe_offset=limit - 1])] >= hi32:
                row_end = _row_bound(self.rows, local, row_begin, limit, hi)
            self.apply_update(
                update.source,
                target_start,
                first,
                min(update.split, row_end) - first,
                row_begin - first,
                row_end - first,
                update.split - first,
                limit - first,
                local,
                mapped,
                runs,
                scratch,
            )

    def apply_update(
        self,
        source: Int,
        target_start: Int,
        first: Int,
        overlap: Int,
        row_begin: Int,
        row_end: Int,
        full_overlap: Int,
        full_height: Int,
        local: Pointer[Int32, MutUntrackedOrigin],
        mapped: Pointer[Int32, MutUntrackedOrigin],
        runs: Pointer[Int32, MutUntrackedOrigin],
        scratch: Pointer[Float64, MutUntrackedOrigin],
    ):
        var factor = self.factor
        var col_start = self.col_start
        var rows = self.rows
        var start = self.panels[unsafe_offset=source]
        var end = self.panels[unsafe_offset=source + 1]
        var external = end + first - self.row_ptr[unsafe_offset=source]
        var rank = end - start
        # Choose the kernel for the full update. A worker can own a thin
        # slice of a large update and still benefit from the packed microtiles.
        if (
            rank >= LDLT_PACKED_UPDATE_MIN_RANK
            and full_overlap >= LDLT_TILE_COLS
            and full_height >= LDLT_BLOCKED_PANEL_MIN_HEIGHT
        ):
            for p in range(row_begin, row_end):
                mapped[unsafe_offset=p] = local[unsafe_offset=Int(rows[unsafe_offset=first + p])]
            _blocked_update[True](
                factor,
                col_start,
                start,
                end,
                external,
                target_start,
                rows.unsafe_offset(first),
                mapped,
                0,
                overlap,
                row_begin,
                row_end,
                scratch,
                self.tuning,
            )
            return

        var run_end = Int32(row_end)
        for p in range(row_end - 1, row_begin - 1, -1):
            var row = local[unsafe_offset=Int(rows[unsafe_offset=first + p])]
            if p + 1 < row_end and row + Int32(1) != mapped[unsafe_offset=p + 1]:
                run_end = Int32(p + 1)
            mapped[unsafe_offset=p] = row
            runs[unsafe_offset=p] = run_end
        # The packing scratch is free on this path. Source column start + k
        # has its row p at factor[sources[k] + p].
        var sources = scratch.unsafe_bitcast[Int]()
        var weights = scratch.unsafe_offset(LDLT_MAX_PANEL_COLS)
        for k in range(rank):
            sources[unsafe_offset=k] = col_start[unsafe_offset=start + k] + external - (start + k)
        for p in range(overlap):
            var j = Int(rows[unsafe_offset=first + p])
            var dst = (
                factor.unsafe_offset(col_start[unsafe_offset=j])
                .unsafe_offset(target_start)
                .unsafe_offset(-(j))
            )
            for k in range(rank):
                weights[unsafe_offset=k] = (
                    -factor[unsafe_offset=col_start[unsafe_offset=start + k]]
                    * factor[unsafe_offset=sources[unsafe_offset=k] + p]
                )
            _update_runs(
                dst, factor, sources, weights, rank, mapped, runs, max(p, row_begin), row_end
            )


comptime _PHASE_NONE = Int32(0)
comptime _PHASE_INIT = Int32(1)
comptime _PHASE_UPDATES = Int32(2)
comptime _PHASE_TRAIL = Int32(3)
comptime _PHASE_BLOCKS = Int32(4)

# Steps of a multi-lane panel in _dag_advance_slot.
comptime _STAGE_INIT = 0
comptime _STAGE_UPDATES = 1
comptime _STAGE_PIVOTS = 2
comptime _STAGE_TRAILED = 3
comptime _STAGE_BLOCKS_DONE = 4


struct _ActivePanel(ImplicitlyCopyable, Movable):
    # One active multi-lane panel slot. `ticket` packs (gen << 32 | remaining_unclaimed)
    # so workers claim chunks lock-free without ABA across phase transitions.
    # Workers scan `ticket` and `priority` of slots they do not own, so both
    # are only accessed atomically; the claiming CAS on `ticket` orders every
    # other field. A scan can still pair a ticket with the priority of the
    # panel that reuses the slot next. That only changes which task a worker
    # takes: every factor entry receives the same updates in the same order
    # whichever worker runs them, so no factor byte depends on the schedule.
    var ticket: Int64
    var occupied: Int32
    var remaining_done: Int32
    var phase_kind: Int32
    var gen: Int32
    var node: Int
    var panel: Int
    var start: Int
    var end: Int
    var height: Int
    var first: Int
    var stop: Int
    var chunk_count: Int
    var max_lanes: Int
    var priority: Int
    var negatives: Int
    var local: Pointer[Int32, MutUntrackedOrigin]
    # Row-block phase: pivot blocks of the diagonal block finished (-1 after
    # a failed pivot), row blocks parked on `progress`, diagonal parts still
    # applying updates, and the diagonal block's encoded pivot result.
    var progress: Int32
    var progress_waiters: Int32
    var diagonal_pending: Int32
    var block_result: Int
    var pad3: Int

    def __init__(out self):
        self.ticket = 0
        self.occupied = 0
        self.remaining_done = 0
        self.phase_kind = _PHASE_NONE
        self.gen = 0
        self.node = -1
        self.panel = -1
        self.start = 0
        self.end = 0
        self.height = 0
        self.first = 0
        self.stop = 0
        self.chunk_count = 0
        self.max_lanes = 1
        self.priority = 0
        self.negatives = 0
        self.local = Pointer[Int32, MutUntrackedOrigin].unsafe_dangling()
        self.progress = 0
        self.progress_waiters = 0
        self.diagonal_pending = 0
        self.block_result = 0
        self.pad3 = 0


struct _DagState:
    var view: _NumericPanels
    var post: Pointer[Int, MutUntrackedOrigin]
    var dag_panel: Pointer[Int, MutUntrackedOrigin]
    var dag_post_begin: Pointer[Int, MutUntrackedOrigin]
    var dag_post_end: Pointer[Int, MutUntrackedOrigin]
    var dag_parent: Pointer[Int, MutUntrackedOrigin]
    var dag_lanes: Pointer[Int, MutUntrackedOrigin]
    var dag_priority: Pointer[Int, MutUntrackedOrigin]
    var deps: Pointer[Int32, MutUntrackedOrigin]
    var heap: Pointer[Int32, MutUntrackedOrigin]
    var heap_size: Int
    var slot_local: Pointer[Int32, MutUntrackedOrigin]
    var active: Pointer[_ActivePanel, MutUntrackedOrigin]
    var threads: Int
    var lock: Int32
    var remaining_nodes: Int32
    var failed: Int32
    var negatives: Int32
    var epoch: Int32
    var waiters: Int32
    var row_blocks: Int32
    var pad: Array[Int, 8]

    def __init__(
        out self,
        view: _NumericPanels,
        post: Pointer[Int, MutUntrackedOrigin],
        dag_panel: Pointer[Int, MutUntrackedOrigin],
        dag_post_begin: Pointer[Int, MutUntrackedOrigin],
        dag_post_end: Pointer[Int, MutUntrackedOrigin],
        dag_parent: Pointer[Int, MutUntrackedOrigin],
        dag_lanes: Pointer[Int, MutUntrackedOrigin],
        dag_priority: Pointer[Int, MutUntrackedOrigin],
        deps: Pointer[Int32, MutUntrackedOrigin],
        heap: Pointer[Int32, MutUntrackedOrigin],
        heap_size: Int,
        slot_local: Pointer[Int32, MutUntrackedOrigin],
        active: Pointer[_ActivePanel, MutUntrackedOrigin],
        threads: Int,
        num_nodes: Int,
    ):
        self.view = view
        self.post = post
        self.dag_panel = dag_panel
        self.dag_post_begin = dag_post_begin
        self.dag_post_end = dag_post_end
        self.dag_parent = dag_parent
        self.dag_lanes = dag_lanes
        self.dag_priority = dag_priority
        self.deps = deps
        self.heap = heap
        self.heap_size = heap_size
        self.slot_local = slot_local
        self.active = active
        self.threads = threads
        self.lock = 0
        self.remaining_nodes = Int32(num_nodes)
        self.failed = 0
        self.negatives = 0
        self.epoch = 0
        self.waiters = 0
        self.row_blocks = 0
        self.pad = Array[Int, 8](fill=0)


@always_inline
def _spin_lock(lock_ptr: Pointer[Int32, MutUntrackedOrigin]):
    while True:
        var expected = Int32(0)
        if Atomic[Int32].compare_exchange(lock_ptr, expected, Int32(1)):
            return
        # Holders only push or pop a few entries, but they can be preempted
        # when threads outnumber cores. Yield after a short spin so waiters
        # do not burn a time slice that the holder needs.
        var spins = 0
        while Atomic[Int32].load[ordering=Ordering.RELAXED](lock_ptr) != 0:
            spins += 1
            if spins == LDLT_MAILBOX_SPINS:
                spins = 0
                _ = external_call["sched_yield", Int32]()


@always_inline
def _spin_unlock(lock_ptr: Pointer[Int32, MutUntrackedOrigin]):
    Atomic[Int32].store[ordering=Ordering.RELEASE](lock_ptr, Int32(0))


@always_inline
def _dag_lock(dag: Pointer[_DagState, MutUntrackedOrigin]):
    _spin_lock(Pointer(to=dag[].lock))


@always_inline
def _dag_unlock(dag: Pointer[_DagState, MutUntrackedOrigin]):
    _spin_unlock(Pointer(to=dag[].lock))


@always_inline
def _dag_notify(dag: Pointer[_DagState, MutUntrackedOrigin]):
    _ = Atomic[Int32].fetch_add[ordering=Ordering.SEQUENTIAL](Pointer(to=dag[].epoch), Int32(1))
    if Atomic[Int32].load[ordering=Ordering.SEQUENTIAL](Pointer(to=dag[].waiters)) > 0:
        _mailbox_wake_all(Pointer(to=dag[].epoch))


def _dag_heap_push_locked(dag: Pointer[_DagState, MutUntrackedOrigin], node: Int):
    var heap = dag[].heap
    var prio = dag[].dag_priority
    var i = dag[].heap_size
    dag[].heap_size = i + 1
    var key = prio[unsafe_offset=node]
    while i > 0:
        var parent = (i - 1) >> 1
        var pnode = Int(heap[unsafe_offset=parent])
        if prio[unsafe_offset=pnode] >= key:
            break
        heap[unsafe_offset=i] = Int32(pnode)
        i = parent
    heap[unsafe_offset=i] = Int32(node)


def _dag_heap_pop_locked(dag: Pointer[_DagState, MutUntrackedOrigin]) -> Int:
    var heap = dag[].heap
    var prio = dag[].dag_priority
    var top = Int(heap[unsafe_offset=0])
    var n = dag[].heap_size - 1
    dag[].heap_size = n
    if n > 0:
        var last = Int(heap[unsafe_offset=n])
        var key = prio[unsafe_offset=last]
        var i = 0
        while True:
            var left = (i << 1) + 1
            if left >= n:
                break
            var best = left
            var right = left + 1
            if (
                right < n
                and prio[unsafe_offset=Int(heap[unsafe_offset=right])]
                > prio[unsafe_offset=Int(heap[unsafe_offset=left])]
            ):
                best = right
            var bnode = Int(heap[unsafe_offset=best])
            if key >= prio[unsafe_offset=bnode]:
                break
            heap[unsafe_offset=i] = Int32(bnode)
            i = best
        heap[unsafe_offset=i] = Int32(last)
    return top


def _dag_complete_node(dag: Pointer[_DagState, MutUntrackedOrigin], node: Int):
    var parent = dag[].dag_parent[unsafe_offset=node]
    var pushed = False
    if parent >= 0:
        var prev = Atomic[Int32].fetch_add[ordering=Ordering.ACQUIRE_RELEASE](
            dag[].deps.unsafe_offset(parent), Int32(-1)
        )
        if prev == 1:
            _dag_lock(dag)
            _dag_heap_push_locked(dag, parent)
            _dag_unlock(dag)
            pushed = True
    var rem = Atomic[Int32].fetch_add[ordering=Ordering.ACQUIRE_RELEASE](
        Pointer(to=dag[].remaining_nodes), Int32(-1)
    )
    if pushed or rem == 1:
        _dag_notify(dag)


def _dag_publish_phase(
    dag: Pointer[_DagState, MutUntrackedOrigin],
    slot: Pointer[_ActivePanel, MutUntrackedOrigin],
    phase: Int32,
    chunks: Int,
):
    slot[].phase_kind = phase
    slot[].chunk_count = chunks
    slot[].gen += 1
    Atomic[Int32].store[ordering=Ordering.RELEASE](Pointer(to=slot[].remaining_done), Int32(chunks))
    var ticket = (Int64(slot[].gen) << 32) | Int64(chunks)
    Atomic[Int64].store[ordering=Ordering.RELEASE](Pointer(to=slot[].ticket), ticket)
    _dag_notify(dag)


def _dag_fail(
    dag: Pointer[_DagState, MutUntrackedOrigin],
    slot: Pointer[_ActivePanel, MutUntrackedOrigin],
):
    Atomic[Int32].store[ordering=Ordering.RELEASE](Pointer(to=dag[].failed), Int32(1))
    Atomic[Int32].store[ordering=Ordering.RELEASE](Pointer(to=slot[].occupied), Int32(0))
    _dag_notify(dag)


def _dag_finish_slot(
    dag: Pointer[_DagState, MutUntrackedOrigin],
    slot: Pointer[_ActivePanel, MutUntrackedOrigin],
    result: Int,
    lane: Int,
    rhs_pulled: Bool = False,
):
    # Record the panel's pivots, free its slot, and release its parent.
    var negative = slot[].negatives + (result if result >= 0 else -result - 1)
    _ = Atomic[Int32].fetch_add[ordering=Ordering.RELAXED](
        Pointer(to=dag[].negatives), Int32(negative)
    )
    if result < 0:
        _dag_fail(dag, slot)
        return
    if dag[].view.forward_rhs:
        var panel = slot[].panel
        # Row-block tasks already pulled their own disjoint ranges.
        if not rhs_pulled:
            dag[].view.pull_rhs(panel, lane, 0, 0, True)
        dag[].view.eliminate_rhs(panel, lane, 0)
    var node = slot[].node
    Atomic[Int32].store[ordering=Ordering.RELEASE](Pointer(to=slot[].occupied), Int32(0))
    _dag_complete_node(dag, node)


@always_inline
def _spin_pause():
    comptime if CompilationTarget.is_x86():
        llvm_intrinsic["llvm.x86.sse2.pause", NoneType]()


def _publish_progress(slot: Pointer[_ActivePanel, MutUntrackedOrigin], value: Int32):
    # The store and the waiter count pair with the parking side of
    # _await_progress: either this load sees a parked row block, or that
    # block sees this value before it sleeps.
    var progress = Pointer(to=slot[].progress)
    Atomic[Int32].store[ordering=Ordering.SEQUENTIAL](progress, value)
    if Atomic[Int32].load[ordering=Ordering.SEQUENTIAL](Pointer(to=slot[].progress_waiters)) > 0:
        _mailbox_wake_all(progress)


def _await_progress(
    slot: Pointer[_ActivePanel, MutUntrackedOrigin], needed: Int32, tuning: LDLTRuntimeTuning
) -> Int32:
    # Wait until the diagonal block has finished `needed` pivot blocks or
    # failed, and return its progress. Spin briefly, since the next pivot
    # block usually lands within microseconds, then park on a futex.
    var progress = Pointer(to=slot[].progress)
    var seen = Atomic[Int32].load[ordering=Ordering.ACQUIRE](progress)
    if seen < 0 or seen >= needed:
        return seen
    var deadline = Int(perf_counter_ns()) + ldlt_wait[LDLT_PROGRESS_SPIN_NS](
        tuning.progress_spin_ns
    )
    var spins = 0
    while True:
        _spin_pause()
        seen = Atomic[Int32].load[ordering=Ordering.ACQUIRE](progress)
        if seen < 0 or seen >= needed:
            return seen
        spins += 1
        if spins % LDLT_CLOCK_CHECK_SPINS == 0 and Int(perf_counter_ns()) >= deadline:
            break
    var waiters = Pointer(to=slot[].progress_waiters)
    while True:
        _ = Atomic[Int32].fetch_add[ordering=Ordering.SEQUENTIAL](waiters, Int32(1))
        seen = Atomic[Int32].load[ordering=Ordering.SEQUENTIAL](progress)
        if seen >= 0 and seen < needed:
            # Returns at once if progress has moved past `seen`.
            _mailbox_wait(progress, seen, ldlt_wait[LDLT_MAILBOX_POLL_NS](tuning.mailbox_poll_ns))
        _ = Atomic[Int32].fetch_add[ordering=Ordering.SEQUENTIAL](waiters, Int32(-1))
        seen = Atomic[Int32].load[ordering=Ordering.ACQUIRE](progress)
        if seen < 0 or seen >= needed:
            return seen


def _dag_run_block(
    dag: Pointer[_DagState, MutUntrackedOrigin],
    slot: Pointer[_ActivePanel, MutUntrackedOrigin],
    block: Int,
    lane: Int,
):
    # One row block of a front: initialize its rows and apply every incoming
    # update to them in the panel's fixed order. The first blocks split the
    # diagonal block's rows. The last of them to finish factors the diagonal
    # block and publishes each finished pivot block. The other blocks then
    # solve their rows and apply the trailing updates one pivot block
    # behind. Every entry gets the operations of factor_panel in the same
    # order, so the factor does not depend on the cuts or on which worker
    # runs a block.
    _ = Atomic[Int32].fetch_add[ordering=Ordering.RELAXED](Pointer(to=dag[].row_blocks), Int32(1))
    var view = dag[].view
    var factor = view.factor
    var col_start = view.col_start
    var panel = slot[].panel
    var start = slot[].start
    var end = slot[].end
    var cuts = view.block_cuts.unsafe_offset(view.block_ptr[unsafe_offset=panel])
    var lo = Int(cuts[unsafe_offset=block])
    var hi = Int(cuts[unsafe_offset=block + 1])
    var scratch = view.pack.unsafe_offset(lane * _PACK_WORK)
    view._init_panel_rows(start, end, lo, hi)
    if view.updates_ptr[unsafe_offset=panel] < view.updates_ptr[unsafe_offset=panel + 1]:
        view.apply_updates(panel, start, lo, hi, slot[].local, lane)
    if hi <= end - start:
        view.pull_rhs(panel, lane, start + lo, start + hi, False)
        var pending = Atomic[Int32].fetch_add[ordering=Ordering.ACQUIRE_RELEASE](
            Pointer(to=slot[].diagonal_pending), Int32(-1)
        )
        if pending != 1:
            return
        # The steps of _factor_blocked_panel over the diagonal rows only.
        var negative = 0
        var done = Int32(0)
        for first in range(start, end, LDLT_PIVOT_BLOCK):
            var stop = min(end, first + LDLT_PIVOT_BLOCK)
            var result = _factor_dense_columns(factor, col_start, view.scale, first, stop, stop)
            if result < 0:
                slot[].block_result = result - negative
                _publish_progress(slot, Int32(-1))
                return
            negative += result
            _solve_panel_rows(factor, col_start, first, stop, stop, end)
            done += 1
            _publish_progress(slot, done)
            if stop < end:
                _trailing_update(
                    factor, col_start, first, stop, 0, end - stop, end - stop, scratch, view.tuning
                )
        slot[].block_result = negative
        return
    # An external row block. Pivot block k's solve reads its finished
    # diagonal entries, and its trailing update also reads the diagonal rows
    # below it, which the diagonal worker solves before it publishes k.
    var needed = Int32(0)
    for first in range(start, end, LDLT_PIVOT_BLOCK):
        var stop = min(end, first + LDLT_PIVOT_BLOCK)
        needed += 1
        if _await_progress(slot, needed, view.tuning) < 0:
            return
        _solve_panel_rows(factor, col_start, first, stop, start + lo, start + hi)
        if stop < end:
            _blocked_update[False](
                factor,
                col_start,
                first,
                stop,
                stop,
                stop,
                col_start.unsafe_bitcast[Int32](),
                col_start.unsafe_bitcast[Int32](),
                0,
                end - stop,
                start + lo - stop,
                start + hi - stop,
                scratch,
                view.tuning,
            )


def _dag_advance_slot(
    dag: Pointer[_DagState, MutUntrackedOrigin],
    slot_idx: Int,
    start_stage: Int,
    lane: Int,
):
    # Run a multi-lane panel's serial steps on this worker until the next
    # step splits into chunks, then publish it for the other workers. The
    # steps and kernels are those of factor_panel, in the same order. A
    # front with row-block cuts runs all its steps as one row-block phase.
    var slot = dag[].active.unsafe_offset(slot_idx)
    if Atomic[Int32].load[ordering=Ordering.ACQUIRE](Pointer(to=dag[].failed)) != 0:
        Atomic[Int32].store[ordering=Ordering.RELEASE](Pointer(to=slot[].occupied), Int32(0))
        _dag_notify(dag)
        return

    var view = dag[].view
    var factor = view.factor
    var col_start = view.col_start
    var threads = dag[].threads
    var panel = slot[].panel
    var start = slot[].start
    var end = slot[].end
    var height = slot[].height
    var row_end = start + height
    var scratch = view.pack.unsafe_offset(lane * _PACK_WORK)
    var stage = start_stage

    while True:
        if stage == _STAGE_INIT:
            var has_updates = (
                view.updates_ptr[unsafe_offset=panel] < view.updates_ptr[unsafe_offset=panel + 1]
            )
            if has_updates:
                view.build_local(panel, slot[].local)
            var blocks = (
                view.block_ptr[unsafe_offset=panel + 1] - view.block_ptr[unsafe_offset=panel] - 1
            )
            if blocks > 0:
                var cuts = view.block_cuts.unsafe_offset(view.block_ptr[unsafe_offset=panel])
                var parts = 0
                while Int(cuts[unsafe_offset=parts + 1]) <= end - start:
                    parts += 1
                slot[].progress = 0
                slot[].diagonal_pending = Int32(parts)
                slot[].block_result = 0
                _dag_publish_phase(dag, slot, _PHASE_BLOCKS, blocks)
                return
            var chunks = _init_chunks(
                threads, end - start, col_start[unsafe_offset=end] - col_start[unsafe_offset=start]
            )
            if chunks > 1:
                _dag_publish_phase(dag, slot, _PHASE_INIT, chunks)
                return
            view._init_panel_columns(start, end)
            stage = _STAGE_UPDATES
        elif stage == _STAGE_UPDATES:
            if view.updates_ptr[unsafe_offset=panel] < view.updates_ptr[unsafe_offset=panel + 1]:
                var chunks = _incoming_lanes(
                    slot[].max_lanes,
                    height,
                    view.work[unsafe_offset=panel],
                    ldlt_work[LDLT_WORK_PER_LANE](view.tuning.work_per_lane),
                )
                if chunks > 1 and view.work[unsafe_offset=panel] >= ldlt_work[
                    LDLT_MIN_PARALLEL_WORK
                ](view.tuning.min_parallel_work):
                    _dag_publish_phase(dag, slot, _PHASE_UPDATES, chunks)
                    return
                view.apply_updates(panel, start, 0, height, slot[].local, lane)
            stage = _STAGE_PIVOTS
        elif stage == _STAGE_PIVOTS:
            if not _uses_blocked_panel(end - start, height):
                _dag_finish_slot(
                    dag,
                    slot,
                    _factor_dense_columns(factor, col_start, view.scale, start, end, row_end),
                    lane,
                )
                return
            if slot[].first >= end:
                _dag_finish_slot(dag, slot, 0, lane)
                return
            var first = slot[].first
            var stop = min(end, first + LDLT_PIVOT_BLOCK)
            var result = _factor_dense_columns(factor, col_start, view.scale, first, stop, stop)
            if result < 0:
                _dag_finish_slot(dag, slot, result, lane)
                return
            slot[].negatives += result
            slot[].stop = stop
            # A multi-lane front with LDLT_BLOCK_MIN_ROWS or more external rows
            # runs as row blocks, so this solve has fewer rows than a panel
            # has columns. Splitting it would not pay; it stays here.
            _solve_panel_rows(factor, col_start, first, stop, stop, row_end)
            if stop < end:
                var chunks = _trailing_chunks(
                    threads,
                    row_end - stop,
                    stop - first,
                    end - stop,
                    ldlt_work[LDLT_TRAILING_WORK_PER_LANE](view.tuning.trailing_work_per_lane),
                )
                if chunks > 1:
                    _dag_publish_phase(dag, slot, _PHASE_TRAIL, chunks)
                    return
                _trailing_update(
                    factor,
                    col_start,
                    first,
                    stop,
                    0,
                    end - stop,
                    row_end - stop,
                    scratch,
                    view.tuning,
                )
            slot[].first = stop
        elif stage == _STAGE_TRAILED:
            # A published trailing update finished.
            slot[].first = slot[].stop
            stage = _STAGE_PIVOTS
        else:
            # Every row block finished.
            _dag_finish_slot(dag, slot, slot[].block_result, lane, rhs_pulled=True)
            return


def _dag_try_claim_chunk(
    dag: Pointer[_DagState, MutUntrackedOrigin],
    slot_idx: Int,
    lane: Int,
) -> Bool:
    var slot = dag[].active.unsafe_offset(slot_idx)
    var ticket_ptr = Pointer(to=slot[].ticket)
    var t = Atomic[Int64].load[ordering=Ordering.ACQUIRE](ticket_ptr)
    var rem = Int(t & Int64(0xFFFF_FFFF))
    while rem > 0:
        if Atomic[Int64].compare_exchange(ticket_ptr, t, t - 1):
            var chunk = slot[].chunk_count - rem
            var phase = slot[].phase_kind
            var view = dag[].view
            var start = slot[].start
            var end = slot[].end
            var height = slot[].height
            var chunks = slot[].chunk_count
            if phase == _PHASE_INIT:
                var width = end - start
                view._init_panel_columns(
                    start + width * chunk // chunks,
                    start + width * (chunk + 1) // chunks,
                )
            elif phase == _PHASE_UPDATES:
                var cuts = view.cuts.unsafe_offset(slot[].panel * view.lane_stride)
                view.apply_updates(
                    slot[].panel,
                    start,
                    Int(cuts[unsafe_offset=chunk]),
                    Int(cuts[unsafe_offset=chunk + 1]),
                    slot[].local,
                    lane,
                )
            elif phase == _PHASE_BLOCKS:
                _dag_run_block(dag, slot, chunk, lane)
            elif phase == _PHASE_TRAIL:
                var trailing = end - slot[].stop
                _trailing_update(
                    view.factor,
                    view.col_start,
                    slot[].first,
                    slot[].stop,
                    trailing * chunk // chunks,
                    trailing * (chunk + 1) // chunks,
                    start + height - slot[].stop,
                    view.pack.unsafe_offset(lane * _PACK_WORK),
                    view.tuning,
                )
            var left = Atomic[Int32].fetch_add[ordering=Ordering.ACQUIRE_RELEASE](
                Pointer(to=slot[].remaining_done), Int32(-1)
            )
            if left == 1:
                var next_stage = _STAGE_UPDATES
                if phase == _PHASE_UPDATES:
                    next_stage = _STAGE_PIVOTS
                elif phase == _PHASE_TRAIL:
                    next_stage = _STAGE_TRAILED
                elif phase == _PHASE_BLOCKS:
                    next_stage = _STAGE_BLOCKS_DONE
                _dag_advance_slot(dag, slot_idx, next_stage, lane)
            return True
        t = Atomic[Int64].load[ordering=Ordering.ACQUIRE](ticket_ptr)
        rem = Int(t & Int64(0xFFFF_FFFF))
    return False


def _dag_find_best_slot(
    dag: Pointer[_DagState, MutUntrackedOrigin], preferred: Int
) -> Tuple[Int, Int]:
    var best_slot = -1
    var best_prio = -1
    var threads = dag[].threads
    for offset in range(threads):
        var idx = (preferred + offset) % threads if preferred >= 0 else offset
        var slot = dag[].active.unsafe_offset(idx)
        var t = Atomic[Int64].load[ordering=Ordering.ACQUIRE](Pointer(to=slot[].ticket))
        if (t & Int64(0xFFFF_FFFF)) > 0:
            # The slot can be freed and reused between these two loads.
            var p = Atomic[Int].load[ordering=Ordering.RELAXED](Pointer(to=slot[].priority))
            if best_slot < 0 or p > best_prio:
                best_slot = idx
                best_prio = p
    return (best_slot, best_prio)


def _dag_acquire_free_slot(dag: Pointer[_DagState, MutUntrackedOrigin], preferred: Int) -> Int:
    var threads = dag[].threads
    for offset in range(threads):
        var idx = (preferred + offset) % threads
        var occ = Pointer(to=dag[].active.unsafe_offset(idx)[].occupied)
        if Atomic[Int32].load[ordering=Ordering.RELAXED](occ) == 0:
            var expected = Int32(0)
            if Atomic[Int32].compare_exchange(occ, expected, Int32(1)):
                return idx
    return -1


def _dag_worker(context: Pointer[UInt8, MutUntrackedOrigin], lane: Int):
    var dag = context.unsafe_bitcast[_DagState]()
    var preferred_slot = lane
    var view = dag[].view
    while True:
        if (
            Atomic[Int32].load[ordering=Ordering.ACQUIRE](Pointer(to=dag[].failed)) != 0
            or Atomic[Int32].load[ordering=Ordering.ACQUIRE](Pointer(to=dag[].remaining_nodes)) <= 0
        ):
            return

        var ep = Atomic[Int32].load[ordering=Ordering.ACQUIRE](Pointer(to=dag[].epoch))
        var best = _dag_find_best_slot(dag, preferred_slot)
        var best_slot = best[0]
        var best_prio = best[1]

        # Check ready heap; pop if it beats active slot priority (or no active slot has chunks).
        var popped = -1
        var claimed_slot = -1
        _dag_lock(dag)
        if dag[].heap_size > 0:
            var top = Int(dag[].heap[unsafe_offset=0])
            var top_prio = dag[].dag_priority[unsafe_offset=top]
            if best_slot < 0 or top_prio >= best_prio:
                if (
                    dag[].dag_post_begin[unsafe_offset=top] >= 0
                    or dag[].dag_lanes[unsafe_offset=top] <= 1
                ):
                    popped = _dag_heap_pop_locked(dag)
                else:
                    claimed_slot = _dag_acquire_free_slot(dag, preferred_slot)
                    if claimed_slot >= 0:
                        popped = _dag_heap_pop_locked(dag)
        _dag_unlock(dag)

        if popped >= 0 and (
            dag[].dag_post_begin[unsafe_offset=popped] >= 0
            or dag[].dag_lanes[unsafe_offset=popped] <= 1
        ):
            # A leaf subtree or a small front runs whole on this worker.
            var negative = 0
            var result = 0
            var p_begin = dag[].dag_post_begin[unsafe_offset=popped]
            if p_begin >= 0:
                for k in range(p_begin, dag[].dag_post_end[unsafe_offset=popped]):
                    var panel = dag[].post[unsafe_offset=k]
                    result = view.factor_panel(panel, lane)
                    if result < 0:
                        break
                    if view.forward_rhs:
                        view.eliminate_rhs(
                            panel, lane, Int(view.forward_local[unsafe_offset=panel])
                        )
                    negative += result
            else:
                var panel = dag[].dag_panel[unsafe_offset=popped]
                result = view.factor_panel(panel, lane)
                if result >= 0 and view.forward_rhs:
                    view.pull_rhs(panel, lane, 0, 0, True)
                    view.eliminate_rhs(panel, lane, 0)
                negative += max(result, 0)
            if result < 0:
                negative += -result - 1
            _ = Atomic[Int32].fetch_add[ordering=Ordering.RELAXED](
                Pointer(to=dag[].negatives), Int32(negative)
            )
            if result < 0:
                Atomic[Int32].store[ordering=Ordering.RELEASE](Pointer(to=dag[].failed), Int32(1))
                _dag_notify(dag)
                return
            _dag_complete_node(dag, popped)
            continue

        if popped >= 0:
            var panel = dag[].dag_panel[unsafe_offset=popped]
            var start = view.panels[unsafe_offset=panel]
            var end = view.panels[unsafe_offset=panel + 1]
            var height = (
                end
                - start
                + view.row_ptr[unsafe_offset=panel + 1]
                - view.row_ptr[unsafe_offset=panel]
            )
            var slot = dag[].active.unsafe_offset(claimed_slot)
            slot[].node = popped
            slot[].panel = panel
            slot[].start = start
            slot[].end = end
            slot[].height = height
            slot[].first = start
            slot[].stop = start
            slot[].max_lanes = dag[].dag_lanes[unsafe_offset=popped]
            Atomic[Int].store[ordering=Ordering.RELAXED](
                Pointer(to=slot[].priority), dag[].dag_priority[unsafe_offset=popped]
            )
            slot[].negatives = 0
            slot[].local = dag[].slot_local.unsafe_offset(claimed_slot * view.n)
            preferred_slot = claimed_slot
            _dag_advance_slot(dag, claimed_slot, _STAGE_INIT, lane)
            continue

        if best_slot >= 0 and _dag_try_claim_chunk(dag, best_slot, lane):
            preferred_slot = best_slot
            continue

        # Brief spin for microsecond phase transitions before parking on futex.
        var woke = False
        for _ in range(LDLT_PARK_SPINS):
            if (
                Atomic[Int32].load[ordering=Ordering.ACQUIRE](Pointer(to=dag[].epoch)) != ep
                or Atomic[Int32].load[ordering=Ordering.ACQUIRE](Pointer(to=dag[].failed)) != 0
                or Atomic[Int32].load[ordering=Ordering.ACQUIRE](Pointer(to=dag[].remaining_nodes))
                <= 0
            ):
                woke = True
                break
        if woke:
            continue
        _ = Atomic[Int32].fetch_add[ordering=Ordering.SEQUENTIAL](
            Pointer(to=dag[].waiters), Int32(1)
        )
        if (
            Atomic[Int32].load[ordering=Ordering.SEQUENTIAL](Pointer(to=dag[].epoch)) == ep
            and Atomic[Int32].load[ordering=Ordering.ACQUIRE](Pointer(to=dag[].failed)) == 0
            and Atomic[Int32].load[ordering=Ordering.ACQUIRE](Pointer(to=dag[].remaining_nodes)) > 0
        ):
            _mailbox_wait(
                Pointer(to=dag[].epoch),
                ep,
                ldlt_wait[LDLT_MAILBOX_POLL_NS](dag[].view.tuning.mailbox_poll_ns),
            )
        _ = Atomic[Int32].fetch_add[ordering=Ordering.SEQUENTIAL](
            Pointer(to=dag[].waiters), Int32(-1)
        )


def _backward_panel[
    T: DType = DType.float64
](
    factor: Pointer[Scalar[T], MutUntrackedOrigin],
    col_start: Pointer[Int, _],
    panels: Pointer[Int, _],
    row_ptr: Pointer[Int, _],
    rows: Pointer[Int32, MutUntrackedOrigin],
    y: Pointer[Scalar[T], MutUntrackedOrigin],
    scratch: Pointer[Scalar[T], MutUntrackedOrigin],
    s: Int,
):
    # Backward substitution for one panel. It reads its own entries of y
    # and those of its external rows, which belong to ancestor panels, and
    # writes only its own entries.
    var start = panels[unsafe_offset=s]
    var end = panels[unsafe_offset=s + 1]
    var start_row = row_ptr[unsafe_offset=s]
    var count = row_ptr[unsafe_offset=s + 1] - start_row
    var index = rows.unsafe_offset(start_row)
    var direct = (
        count >= 16
        and Int(index[unsafe_offset=count - 1]) - Int(index[unsafe_offset=0]) == count - 1
    )
    var buffered = not direct and count >= 24 and end - start >= 4
    if direct or buffered:
        var tail = y.unsafe_offset(Int(index[unsafe_offset=0])) if direct else scratch
        if buffered:
            for i in range(count):
                tail[unsafe_offset=i] = y[unsafe_offset=Int(index[unsafe_offset=i])]
        var j = end - 1
        while j - 3 >= start:
            var dots = _dot_tail4[T](
                factor.unsafe_offset(col_start[unsafe_offset=j] - j + end),
                factor.unsafe_offset(col_start[unsafe_offset=j - 1] - (j - 1) + end),
                factor.unsafe_offset(col_start[unsafe_offset=j - 2] - (j - 2) + end),
                factor.unsafe_offset(col_start[unsafe_offset=j - 3] - (j - 3) + end),
                tail,
                count,
            )

            comptime for step in range(4):
                var col = j - step
                var pivot_rhs = (
                    y[unsafe_offset=col] / factor[unsafe_offset=col_start[unsafe_offset=col]]
                )
                var base = col_start[unsafe_offset=col] - col
                for i in range(col + 1, end):
                    pivot_rhs -= factor[unsafe_offset=base + i] * y[unsafe_offset=i]
                y[unsafe_offset=col] = pivot_rhs - dots[step]
            j -= 4
        while j >= start:
            var pivot_rhs = y[unsafe_offset=j] / factor[unsafe_offset=col_start[unsafe_offset=j]]
            var base = col_start[unsafe_offset=j] - j
            for i in range(j + 1, end):
                pivot_rhs -= factor[unsafe_offset=base + i] * y[unsafe_offset=i]
            var external = factor.unsafe_offset(base).unsafe_offset(end)
            y[unsafe_offset=j] = pivot_rhs - _dot_tail[T](external, tail, count)
            j -= 1
    else:
        for j in range(end - 1, start - 1, -1):
            var pivot_rhs = y[unsafe_offset=j] / factor[unsafe_offset=col_start[unsafe_offset=j]]
            var base = col_start[unsafe_offset=j] - j
            for i in range(j + 1, end):
                pivot_rhs -= factor[unsafe_offset=base + i] * y[unsafe_offset=i]
            var external = factor.unsafe_offset(base).unsafe_offset(end)
            for i in range(count):
                pivot_rhs -= (
                    external[unsafe_offset=i] * y[unsafe_offset=Int(index[unsafe_offset=i])]
                )
            y[unsafe_offset=j] = pivot_rhs


struct _SolveState[T: DType = DType.float64]:
    # Backward substitution over the factorization DAG, top down. A node
    # starts after its parent finished, so every ancestor entry of y that
    # it reads is final, and it writes only the entries of its own panels.
    # Each panel's arithmetic is that of the serial pass.
    var factor: Pointer[Scalar[Self.T], MutUntrackedOrigin]
    var col_start: Pointer[Int, MutUntrackedOrigin]
    var panels: Pointer[Int, MutUntrackedOrigin]
    var row_ptr: Pointer[Int, MutUntrackedOrigin]
    var rows: Pointer[Int32, MutUntrackedOrigin]
    var y: Pointer[Scalar[Self.T], MutUntrackedOrigin]
    var scratch: Pointer[Scalar[Self.T], MutUntrackedOrigin]
    var scratch_stride: Int
    var post: Pointer[Int, MutUntrackedOrigin]
    var dag_panel: Pointer[Int, MutUntrackedOrigin]
    var dag_post_begin: Pointer[Int, MutUntrackedOrigin]
    var dag_post_end: Pointer[Int, MutUntrackedOrigin]
    var child_ptr: Pointer[Int, MutUntrackedOrigin]
    var children: Pointer[Int32, MutUntrackedOrigin]
    var stack: Pointer[Int32, MutUntrackedOrigin]
    var stack_size: Int
    var lock: Int32
    var remaining: Int32
    var epoch: Int32
    var waiters: Int32
    var poll_ns: Int
    var pad: Array[Int, 8]

    def __init__(
        out self,
        factor: Pointer[Scalar[Self.T], MutUntrackedOrigin],
        col_start: Pointer[Int, MutUntrackedOrigin],
        panels: Pointer[Int, MutUntrackedOrigin],
        row_ptr: Pointer[Int, MutUntrackedOrigin],
        rows: Pointer[Int32, MutUntrackedOrigin],
        y: Pointer[Scalar[Self.T], MutUntrackedOrigin],
        scratch: Pointer[Scalar[Self.T], MutUntrackedOrigin],
        scratch_stride: Int,
        post: Pointer[Int, MutUntrackedOrigin],
        dag_panel: Pointer[Int, MutUntrackedOrigin],
        dag_post_begin: Pointer[Int, MutUntrackedOrigin],
        dag_post_end: Pointer[Int, MutUntrackedOrigin],
        child_ptr: Pointer[Int, MutUntrackedOrigin],
        children: Pointer[Int32, MutUntrackedOrigin],
        stack: Pointer[Int32, MutUntrackedOrigin],
        num_nodes: Int,
        poll_ns: Int,
    ):
        self.factor = factor
        self.col_start = col_start
        self.panels = panels
        self.row_ptr = row_ptr
        self.rows = rows
        self.y = y
        self.scratch = scratch
        self.scratch_stride = scratch_stride
        self.post = post
        self.dag_panel = dag_panel
        self.dag_post_begin = dag_post_begin
        self.dag_post_end = dag_post_end
        self.child_ptr = child_ptr
        self.children = children
        self.stack = stack
        self.stack_size = 0
        self.lock = 0
        self.remaining = Int32(num_nodes)
        self.epoch = 0
        self.waiters = 0
        self.poll_ns = poll_ns
        self.pad = Array[Int, 8](fill=0)


def _solve_worker_typed[T: DType](context: Pointer[UInt8, MutUntrackedOrigin], lane: Int):
    var state = context.unsafe_bitcast[_SolveState[T]]()
    var scratch = state[].scratch.unsafe_offset(lane * state[].scratch_stride)
    var remaining = Pointer(to=state[].remaining)
    var epoch = Pointer(to=state[].epoch)
    var lock = Pointer(to=state[].lock)
    while True:
        if Atomic[Int32].load[ordering=Ordering.ACQUIRE](remaining) <= 0:
            return
        var seen = Atomic[Int32].load[ordering=Ordering.ACQUIRE](epoch)
        var node = -1
        _spin_lock(lock)
        if state[].stack_size > 0:
            state[].stack_size -= 1
            node = Int(state[].stack[unsafe_offset=state[].stack_size])
        _spin_unlock(lock)
        if node < 0:
            # Brief spin for a sibling to finish before parking on the futex.
            var woke = False
            for _ in range(LDLT_PARK_SPINS):
                if (
                    Atomic[Int32].load[ordering=Ordering.ACQUIRE](epoch) != seen
                    or Atomic[Int32].load[ordering=Ordering.ACQUIRE](remaining) <= 0
                ):
                    woke = True
                    break
            if woke:
                continue
            _ = Atomic[Int32].fetch_add[ordering=Ordering.SEQUENTIAL](
                Pointer(to=state[].waiters), Int32(1)
            )
            if (
                Atomic[Int32].load[ordering=Ordering.SEQUENTIAL](epoch) == seen
                and Atomic[Int32].load[ordering=Ordering.ACQUIRE](remaining) > 0
            ):
                _mailbox_wait(epoch, seen, state[].poll_ns)
            _ = Atomic[Int32].fetch_add[ordering=Ordering.SEQUENTIAL](
                Pointer(to=state[].waiters), Int32(-1)
            )
            continue
        # Follow one child down on this worker and publish its siblings, so a
        # chain of nodes never passes through the stack or wakes anyone.
        while node >= 0:
            var begin = state[].dag_post_begin[unsafe_offset=node]
            if begin >= 0:
                # A leaf subtree: parents come before children in reverse postorder.
                for k in range(state[].dag_post_end[unsafe_offset=node] - 1, begin - 1, -1):
                    _backward_panel[T](
                        state[].factor,
                        state[].col_start,
                        state[].panels,
                        state[].row_ptr,
                        state[].rows,
                        state[].y,
                        scratch,
                        state[].post[unsafe_offset=k],
                    )
            else:
                _backward_panel[T](
                    state[].factor,
                    state[].col_start,
                    state[].panels,
                    state[].row_ptr,
                    state[].rows,
                    state[].y,
                    scratch,
                    state[].dag_panel[unsafe_offset=node],
                )
            var first = state[].child_ptr[unsafe_offset=node]
            var last = state[].child_ptr[unsafe_offset=node + 1]
            node = -1
            if first < last:
                node = Int(state[].children[unsafe_offset=first])
            if first + 1 < last:
                _spin_lock(lock)
                for c in range(first + 1, last):
                    state[].stack[unsafe_offset=state[].stack_size] = state[].children[
                        unsafe_offset=c
                    ]
                    state[].stack_size += 1
                _spin_unlock(lock)
            var left = Atomic[Int32].fetch_add[ordering=Ordering.ACQUIRE_RELEASE](
                remaining, Int32(-1)
            )
            if first + 1 < last or left == 1:
                _ = Atomic[Int32].fetch_add[ordering=Ordering.SEQUENTIAL](epoch, Int32(1))
                if (
                    Atomic[Int32].load[ordering=Ordering.SEQUENTIAL](Pointer(to=state[].waiters))
                    > 0
                ):
                    _mailbox_wake_all(epoch)


def _solve_worker(context: Pointer[UInt8, MutUntrackedOrigin], lane: Int):
    _solve_worker_typed[DType.float64](context, lane)


def _solve_worker_f32(context: Pointer[UInt8, MutUntrackedOrigin], lane: Int):
    _solve_worker_typed[DType.float32](context, lane)


@always_inline
def _forward_row_bound(
    rows: Pointer[Int32, MutUntrackedOrigin], first: Int, end: Int, row: Int
) -> Int:
    var lo = first
    var hi = end
    var target = Int32(row)
    while lo < hi:
        var mid = (lo + hi) // 2
        if rows[unsafe_offset=mid] < target:
            lo = mid + 1
        else:
            hi = mid
    return lo


def _forward_panel[
    T: DType = DType.float64
](
    factor: Pointer[Scalar[T], MutUntrackedOrigin],
    col_start: Pointer[Int, _],
    panels: Pointer[Int, _],
    row_ptr: Pointer[Int, _],
    rows: Pointer[Int32, MutUntrackedOrigin],
    y: Pointer[Scalar[T], MutUntrackedOrigin],
    scratch: Pointer[Scalar[T], MutUntrackedOrigin],
    s: Int,
    local: Int,
):
    # The serial forward step of one panel, applied to its own entries and
    # to its first `local` external rows only. The rest belong to panels of
    # other DAG nodes, which pull them with _forward_pull. The kernel is
    # chosen from the full row count, as the serial pass chooses it, so
    # every entry sees the same operations.
    var start = panels[unsafe_offset=s]
    var end = panels[unsafe_offset=s + 1]
    var start_row = row_ptr[unsafe_offset=s]
    var count = row_ptr[unsafe_offset=s + 1] - start_row
    for j in range(start, end):
        var pivot_rhs = y[unsafe_offset=j]
        var base = col_start[unsafe_offset=j] - j
        for i in range(j + 1, end):
            y[unsafe_offset=i] -= factor[unsafe_offset=base + i] * pivot_rhs
    if local == 0:
        return
    _forward_update[T](
        factor,
        col_start,
        y,
        scratch,
        rows.unsafe_offset(start_row),
        start,
        end,
        end,
        count,
        rows.unsafe_offset(start_row),
        local,
    )


def _forward_update[
    T: DType = DType.float64
](
    factor: Pointer[Scalar[T], MutUntrackedOrigin],
    col_start: Pointer[Int, _],
    y: Pointer[Scalar[T], MutUntrackedOrigin],
    scratch: Pointer[Scalar[T], MutUntrackedOrigin],
    index: Pointer[Int32, MutUntrackedOrigin],
    start: Int,
    end: Int,
    offset: Int,
    count: Int,
    target: Pointer[Int32, MutUntrackedOrigin],
    length: Int,
):
    # Select the arithmetic from the full source front, as the serial solve
    # does, even when this destination owns only a subset of its external rows.
    var direct = (
        count >= 16
        and Int(index[unsafe_offset=count - 1]) - Int(index[unsafe_offset=0]) == count - 1
    )
    if direct or (count >= 24 and end - start >= 4):
        var contiguous = (
            Int(target[unsafe_offset=length - 1]) - Int(target[unsafe_offset=0]) == length - 1
        )
        var tail = y.unsafe_offset(Int(target[unsafe_offset=0])) if contiguous else scratch
        if not contiguous:
            for i in range(length):
                tail[unsafe_offset=i] = y[unsafe_offset=Int(target[unsafe_offset=i])]
        var j = start
        while j + 4 <= end:
            _update_columns[4, T](
                tail,
                factor.unsafe_offset(col_start[unsafe_offset=j] - j + offset),
                factor.unsafe_offset(col_start[unsafe_offset=j + 1] - (j + 1) + offset),
                factor.unsafe_offset(col_start[unsafe_offset=j + 2] - (j + 2) + offset),
                factor.unsafe_offset(col_start[unsafe_offset=j + 3] - (j + 3) + offset),
                length,
                -y[unsafe_offset=j],
                -y[unsafe_offset=j + 1],
                -y[unsafe_offset=j + 2],
                -y[unsafe_offset=j + 3],
            )
            j += 4
        while j < end:
            var external = factor.unsafe_offset(col_start[unsafe_offset=j] - j + offset)
            _update_columns[1, T](
                tail,
                external,
                external,
                external,
                external,
                length,
                -y[unsafe_offset=j],
                Scalar[T](0),
                Scalar[T](0),
                Scalar[T](0),
            )
            j += 1
        if not contiguous:
            for i in range(length):
                y[unsafe_offset=Int(target[unsafe_offset=i])] = tail[unsafe_offset=i]
    else:
        for j in range(start, end):
            var pivot_rhs = y[unsafe_offset=j]
            var external = factor.unsafe_offset(col_start[unsafe_offset=j] - j + offset)
            for i in range(length):
                y[unsafe_offset=Int(target[unsafe_offset=i])] -= (
                    external[unsafe_offset=i] * pivot_rhs
                )


def _forward_pull[
    T: DType = DType.float64
](
    factor: Pointer[Scalar[T], MutUntrackedOrigin],
    col_start: Pointer[Int, _],
    panels: Pointer[Int, _],
    row_ptr: Pointer[Int, _],
    rows: Pointer[Int32, MutUntrackedOrigin],
    updates: Pointer[PanelUpdate, MutUntrackedOrigin],
    first_update: Int,
    end_update: Int,
    y: Pointer[Scalar[T], MutUntrackedOrigin],
    scratch: Pointer[Scalar[T], MutUntrackedOrigin],
    lo: Int,
    hi: Int,
    whole: Bool,
):
    # Apply to rows [lo, hi) of one panel every update its descendants
    # deferred. The serial pass subtracts from each entry one product per
    # source column, in ascending column order, with one fused multiply-add
    # each (or one multiply and subtract for the sources it handles with the
    # scalar loop). This walks the sources in the same order with the same
    # kernel per source, so each entry sees the same chain. _schedule_panels
    # stores a target's sources in descending order.
    var i = end_update - 1
    while i >= first_update:
        var update = updates[unsafe_offset=i]
        i -= 1
        var k0 = update.first
        var k1 = update.split
        if not whole:
            k0 = _forward_row_bound(rows, k0, k1, lo)
            k1 = _forward_row_bound(rows, k0, k1, hi)
        var length = k1 - k0
        if length <= 0:
            continue
        var source = update.source
        var start = panels[unsafe_offset=source]
        var end = panels[unsafe_offset=source + 1]
        var start_row = row_ptr[unsafe_offset=source]
        var count = row_ptr[unsafe_offset=source + 1] - start_row
        _forward_update[T](
            factor,
            col_start,
            y,
            scratch,
            rows.unsafe_offset(start_row),
            start,
            end,
            end + k0 - start_row,
            count,
            rows.unsafe_offset(k0),
            length,
        )


struct _ForwardState[T: DType = DType.float64]:
    # Forward substitution over the factorization DAG, bottom up. A leaf
    # subtree runs the serial step on one worker, in ascending panel order,
    # for the rows inside the subtree. A panel above the leaf subtrees starts
    # after its children finished, pulls what its descendants owe its rows
    # and then eliminates its own columns. A node writes only its own
    # entries of y and reads only those of finished descendants.
    var factor: Pointer[Scalar[Self.T], MutUntrackedOrigin]
    var col_start: Pointer[Int, MutUntrackedOrigin]
    var panels: Pointer[Int, MutUntrackedOrigin]
    var row_ptr: Pointer[Int, MutUntrackedOrigin]
    var rows: Pointer[Int32, MutUntrackedOrigin]
    var updates_ptr: Pointer[Int, MutUntrackedOrigin]
    var updates: Pointer[PanelUpdate, MutUntrackedOrigin]
    var y: Pointer[Scalar[Self.T], MutUntrackedOrigin]
    var scratch: Pointer[Scalar[Self.T], MutUntrackedOrigin]
    var scratch_stride: Int
    var post: Pointer[Int, MutUntrackedOrigin]
    var local: Pointer[Int32, MutUntrackedOrigin]
    var dag_panel: Pointer[Int, MutUntrackedOrigin]
    var dag_post_begin: Pointer[Int, MutUntrackedOrigin]
    var dag_post_end: Pointer[Int, MutUntrackedOrigin]
    var dag_parent: Pointer[Int, MutUntrackedOrigin]
    var chunk_ptr: Pointer[Int, MutUntrackedOrigin]
    var chunk_node: Pointer[Int32, MutUntrackedOrigin]
    var chunk_cut: Pointer[Int32, MutUntrackedOrigin]
    var deps: Pointer[Int32, MutUntrackedOrigin]
    var stack: Pointer[Int32, MutUntrackedOrigin]
    var num_dag: Int
    var stack_size: Int
    var lock: Int32
    var remaining: Int32
    var epoch: Int32
    var waiters: Int32
    var poll_ns: Int
    var pad: Array[Int, 8]

    def __init__(
        out self,
        factor: Pointer[Scalar[Self.T], MutUntrackedOrigin],
        col_start: Pointer[Int, MutUntrackedOrigin],
        panels: Pointer[Int, MutUntrackedOrigin],
        row_ptr: Pointer[Int, MutUntrackedOrigin],
        rows: Pointer[Int32, MutUntrackedOrigin],
        updates_ptr: Pointer[Int, MutUntrackedOrigin],
        updates: Pointer[PanelUpdate, MutUntrackedOrigin],
        y: Pointer[Scalar[Self.T], MutUntrackedOrigin],
        scratch: Pointer[Scalar[Self.T], MutUntrackedOrigin],
        scratch_stride: Int,
        post: Pointer[Int, MutUntrackedOrigin],
        local: Pointer[Int32, MutUntrackedOrigin],
        dag_panel: Pointer[Int, MutUntrackedOrigin],
        dag_post_begin: Pointer[Int, MutUntrackedOrigin],
        dag_post_end: Pointer[Int, MutUntrackedOrigin],
        dag_parent: Pointer[Int, MutUntrackedOrigin],
        chunk_ptr: Pointer[Int, MutUntrackedOrigin],
        chunk_node: Pointer[Int32, MutUntrackedOrigin],
        chunk_cut: Pointer[Int32, MutUntrackedOrigin],
        deps: Pointer[Int32, MutUntrackedOrigin],
        stack: Pointer[Int32, MutUntrackedOrigin],
        num_dag: Int,
        poll_ns: Int,
    ):
        self.factor = factor
        self.col_start = col_start
        self.panels = panels
        self.row_ptr = row_ptr
        self.rows = rows
        self.updates_ptr = updates_ptr
        self.updates = updates
        self.y = y
        self.scratch = scratch
        self.scratch_stride = scratch_stride
        self.post = post
        self.local = local
        self.dag_panel = dag_panel
        self.dag_post_begin = dag_post_begin
        self.dag_post_end = dag_post_end
        self.dag_parent = dag_parent
        self.chunk_ptr = chunk_ptr
        self.chunk_node = chunk_node
        self.chunk_cut = chunk_cut
        self.deps = deps
        self.stack = stack
        self.num_dag = num_dag
        self.stack_size = 0
        self.lock = 0
        self.remaining = Int32(num_dag)
        self.epoch = 0
        self.waiters = 0
        self.poll_ns = poll_ns
        self.pad = Array[Int, 8](fill=0)


def _forward_worker_typed[T: DType](context: Pointer[UInt8, MutUntrackedOrigin], lane: Int):
    var state = context.unsafe_bitcast[_ForwardState[T]]()
    var scratch = state[].scratch.unsafe_offset(lane * state[].scratch_stride)
    var remaining = Pointer(to=state[].remaining)
    var epoch = Pointer(to=state[].epoch)
    var lock = Pointer(to=state[].lock)
    var num_dag = state[].num_dag
    while True:
        if Atomic[Int32].load[ordering=Ordering.ACQUIRE](remaining) <= 0:
            return
        var seen = Atomic[Int32].load[ordering=Ordering.ACQUIRE](epoch)
        var task = -1
        _spin_lock(lock)
        if state[].stack_size > 0:
            state[].stack_size -= 1
            task = Int(state[].stack[unsafe_offset=state[].stack_size])
        _spin_unlock(lock)
        if task < 0:
            # Brief spin for a published chunk before parking on the futex.
            var woke = False
            for _ in range(LDLT_PARK_SPINS):
                if (
                    Atomic[Int32].load[ordering=Ordering.ACQUIRE](epoch) != seen
                    or Atomic[Int32].load[ordering=Ordering.ACQUIRE](remaining) <= 0
                ):
                    woke = True
                    break
            if woke:
                continue
            _ = Atomic[Int32].fetch_add[ordering=Ordering.SEQUENTIAL](
                Pointer(to=state[].waiters), Int32(1)
            )
            if (
                Atomic[Int32].load[ordering=Ordering.SEQUENTIAL](epoch) == seen
                and Atomic[Int32].load[ordering=Ordering.ACQUIRE](remaining) > 0
            ):
                _mailbox_wait(epoch, seen, state[].poll_ns)
            _ = Atomic[Int32].fetch_add[ordering=Ordering.SEQUENTIAL](
                Pointer(to=state[].waiters), Int32(-1)
            )
            continue
        # Stack entries below num_dag are nodes. The rest are row chunks of
        # a node whose children all finished.
        var node = task
        var chunk = -1
        if task >= num_dag:
            chunk = task - num_dag
            node = Int(state[].chunk_node[unsafe_offset=chunk])
        # Follow the parent up on this worker when this node was its last
        # unfinished child, so a chain never passes through the stack.
        while node >= 0:
            var panel = state[].dag_panel[unsafe_offset=node]
            var begin = state[].dag_post_begin[unsafe_offset=node]
            if chunk >= 0:
                _forward_pull[T](
                    state[].factor,
                    state[].col_start,
                    state[].panels,
                    state[].row_ptr,
                    state[].rows,
                    state[].updates,
                    state[].updates_ptr[unsafe_offset=panel],
                    state[].updates_ptr[unsafe_offset=panel + 1],
                    state[].y,
                    scratch,
                    Int(state[].chunk_cut[unsafe_offset=2 * chunk]),
                    Int(state[].chunk_cut[unsafe_offset=2 * chunk + 1]),
                    False,
                )
                chunk = -1
                var pending = Atomic[Int32].fetch_add[ordering=Ordering.ACQUIRE_RELEASE](
                    state[].deps.unsafe_offset(node), Int32(-1)
                )
                if pending != 1:
                    # Another worker still pulls rows of this panel. The last
                    # one to finish eliminates its columns.
                    break
                _forward_panel[T](
                    state[].factor,
                    state[].col_start,
                    state[].panels,
                    state[].row_ptr,
                    state[].rows,
                    state[].y,
                    scratch,
                    panel,
                    0,
                )
            elif begin >= 0:
                for k in range(begin, state[].dag_post_end[unsafe_offset=node]):
                    var s = state[].post[unsafe_offset=k]
                    _forward_panel[T](
                        state[].factor,
                        state[].col_start,
                        state[].panels,
                        state[].row_ptr,
                        state[].rows,
                        state[].y,
                        scratch,
                        s,
                        Int(state[].local[unsafe_offset=s]),
                    )
            else:
                var first_chunk = state[].chunk_ptr[unsafe_offset=node]
                var end_chunk = state[].chunk_ptr[unsafe_offset=node + 1]
                if end_chunk - first_chunk > 1:
                    # Publish all chunks but the first and take that one here.
                    Atomic[Int32].store[ordering=Ordering.RELEASE](
                        state[].deps.unsafe_offset(node), Int32(end_chunk - first_chunk)
                    )
                    _spin_lock(lock)
                    for c in range(first_chunk + 1, end_chunk):
                        state[].stack[unsafe_offset=state[].stack_size] = Int32(num_dag + c)
                        state[].stack_size += 1
                    _spin_unlock(lock)
                    _ = Atomic[Int32].fetch_add[ordering=Ordering.SEQUENTIAL](epoch, Int32(1))
                    if (
                        Atomic[Int32].load[ordering=Ordering.SEQUENTIAL](
                            Pointer(to=state[].waiters)
                        )
                        > 0
                    ):
                        _mailbox_wake_all(epoch)
                    chunk = first_chunk
                    continue
                _forward_pull[T](
                    state[].factor,
                    state[].col_start,
                    state[].panels,
                    state[].row_ptr,
                    state[].rows,
                    state[].updates,
                    state[].updates_ptr[unsafe_offset=panel],
                    state[].updates_ptr[unsafe_offset=panel + 1],
                    state[].y,
                    scratch,
                    0,
                    0,
                    True,
                )
                _forward_panel[T](
                    state[].factor,
                    state[].col_start,
                    state[].panels,
                    state[].row_ptr,
                    state[].rows,
                    state[].y,
                    scratch,
                    panel,
                    0,
                )
            var parent = state[].dag_parent[unsafe_offset=node]
            node = -1
            if parent >= 0:
                var prev = Atomic[Int32].fetch_add[ordering=Ordering.ACQUIRE_RELEASE](
                    state[].deps.unsafe_offset(parent), Int32(-1)
                )
                if prev == 1:
                    node = parent
            var left = Atomic[Int32].fetch_add[ordering=Ordering.ACQUIRE_RELEASE](
                remaining, Int32(-1)
            )
            if left == 1:
                _ = Atomic[Int32].fetch_add[ordering=Ordering.SEQUENTIAL](epoch, Int32(1))
                if (
                    Atomic[Int32].load[ordering=Ordering.SEQUENTIAL](Pointer(to=state[].waiters))
                    > 0
                ):
                    _mailbox_wake_all(epoch)


def _forward_worker(context: Pointer[UInt8, MutUntrackedOrigin], lane: Int):
    _forward_worker_typed[DType.float64](context, lane)


def _forward_worker_f32(context: Pointer[UInt8, MutUntrackedOrigin], lane: Int):
    _forward_worker_typed[DType.float32](context, lane)


def _backward_panel_q16(
    factor: Pointer[Int16, MutUntrackedOrigin],
    inv_diag: Pointer[Float32, MutUntrackedOrigin],
    col_scale: Pointer[Float32, MutUntrackedOrigin],
    col_start: Pointer[Int, _],
    panels: Pointer[Int, _],
    row_ptr: Pointer[Int, _],
    rows: Pointer[Int32, MutUntrackedOrigin],
    y: Pointer[Float32, MutUntrackedOrigin],
    scratch: Pointer[Float32, MutUntrackedOrigin],
    s: Int,
):
    var start = panels[unsafe_offset=s]
    var end = panels[unsafe_offset=s + 1]
    var start_row = row_ptr[unsafe_offset=s]
    var count = row_ptr[unsafe_offset=s + 1] - start_row
    var index = rows.unsafe_offset(start_row)
    var direct = (
        count >= 16
        and Int(index[unsafe_offset=count - 1]) - Int(index[unsafe_offset=0]) == count - 1
    )
    var buffered = not direct and count >= 24 and end - start >= 4
    if direct or buffered:
        var tail = y.unsafe_offset(Int(index[unsafe_offset=0])) if direct else scratch
        if buffered:
            for i in range(count):
                tail[unsafe_offset=i] = y[unsafe_offset=Int(index[unsafe_offset=i])]
        var j = end - 1
        while j - 3 >= start:
            var dots = _dot_tail4_q16(
                factor.unsafe_offset(col_start[unsafe_offset=j] - j + end),
                factor.unsafe_offset(col_start[unsafe_offset=j - 1] - (j - 1) + end),
                factor.unsafe_offset(col_start[unsafe_offset=j - 2] - (j - 2) + end),
                factor.unsafe_offset(col_start[unsafe_offset=j - 3] - (j - 3) + end),
                tail,
                count,
            )
            var diag_below = end - (j + 1)
            var diag_dots = SIMD[DType.float32, 4](0.0)
            if diag_below > 0:
                diag_dots = _dot_tail4_q16(
                    factor.unsafe_offset(col_start[unsafe_offset=j] + 1),
                    factor.unsafe_offset(col_start[unsafe_offset=j - 1] + 2),
                    factor.unsafe_offset(col_start[unsafe_offset=j - 2] + 3),
                    factor.unsafe_offset(col_start[unsafe_offset=j - 3] + 4),
                    y.unsafe_offset(j + 1),
                    diag_below,
                )

            comptime for step in range(4):
                var col = j - step
                var pivot_rhs = y[unsafe_offset=col] * inv_diag[unsafe_offset=col]
                var base = col_start[unsafe_offset=col] - col
                var diag_dot = diag_dots[step]
                for i in range(col + 1, j + 1):
                    diag_dot += Float32(factor[unsafe_offset=base + i]) * y[unsafe_offset=i]
                y[unsafe_offset=col] = pivot_rhs - col_scale[unsafe_offset=col] * (
                    diag_dot + dots[step]
                )
            j -= 4
        while j >= start:
            var pivot_rhs = y[unsafe_offset=j] * inv_diag[unsafe_offset=j]
            var base = col_start[unsafe_offset=j] - j
            var diag_dot = _dot_tail_q16(
                factor.unsafe_offset(base + j + 1), y.unsafe_offset(j + 1), end - (j + 1)
            )
            var external = factor.unsafe_offset(base).unsafe_offset(end)
            y[unsafe_offset=j] = pivot_rhs - col_scale[unsafe_offset=j] * (
                diag_dot + _dot_tail_q16(external, tail, count)
            )
            j -= 1
    else:
        var j = end - 1
        while j - 3 >= start and end - start >= 8:
            var diag_below = end - (j + 1)
            var diag_dots = SIMD[DType.float32, 4](0.0)
            if diag_below > 0:
                diag_dots = _dot_tail4_q16(
                    factor.unsafe_offset(col_start[unsafe_offset=j] + 1),
                    factor.unsafe_offset(col_start[unsafe_offset=j - 1] + 2),
                    factor.unsafe_offset(col_start[unsafe_offset=j - 2] + 3),
                    factor.unsafe_offset(col_start[unsafe_offset=j - 3] + 4),
                    y.unsafe_offset(j + 1),
                    diag_below,
                )

            comptime for step in range(4):
                var col = j - step
                var pivot_rhs = y[unsafe_offset=col] * inv_diag[unsafe_offset=col]
                var base = col_start[unsafe_offset=col] - col
                var acc = diag_dots[step]
                for i in range(col + 1, j + 1):
                    acc += Float32(factor[unsafe_offset=base + i]) * y[unsafe_offset=i]
                var external = factor.unsafe_offset(base).unsafe_offset(end)
                for i in range(count):
                    acc += (
                        Float32(external[unsafe_offset=i])
                        * y[unsafe_offset=Int(index[unsafe_offset=i])]
                    )
                y[unsafe_offset=col] = pivot_rhs - col_scale[unsafe_offset=col] * acc
            j -= 4
        while j >= start:
            var pivot_rhs = y[unsafe_offset=j] * inv_diag[unsafe_offset=j]
            var base = col_start[unsafe_offset=j] - j
            var acc = _dot_tail_q16(
                factor.unsafe_offset(base + j + 1), y.unsafe_offset(j + 1), end - (j + 1)
            )
            var external = factor.unsafe_offset(base).unsafe_offset(end)
            for i in range(count):
                acc += (
                    Float32(external[unsafe_offset=i])
                    * y[unsafe_offset=Int(index[unsafe_offset=i])]
                )
            y[unsafe_offset=j] = pivot_rhs - col_scale[unsafe_offset=j] * acc
            j -= 1


struct _SolveStateQ16:
    var factor: Pointer[Int16, MutUntrackedOrigin]
    var inv_diag: Pointer[Float32, MutUntrackedOrigin]
    var col_scale: Pointer[Float32, MutUntrackedOrigin]
    var col_start: Pointer[Int, MutUntrackedOrigin]
    var panels: Pointer[Int, MutUntrackedOrigin]
    var row_ptr: Pointer[Int, MutUntrackedOrigin]
    var rows: Pointer[Int32, MutUntrackedOrigin]
    var y: Pointer[Float32, MutUntrackedOrigin]
    var scratch: Pointer[Float32, MutUntrackedOrigin]
    var scratch_stride: Int
    var post: Pointer[Int, MutUntrackedOrigin]
    var dag_panel: Pointer[Int, MutUntrackedOrigin]
    var dag_post_begin: Pointer[Int, MutUntrackedOrigin]
    var dag_post_end: Pointer[Int, MutUntrackedOrigin]
    var child_ptr: Pointer[Int, MutUntrackedOrigin]
    var children: Pointer[Int32, MutUntrackedOrigin]
    var stack: Pointer[Int32, MutUntrackedOrigin]
    var stack_size: Int
    var lock: Int32
    var remaining: Int32
    var epoch: Int32
    var waiters: Int32
    var poll_ns: Int
    var pad: Array[Int, 8]

    def __init__(
        out self,
        factor: Pointer[Int16, MutUntrackedOrigin],
        inv_diag: Pointer[Float32, MutUntrackedOrigin],
        col_scale: Pointer[Float32, MutUntrackedOrigin],
        col_start: Pointer[Int, MutUntrackedOrigin],
        panels: Pointer[Int, MutUntrackedOrigin],
        row_ptr: Pointer[Int, MutUntrackedOrigin],
        rows: Pointer[Int32, MutUntrackedOrigin],
        y: Pointer[Float32, MutUntrackedOrigin],
        scratch: Pointer[Float32, MutUntrackedOrigin],
        scratch_stride: Int,
        post: Pointer[Int, MutUntrackedOrigin],
        dag_panel: Pointer[Int, MutUntrackedOrigin],
        dag_post_begin: Pointer[Int, MutUntrackedOrigin],
        dag_post_end: Pointer[Int, MutUntrackedOrigin],
        child_ptr: Pointer[Int, MutUntrackedOrigin],
        children: Pointer[Int32, MutUntrackedOrigin],
        stack: Pointer[Int32, MutUntrackedOrigin],
        num_nodes: Int,
        poll_ns: Int,
    ):
        self.factor = factor
        self.inv_diag = inv_diag
        self.col_scale = col_scale
        self.col_start = col_start
        self.panels = panels
        self.row_ptr = row_ptr
        self.rows = rows
        self.y = y
        self.scratch = scratch
        self.scratch_stride = scratch_stride
        self.post = post
        self.dag_panel = dag_panel
        self.dag_post_begin = dag_post_begin
        self.dag_post_end = dag_post_end
        self.child_ptr = child_ptr
        self.children = children
        self.stack = stack
        self.stack_size = 0
        self.lock = 0
        self.remaining = Int32(num_nodes)
        self.epoch = 0
        self.waiters = 0
        self.poll_ns = poll_ns
        self.pad = Array[Int, 8](fill=0)


def _solve_worker_q16(context: Pointer[UInt8, MutUntrackedOrigin], lane: Int):
    var state = context.unsafe_bitcast[_SolveStateQ16]()
    var scratch = state[].scratch.unsafe_offset(lane * state[].scratch_stride)
    var remaining = Pointer(to=state[].remaining)
    var epoch = Pointer(to=state[].epoch)
    var lock = Pointer(to=state[].lock)
    while True:
        if Atomic[Int32].load[ordering=Ordering.ACQUIRE](remaining) <= 0:
            return
        var seen = Atomic[Int32].load[ordering=Ordering.ACQUIRE](epoch)
        var node = -1
        _spin_lock(lock)
        if state[].stack_size > 0:
            state[].stack_size -= 1
            node = Int(state[].stack[unsafe_offset=state[].stack_size])
        _spin_unlock(lock)
        if node < 0:
            var woke = False
            for _ in range(LDLT_PARK_SPINS):
                if (
                    Atomic[Int32].load[ordering=Ordering.ACQUIRE](epoch) != seen
                    or Atomic[Int32].load[ordering=Ordering.ACQUIRE](remaining) <= 0
                ):
                    woke = True
                    break
            if woke:
                continue
            _ = Atomic[Int32].fetch_add[ordering=Ordering.SEQUENTIAL](
                Pointer(to=state[].waiters), Int32(1)
            )
            if (
                Atomic[Int32].load[ordering=Ordering.SEQUENTIAL](epoch) == seen
                and Atomic[Int32].load[ordering=Ordering.ACQUIRE](remaining) > 0
            ):
                _mailbox_wait(epoch, seen, state[].poll_ns)
            _ = Atomic[Int32].fetch_add[ordering=Ordering.SEQUENTIAL](
                Pointer(to=state[].waiters), Int32(-1)
            )
            continue
        while node >= 0:
            var begin = state[].dag_post_begin[unsafe_offset=node]
            if begin >= 0:
                for k in range(state[].dag_post_end[unsafe_offset=node] - 1, begin - 1, -1):
                    _backward_panel_q16(
                        state[].factor,
                        state[].inv_diag,
                        state[].col_scale,
                        state[].col_start,
                        state[].panels,
                        state[].row_ptr,
                        state[].rows,
                        state[].y,
                        scratch,
                        state[].post[unsafe_offset=k],
                    )
            else:
                _backward_panel_q16(
                    state[].factor,
                    state[].inv_diag,
                    state[].col_scale,
                    state[].col_start,
                    state[].panels,
                    state[].row_ptr,
                    state[].rows,
                    state[].y,
                    scratch,
                    state[].dag_panel[unsafe_offset=node],
                )
            var first = state[].child_ptr[unsafe_offset=node]
            var last = state[].child_ptr[unsafe_offset=node + 1]
            node = -1
            if first < last:
                node = Int(state[].children[unsafe_offset=first])
            if first + 1 < last:
                _spin_lock(lock)
                for c in range(first + 1, last):
                    state[].stack[unsafe_offset=state[].stack_size] = state[].children[
                        unsafe_offset=c
                    ]
                    state[].stack_size += 1
                _spin_unlock(lock)
            var left = Atomic[Int32].fetch_add[ordering=Ordering.ACQUIRE_RELEASE](
                remaining, Int32(-1)
            )
            if first + 1 < last or left == 1:
                _ = Atomic[Int32].fetch_add[ordering=Ordering.SEQUENTIAL](epoch, Int32(1))
                if (
                    Atomic[Int32].load[ordering=Ordering.SEQUENTIAL](Pointer(to=state[].waiters))
                    > 0
                ):
                    _mailbox_wake_all(epoch)


def _forward_update_q16(
    factor: Pointer[Int16, MutUntrackedOrigin],
    col_scale: Pointer[Float32, MutUntrackedOrigin],
    col_start: Pointer[Int, _],
    y: Pointer[Float32, MutUntrackedOrigin],
    scratch: Pointer[Float32, MutUntrackedOrigin],
    index: Pointer[Int32, MutUntrackedOrigin],
    start: Int,
    end: Int,
    offset: Int,
    count: Int,
    target: Pointer[Int32, MutUntrackedOrigin],
    length: Int,
):
    var contiguous = (
        length > 0
        and Int(target[unsafe_offset=length - 1]) - Int(target[unsafe_offset=0]) == length - 1
    )
    var direct = (
        count >= 16
        and Int(index[unsafe_offset=count - 1]) - Int(index[unsafe_offset=0]) == count - 1
    )
    if (contiguous and length >= 4) or direct or (count >= 24 and end - start >= 4):
        var tail = y.unsafe_offset(Int(target[unsafe_offset=0])) if contiguous else scratch
        if not contiguous:
            for i in range(length):
                tail[unsafe_offset=i] = y[unsafe_offset=Int(target[unsafe_offset=i])]
        var j = start
        while j + 4 <= end:
            _update_columns_q16[4](
                tail,
                factor.unsafe_offset(col_start[unsafe_offset=j] - j + offset),
                factor.unsafe_offset(col_start[unsafe_offset=j + 1] - (j + 1) + offset),
                factor.unsafe_offset(col_start[unsafe_offset=j + 2] - (j + 2) + offset),
                factor.unsafe_offset(col_start[unsafe_offset=j + 3] - (j + 3) + offset),
                length,
                -y[unsafe_offset=j] * col_scale[unsafe_offset=j],
                -y[unsafe_offset=j + 1] * col_scale[unsafe_offset=j + 1],
                -y[unsafe_offset=j + 2] * col_scale[unsafe_offset=j + 2],
                -y[unsafe_offset=j + 3] * col_scale[unsafe_offset=j + 3],
            )
            j += 4
        while j < end:
            var external = factor.unsafe_offset(col_start[unsafe_offset=j] - j + offset)
            _update_columns_q16[1](
                tail,
                external,
                external,
                external,
                external,
                length,
                -y[unsafe_offset=j] * col_scale[unsafe_offset=j],
                Float32(0.0),
                Float32(0.0),
                Float32(0.0),
            )
            j += 1
        if not contiguous:
            for i in range(length):
                y[unsafe_offset=Int(target[unsafe_offset=i])] = tail[unsafe_offset=i]
    else:
        for j in range(start, end):
            var neg_pivot = -y[unsafe_offset=j] * col_scale[unsafe_offset=j]
            var external = factor.unsafe_offset(col_start[unsafe_offset=j] - j + offset)
            for i in range(length):
                var idx = Int(target[unsafe_offset=i])
                y[unsafe_offset=idx] = fma(
                    Float32(external[unsafe_offset=i]), neg_pivot, y[unsafe_offset=idx]
                )


def _forward_panel_q16(
    factor: Pointer[Int16, MutUntrackedOrigin],
    col_scale: Pointer[Float32, MutUntrackedOrigin],
    col_start: Pointer[Int, _],
    panels: Pointer[Int, _],
    row_ptr: Pointer[Int, _],
    rows: Pointer[Int32, MutUntrackedOrigin],
    y: Pointer[Float32, MutUntrackedOrigin],
    scratch: Pointer[Float32, MutUntrackedOrigin],
    s: Int,
    local: Int,
):
    var start = panels[unsafe_offset=s]
    var end = panels[unsafe_offset=s + 1]
    var start_row = row_ptr[unsafe_offset=s]
    var count = row_ptr[unsafe_offset=s + 1] - start_row
    var j = start
    while j + 4 <= end:
        var b0 = col_start[unsafe_offset=j] - j
        var p0 = y[unsafe_offset=j] * col_scale[unsafe_offset=j]
        y[unsafe_offset=j + 1] -= Float32(factor[unsafe_offset=b0 + j + 1]) * p0
        y[unsafe_offset=j + 2] -= Float32(factor[unsafe_offset=b0 + j + 2]) * p0
        y[unsafe_offset=j + 3] -= Float32(factor[unsafe_offset=b0 + j + 3]) * p0

        var b1 = col_start[unsafe_offset=j + 1] - (j + 1)
        var p1 = y[unsafe_offset=j + 1] * col_scale[unsafe_offset=j + 1]
        y[unsafe_offset=j + 2] -= Float32(factor[unsafe_offset=b1 + j + 2]) * p1
        y[unsafe_offset=j + 3] -= Float32(factor[unsafe_offset=b1 + j + 3]) * p1

        var b2 = col_start[unsafe_offset=j + 2] - (j + 2)
        var p2 = y[unsafe_offset=j + 2] * col_scale[unsafe_offset=j + 2]
        y[unsafe_offset=j + 3] -= Float32(factor[unsafe_offset=b2 + j + 3]) * p2

        var b3 = col_start[unsafe_offset=j + 3] - (j + 3)
        var p3 = y[unsafe_offset=j + 3] * col_scale[unsafe_offset=j + 3]

        var rem = end - (j + 4)
        if rem > 0:
            _update_columns_q16[4](
                y.unsafe_offset(j + 4),
                factor.unsafe_offset(b0 + j + 4),
                factor.unsafe_offset(b1 + j + 4),
                factor.unsafe_offset(b2 + j + 4),
                factor.unsafe_offset(b3 + j + 4),
                rem,
                -p0,
                -p1,
                -p2,
                -p3,
            )
        j += 4
    while j < end:
        var pivot_rhs = y[unsafe_offset=j] * col_scale[unsafe_offset=j]
        var base = col_start[unsafe_offset=j] - j
        for i in range(j + 1, end):
            y[unsafe_offset=i] -= Float32(factor[unsafe_offset=base + i]) * pivot_rhs
        j += 1
    if local == 0:
        return
    _forward_update_q16(
        factor,
        col_scale,
        col_start,
        y,
        scratch,
        rows.unsafe_offset(start_row),
        start,
        end,
        end,
        count,
        rows.unsafe_offset(start_row),
        local,
    )


def _forward_pull_q16(
    factor: Pointer[Int16, MutUntrackedOrigin],
    col_scale: Pointer[Float32, MutUntrackedOrigin],
    col_start: Pointer[Int, _],
    panels: Pointer[Int, _],
    row_ptr: Pointer[Int, _],
    rows: Pointer[Int32, MutUntrackedOrigin],
    updates: Pointer[PanelUpdate, MutUntrackedOrigin],
    first_update: Int,
    end_update: Int,
    y: Pointer[Float32, MutUntrackedOrigin],
    scratch: Pointer[Float32, MutUntrackedOrigin],
    lo: Int,
    hi: Int,
    whole: Bool,
):
    var i = end_update - 1
    while i >= first_update:
        var update = updates[unsafe_offset=i]
        i -= 1
        var k0 = update.first
        var k1 = update.split
        if not whole:
            k0 = _forward_row_bound(rows, k0, k1, lo)
            k1 = _forward_row_bound(rows, k0, k1, hi)
        var length = k1 - k0
        if length <= 0:
            continue
        var source = update.source
        var start = panels[unsafe_offset=source]
        var end = panels[unsafe_offset=source + 1]
        var start_row = row_ptr[unsafe_offset=source]
        var count = row_ptr[unsafe_offset=source + 1] - start_row
        _forward_update_q16(
            factor,
            col_scale,
            col_start,
            y,
            scratch,
            rows.unsafe_offset(start_row),
            start,
            end,
            end + k0 - start_row,
            count,
            rows.unsafe_offset(k0),
            length,
        )


struct _ForwardStateQ16:
    var factor: Pointer[Int16, MutUntrackedOrigin]
    var col_scale: Pointer[Float32, MutUntrackedOrigin]
    var col_start: Pointer[Int, MutUntrackedOrigin]
    var panels: Pointer[Int, MutUntrackedOrigin]
    var row_ptr: Pointer[Int, MutUntrackedOrigin]
    var rows: Pointer[Int32, MutUntrackedOrigin]
    var updates_ptr: Pointer[Int, MutUntrackedOrigin]
    var updates: Pointer[PanelUpdate, MutUntrackedOrigin]
    var y: Pointer[Float32, MutUntrackedOrigin]
    var scratch: Pointer[Float32, MutUntrackedOrigin]
    var scratch_stride: Int
    var post: Pointer[Int, MutUntrackedOrigin]
    var local: Pointer[Int32, MutUntrackedOrigin]
    var dag_panel: Pointer[Int, MutUntrackedOrigin]
    var dag_post_begin: Pointer[Int, MutUntrackedOrigin]
    var dag_post_end: Pointer[Int, MutUntrackedOrigin]
    var dag_parent: Pointer[Int, MutUntrackedOrigin]
    var chunk_ptr: Pointer[Int, MutUntrackedOrigin]
    var chunk_node: Pointer[Int32, MutUntrackedOrigin]
    var chunk_cut: Pointer[Int32, MutUntrackedOrigin]
    var deps: Pointer[Int32, MutUntrackedOrigin]
    var stack: Pointer[Int32, MutUntrackedOrigin]
    var num_dag: Int
    var stack_size: Int
    var lock: Int32
    var remaining: Int32
    var epoch: Int32
    var waiters: Int32
    var poll_ns: Int
    var pad: Array[Int, 8]

    def __init__(
        out self,
        factor: Pointer[Int16, MutUntrackedOrigin],
        col_scale: Pointer[Float32, MutUntrackedOrigin],
        col_start: Pointer[Int, MutUntrackedOrigin],
        panels: Pointer[Int, MutUntrackedOrigin],
        row_ptr: Pointer[Int, MutUntrackedOrigin],
        rows: Pointer[Int32, MutUntrackedOrigin],
        updates_ptr: Pointer[Int, MutUntrackedOrigin],
        updates: Pointer[PanelUpdate, MutUntrackedOrigin],
        y: Pointer[Float32, MutUntrackedOrigin],
        scratch: Pointer[Float32, MutUntrackedOrigin],
        scratch_stride: Int,
        post: Pointer[Int, MutUntrackedOrigin],
        local: Pointer[Int32, MutUntrackedOrigin],
        dag_panel: Pointer[Int, MutUntrackedOrigin],
        dag_post_begin: Pointer[Int, MutUntrackedOrigin],
        dag_post_end: Pointer[Int, MutUntrackedOrigin],
        dag_parent: Pointer[Int, MutUntrackedOrigin],
        chunk_ptr: Pointer[Int, MutUntrackedOrigin],
        chunk_node: Pointer[Int32, MutUntrackedOrigin],
        chunk_cut: Pointer[Int32, MutUntrackedOrigin],
        deps: Pointer[Int32, MutUntrackedOrigin],
        stack: Pointer[Int32, MutUntrackedOrigin],
        num_dag: Int,
        poll_ns: Int,
    ):
        self.factor = factor
        self.col_scale = col_scale
        self.col_start = col_start
        self.panels = panels
        self.row_ptr = row_ptr
        self.rows = rows
        self.updates_ptr = updates_ptr
        self.updates = updates
        self.y = y
        self.scratch = scratch
        self.scratch_stride = scratch_stride
        self.post = post
        self.local = local
        self.dag_panel = dag_panel
        self.dag_post_begin = dag_post_begin
        self.dag_post_end = dag_post_end
        self.dag_parent = dag_parent
        self.chunk_ptr = chunk_ptr
        self.chunk_node = chunk_node
        self.chunk_cut = chunk_cut
        self.deps = deps
        self.stack = stack
        self.num_dag = num_dag
        self.stack_size = 0
        self.lock = 0
        self.remaining = Int32(num_dag)
        self.epoch = 0
        self.waiters = 0
        self.poll_ns = poll_ns
        self.pad = Array[Int, 8](fill=0)


def _forward_worker_q16(context: Pointer[UInt8, MutUntrackedOrigin], lane: Int):
    var state = context.unsafe_bitcast[_ForwardStateQ16]()
    var scratch = state[].scratch.unsafe_offset(lane * state[].scratch_stride)
    var remaining = Pointer(to=state[].remaining)
    var epoch = Pointer(to=state[].epoch)
    var lock = Pointer(to=state[].lock)
    var num_dag = state[].num_dag
    while True:
        if Atomic[Int32].load[ordering=Ordering.ACQUIRE](remaining) <= 0:
            return
        var seen = Atomic[Int32].load[ordering=Ordering.ACQUIRE](epoch)
        var task = -1
        _spin_lock(lock)
        if state[].stack_size > 0:
            state[].stack_size -= 1
            task = Int(state[].stack[unsafe_offset=state[].stack_size])
        _spin_unlock(lock)
        if task < 0:
            var woke = False
            for _ in range(LDLT_PARK_SPINS):
                if (
                    Atomic[Int32].load[ordering=Ordering.ACQUIRE](epoch) != seen
                    or Atomic[Int32].load[ordering=Ordering.ACQUIRE](remaining) <= 0
                ):
                    woke = True
                    break
            if woke:
                continue
            _ = Atomic[Int32].fetch_add[ordering=Ordering.SEQUENTIAL](
                Pointer(to=state[].waiters), Int32(1)
            )
            if (
                Atomic[Int32].load[ordering=Ordering.SEQUENTIAL](epoch) == seen
                and Atomic[Int32].load[ordering=Ordering.ACQUIRE](remaining) > 0
            ):
                _mailbox_wait(epoch, seen, state[].poll_ns)
            _ = Atomic[Int32].fetch_add[ordering=Ordering.SEQUENTIAL](
                Pointer(to=state[].waiters), Int32(-1)
            )
            continue
        var node = task
        var chunk = -1
        if task >= num_dag:
            chunk = task - num_dag
            node = Int(state[].chunk_node[unsafe_offset=chunk])
        while node >= 0:
            var panel = state[].dag_panel[unsafe_offset=node]
            var begin = state[].dag_post_begin[unsafe_offset=node]
            if chunk >= 0:
                _forward_pull_q16(
                    state[].factor,
                    state[].col_scale,
                    state[].col_start,
                    state[].panels,
                    state[].row_ptr,
                    state[].rows,
                    state[].updates,
                    state[].updates_ptr[unsafe_offset=panel],
                    state[].updates_ptr[unsafe_offset=panel + 1],
                    state[].y,
                    scratch,
                    Int(state[].chunk_cut[unsafe_offset=2 * chunk]),
                    Int(state[].chunk_cut[unsafe_offset=2 * chunk + 1]),
                    False,
                )
                chunk = -1
                var pending = Atomic[Int32].fetch_add[ordering=Ordering.ACQUIRE_RELEASE](
                    state[].deps.unsafe_offset(node), Int32(-1)
                )
                if pending != 1:
                    break
                _forward_panel_q16(
                    state[].factor,
                    state[].col_scale,
                    state[].col_start,
                    state[].panels,
                    state[].row_ptr,
                    state[].rows,
                    state[].y,
                    scratch,
                    panel,
                    0,
                )
            elif begin >= 0:
                for k in range(begin, state[].dag_post_end[unsafe_offset=node]):
                    var s = state[].post[unsafe_offset=k]
                    _forward_panel_q16(
                        state[].factor,
                        state[].col_scale,
                        state[].col_start,
                        state[].panels,
                        state[].row_ptr,
                        state[].rows,
                        state[].y,
                        scratch,
                        s,
                        Int(state[].local[unsafe_offset=s]),
                    )
            else:
                var first_chunk = state[].chunk_ptr[unsafe_offset=node]
                var end_chunk = state[].chunk_ptr[unsafe_offset=node + 1]
                if end_chunk - first_chunk > 1:
                    Atomic[Int32].store[ordering=Ordering.RELEASE](
                        state[].deps.unsafe_offset(node), Int32(end_chunk - first_chunk)
                    )
                    _spin_lock(lock)
                    for c in range(first_chunk + 1, end_chunk):
                        state[].stack[unsafe_offset=state[].stack_size] = Int32(num_dag + c)
                        state[].stack_size += 1
                    _spin_unlock(lock)
                    _ = Atomic[Int32].fetch_add[ordering=Ordering.SEQUENTIAL](epoch, Int32(1))
                    if (
                        Atomic[Int32].load[ordering=Ordering.SEQUENTIAL](
                            Pointer(to=state[].waiters)
                        )
                        > 0
                    ):
                        _mailbox_wake_all(epoch)
                    chunk = first_chunk
                    continue
                _forward_pull_q16(
                    state[].factor,
                    state[].col_scale,
                    state[].col_start,
                    state[].panels,
                    state[].row_ptr,
                    state[].rows,
                    state[].updates,
                    state[].updates_ptr[unsafe_offset=panel],
                    state[].updates_ptr[unsafe_offset=panel + 1],
                    state[].y,
                    scratch,
                    0,
                    0,
                    True,
                )
                _forward_panel_q16(
                    state[].factor,
                    state[].col_scale,
                    state[].col_start,
                    state[].panels,
                    state[].row_ptr,
                    state[].rows,
                    state[].y,
                    scratch,
                    panel,
                    0,
                )
            var parent = state[].dag_parent[unsafe_offset=node]
            node = -1
            if parent >= 0:
                var prev = Atomic[Int32].fetch_add[ordering=Ordering.ACQUIRE_RELEASE](
                    state[].deps.unsafe_offset(parent), Int32(-1)
                )
                if prev == 1:
                    node = parent
            var left = Atomic[Int32].fetch_add[ordering=Ordering.ACQUIRE_RELEASE](
                remaining, Int32(-1)
            )
            if left == 1:
                _ = Atomic[Int32].fetch_add[ordering=Ordering.SEQUENTIAL](epoch, Int32(1))
                if (
                    Atomic[Int32].load[ordering=Ordering.SEQUENTIAL](Pointer(to=state[].waiters))
                    > 0
                ):
                    _mailbox_wake_all(epoch)


@always_inline
def _gmres_dot(
    a: Pointer[Float64, ImmUntrackedOrigin],
    b: Pointer[Float64, ImmUntrackedOrigin],
    n: Int,
) -> Float64:
    comptime lanes = FLOAT64_REDUCTION_WIDTH
    var acc = SIMD[DType.float64, lanes](0.0)
    var i = 0
    while i + lanes <= n:
        acc = fma(
            a.unsafe_load[width=lanes, alignment=1](i),
            b.unsafe_load[width=lanes, alignment=1](i),
            acc,
        )
        i += lanes
    var total = acc.reduce_add()
    for k in range(i, n):
        total += a[unsafe_offset=k] * b[unsafe_offset=k]
    return total


@always_inline
def _gmres_axpy(
    y: Pointer[Float64, MutUntrackedOrigin],
    x: Pointer[Float64, ImmUntrackedOrigin],
    alpha: Float64,
    n: Int,
):
    comptime width = FLOAT64_SIMD_WIDTH
    var a_vec = SIMD[DType.float64, width](alpha)
    var i = 0
    while i + width <= n:
        var v = fma(
            a_vec,
            x.unsafe_load[width=width, alignment=1](i),
            y.unsafe_load[width=width, alignment=1](i),
        )
        y.unsafe_store[width=width, alignment=1](i, v)
        i += width
    for k in range(i, n):
        y[unsafe_offset=k] = fma(alpha, x[unsafe_offset=k], y[unsafe_offset=k])


@always_inline
def _gmres_mul_vec(
    out_ptr: Pointer[Float64, MutUntrackedOrigin],
    a: Pointer[Float64, ImmUntrackedOrigin],
    b: Pointer[Float64, ImmUntrackedOrigin],
    n: Int,
):
    comptime width = FLOAT64_SIMD_WIDTH
    var i = 0
    while i + width <= n:
        out_ptr.unsafe_store[width=width, alignment=1](
            i,
            a.unsafe_load[width=width, alignment=1](i) * b.unsafe_load[width=width, alignment=1](i),
        )
        i += width
    for k in range(i, n):
        out_ptr[unsafe_offset=k] = a[unsafe_offset=k] * b[unsafe_offset=k]


@always_inline
def _gmres_scale_copy(
    out_ptr: Pointer[Float64, MutUntrackedOrigin],
    src: Pointer[Float64, ImmUntrackedOrigin],
    alpha: Float64,
    n: Int,
):
    comptime width = FLOAT64_SIMD_WIDTH
    var a_vec = SIMD[DType.float64, width](alpha)
    var i = 0
    while i + width <= n:
        out_ptr.unsafe_store[width=width, alignment=1](
            i, src.unsafe_load[width=width, alignment=1](i) * a_vec
        )
        i += width
    for k in range(i, n):
        out_ptr[unsafe_offset=k] = src[unsafe_offset=k] * alpha


comptime GMRES_SYM_SPMV_CHUNKS = 8


struct SparseLDLT(GpuTrialTimer, Movable):
    var _order: List[Int]
    var _tuning: LDLTRuntimeTuning
    var _parent: List[Int]
    var _upper: _Graph
    var _upper_input: _Offsets
    var _input_ptr: List[Int]
    var _scale_row: List[Int32]
    var _inverse: List[Int]
    var _matrix_ptr: List[Int]
    var _matrix_input: _Offsets
    var _scatter: _Offsets
    var _pack: List[Float64]
    var _factor: List[Float64]
    var _col_start: List[Int]
    var _panel_of: List[Int]
    var _panel_start: List[Int]
    var _panel_row_ptr: List[Int]
    var _panel_rows: List[Int32]
    var _work: List[Float64]
    var _solve_tail: List[Float64]
    var _scale: List[Float64]
    var _cursor: List[Int]
    var _mark: List[Int]
    var _reach: List[Int]
    var _threads: Int
    var _active_threads: Int
    var _pool: _WorkerPool
    var _indices: List[Int32]
    var _updates_ptr: List[Int]
    var _updates: List[PanelUpdate]
    var _panel_work: List[Int]
    var _row_cuts: List[Int32]
    var _block_ptr: List[Int]
    var _block_cuts: List[Int32]
    var _row_block_tasks: Int
    var _panel_post: List[Int]
    var _dag_panel: List[Int]
    var _dag_post_begin: List[Int]
    var _dag_post_end: List[Int]
    var _dag_parent: List[Int]
    var _dag_deps_init: List[Int32]
    var _dag_deps: List[Int32]
    var _dag_lanes: List[Int]
    var _dag_priority: List[Int]
    var _dag_heap: List[Int32]
    var _dag_child_ptr: List[Int]
    var _dag_children: List[Int32]
    var _solve_stack: List[Int32]
    var _parallel_backward: Bool
    var _forward_post: List[Int]
    var _forward_local: List[Int32]
    var _forward_chunk_ptr: List[Int]
    var _forward_chunk_node: List[Int32]
    var _forward_chunk_cut: List[Int32]
    var _forward_deps: List[Int32]
    var _forward_stack: List[Int32]
    var _parallel_forward: Bool
    var _slot_local: List[Int32]
    var _active_panels: List[_ActivePanel]
    var _max_panel: Int
    var _max_front: Int
    var _tree_height: Int
    var _tree_leaves: Int
    var _tree_roots: Int
    var _flops: Int
    var _nnz: Int
    var _negative: Int
    var _mode: Int
    var _analyzed: Bool
    var _valid: Bool
    var _gpu: Optional[GpuLdlt]
    var _gpu_end: Int
    var _gpu_interior: Int
    var _gpu_roots: List[Int]
    var _factor_threads: Int
    var _factor_teams: List[Int]
    var _gpu_trials: List[Int]
    var _gpu_tree_path: String
    var gpu_requested: Bool
    var _time_numeric: Bool
    var _trace: LinearTrace
    var _work_block: List[Float64]
    var _solve_tail_block: List[Float64]
    # Equilibrated Float32 or per-column-scaled Int16 factor copy and scratch for GMRES-IR.
    var _factor32: List[Float32]
    var _factor_q16: List[Int16]
    var _inv_diag_q16: List[Float32]
    var _col_scale_q16: List[Float32]
    var _factor_is_q16: Bool
    var _work32: List[Float32]
    var _solve_tail32: List[Float32]
    var _equil_scale: List[Float64]
    var _equil_scale_perm: List[Float64]
    var _factor32_valid: Bool
    var _gmres_v: List[Float64]
    var _gmres_z: List[Float64]
    var _gmres_w: List[Float64]
    var _gmres_tmp: List[Float64]
    var _gmres_sym_y: List[Float64]
    var _gmres_capacity_m: Int

    def __init__(out self, threads: Int = 0):
        self._threads = max(1, num_performance_cores() if threads == 0 else threads)
        self._active_threads = 1
        self._tuning = LDLTRuntimeTuning.from_environment()
        self._pool = _WorkerPool(ldlt_wait[LDLT_MAILBOX_POLL_NS](self._tuning.mailbox_poll_ns))
        self._order = []
        self._parent = []
        self._upper = _Graph(0, 0)
        self._upper_input = _Offsets()
        self._input_ptr = []
        self._scale_row = []
        self._inverse = []
        self._matrix_ptr = []
        self._matrix_input = _Offsets()
        self._scatter = _Offsets()
        self._pack = []
        self._factor = []
        self._col_start = []
        self._panel_of = []
        self._panel_start = []
        self._panel_row_ptr = []
        self._panel_rows = []
        self._work = []
        self._solve_tail = []
        self._scale = []
        self._cursor = []
        self._mark = []
        self._reach = []
        self._indices = []
        self._updates_ptr = []
        self._updates = []
        self._panel_work = []
        self._row_cuts = []
        self._block_ptr = []
        self._block_cuts = []
        self._row_block_tasks = 0
        self._panel_post = []
        self._dag_panel = []
        self._dag_post_begin = []
        self._dag_post_end = []
        self._dag_parent = []
        self._dag_deps_init = []
        self._dag_deps = []
        self._dag_lanes = []
        self._dag_priority = []
        self._dag_heap = []
        self._dag_child_ptr = []
        self._dag_children = []
        self._solve_stack = []
        self._parallel_backward = False
        self._forward_post = []
        self._forward_local = []
        self._forward_chunk_ptr = []
        self._forward_chunk_node = []
        self._forward_chunk_cut = []
        self._forward_deps = []
        self._forward_stack = []
        self._parallel_forward = False
        self._slot_local = []
        self._active_panels = []
        self._max_panel = 0
        self._max_front = 0
        self._tree_height = 0
        self._tree_leaves = 0
        self._tree_roots = 0
        self._flops = 0
        self._nnz = 0
        self._negative = 0
        self._mode = SparseFactorMode.Supernodal
        self._analyzed = False
        self._valid = False
        self._gpu = None
        self._gpu_end = 0
        self._gpu_interior = 0
        self._gpu_roots = []
        self._factor_threads = 1
        self._factor_teams = []
        self._gpu_trials = []
        self._gpu_tree_path = ""
        self.gpu_requested = False
        self._time_numeric = getenv("STRUT_LDLT_TIMING") == "1"
        self._trace = LinearTrace()
        self._work_block = []
        self._solve_tail_block = []
        self._factor32 = []
        self._factor_q16 = []
        self._inv_diag_q16 = []
        self._col_scale_q16 = []
        self._factor_is_q16 = False
        self._work32 = []
        self._solve_tail32 = []
        self._equil_scale = []
        self._equil_scale_perm = []
        self._factor32_valid = False
        self._gmres_v = []
        self._gmres_z = []
        self._gmres_w = []
        self._gmres_tmp = []
        self._gmres_sym_y = []
        self._gmres_capacity_m = 0

    def calibrated_cpu(self) -> Bool:
        return self.gpu_requested and self._gpu_end == 0 and self._gpu_tree_path != ""

    def uses_gpu(self) -> Bool:
        return Bool(self._gpu)

    def factor_nnz(self) -> Int:
        """Number of structural entries in L, including its unit diagonal."""
        return self._nnz

    def supernode_count(self) -> Int:
        """Number of stored panels, including any relaxed amalgamation."""
        return max(0, len(self._panel_start) - 1)

    def negative_pivots(self) -> Int:
        """Number of negative pivots accepted in the last numeric attempt."""
        return self._negative

    def factor_flops(self) -> Int:
        """Structural LDLᵀ update and scaling operations from the exact column counts."""
        return self._flops

    def largest_supernode(self) -> Int:
        """Maximum number of pivot columns in a stored panel."""
        return self._max_panel

    def largest_front(self) -> Int:
        """Maximum panel height including the external rows."""
        return self._max_front

    def panel_tree_height(self) -> Int:
        """Levels in the supernodal elimination tree (1 for a single panel)."""
        return self._tree_height

    def panel_tree_leaves(self) -> Int:
        """Panels with no child in the supernodal elimination tree."""
        return self._tree_leaves

    def panel_tree_roots(self) -> Int:
        """Panels with no parent: one per independent block of the matrix."""
        return self._tree_roots

    def _measure_panel_tree(mut self):
        var count = self.supernode_count()
        var heights = List[Int](length=count, fill=1)
        var leaves = count
        var height = 0
        var roots = 0
        for panel in range(count):
            var begin = self._panel_row_ptr[panel]
            var end = self._panel_row_ptr[panel + 1]
            height = max(height, heights[panel])
            if begin == end:
                roots += 1
            else:
                var parent = self._panel_of[Int(self._panel_rows[begin])]
                leaves -= Int(heights[parent] == 1)
                heights[parent] = max(heights[parent], heights[panel] + 1)
        self._tree_height = height
        self._tree_leaves = leaves
        self._tree_roots = roots

    def analyze(
        mut self,
        n: Int,
        col_ptr: List[Int],
        row_idx: List[Int],
        ordering: Int = SparseOrdering.Auto,
        mode: Int = SparseFactorMode.Supernodal,
        permutation: List[Int] = [],
        dense_multiplier: Int = LDLT_AMD_DENSE_MULTIPLIER,
    ) raises:
        """Analyze and allocate for a lower CSC pattern. Invalid input raises."""
        _validate_symbolic_input(n, col_ptr, row_idx, ordering, dense_multiplier)
        if mode != SparseFactorMode.Supernodal and mode != SparseFactorMode.Simplicial:
            raise Error("unknown sparse LDLT factorization mode")

        var requested_order = permutation.copy()
        var order_library = getenv("STRUT_LDLT_NESDIS")
        if order_library != "" and len(requested_order) == 0 and n >= LDLT_CHOLMOD_MIN_ORDER:
            requested_order = nested_dissection_order(order_library, n, col_ptr, row_idx)
        var custom_order = len(requested_order) > 0
        if custom_order:
            if len(requested_order) != n:
                raise Error("sparse LDLT permutation length does not match the dimension")
            var seen = _ints(n)
            for j in range(n):
                var col = requested_order[j]
                if col < 0 or col >= n or seen[col] != 0:
                    raise Error("invalid sparse LDLT permutation")
                seen[col] = 1

        self._valid = False
        self._analyzed = False
        self._negative = 0
        self._mode = mode
        self._clear_parallel_plans()
        self._gpu = None
        var startup = GpuStartup()
        comptime if gpu_build_enabled():
            # Overlap device initialization with ordering and symbolic work.
            # Join before the next raising operation or reuse of the pool.
            if self.gpu_requested and self._threads > 1:
                self._pool.start(self._threads + 1)
                _launch_workers(
                    self._pool.slots,
                    1,
                    GpuStartup.prepare,
                    unsafe_untrack(Pointer(to=startup)).unsafe_bitcast[UInt8](),
                    0,
                )
        var graph = _adjacency(n, col_ptr, row_idx)
        var symbolic = _choose_symbolic(
            graph, len(row_idx), ordering, requested_order, dense_multiplier, self._threads
        )
        symbolic.apply_postorder()
        self._order = symbolic.order.copy()
        self._inverse = _ints(n)
        for j in range(n):
            self._inverse[self._order[j]] = j
        self._input_ptr = col_ptr.copy()
        self._fill_scale_rows(row_idx)
        self._parent = symbolic.parent.copy()
        self._nnz = symbolic.nnz
        self._flops = symbolic.flops
        self._build_panels(graph, symbolic.counts)
        graph.rows = []
        self._install_pattern(col_ptr, row_idx)

        self._work = _floats(n)
        self._solve_tail.resize(self._max_front, 0.0)
        self._scale = _floats(n)
        self._cursor = _ints(n)
        self._mark = _ints(n)
        self._reach = _ints(n)
        self._active_threads = 1
        comptime if gpu_build_enabled():
            if self.gpu_requested and self._threads > 1:
                _join_workers(self._pool.slots, 1)
        self._gpu_end = self.supernode_count() if self.gpu_requested else 0
        self._gpu_interior = 0
        self._gpu_roots = []
        self._factor_threads = 1
        self._factor_teams = []
        self._gpu_trials = []
        self._gpu_tree_path = ""
        if self.gpu_requested:
            require_gpu_backend()
            if mode != SparseFactorMode.Supernodal:
                raise Error("GPU LDLT requires supernodal factorization")
        self._factor32_valid = False
        self._factor32.clear()
        self._factor_q16.clear()
        self._inv_diag_q16.clear()
        self._col_scale_q16.clear()
        self._factor_is_q16 = False
        self._equil_scale.clear()
        self._equil_scale_perm.clear()
        self._gmres_capacity_m = 0
        if mode == SparseFactorMode.Supernodal:
            if n >= LDLT_PARALLEL_FACTOR_MIN_ORDER and self._flops >= ldlt_work[
                LDLT_MIN_PARALLEL_WORK
            ](self._tuning.min_parallel_work):
                self._active_threads = self._threads
                var env_factor_threads = getenv("STRUT_LDLT_THREADS")
                if env_factor_threads != "":
                    try:
                        var parsed = atol(env_factor_threads)
                        if 1 <= parsed <= 64:
                            self._active_threads = parsed
                    except:
                        pass
            self._factor_threads = self._active_threads
            self._factor_teams.append(self._factor_threads)
            comptime if gpu_build_enabled():
                if (
                    self.gpu_requested
                    and self._active_threads > 1
                    and getenv("STRUT_GPU_TREE_CACHE") != ""
                ):
                    # Allocate DAG scratch once for the largest candidate. Only
                    # factorization varies the number of dispatched workers.
                    var teams = String(getenv("STRUT_GPU_TREE_WORKERS"))
                    for item in teams.split(","):
                        try:
                            var team = atol(item)
                            if 2 <= team <= 2 * self._threads and team not in self._factor_teams:
                                self._factor_teams.append(team)
                                self._active_threads = max(self._active_threads, team)
                        except:
                            pass
            self._schedule_panels()
            # In hybrid mode the caller waits for DMA while all numerical
            # lanes run on workers. Otherwise the caller is lane zero.
            self._pool.start(self._active_threads + Int(len(self._gpu_roots) > 0))
        if self._gpu_end == 0:
            _resize_zeroed(self._factor, self._col_start[n], self._threads)

        comptime if gpu_build_enabled():
            if self.gpu_requested:
                if not self._matrix_input.compact or not self._scatter.compact:
                    raise Error("GPU LDLT requires compact offsets")
                if len(row_idx) >= 2_147_483_647 or self._col_start[n] >= 2_147_483_647:
                    raise Error("GPU LDLT requires signed 32-bit indexing")
                if self._gpu_end > 0:
                    self._install_gpu_plan(startup)
        self._measure_panel_tree()
        self._analyzed = True
        self._trace.pattern(n, col_ptr, row_idx)

    def _install_gpu_plan(mut self, mut startup: GpuStartup) raises:
        comptime if gpu_build_enabled():
            self._gpu = GpuLdlt(
                startup,
                self._gpu_end,
                self._matrix_ptr[self._panel_start[self._gpu_end]],
                self._input_ptr,
                self._order,
                self._scale_row,
                self._panel_start,
                self._panel_row_ptr,
                self._panel_rows,
                self._col_start,
                self._updates_ptr,
                self._updates,
                self._matrix_input.narrow,
                self._scatter.narrow,
            )

    def _fill_scale_rows(mut self, row_idx: List[Int]):
        """Store the permuted row of every input entry."""
        var count = len(row_idx)
        reserve_huge_growth(self._scale_row, count)
        self._scale_row.resize(unsafe_uninit_length=count)
        var scale_rows = unsafe_untrack(self._scale_row.unsafe_ptr())
        var rows = unsafe_untrack(row_idx.unsafe_ptr())
        var inverse = unsafe_untrack(self._inverse.unsafe_ptr())
        var workers = bulk_workers(count, self._threads)

        def fill(worker: Int) {imm}:
            for p in range(
                bulk_begin(count, worker, workers), bulk_begin(count, worker + 1, workers)
            ):
                scale_rows[unsafe_offset=p] = Int32(inverse[unsafe_offset=rows[unsafe_offset=p]])

        strut_parallelize(fill, workers)

    def _install_pattern(mut self, col_ptr: List[Int], row_idx: List[Int]):
        var simple = self._mode == SparseFactorMode.Simplicial
        var pattern = _PermutedTriangle(self._inverse, col_ptr, row_idx, simple)
        if simple:
            self._upper.ptr = pattern.graph.ptr.copy()
            self._upper.rows = pattern.graph.rows.copy()
            self._upper_input = pattern.input.copy()
            self._matrix_ptr = []
            self._matrix_input = _Offsets()
            self._scatter = _Offsets()
            return
        self._upper.ptr = _ints(1)
        self._upper.rows = []
        self._upper_input = _Offsets()
        self._matrix_ptr = pattern.graph.ptr.copy()
        self._matrix_input = pattern.input.copy()
        self._scatter = _Offsets(len(row_idx), self._col_start[len(self._order)])
        var local = _ints(len(self._order))
        for s in range(self.supernode_count()):
            var start = self._panel_start[s]
            var end = self._panel_start[s + 1]
            for j in range(start, end):
                local[j] = j - start
            var first_row = self._panel_row_ptr[s]
            for p in range(first_row, self._panel_row_ptr[s + 1]):
                local[Int(self._panel_rows[p])] = end - start + p - first_row
            for j in range(start, end):
                var base = self._col_start[j] - (j - start)
                for p in range(self._matrix_ptr[j], self._matrix_ptr[j + 1]):
                    self._scatter.set(p, base + local[Int(pattern.graph.rows[p])])

    def _build_panels(mut self, graph: _Graph, counts: List[Int]):
        var n = len(counts)
        self._panel_start = []
        self._panel_row_ptr = []
        self._panel_of = _ints(n)
        self._col_start = _ints(n + 1)
        var pos = 0
        var row_count = 0
        var start = 0
        self._max_front = 0
        self._max_panel = 0
        while start < n:
            var panel = len(self._panel_start)
            self._panel_start.append(start)
            self._panel_row_ptr.append(row_count)
            var end = start + 1
            var entries = counts[start]
            # Along a consecutive etree chain, each column's external
            # rows are contained in its parent's. The last column supplies
            # the shared row list even when we allow a little padding.
            while end < n and end - start < LDLT_MAX_PANEL_COLS and self._parent[end - 1] == end:
                var width = end - start + 1
                var exact = entries + counts[end]
                var packed = width * (counts[end] - 1) + width * (width + 1) // 2
                var padding = packed - exact
                if padding > 0 and (
                    self._mode == SparseFactorMode.Simplicial or padding * 12 > exact
                ):
                    break
                entries = exact
                end += 1
            var external = counts[end - 1] - 1
            self._max_panel = max(self._max_panel, end - start)
            self._max_front = max(self._max_front, end - start + external)
            row_count += external
            for j in range(start, end):
                self._col_start[j] = pos
                self._panel_of[j] = panel
                pos += end - j + external
            start = end
        self._col_start[n] = pos
        self._panel_start.append(n)
        self._panel_row_ptr.append(row_count)
        self._panel_rows = make_huge_list(row_count, Int32(0))

        # Row-wise symbolic reach on the contracted etree. Visit only the
        # external row list, once per supernode regardless of its width.
        var mark = _ints(self.supernode_count(), -1)
        var next_row = self._panel_row_ptr.copy()
        var panel_parent = _ints(self.supernode_count(), -1)
        for s in range(self.supernode_count()):
            var p = self._parent[self._panel_start[s + 1] - 1]
            if p >= 0:
                panel_parent[s] = self._panel_of[p]
        var panels = self._panel_of.unsafe_ptr()
        var starts = graph.ptr.unsafe_ptr()
        var rows = graph.rows.unsafe_ptr()
        var stamps = mark.unsafe_ptr()
        var cursor = next_row.unsafe_ptr()
        var parents = panel_parent.unsafe_ptr()
        var panel_rows = self._panel_rows.unsafe_ptr()
        var row_ptr = self._panel_row_ptr.unsafe_ptr()
        for i in range(n):
            var target = panels[unsafe_offset=i]
            var original = self._order[i]
            for p in range(starts[unsafe_offset=original], starts[unsafe_offset=original + 1]):
                var s = panels[unsafe_offset=self._inverse[Int(rows[unsafe_offset=p])]]
                if s >= target:
                    continue
                while s != target:
                    debug_assert(s >= 0 and s < target, "invalid sparse LDLT panel reach")
                    if stamps[unsafe_offset=s] == i:
                        break
                    stamps[unsafe_offset=s] = i
                    debug_assert(
                        cursor[unsafe_offset=s] < row_ptr[unsafe_offset=s + 1],
                        "sparse LDLT column count too small",
                    )
                    panel_rows[unsafe_offset=cursor[unsafe_offset=s]] = Int32(i)
                    cursor[unsafe_offset=s] += 1
                    s = parents[unsafe_offset=s]
        for s in range(self.supernode_count()):
            debug_assert(
                cursor[unsafe_offset=s] == row_ptr[unsafe_offset=s + 1],
                "sparse LDLT column count too large",
            )

    def factorize(mut self, values: List[Float64], first_rhs: LDLTFirstRHSRequest = None) -> Bool:
        """Replace the numeric factor. Return False if a pivot is unsafe."""
        var start = Int(perf_counter_ns()) if self._time_numeric else 0
        self._negative = 0
        self._valid = False
        self._factor32_valid = False
        if first_rhs:
            first_rhs.value()[].forwarded = False
        if not self._analyzed or len(values) != len(self._scale_row):
            return False
        comptime if gpu_build_enabled():
            if len(self._gpu_trials) > 0:
                self._time_gpu_cuts(values)
                # Trial factors are private scratch. Only the real solve may
                # contribute a trace, a pivot count or a numeric timing.
                self._negative = 0
                if self._time_numeric:
                    start = Int(perf_counter_ns())
        var forward_rhs = False
        if first_rhs:
            # Parallel tasks need the forward plan to own disjoint portions
            # of the RHS. Simplicial factorization uses _work for the factor.
            forward_rhs = (
                not self._gpu
                and self._mode != SparseFactorMode.Simplicial
                and (self._active_threads == 1 or self._parallel_forward)
                and first_rhs.value()[].size == len(self._order)
            )
            if forward_rhs:
                var b = first_rhs.value()[].rhs
                for i in range(len(self._order)):
                    self._work[i] = b[unsafe_offset=self._order[i]]
        self._valid = self._factorize_numeric(values, forward_rhs)
        if forward_rhs and self._valid:
            first_rhs.value()[].forwarded = True
        if self._time_numeric:
            print(
                "LDLT numeric us:",
                (Int(perf_counter_ns()) - start) // 1000,
                "negative pivots:",
                self._negative,
            )
        if self._valid:
            self._trace.tangent(values)
        return self._valid

    def _factor_data(mut self) -> Pointer[Float64, MutUntrackedOrigin]:
        comptime if gpu_build_enabled():
            if self._gpu:
                return unsafe_untrack(self._gpu.value().host.unsafe_ptr())
        return unsafe_untrack(self._factor.unsafe_ptr())

    def _factorize_numeric(mut self, values: List[Float64], forward_rhs: Bool = False) -> Bool:
        # GPU runs compute the same row maxima during upload.
        if not self._gpu:
            var n = len(self._order)
            var scale = self._scale.unsafe_ptr()
            for i in range(n):
                scale[unsafe_offset=i] = 0.0
            var starts = self._input_ptr.unsafe_ptr()
            var rows = self._scale_row.unsafe_ptr()
            var inverse = self._inverse.unsafe_ptr()
            var input_values = values.unsafe_ptr()
            for column in range(n):
                var i = inverse[unsafe_offset=column]
                var largest = scale[unsafe_offset=i]
                for p in range(starts[unsafe_offset=column], starts[unsafe_offset=column + 1]):
                    var magnitude = abs(input_values[unsafe_offset=p])
                    if not isfinite(magnitude):
                        return False
                    var j = Int(rows[unsafe_offset=p])
                    largest = max(largest, magnitude)
                    scale[unsafe_offset=j] = max(scale[unsafe_offset=j], magnitude)
                scale[unsafe_offset=i] = largest
        comptime if gpu_build_enabled():
            if self._gpu:
                try:
                    self._gpu.value().begin(values, self._scale)
                    if self._gpu_end < self.supernode_count():
                        return self._factorize_supernodal(values)
                    if not self._gpu.value().finish():
                        return False
                except error:
                    abort("Mojo GPU factorization failed. " + String(error))
                var data = self._factor_data()
                for j in range(len(self._order)):
                    self._negative += Int(data[unsafe_offset=self._col_start[j]] < 0.0)
                return True
        if self._mode == SparseFactorMode.Simplicial:
            return self._factorize_simplicial(values)
        return self._factorize_supernodal(values, forward_rhs)

    @always_inline
    def _accept_pivot(mut self, k: Int, pivot: Float64) -> Bool:
        var scale = self._scale.unsafe_ptr()[unsafe_offset=k]
        if not _usable_pivot(pivot, scale):
            return False
        self._negative += Int(pivot < 0.0)
        return True

    def _factorize_simplicial(mut self, values: List[Float64]) -> Bool:
        # In up-looking LDLᵀ, etree reach gives the topological order in which
        # the previously built column prefixes update the current row.
        var n = len(self._order)
        var starts = self._upper.ptr.unsafe_ptr()
        var rows = self._upper.rows.unsafe_ptr()
        var input_values = values.unsafe_ptr()
        var col_start = self._col_start.unsafe_ptr()
        var parent = self._parent.unsafe_ptr()
        var panel_of = self._panel_of.unsafe_ptr()
        var panel_start = self._panel_start.unsafe_ptr()
        var panel_row_ptr = self._panel_row_ptr.unsafe_ptr()
        var panel_rows = self._panel_rows.unsafe_ptr()
        var work = self._work.unsafe_ptr()
        var factor = self._factor.unsafe_ptr()
        var cursor = self._cursor.unsafe_ptr()
        var mark = self._mark.unsafe_ptr()
        var reach = self._reach.unsafe_ptr()
        for i in range(n):
            work[unsafe_offset=i] = 0.0
            cursor[unsafe_offset=i] = col_start[unsafe_offset=i] + 1
            mark[unsafe_offset=i] = -1
        for k in range(n):
            var top = n
            mark[unsafe_offset=k] = k
            for p in range(starts[unsafe_offset=k], starts[unsafe_offset=k + 1]):
                var i = Int(rows[unsafe_offset=p])
                work[unsafe_offset=i] = input_values[unsafe_offset=self._upper_input[p]]
                var length = 0
                while mark[unsafe_offset=i] != k:
                    reach[unsafe_offset=length] = i
                    length += 1
                    mark[unsafe_offset=i] = k
                    i = parent[unsafe_offset=i]
                while length > 0:
                    length -= 1
                    top -= 1
                    reach[unsafe_offset=top] = reach[unsafe_offset=length]
            var pivot = work[unsafe_offset=k]
            work[unsafe_offset=k] = 0.0
            for p in range(top, n):
                var j = reach[unsafe_offset=p]
                var y = work[unsafe_offset=j]
                work[unsafe_offset=j] = 0.0
                var diag = col_start[unsafe_offset=j]
                var s = panel_of[unsafe_offset=j]
                var first = diag + 1
                var external = diag + panel_start[unsafe_offset=s + 1] - j
                var end = cursor[unsafe_offset=j]
                for q in range(first, min(end, external)):
                    work[unsafe_offset=j + q - diag] -= factor[unsafe_offset=q] * y
                for q in range(external, end):
                    work[
                        unsafe_offset=Int(
                            panel_rows[unsafe_offset=panel_row_ptr[unsafe_offset=s] + q - external]
                        )
                    ] -= (factor[unsafe_offset=q] * y)
                var lij = y / factor[unsafe_offset=diag]
                factor[unsafe_offset=end] = lij
                cursor[unsafe_offset=j] = end + 1
                pivot -= lij * y
            if not self._accept_pivot(k, pivot):
                return False
            factor[unsafe_offset=col_start[unsafe_offset=k]] = pivot
        return True

    def _clear_parallel_plans(mut self):
        # Drop the DAG, row-block and backward-solve plans of the previous
        # analysis. Only a threaded supernodal analysis builds new ones, and
        # neither factorize nor solve may follow a plan for another pattern.
        self._panel_post = []
        self._dag_panel = []
        self._dag_post_begin = []
        self._dag_post_end = []
        self._dag_parent = []
        self._dag_deps_init = []
        self._dag_deps = []
        self._dag_lanes = []
        self._dag_priority = []
        self._dag_heap = []
        self._dag_child_ptr = []
        self._dag_children = []
        self._solve_stack = []
        self._parallel_backward = False
        self._forward_post = []
        self._forward_local = []
        self._forward_chunk_ptr = []
        self._forward_chunk_node = []
        self._forward_chunk_cut = []
        self._forward_deps = []
        self._forward_stack = []
        self._parallel_forward = False
        self._row_cuts = []
        self._block_ptr = []
        self._block_cuts = []
        self._row_block_tasks = 0
        self._slot_local = []
        self._active_panels = []

    def _schedule_panels(mut self):
        # An update contributes to exactly the ancestor panels containing
        # its source's external rows. Store their inputs in CSC-like order.
        var count = self.supernode_count()
        self._updates_ptr = _ints(count + 1)
        self._panel_work = _ints(count)
        var parents = _ints(count, -1)
        var panels = self._panel_start.unsafe_ptr()
        var panel_of = self._panel_of.unsafe_ptr()
        var row_ptr = self._panel_row_ptr.unsafe_ptr()
        var rows = unsafe_untrack(self._panel_rows.unsafe_ptr())
        var work = unsafe_untrack(self._panel_work.unsafe_ptr())
        for s in range(count):
            var width = panels[unsafe_offset=s + 1] - panels[unsafe_offset=s]
            var height = width + row_ptr[unsafe_offset=s + 1] - row_ptr[unsafe_offset=s]
            for j in range(width):
                var tail = height - j - 1
                var cols = width - j - 1
                work[unsafe_offset=s] += tail + cols * (2 * tail - cols + 1)
            var first = row_ptr[unsafe_offset=s]
            var limit = row_ptr[unsafe_offset=s + 1]
            if first < limit:
                parents[s] = panel_of[unsafe_offset=Int(rows[unsafe_offset=first])]
            while first < limit:
                var target = panel_of[unsafe_offset=Int(rows[unsafe_offset=first])]
                var split = first + 1
                while (
                    split < limit
                    and Int(rows[unsafe_offset=split]) < panels[unsafe_offset=target + 1]
                ):
                    split += 1
                self._updates_ptr[target + 1] += 1
                var cols = split - first
                work[unsafe_offset=target] += width * cols * (2 * (limit - first) - cols + 1)
                first = split
        for s in range(count):
            self._updates_ptr[s + 1] += self._updates_ptr[s]
        resize_huge(self._updates, self._updates_ptr[count], PanelUpdate(0, 0, 0))
        var cursor = self._updates_ptr.copy()
        for s in range(count - 1, -1, -1):
            var first = row_ptr[unsafe_offset=s]
            var limit = row_ptr[unsafe_offset=s + 1]
            while first < limit:
                var target = panel_of[unsafe_offset=Int(rows[unsafe_offset=first])]
                var split = first + 1
                while (
                    split < limit
                    and Int(rows[unsafe_offset=split]) < panels[unsafe_offset=target + 1]
                ):
                    split += 1
                self._updates[cursor[target]] = PanelUpdate(s, first, split)
                cursor[target] += 1
                first = split
        resize_huge(
            self._indices,
            self._active_threads * (len(self._order) + 2 * self._max_front),
            Int32(0),
        )
        resize_huge(self._pack, self._active_threads * _PACK_WORK, 0.0)
        if self._active_threads == 1:
            return

        # Coarsen small leaf subtrees into single-thread DAG tasks and keep
        # larger fronts as individual dependency-driven DAG nodes.
        self._panel_post = _postorder(parents)
        var subtree_work = self._panel_work.copy()
        var subtree_start = _ints(count)
        var total = 0
        for k in range(count):
            subtree_start[self._panel_post[k]] = k
            total += work[unsafe_offset=k]
        for s in range(count):
            var p = parents[s]
            if p >= 0:
                subtree_start[p] = min(subtree_start[p], subtree_start[s])
                subtree_work[p] += subtree_work[s]
        # CPU task granularity only. GPU cuts are checked against actual tasks below.
        var leaf_budget = self._tuning.dag_leaf_budget(total, self._active_threads)
        var panel_to_dag = _ints(count, -1)
        for k in range(count):
            var s = self._panel_post[k]
            if subtree_work[s] > leaf_budget:
                panel_to_dag[s] = len(self._dag_panel)
                self._dag_panel.append(s)
                self._dag_post_begin.append(-1)
                self._dag_post_end.append(-1)
            else:
                var p = parents[s]
                if p >= 0 and subtree_work[p] <= leaf_budget:
                    continue
                panel_to_dag[s] = len(self._dag_panel)
                self._dag_panel.append(s)
                self._dag_post_begin.append(subtree_start[s])
                self._dag_post_end.append(k + 1)

        var num_dag = len(self._dag_panel)
        self._dag_parent = _ints(num_dag, -1)
        self._dag_deps_init = List[Int32](length=num_dag, fill=Int32(0))
        self._dag_deps = List[Int32](length=num_dag, fill=Int32(0))
        self._dag_lanes = _ints(num_dag, 1)
        self._dag_priority = _ints(num_dag, 0)
        self._dag_heap = List[Int32](length=num_dag, fill=Int32(0))
        for u in range(num_dag):
            var p = parents[self._dag_panel[u]]
            if p >= 0:
                var pu = panel_to_dag[p]
                self._dag_parent[u] = pu
                self._dag_deps_init[pu] += Int32(1)

        comptime if gpu_build_enabled():
            if self.gpu_requested and (
                total >= LDLT_GPU_PREFIX_MIN_FLOPS
                or getenv("STRUT_GPU_TREE_CACHE") != ""
                or getenv("STRUT_GPU_TUNED_PREFIX") != ""
            ):
                self._plan_gpu_prefix(subtree_work, total)

        var dag_depth = _ints(num_dag, 0)
        var max_depth = 0
        for u in range(num_dag - 1, -1, -1):
            var p = self._dag_parent[u]
            var d = 0 if p < 0 else dag_depth[p] + 1
            dag_depth[u] = d
            max_depth = max(max_depth, d)
            var s = self._dag_panel[u]
            var w = self._panel_work[s] if self._dag_post_begin[u] < 0 else subtree_work[s]
            self._dag_priority[u] = w + (0 if p < 0 else self._dag_priority[p])

        var depth_work = _ints(max_depth + 1, 0)
        for u in range(num_dag):
            depth_work[dag_depth[u]] += subtree_work[self._dag_panel[u]]

        var col_start = self._col_start.unsafe_ptr()
        for u in range(num_dag):
            if self._dag_post_begin[u] >= 0:
                continue
            var s = self._dag_panel[u]
            var dw = max(1, depth_work[dag_depth[u]])
            var share = (self._active_threads * subtree_work[s] + dw - 1) // dw
            var max_lanes = max(1, min(self._active_threads, share))
            var start = panels[unsafe_offset=s]
            var end = panels[unsafe_offset=s + 1]
            var width = end - start
            var height = width + row_ptr[unsafe_offset=s + 1] - row_ptr[unsafe_offset=s]
            var panel_entries = col_start[unsafe_offset=end] - col_start[unsafe_offset=start]
            var has_updates = self._updates_ptr[s] < self._updates_ptr[s + 1]
            var multi_updates = (
                has_updates
                and self._panel_work[s]
                >= ldlt_work[LDLT_MIN_PARALLEL_WORK](self._tuning.min_parallel_work)
                and _incoming_lanes(
                    max_lanes,
                    height,
                    self._panel_work[s],
                    ldlt_work[LDLT_WORK_PER_LANE](self._tuning.work_per_lane),
                )
                > 1
            )
            var threads = self._active_threads
            var multi_init = _init_chunks(threads, width, panel_entries) > 1
            var multi_factor = False
            if _uses_blocked_panel(width, height):
                # The first pivot block has the largest solve and trailing update.
                var rows = height - LDLT_PIVOT_BLOCK
                multi_factor = (
                    _solve_chunks(
                        threads,
                        rows,
                        LDLT_PIVOT_BLOCK,
                        ldlt_work[LDLT_SOLVE_WORK_PER_LANE](self._tuning.solve_work_per_lane),
                    )
                    > 1
                    or _trailing_chunks(
                        threads,
                        rows,
                        LDLT_PIVOT_BLOCK,
                        width - LDLT_PIVOT_BLOCK,
                        ldlt_work[LDLT_TRAILING_WORK_PER_LANE](self._tuning.trailing_work_per_lane),
                    )
                    > 1
                )
            if multi_updates or multi_init or multi_factor:
                self._dag_lanes[u] = max(2, max_lanes) if (
                    multi_init or multi_factor
                ) else max_lanes

        self._slot_local.resize(self._active_threads * len(self._order), Int32(0))
        self._active_panels.resize(self._active_threads, _ActivePanel())
        self._build_row_cuts()
        self._build_block_cuts()
        self._plan_backward_solve()
        self._plan_forward_solve()

    def _plan_gpu_prefix(mut self, subtree_work: List[Int], total: Int):
        # A prefix of complete subtrees has no dependencies on CPU panels.
        # One contiguous transfer can publish its packed columns. Keep the
        # full GPU schedule if a coarsened task could straddle the cut.
        # The launcher supplies a measured work share. For a bare binary
        # without calibration, count the device as one additional worker.
        var budget = max(1, 100 // (self._threads + 1))
        var setting = getenv("STRUT_GPU_TUNED_PREFIX")
        if setting != "":
            try:
                var percent = atol(StringSpan(setting))
                if 1 <= percent < 100:
                    budget = percent
            except:
                pass
        var cache = getenv("STRUT_GPU_TREE_CACHE")
        var budgets = List[Int]()
        budgets.append(budget)
        if cache != "":
            comptime for i in range(len(HYBRID_PREFIX_PERCENTAGES)):
                budgets.append(HYBRID_PREFIX_PERCENTAGES[i])
        for percent in budgets:
            var best = 0
            var prefix = 0
            var cut = 0
            for s in range(self.supernode_count()):
                prefix += self._panel_work[s]
                if prefix > (total // 100) * percent:
                    break
                if subtree_work[s] > best:
                    cut = s + 1
                    best = subtree_work[s]
            if cut > 0 and cut not in self._gpu_trials and self._valid_gpu_cut(cut):
                self._gpu_trials.append(cut)
        if cache != "":
            # A tree without a legal hybrid cut can still compare the full
            # device schedule with host factorization.
            if len(self._gpu_trials) == 0:
                self._gpu_trials.append(self.supernode_count())
            self._gpu_trials.append(0)
        if len(self._gpu_trials) == 0:
            return
        var first = self._gpu_trials[0]
        if cache != "":
            # Hash the ordered tree and per-panel work. The directory prefix
            # identifies the executable, device, affinity and tuning settings.
            var key = UInt64(self._active_threads)
            for team in self._factor_teams:
                key = (key ^ UInt64(team)) * 1099511628211
            for s in range(self.supernode_count()):
                key = (key ^ UInt64(self._panel_start[s])) * 1099511628211
                key = (key ^ UInt64(self._panel_work[s])) * 1099511628211
                key = (key ^ UInt64(subtree_work[s])) * 1099511628211
            var suffix = "-staged-v1.cut" if self._stage_gpu_trials(self._gpu_trials) else ".cut"
            self._gpu_tree_path = String(cache) + "-" + String(key) + suffix
            try:
                var saved = Path(self._gpu_tree_path).read_text()
                # Treat stale or incomplete files as misses. Never install a
                # cached cut without validating it against the current DAG.
                for candidate in self._gpu_trials:
                    for team in self._factor_teams:
                        if saved == String(candidate) + " " + String(team):
                            first = candidate
                            self._factor_threads = team
                if saved == String(first) + " " + String(self._factor_threads):
                    self._gpu_trials = []
            except:
                pass
        else:
            self._gpu_trials = []
        self._set_gpu_cut(first)
        if len(self._gpu_trials) == 0:
            self._report_gpu_cut()

    def _valid_gpu_cut(self, cut: Int) -> Bool:
        # Check actual coarsened task boundaries, including whole small
        # leaves. A fixed subtree FLOP floor cannot establish this property.
        var blocked = _ints(len(self._dag_panel))
        var independent = 0
        for u in range(len(self._dag_panel)):
            if self._dag_panel[u] < cut:
                blocked[u] = 1
            elif self._dag_post_begin[u] >= 0:
                for k in range(self._dag_post_begin[u], self._dag_post_end[u]):
                    if self._panel_post[k] < cut:
                        return False
            if blocked[u]:
                var parent = self._dag_parent[u]
                if parent >= 0:
                    blocked[parent] = 1
            else:
                independent += 1
        return independent > 0

    def _report_gpu_cut(self):
        if getenv("STRUT_VERBOSE") == "1":
            print(
                "GPU LDLT panels:",
                self._gpu_end,
                "of",
                self.supernode_count(),
                "workers:",
                self._factor_threads,
            )

    def _set_gpu_cut(mut self, cut: Int):
        self._gpu_end = cut
        self._gpu_roots = []
        self._gpu_interior = 0
        for u in range(len(self._dag_panel)):
            var parent = self._dag_parent[u]
            if self._dag_panel[u] < cut:
                if parent >= 0 and self._dag_panel[parent] < cut:
                    self._gpu_interior += 1
                else:
                    self._gpu_roots.append(u)

    def _switch_gpu_cut(mut self, cut: Int) raises:
        # Every prior factorization has joined the workers and completed DMA.
        # Free the pinned factor and device allocations before rebuilding.
        self._gpu = None
        self._set_gpu_cut(cut)
        if cut == 0:
            _resize_zeroed(self._factor, self._col_start[len(self._order)], self._threads)
            return
        self._factor = []
        var startup = GpuStartup()
        self._install_gpu_plan(startup)

    def _stage_gpu_trials(self, candidates: List[Int]) -> Bool:
        # A full-device plan has only one team, so keep the direct comparison.
        return candidates[0] != self.supernode_count() and use_staged_calibration(
            len(candidates), len(self._factor_teams), getenv("STRUT_GPU_STAGED_CALIBRATION") == "1"
        )

    def _gpu_trial_ns(
        mut self,
        values: List[Float64],
        cut: Int,
        team: Int,
        mut expected_negative: Int,
        screen: Bool,
    ) -> Int:
        if cut != self._gpu_end or (cut > 0 and not self._gpu):
            try:
                self._switch_gpu_cut(cut)
            except:
                return Int.MAX
        self._factor_threads = team
        # Warm after each plan change. Trial factors never advance Newton.
        var times = _ints(3)
        for step in range(HYBRID_TRIAL_WARMUP + (1 if screen else 3)):
            self._negative = 0
            var start = Int(perf_counter_ns())
            if not self._factorize_numeric(values):
                return Int.MAX
            var elapsed = Int(perf_counter_ns()) - start
            if expected_negative < 0:
                expected_negative = self._negative
            if self._negative != expected_negative:
                return Int.MAX
            if step >= HYBRID_TRIAL_WARMUP:
                times[step - HYBRID_TRIAL_WARMUP] = elapsed
        if screen:
            if getenv("STRUT_VERBOSE") == "1":
                print("GPU LDLT screen panels:", cut, "sample ns:", times[0], "workers:", team)
            return times[0]
        var mid = max(min(times[0], times[1]), min(max(times[0], times[1]), times[2]))
        if getenv("STRUT_VERBOSE") == "1":
            print("GPU LDLT trial panels:", cut, "median ns:", mid, "workers:", team)
        return mid

    def _time_gpu_cuts(mut self, values: List[Float64]):
        var candidates = self._gpu_trials^
        self._gpu_trials = []
        var initial_cut = self._gpu_end
        var winner = -1
        var winning_team = self._factor_threads
        var workers = self._factor_teams.copy()
        var expected_negative = -1
        var message = String("Calibrating Strut GPU for this elimination tree...\n")
        var message_bytes = message.as_c_string_span()
        _ = external_call["write", Int](Int32(2), message_bytes.ptr(), message.byte_length())
        if self._stage_gpu_trials(candidates):
            var plan = staged_gpu_plan(self, values, candidates, workers, expected_negative)
            if plan[0] >= 0:
                winner = plan[0]
                winning_team = plan[1]
        if winner < 0:
            var fastest = Int.MAX
            for cut in candidates:
                if cut == 0 and winner < 0:
                    break
                for team in workers:
                    if cut == self.supernode_count() and team != self._threads:
                        continue
                    var mid = self._gpu_trial_ns(values, cut, team, expected_negative, False)
                    if cut > 0 and not self._gpu:
                        break
                    if mid < fastest:
                        winner = cut
                        fastest = mid
                        winning_team = team
        var valid = winner >= 0
        if not valid:
            winner = initial_cut
        self._factor_threads = winning_team
        if winner != self._gpu_end or (winner > 0 and not self._gpu):
            try:
                self._switch_gpu_cut(winner)
            except error:
                abort("Cannot restore GPU factorization plan. " + String(error))
        self._report_gpu_cut()
        if valid:
            try:
                Path(self._gpu_tree_path).write_text(String(winner) + " " + String(winning_team))
            except:
                if getenv("STRUT_VERBOSE") == "1":
                    print("Could not cache the GPU tree split")

    def _build_block_cuts(mut self):
        # Cut each multi-lane blocked front with external rows into diagonal
        # parts and external row blocks of similar work: the incoming update
        # entries of each row, plus each external row's share of the front's
        # own solve and trailing updates. Fronts of fewer than
        # LDLT_BLOCK_MIN_ROWS external rows keep the phases of _dag_advance_slot.
        var count = self.supernode_count()
        self._block_ptr = _ints(count + 1)
        self._block_cuts = []
        var lanes = _ints(count)
        for u in range(len(self._dag_panel)):
            if self._dag_post_begin[u] < 0 and self._dag_lanes[u] > 1:
                lanes[self._dag_panel[u]] = self._dag_lanes[u]
        var local_array = List[Int32](length=len(self._order), fill=Int32(0))
        var local = local_array.unsafe_ptr()
        var row_work = _ints(self._max_front)
        var rows = unsafe_untrack(self._panel_rows.unsafe_ptr())
        var row_ptr = self._panel_row_ptr.unsafe_ptr()
        var panels = self._panel_start.unsafe_ptr()
        var updates = self._updates.unsafe_ptr()
        for s in range(count):
            var start = panels[unsafe_offset=s]
            var end = panels[unsafe_offset=s + 1]
            var width = end - start
            var height = width + row_ptr[unsafe_offset=s + 1] - row_ptr[unsafe_offset=s]
            if (
                lanes[s] > 1
                and _uses_blocked_panel(width, height)
                and height - width >= LDLT_BLOCK_MIN_ROWS
            ):
                for j in range(start, end):
                    local[unsafe_offset=j] = Int32(j - start)
                for p in range(row_ptr[unsafe_offset=s], row_ptr[unsafe_offset=s + 1]):
                    local[unsafe_offset=Int(rows[unsafe_offset=p])] = Int32(
                        width + p - row_ptr[unsafe_offset=s]
                    )
                for r in range(height):
                    row_work[r] = 0 if r < width else width * width // 2
                for i in range(self._updates_ptr[s], self._updates_ptr[s + 1]):
                    var update = updates[unsafe_offset=i]
                    var rank = (
                        panels[unsafe_offset=update.source + 1]
                        - panels[unsafe_offset=update.source]
                    )
                    var overlap = update.split - update.first
                    for q in range(update.first, row_ptr[unsafe_offset=update.source + 1]):
                        var r = Int(local[unsafe_offset=Int(rows[unsafe_offset=q])])
                        row_work[r] += rank * min(q - update.first + 1, overlap)
                var total = 0
                for r in range(width, height):
                    total += row_work[r]
                # As many external blocks as the front has lanes, while each
                # keeps enough rows and update work to be worth a task.
                var blocks = max(
                    1,
                    min(
                        lanes[s],
                        min(
                            total // ldlt_work[LDLT_BLOCK_MIN_WORK](self._tuning.block_min_work),
                            (height - width) // LDLT_BLOCK_MIN_ROWS,
                        ),
                    ),
                )
                # Every external block waits for the diagonal block, so split
                # its rows into parts of about one block's update work each.
                var diagonal_work = 0
                for r in range(width):
                    diagonal_work += row_work[r]
                var share = max(1, total // blocks)
                var parts = max(
                    1, min((diagonal_work + share - 1) // share, width // LDLT_BLOCK_MIN_ROWS)
                )
                self._block_cuts.append(Int32(0))
                var diagonal_acc = 0
                var diagonal_made = 1
                for r in range(width - 1):
                    diagonal_acc += row_work[r]
                    if (
                        diagonal_made < parts
                        and diagonal_acc * parts >= diagonal_work * diagonal_made
                    ):
                        self._block_cuts.append(Int32(r + 1))
                        diagonal_made += 1
                self._block_cuts.append(Int32(width))
                var acc = 0
                var made = 1
                for r in range(width, height - 1):
                    acc += row_work[r]
                    if made < blocks and acc * blocks >= total * made:
                        self._block_cuts.append(Int32(r + 1))
                        made += 1
                self._block_cuts.append(Int32(height))
            self._block_ptr[s + 1] = len(self._block_cuts)

    def _plan_backward_solve(mut self):
        # Children lists for the top-down backward solve, and whether it pays
        # to wake the workers for it at all.
        var num_dag = len(self._dag_panel)
        self._dag_child_ptr = _ints(num_dag + 1)
        self._dag_children = List[Int32](length=num_dag, fill=Int32(0))
        self._solve_stack = List[Int32](length=num_dag, fill=Int32(0))
        for u in range(num_dag):
            if self._dag_parent[u] >= 0:
                self._dag_child_ptr[self._dag_parent[u] + 1] += 1
        for u in range(num_dag):
            self._dag_child_ptr[u + 1] += self._dag_child_ptr[u]
        var cursor = self._dag_child_ptr.copy()
        for u in range(num_dag):
            var p = self._dag_parent[u]
            if p >= 0:
                self._dag_children[cursor[p]] = Int32(u)
                cursor[p] += 1
        # Entries each node reads, and the most on any path from a root.
        # Parents follow their children in DAG order.
        var col_start = self._col_start.unsafe_ptr()
        var panels = self._panel_start.unsafe_ptr()
        var path = _ints(num_dag)
        var total = 0
        var critical = 0
        for u in range(num_dag - 1, -1, -1):
            var entries = 0
            var begin = self._dag_post_begin[u]
            if begin >= 0:
                for k in range(begin, self._dag_post_end[u]):
                    var s = self._panel_post[k]
                    entries += (
                        col_start[unsafe_offset=panels[unsafe_offset=s + 1]]
                        - col_start[unsafe_offset=panels[unsafe_offset=s]]
                    )
            else:
                var s = self._dag_panel[u]
                entries = (
                    col_start[unsafe_offset=panels[unsafe_offset=s + 1]]
                    - col_start[unsafe_offset=panels[unsafe_offset=s]]
                )
            var p = self._dag_parent[u]
            path[u] = entries + (0 if p < 0 else path[p])
            total += entries
            critical = max(critical, path[u])
        self._parallel_backward = (
            total >= self._tuning.solve_threshold[LDLT_PARALLEL_SOLVE_ENTRIES]()
            and total >= num_dag * self._tuning.solve_threshold[LDLT_PARALLEL_SOLVE_NODE_ENTRIES]()
            and critical * LDLT_CRITICAL_PATH_DENOMINATOR <= total * LDLT_CRITICAL_PATH_NUMERATOR
        )
        # One gather buffer per worker lane.
        self._solve_tail.resize(self._active_threads * self._max_front, 0.0)

    def _plan_forward_solve(mut self):
        # Plans for the bottom-up forward solve: the panel order and local
        # row counts of each leaf subtree, the row chunks of heavy panels
        # above them, and whether waking the workers pays at all.
        # Runs after _plan_backward_solve, which builds the children lists
        # and sizes one gather buffer per lane.
        var count = self.supernode_count()
        var num_dag = len(self._dag_panel)
        var factor_entries = self._col_start[len(self._order)]
        var min_work = self._tuning.solve_threshold[LDLT_PARALLEL_FORWARD_WORK]()
        var min_node_work = self._tuning.solve_threshold[LDLT_PARALLEL_FORWARD_NODE_WORK]()
        var chunk_work = self._tuning.solve_threshold[LDLT_FORWARD_CHUNK_WORK]()
        if num_dag < 2 or factor_entries < min_work or factor_entries < num_dag * min_node_work:
            return
        var panels = self._panel_start.unsafe_ptr()
        var row_ptr = self._panel_row_ptr.unsafe_ptr()
        var rows = unsafe_untrack(self._panel_rows.unsafe_ptr())
        var updates = self._updates.unsafe_ptr()

        # The serial pass visits panels in ascending order, and an entry must
        # receive its sources in that order. The factorization postorder may
        # visit sibling subtrees in another order, so sort each leaf subtree.
        var owner = _ints(count, -1)
        var cursor = _ints(num_dag)
        for u in range(num_dag):
            var begin = self._dag_post_begin[u]
            if begin >= 0:
                cursor[u] = begin
                for k in range(begin, self._dag_post_end[u]):
                    owner[self._panel_post[k]] = u
        self._forward_post = self._panel_post.copy()
        self._forward_local = List[Int32](length=count, fill=Int32(0))
        var leaf_work = _ints(num_dag)
        for s in range(count):
            var u = owner[s]
            if u < 0:
                continue
            self._forward_post[cursor[u]] = s
            cursor[u] += 1
            # Ancestors inside the subtree end at its root panel. Later
            # rows belong to panels above, which pull them.
            var limit = panels[unsafe_offset=self._dag_panel[u] + 1]
            var first = row_ptr[unsafe_offset=s]
            var local = _forward_row_bound(rows, first, row_ptr[unsafe_offset=s + 1], limit) - first
            self._forward_local[s] = Int32(local)
            var width = panels[unsafe_offset=s + 1] - panels[unsafe_offset=s]
            leaf_work[u] += width * (width - 1) // 2 + width * local

        self._forward_chunk_ptr = _ints(num_dag + 1)
        self._forward_chunk_node = []
        self._forward_chunk_cut = []
        var row_work = _ints(self._max_panel)
        var cost = _ints(num_dag)
        var total = 0
        for u in range(num_dag):
            if self._dag_post_begin[u] >= 0:
                cost[u] = leaf_work[u]
                total += leaf_work[u]
                self._forward_chunk_ptr[u + 1] = len(self._forward_chunk_node)
                continue
            var s = self._dag_panel[u]
            var start = panels[unsafe_offset=s]
            var width = panels[unsafe_offset=s + 1] - start
            for r in range(width):
                row_work[r] = 0
            var pull = 0
            for i in range(self._updates_ptr[s], self._updates_ptr[s + 1]):
                var update = updates[unsafe_offset=i]
                var rank = (
                    panels[unsafe_offset=update.source + 1] - panels[unsafe_offset=update.source]
                )
                for k in range(update.first, update.split):
                    row_work[Int(rows[unsafe_offset=k]) - start] += rank
                pull += rank * (update.split - update.first)
            var parts = min(self._active_threads, min(width, pull // chunk_work))
            var made = 1
            if parts > 1:
                # Cut where the running work passes each equal share.
                var acc = 0
                var lo = 0
                for r in range(width - 1):
                    acc += row_work[r]
                    if made < parts and acc * parts >= pull * made:
                        self._forward_chunk_node.append(Int32(u))
                        self._forward_chunk_cut.append(Int32(start + lo))
                        self._forward_chunk_cut.append(Int32(start + r + 1))
                        lo = r + 1
                        made += 1
                if made > 1:
                    self._forward_chunk_node.append(Int32(u))
                    self._forward_chunk_cut.append(Int32(start + lo))
                    self._forward_chunk_cut.append(Int32(start + width))
            self._forward_chunk_ptr[u + 1] = len(self._forward_chunk_node)
            var own = width * (width - 1) // 2
            cost[u] = own + pull // made
            total += own + pull

        # Work on the longest path from a leaf to a root. Parents follow
        # their children in DAG order.
        var path = _ints(num_dag)
        var critical = 0
        for u in range(num_dag):
            path[u] += cost[u]
            critical = max(critical, path[u])
            var p = self._dag_parent[u]
            if p >= 0:
                path[p] = max(path[p], path[u])
        self._parallel_forward = (
            total >= min_work
            and total >= num_dag * min_node_work
            and critical * LDLT_CRITICAL_PATH_DENOMINATOR <= total * LDLT_CRITICAL_PATH_NUMERATOR
        )
        if self._parallel_forward:
            self._forward_deps = List[Int32](length=num_dag, fill=Int32(0))
            self._forward_stack = List[Int32](
                length=num_dag + len(self._forward_chunk_node), fill=Int32(0)
            )
        else:
            self._forward_post = []
            self._forward_local = []
            self._forward_chunk_ptr = []
            self._forward_chunk_node = []
            self._forward_chunk_cut = []

    def _build_row_cuts(mut self):
        # A row split by height can give one lane most of the work when
        # several source panels begin high in the destination front.
        # Use the exact triangular update count below each cut instead.
        var stride = self._active_threads + 1
        self._row_cuts = List[Int32](length=self.supernode_count() * stride, fill=Int32(0))
        var local_array = List[Int32](length=len(self._order), fill=Int32(0))
        var local = local_array.unsafe_ptr()
        var rows = unsafe_untrack(self._panel_rows.unsafe_ptr())
        var row_ptr = self._panel_row_ptr.unsafe_ptr()
        var panels = self._panel_start.unsafe_ptr()
        var updates = self._updates.unsafe_ptr()
        for u in range(len(self._dag_panel)):
            if self._dag_post_begin[u] >= 0 or self._dag_lanes[u] <= 1:
                continue
            var s = self._dag_panel[u]
            var start = panels[unsafe_offset=s]
            var end = panels[unsafe_offset=s + 1]
            var width = end - start
            var height = width + row_ptr[unsafe_offset=s + 1] - row_ptr[unsafe_offset=s]
            var first_update = self._updates_ptr[s]
            var end_update = self._updates_ptr[s + 1]
            var lanes = _incoming_lanes(
                self._dag_lanes[u],
                height,
                self._panel_work[s],
                ldlt_work[LDLT_WORK_PER_LANE](self._tuning.work_per_lane),
            )
            if lanes == 1 or first_update == end_update:
                continue
            for j in range(start, end):
                local[unsafe_offset=j] = Int32(j - start)
            for j in range(row_ptr[unsafe_offset=s], row_ptr[unsafe_offset=s + 1]):
                local[unsafe_offset=Int(rows[unsafe_offset=j])] = Int32(
                    width + j - row_ptr[unsafe_offset=s]
                )
            var total = 0
            for i in range(first_update, end_update):
                var update = updates[unsafe_offset=i]
                var rank = (
                    panels[unsafe_offset=update.source + 1] - panels[unsafe_offset=update.source]
                )
                var overlap = update.split - update.first
                total += (
                    rank
                    * overlap
                    * (2 * (row_ptr[unsafe_offset=update.source + 1] - update.first) - overlap + 1)
                )

            var base = s * stride
            var last = 0
            for lane in range(1, lanes):
                var goal = total * lane // lanes
                var lo = last
                var hi = height
                while lo < hi:
                    var mid = (lo + hi) // 2
                    var subtotal = 0
                    for i in range(first_update, end_update):
                        var update = updates[unsafe_offset=i]
                        var upto = (
                            _row_bound(
                                rows,
                                local,
                                update.first,
                                row_ptr[unsafe_offset=update.source + 1],
                                mid,
                            )
                            - update.first
                        )
                        var cols = min(upto, update.split - update.first)
                        var rank = (
                            panels[unsafe_offset=update.source + 1]
                            - panels[unsafe_offset=update.source]
                        )
                        subtotal += rank * cols * (2 * upto - cols + 1)
                    if subtotal < goal:
                        lo = mid + 1
                    else:
                        hi = mid
                self._row_cuts[base + lane] = Int32(lo)
                last = lo
            self._row_cuts[base + lanes] = Int32(height)

    def _factorize_supernodal(mut self, values: List[Float64], forward_rhs: Bool = False) -> Bool:
        var y: Optional[Pointer[Float64, MutUntrackedOrigin]] = None
        if forward_rhs:
            y = unsafe_untrack(self._work.unsafe_ptr())
        var view = _NumericPanels(
            unsafe_untrack(self._panel_start.unsafe_ptr()),
            unsafe_untrack(self._panel_row_ptr.unsafe_ptr()),
            unsafe_untrack(self._panel_rows.unsafe_ptr()),
            unsafe_untrack(self._col_start.unsafe_ptr()),
            unsafe_untrack(self._matrix_ptr.unsafe_ptr()),
            unsafe_untrack(self._matrix_input.narrow.unsafe_ptr()),
            unsafe_untrack(self._matrix_input.wide.unsafe_ptr()),
            unsafe_untrack(self._scatter.narrow.unsafe_ptr()),
            unsafe_untrack(self._scatter.wide.unsafe_ptr()),
            self._matrix_input.compact,
            self._scatter.compact,
            unsafe_untrack(self._updates_ptr.unsafe_ptr()),
            unsafe_untrack(self._updates.unsafe_ptr()),
            unsafe_untrack(self._panel_work.unsafe_ptr()),
            unsafe_untrack(self._row_cuts.unsafe_ptr()),
            self._active_threads + 1,
            unsafe_untrack(self._block_ptr.unsafe_ptr()),
            unsafe_untrack(self._block_cuts.unsafe_ptr()),
            self._factor_data(),
            unsafe_untrack(self._scale.unsafe_ptr()),
            unsafe_untrack(values.unsafe_ptr()),
            unsafe_untrack(self._indices.unsafe_ptr()),
            unsafe_untrack(self._pack.unsafe_ptr()),
            len(self._order),
            self._max_front,
            self._tuning,
            y,
            unsafe_untrack(self._solve_tail.unsafe_ptr()),
            unsafe_untrack(self._forward_local.unsafe_ptr()),
        )
        self._row_block_tasks = 0
        if self._active_threads == 1:
            for s in range(self.supernode_count()):
                var result = view.factor_panel(s, 0)
                if not self._record_pivots(result):
                    return False
                if forward_rhs:
                    view.eliminate_rhs(s, 0, self._panel_row_ptr[s + 1] - self._panel_row_ptr[s])
            return True

        var num_dag = len(self._dag_panel)
        if num_dag == 0:
            return True
        for i in range(self._factor_threads):
            self._active_panels[i] = _ActivePanel()
        var deps = unsafe_untrack(self._dag_deps.unsafe_ptr())
        var deps_init = self._dag_deps_init.unsafe_ptr()
        for u in range(num_dag):
            deps[unsafe_offset=u] = deps_init[unsafe_offset=u]
        # Leaf tasks use ascending panel order so every RHS row sees the
        # original sequence of updates. Numeric updates keep their own order.
        var post = unsafe_untrack(self._panel_post.unsafe_ptr())
        if forward_rhs:
            post = unsafe_untrack(self._forward_post.unsafe_ptr())
        var dag = _DagState(
            view,
            post,
            unsafe_untrack(self._dag_panel.unsafe_ptr()),
            unsafe_untrack(self._dag_post_begin.unsafe_ptr()),
            unsafe_untrack(self._dag_post_end.unsafe_ptr()),
            unsafe_untrack(self._dag_parent.unsafe_ptr()),
            unsafe_untrack(self._dag_lanes.unsafe_ptr()),
            unsafe_untrack(self._dag_priority.unsafe_ptr()),
            deps,
            unsafe_untrack(self._dag_heap.unsafe_ptr()),
            0,
            unsafe_untrack(self._slot_local.unsafe_ptr()),
            unsafe_untrack(self._active_panels.unsafe_ptr()),
            self._factor_threads,
            num_dag,
        )
        var dag_ptr = unsafe_untrack(Pointer(to=dag))
        comptime if gpu_build_enabled():
            if self._gpu:
                # GPU children keep their parents blocked until the transfer
                # completes. Workers drain only the independent host branches.
                dag.remaining_nodes -= Int32(self._gpu_interior)
        for u in range(num_dag):
            comptime if gpu_build_enabled():
                if self._gpu and self._dag_panel[u] < self._gpu_end:
                    continue
            if deps_init[unsafe_offset=u] == 0:
                _dag_heap_push_locked(dag_ptr, u)
        comptime if gpu_build_enabled():
            if self._gpu:
                _launch_workers(
                    self._pool.slots,
                    self._factor_threads,
                    _dag_worker,
                    dag_ptr.unsafe_bitcast[UInt8](),
                    0,
                )
                try:
                    if self._gpu.value().finish():
                        # Release the roots with the same atomic dependency
                        # counters as CPU workers. No intermediate team join.
                        for u in self._gpu_roots:
                            _dag_complete_node(dag_ptr, u)
                        var data = self._factor_data()
                        for j in range(self._panel_start[self._gpu_end]):
                            self._negative += Int(data[unsafe_offset=self._col_start[j]] < 0.0)
                    else:
                        Atomic[Int32].store[ordering=Ordering.RELEASE](
                            Pointer(to=dag_ptr[].failed), Int32(1)
                        )
                        _dag_notify(dag_ptr)
                except error:
                    abort(String(error))
                _join_workers(self._pool.slots, self._factor_threads)
        if not self._gpu:
            _dispatch(
                self._pool.slots,
                self._factor_threads,
                _dag_worker,
                Pointer(to=dag).unsafe_bitcast[UInt8](),
            )
        self._negative += Int(dag.negatives)
        self._row_block_tasks = Int(dag.row_blocks)
        return dag.failed == 0

    @always_inline
    def _record_pivots(mut self, result: Int) -> Bool:
        if result < 0:
            self._negative += -result - 1
            return False
        self._negative += result
        return True

    def solve(mut self, rhs: List[Float64], mut x: List[Float64], forwarded: Bool = False):
        """Solve with the last successful factor and pre-sized vectors."""
        var n = len(self._order)
        debug_assert(self._valid and len(rhs) == n and len(x) == n, "invalid sparse LDLT solve")
        self._solve_single_ptr(
            unsafe_untrack(rhs.unsafe_ptr()), unsafe_untrack(x.unsafe_ptr()), forwarded
        )
        self._trace.solution(rhs, x)

    def _solve_single_ptr(
        mut self,
        b: Pointer[Float64, ImmUntrackedOrigin],
        output: Pointer[Float64, MutUntrackedOrigin],
        forwarded: Bool = False,
    ):
        var n = len(self._order)
        var order = self._order.unsafe_ptr()
        var col_start = self._col_start.unsafe_ptr()
        var panels = self._panel_start.unsafe_ptr()
        var row_ptr = self._panel_row_ptr.unsafe_ptr()
        var rows = unsafe_untrack(self._panel_rows.unsafe_ptr())
        var factor = self._factor_data()
        var y = unsafe_untrack(self._work.unsafe_ptr())
        var scratch = unsafe_untrack(self._solve_tail.unsafe_ptr())
        var serial_end = 0
        if not forwarded:
            for i in range(n):
                y[unsafe_offset=i] = b[unsafe_offset=order[unsafe_offset=i]]
            if self._parallel_forward:
                self._forward_parallel(y)
            else:
                serial_end = self.supernode_count()
        for s in range(serial_end):
            var start = panels[unsafe_offset=s]
            var end = panels[unsafe_offset=s + 1]
            var start_row = row_ptr[unsafe_offset=s]
            var count = row_ptr[unsafe_offset=s + 1] - start_row
            for j in range(start, end):
                var pivot_rhs = y[unsafe_offset=j]
                var base = col_start[unsafe_offset=j] - j
                for i in range(j + 1, end):
                    y[unsafe_offset=i] -= factor[unsafe_offset=base + i] * pivot_rhs
            if count == 0:
                continue
            var index = rows.unsafe_offset(start_row)
            var direct = (
                count >= 16
                and Int(index[unsafe_offset=count - 1]) - Int(index[unsafe_offset=0]) == count - 1
            )
            var buffered = not direct and count >= 24 and end - start >= 4
            if direct or buffered:
                var tail = y.unsafe_offset(Int(index[unsafe_offset=0])) if direct else scratch
                if buffered:
                    for i in range(count):
                        tail[unsafe_offset=i] = y[unsafe_offset=Int(index[unsafe_offset=i])]
                var j = start
                while j + 4 <= end:
                    _update_columns[4](
                        tail,
                        factor.unsafe_offset(col_start[unsafe_offset=j] - j + end),
                        factor.unsafe_offset(col_start[unsafe_offset=j + 1] - (j + 1) + end),
                        factor.unsafe_offset(col_start[unsafe_offset=j + 2] - (j + 2) + end),
                        factor.unsafe_offset(col_start[unsafe_offset=j + 3] - (j + 3) + end),
                        count,
                        -y[unsafe_offset=j],
                        -y[unsafe_offset=j + 1],
                        -y[unsafe_offset=j + 2],
                        -y[unsafe_offset=j + 3],
                    )
                    j += 4
                while j < end:
                    var external = factor.unsafe_offset(col_start[unsafe_offset=j] - j + end)
                    _update_columns[1](
                        tail,
                        external,
                        external,
                        external,
                        external,
                        count,
                        -y[unsafe_offset=j],
                        0.0,
                        0.0,
                        0.0,
                    )
                    j += 1
                if buffered:
                    for i in range(count):
                        y[unsafe_offset=Int(index[unsafe_offset=i])] = tail[unsafe_offset=i]
            else:
                for j in range(start, end):
                    var pivot_rhs = y[unsafe_offset=j]
                    var external = factor.unsafe_offset(col_start[unsafe_offset=j] - j + end)
                    for i in range(count):
                        y[unsafe_offset=Int(index[unsafe_offset=i])] -= (
                            external[unsafe_offset=i] * pivot_rhs
                        )

        if self._parallel_backward:
            self._backward_parallel(y)
        else:
            for s in range(self.supernode_count() - 1, -1, -1):
                _backward_panel(factor, col_start, panels, row_ptr, rows, y, scratch, s)
        for i in range(n):
            output[unsafe_offset=order[unsafe_offset=i]] = y[unsafe_offset=i]

    def _forward_parallel(mut self, y: Pointer[Float64, MutUntrackedOrigin]):
        # Workers take DAG nodes bottom up, starting from the childless ones.
        var num_dag = len(self._dag_panel)
        var state = _ForwardState(
            self._factor_data(),
            unsafe_untrack(self._col_start.unsafe_ptr()),
            unsafe_untrack(self._panel_start.unsafe_ptr()),
            unsafe_untrack(self._panel_row_ptr.unsafe_ptr()),
            unsafe_untrack(self._panel_rows.unsafe_ptr()),
            unsafe_untrack(self._updates_ptr.unsafe_ptr()),
            unsafe_untrack(self._updates.unsafe_ptr()),
            y,
            unsafe_untrack(self._solve_tail.unsafe_ptr()),
            self._max_front,
            unsafe_untrack(self._forward_post.unsafe_ptr()),
            unsafe_untrack(self._forward_local.unsafe_ptr()),
            unsafe_untrack(self._dag_panel.unsafe_ptr()),
            unsafe_untrack(self._dag_post_begin.unsafe_ptr()),
            unsafe_untrack(self._dag_post_end.unsafe_ptr()),
            unsafe_untrack(self._dag_parent.unsafe_ptr()),
            unsafe_untrack(self._forward_chunk_ptr.unsafe_ptr()),
            unsafe_untrack(self._forward_chunk_node.unsafe_ptr()),
            unsafe_untrack(self._forward_chunk_cut.unsafe_ptr()),
            unsafe_untrack(self._forward_deps.unsafe_ptr()),
            unsafe_untrack(self._forward_stack.unsafe_ptr()),
            num_dag,
            ldlt_wait[LDLT_MAILBOX_POLL_NS](self._tuning.mailbox_poll_ns),
        )
        for u in range(num_dag):
            var children = self._dag_child_ptr[u + 1] - self._dag_child_ptr[u]
            state.deps[unsafe_offset=u] = Int32(children)
            if children == 0:
                state.stack[unsafe_offset=state.stack_size] = Int32(u)
                state.stack_size += 1
        _dispatch(
            self._pool.slots,
            min(self._threads, self._active_threads),
            _forward_worker,
            Pointer(to=state).unsafe_bitcast[UInt8](),
        )

    def _backward_parallel(mut self, y: Pointer[Float64, MutUntrackedOrigin]):
        # After the serial forward pass, workers take DAG nodes top down.
        var num_dag = len(self._dag_panel)
        var state = _SolveState(
            self._factor_data(),
            unsafe_untrack(self._col_start.unsafe_ptr()),
            unsafe_untrack(self._panel_start.unsafe_ptr()),
            unsafe_untrack(self._panel_row_ptr.unsafe_ptr()),
            unsafe_untrack(self._panel_rows.unsafe_ptr()),
            y,
            unsafe_untrack(self._solve_tail.unsafe_ptr()),
            self._max_front,
            unsafe_untrack(self._panel_post.unsafe_ptr()),
            unsafe_untrack(self._dag_panel.unsafe_ptr()),
            unsafe_untrack(self._dag_post_begin.unsafe_ptr()),
            unsafe_untrack(self._dag_post_end.unsafe_ptr()),
            unsafe_untrack(self._dag_child_ptr.unsafe_ptr()),
            unsafe_untrack(self._dag_children.unsafe_ptr()),
            unsafe_untrack(self._solve_stack.unsafe_ptr()),
            num_dag,
            ldlt_wait[LDLT_MAILBOX_POLL_NS](self._tuning.mailbox_poll_ns),
        )
        for u in range(num_dag):
            if self._dag_parent[u] < 0:
                state.stack[unsafe_offset=state.stack_size] = Int32(u)
                state.stack_size += 1
        _dispatch(
            self._pool.slots,
            min(self._threads, self._active_threads),
            _solve_worker,
            Pointer(to=state).unsafe_bitcast[UInt8](),
        )

    def has_fp32_factor(self) -> Bool:
        return self._factor32_valid and self._valid

    def invalidate_fp32_factor(mut self):
        self._factor32_valid = False

    def refresh_fp32_factor(
        mut self,
        col_start_in: List[Int],
        values_in: List[Float64],
        quantize: Optional[Bool] = None,
    ):
        """Build an equilibrated Float32 copy of L and D from the current FP64 factor.

        With S = diag(1 / sqrt(|A_ii|)), A_tilde = S A S = L_tilde D_tilde L_tilde^T
        has L_tilde_ij = (S_i / S_j) L_ij and D_tilde_jj = S_j^2 D_jj, keeping
        every Float32 entry O(1) even across 1e12 stiffness ratios.
        """
        self._factor32_valid = False
        if not self._valid or self._mode != SparseFactorMode.Supernodal:
            return
        var n = len(self._order)
        if n == 0 or len(col_start_in) < n:
            return
        if len(self._equil_scale) != n:
            self._equil_scale.resize(n, 1.0)
            self._equil_scale_perm.resize(n, 1.0)
        for i in range(n):
            var d = abs(values_in[col_start_in[i]])
            self._equil_scale[i] = 1.0 / sqrt(d) if (d > 0.0 and isfinite(d)) else 1.0
        for k in range(n):
            self._equil_scale_perm[k] = self._equil_scale[self._order[k]]

        var nnz = self._col_start[n]
        var use_q16 = quantize.value() if quantize else (getenv("STRUT_LDLT_FP32_QUANT") != "0")
        self._factor_is_q16 = use_q16
        if len(self._work32) != n:
            resize_huge(self._work32, n, Float32(0.0))
        var tail_len = max(self._active_threads, 1) * max(self._max_front, 1)
        if len(self._solve_tail32) < tail_len:
            self._solve_tail32.resize(tail_len, Float32(0.0))

        var num_panels = self.supernode_count()
        var workers = min(max(self._threads, 1), max(num_panels, 1))
        var failed = List[UInt8](length=workers, fill=0)
        var failed_ptr = unsafe_untrack(failed.unsafe_ptr())
        var factor64 = self._factor_data()
        var col_start = unsafe_untrack(self._col_start.unsafe_ptr())
        var panels = unsafe_untrack(self._panel_start.unsafe_ptr())
        var row_ptr = unsafe_untrack(self._panel_row_ptr.unsafe_ptr())
        var rows = unsafe_untrack(self._panel_rows.unsafe_ptr())
        var s_perm = unsafe_untrack(self._equil_scale_perm.unsafe_ptr())

        if use_q16:
            if len(self._factor_q16) != nnz:
                resize_huge(self._factor_q16, nnz, Int16(0))
            if len(self._inv_diag_q16) != n:
                self._inv_diag_q16.resize(n, Float32(1.0))
            if len(self._col_scale_q16) != n:
                self._col_scale_q16.resize(n, Float32(1.0))
            var factor_q16 = unsafe_untrack(self._factor_q16.unsafe_ptr())
            var inv_diag = unsafe_untrack(self._inv_diag_q16.unsafe_ptr())
            var col_scale = unsafe_untrack(self._col_scale_q16.unsafe_ptr())

            def quant_panels(worker: Int) {imm}:
                var s0 = (num_panels * worker) // workers
                var s1 = (num_panels * (worker + 1)) // workers
                for s in range(s0, s1):
                    var start = panels[unsafe_offset=s]
                    var end = panels[unsafe_offset=s + 1]
                    var start_row = row_ptr[unsafe_offset=s]
                    var count = row_ptr[unsafe_offset=s + 1] - start_row
                    for j in range(start, end):
                        var sj = s_perm[unsafe_offset=j]
                        var inv_sj = 1.0 / sj
                        var c0 = col_start[unsafe_offset=j]
                        var d_tilde = sj * sj * factor64[unsafe_offset=c0]
                        if not isfinite(d_tilde) or d_tilde == 0.0:
                            failed_ptr[unsafe_offset=worker] = 1
                            return
                        var inv_d = Float32(1.0 / d_tilde)
                        if not isfinite(Float64(inv_d)) or inv_d == Float32(0.0):
                            failed_ptr[unsafe_offset=worker] = 1
                            return
                        inv_diag[unsafe_offset=j] = inv_d
                        var base = c0 - j
                        var max_abs = 0.0
                        for i in range(j + 1, end):
                            var a = abs(
                                (s_perm[unsafe_offset=i] * inv_sj)
                                * factor64[unsafe_offset=base + i]
                            )
                            if a > max_abs:
                                max_abs = a
                        var ext_base = base + end
                        for k in range(count):
                            var row = Int(rows[unsafe_offset=start_row + k])
                            var a = abs(
                                (s_perm[unsafe_offset=row] * inv_sj)
                                * factor64[unsafe_offset=ext_base + k]
                            )
                            if a > max_abs:
                                max_abs = a
                        if not isfinite(max_abs):
                            failed_ptr[unsafe_offset=worker] = 1
                            return
                        var cs = max_abs / 32767.0 if max_abs > 0.0 else 1.0
                        var inv_cs = 1.0 / cs
                        col_scale[unsafe_offset=j] = Float32(cs)
                        factor_q16[unsafe_offset=c0] = Int16(0)
                        for i in range(j + 1, end):
                            var v = (
                                (s_perm[unsafe_offset=i] * inv_sj)
                                * factor64[unsafe_offset=base + i]
                                * inv_cs
                            )
                            var qi = Int(v + 0.5) if v >= 0.0 else Int(v - 0.5)
                            factor_q16[unsafe_offset=base + i] = Int16(max(-32767, min(32767, qi)))
                        for k in range(count):
                            var row = Int(rows[unsafe_offset=start_row + k])
                            var v = (
                                (s_perm[unsafe_offset=row] * inv_sj)
                                * factor64[unsafe_offset=ext_base + k]
                                * inv_cs
                            )
                            var qi = Int(v + 0.5) if v >= 0.0 else Int(v - 0.5)
                            factor_q16[unsafe_offset=ext_base + k] = Int16(
                                max(-32767, min(32767, qi))
                            )

            strut_parallelize(quant_panels, workers)
            var ok = True
            for w in range(workers):
                if failed[w] != 0:
                    ok = False
            self._factor32_valid = ok
            return

        if len(self._factor32) != nnz:
            resize_huge(self._factor32, nnz, Float32(0.0))
        var factor32 = unsafe_untrack(self._factor32.unsafe_ptr())

        def cast_panels(worker: Int) {imm}:
            var s0 = (num_panels * worker) // workers
            var s1 = (num_panels * (worker + 1)) // workers
            for s in range(s0, s1):
                var start = panels[unsafe_offset=s]
                var end = panels[unsafe_offset=s + 1]
                var start_row = row_ptr[unsafe_offset=s]
                var count = row_ptr[unsafe_offset=s + 1] - start_row
                for j in range(start, end):
                    var sj = s_perm[unsafe_offset=j]
                    var inv_sj = 1.0 / sj
                    var c0 = col_start[unsafe_offset=j]
                    var d_tilde = Float32(sj * sj * factor64[unsafe_offset=c0])
                    if not isfinite(Float64(d_tilde)) or d_tilde == Float32(0.0):
                        failed_ptr[unsafe_offset=worker] = 1
                        return
                    factor32[unsafe_offset=c0] = d_tilde
                    var base = c0 - j
                    for i in range(j + 1, end):
                        var v = Float32(
                            (s_perm[unsafe_offset=i] * inv_sj) * factor64[unsafe_offset=base + i]
                        )
                        if not isfinite(Float64(v)):
                            failed_ptr[unsafe_offset=worker] = 1
                            return
                        factor32[unsafe_offset=base + i] = v
                    var ext_base = base + end
                    for k in range(count):
                        var row = Int(rows[unsafe_offset=start_row + k])
                        var v = Float32(
                            (s_perm[unsafe_offset=row] * inv_sj)
                            * factor64[unsafe_offset=ext_base + k]
                        )
                        if not isfinite(Float64(v)):
                            failed_ptr[unsafe_offset=worker] = 1
                            return
                        factor32[unsafe_offset=ext_base + k] = v

        strut_parallelize(cast_panels, workers)
        var ok = True
        for w in range(workers):
            if failed[w] != 0:
                ok = False
        self._factor32_valid = ok

    def _forward_parallel_f32(mut self, y: Pointer[Float32, MutUntrackedOrigin]):
        var num_dag = len(self._dag_panel)
        var state = _ForwardState[DType.float32](
            unsafe_untrack(self._factor32.unsafe_ptr()),
            unsafe_untrack(self._col_start.unsafe_ptr()),
            unsafe_untrack(self._panel_start.unsafe_ptr()),
            unsafe_untrack(self._panel_row_ptr.unsafe_ptr()),
            unsafe_untrack(self._panel_rows.unsafe_ptr()),
            unsafe_untrack(self._updates_ptr.unsafe_ptr()),
            unsafe_untrack(self._updates.unsafe_ptr()),
            y,
            unsafe_untrack(self._solve_tail32.unsafe_ptr()),
            self._max_front,
            unsafe_untrack(self._forward_post.unsafe_ptr()),
            unsafe_untrack(self._forward_local.unsafe_ptr()),
            unsafe_untrack(self._dag_panel.unsafe_ptr()),
            unsafe_untrack(self._dag_post_begin.unsafe_ptr()),
            unsafe_untrack(self._dag_post_end.unsafe_ptr()),
            unsafe_untrack(self._dag_parent.unsafe_ptr()),
            unsafe_untrack(self._forward_chunk_ptr.unsafe_ptr()),
            unsafe_untrack(self._forward_chunk_node.unsafe_ptr()),
            unsafe_untrack(self._forward_chunk_cut.unsafe_ptr()),
            unsafe_untrack(self._forward_deps.unsafe_ptr()),
            unsafe_untrack(self._forward_stack.unsafe_ptr()),
            num_dag,
            ldlt_wait[LDLT_MAILBOX_POLL_NS](self._tuning.mailbox_poll_ns),
        )
        for u in range(num_dag):
            var children = self._dag_child_ptr[u + 1] - self._dag_child_ptr[u]
            state.deps[unsafe_offset=u] = Int32(children)
            if children == 0:
                state.stack[unsafe_offset=state.stack_size] = Int32(u)
                state.stack_size += 1
        _dispatch(
            self._pool.slots,
            min(self._threads, self._active_threads),
            _forward_worker_f32,
            Pointer(to=state).unsafe_bitcast[UInt8](),
        )

    def _backward_parallel_f32(mut self, y: Pointer[Float32, MutUntrackedOrigin]):
        var num_dag = len(self._dag_panel)
        var state = _SolveState[DType.float32](
            unsafe_untrack(self._factor32.unsafe_ptr()),
            unsafe_untrack(self._col_start.unsafe_ptr()),
            unsafe_untrack(self._panel_start.unsafe_ptr()),
            unsafe_untrack(self._panel_row_ptr.unsafe_ptr()),
            unsafe_untrack(self._panel_rows.unsafe_ptr()),
            y,
            unsafe_untrack(self._solve_tail32.unsafe_ptr()),
            self._max_front,
            unsafe_untrack(self._panel_post.unsafe_ptr()),
            unsafe_untrack(self._dag_panel.unsafe_ptr()),
            unsafe_untrack(self._dag_post_begin.unsafe_ptr()),
            unsafe_untrack(self._dag_post_end.unsafe_ptr()),
            unsafe_untrack(self._dag_child_ptr.unsafe_ptr()),
            unsafe_untrack(self._dag_children.unsafe_ptr()),
            unsafe_untrack(self._solve_stack.unsafe_ptr()),
            num_dag,
            ldlt_wait[LDLT_MAILBOX_POLL_NS](self._tuning.mailbox_poll_ns),
        )
        for u in range(num_dag):
            if self._dag_parent[u] < 0:
                state.stack[unsafe_offset=state.stack_size] = Int32(u)
                state.stack_size += 1
        _dispatch(
            self._pool.slots,
            min(self._threads, self._active_threads),
            _solve_worker_f32,
            Pointer(to=state).unsafe_bitcast[UInt8](),
        )

    def _forward_parallel_q16(mut self, y: Pointer[Float32, MutUntrackedOrigin]):
        var num_dag = len(self._dag_panel)
        var state = _ForwardStateQ16(
            unsafe_untrack(self._factor_q16.unsafe_ptr()),
            unsafe_untrack(self._col_scale_q16.unsafe_ptr()),
            unsafe_untrack(self._col_start.unsafe_ptr()),
            unsafe_untrack(self._panel_start.unsafe_ptr()),
            unsafe_untrack(self._panel_row_ptr.unsafe_ptr()),
            unsafe_untrack(self._panel_rows.unsafe_ptr()),
            unsafe_untrack(self._updates_ptr.unsafe_ptr()),
            unsafe_untrack(self._updates.unsafe_ptr()),
            y,
            unsafe_untrack(self._solve_tail32.unsafe_ptr()),
            self._max_front,
            unsafe_untrack(self._forward_post.unsafe_ptr()),
            unsafe_untrack(self._forward_local.unsafe_ptr()),
            unsafe_untrack(self._dag_panel.unsafe_ptr()),
            unsafe_untrack(self._dag_post_begin.unsafe_ptr()),
            unsafe_untrack(self._dag_post_end.unsafe_ptr()),
            unsafe_untrack(self._dag_parent.unsafe_ptr()),
            unsafe_untrack(self._forward_chunk_ptr.unsafe_ptr()),
            unsafe_untrack(self._forward_chunk_node.unsafe_ptr()),
            unsafe_untrack(self._forward_chunk_cut.unsafe_ptr()),
            unsafe_untrack(self._forward_deps.unsafe_ptr()),
            unsafe_untrack(self._forward_stack.unsafe_ptr()),
            num_dag,
            ldlt_wait[LDLT_MAILBOX_POLL_NS](self._tuning.mailbox_poll_ns),
        )
        for u in range(num_dag):
            var children = self._dag_child_ptr[u + 1] - self._dag_child_ptr[u]
            state.deps[unsafe_offset=u] = Int32(children)
            if children == 0:
                state.stack[unsafe_offset=state.stack_size] = Int32(u)
                state.stack_size += 1
        _dispatch(
            self._pool.slots,
            min(self._threads, self._active_threads),
            _forward_worker_q16,
            Pointer(to=state).unsafe_bitcast[UInt8](),
        )

    def _backward_parallel_q16(mut self, y: Pointer[Float32, MutUntrackedOrigin]):
        var num_dag = len(self._dag_panel)
        var state = _SolveStateQ16(
            unsafe_untrack(self._factor_q16.unsafe_ptr()),
            unsafe_untrack(self._inv_diag_q16.unsafe_ptr()),
            unsafe_untrack(self._col_scale_q16.unsafe_ptr()),
            unsafe_untrack(self._col_start.unsafe_ptr()),
            unsafe_untrack(self._panel_start.unsafe_ptr()),
            unsafe_untrack(self._panel_row_ptr.unsafe_ptr()),
            unsafe_untrack(self._panel_rows.unsafe_ptr()),
            y,
            unsafe_untrack(self._solve_tail32.unsafe_ptr()),
            self._max_front,
            unsafe_untrack(self._panel_post.unsafe_ptr()),
            unsafe_untrack(self._dag_panel.unsafe_ptr()),
            unsafe_untrack(self._dag_post_begin.unsafe_ptr()),
            unsafe_untrack(self._dag_post_end.unsafe_ptr()),
            unsafe_untrack(self._dag_child_ptr.unsafe_ptr()),
            unsafe_untrack(self._dag_children.unsafe_ptr()),
            unsafe_untrack(self._solve_stack.unsafe_ptr()),
            num_dag,
            ldlt_wait[LDLT_MAILBOX_POLL_NS](self._tuning.mailbox_poll_ns),
        )
        for u in range(num_dag):
            if self._dag_parent[u] < 0:
                state.stack[unsafe_offset=state.stack_size] = Int32(u)
                state.stack_size += 1
        _dispatch(
            self._pool.slots,
            min(self._threads, self._active_threads),
            _solve_worker_q16,
            Pointer(to=state).unsafe_bitcast[UInt8](),
        )

    def _solve_q16_single_ptr(
        mut self,
        b: Pointer[Float64, ImmUntrackedOrigin],
        output: Pointer[Float64, MutUntrackedOrigin],
    ):
        var n = len(self._order)
        var order = self._order.unsafe_ptr()
        var col_start = self._col_start.unsafe_ptr()
        var panels = self._panel_start.unsafe_ptr()
        var row_ptr = self._panel_row_ptr.unsafe_ptr()
        var rows = unsafe_untrack(self._panel_rows.unsafe_ptr())
        var factor = unsafe_untrack(self._factor_q16.unsafe_ptr())
        var inv_diag = unsafe_untrack(self._inv_diag_q16.unsafe_ptr())
        var col_scale = unsafe_untrack(self._col_scale_q16.unsafe_ptr())
        var y = unsafe_untrack(self._work32.unsafe_ptr())
        var scratch = unsafe_untrack(self._solve_tail32.unsafe_ptr())
        for i in range(n):
            y[unsafe_offset=i] = Float32(b[unsafe_offset=order[unsafe_offset=i]])
        var serial_end = 0
        if self._parallel_forward:
            self._forward_parallel_q16(y)
        else:
            serial_end = self.supernode_count()
        for s in range(serial_end):
            var count = row_ptr[unsafe_offset=s + 1] - row_ptr[unsafe_offset=s]
            _forward_panel_q16(
                factor, col_scale, col_start, panels, row_ptr, rows, y, scratch, s, count
            )

        if self._parallel_backward:
            self._backward_parallel_q16(y)
        else:
            for s in range(self.supernode_count() - 1, -1, -1):
                _backward_panel_q16(
                    factor, inv_diag, col_scale, col_start, panels, row_ptr, rows, y, scratch, s
                )
        for i in range(n):
            output[unsafe_offset=order[unsafe_offset=i]] = Float64(y[unsafe_offset=i])

    def _solve_fp32_single_ptr(
        mut self,
        b: Pointer[Float64, ImmUntrackedOrigin],
        output: Pointer[Float64, MutUntrackedOrigin],
    ):
        if self._factor_is_q16:
            self._solve_q16_single_ptr(b, output)
            return
        var n = len(self._order)
        var order = self._order.unsafe_ptr()
        var col_start = self._col_start.unsafe_ptr()
        var panels = self._panel_start.unsafe_ptr()
        var row_ptr = self._panel_row_ptr.unsafe_ptr()
        var rows = unsafe_untrack(self._panel_rows.unsafe_ptr())
        var factor = unsafe_untrack(self._factor32.unsafe_ptr())
        var y = unsafe_untrack(self._work32.unsafe_ptr())
        var scratch = unsafe_untrack(self._solve_tail32.unsafe_ptr())
        for i in range(n):
            y[unsafe_offset=i] = Float32(b[unsafe_offset=order[unsafe_offset=i]])
        var serial_end = 0
        if self._parallel_forward:
            self._forward_parallel_f32(y)
        else:
            serial_end = self.supernode_count()
        for s in range(serial_end):
            var start = panels[unsafe_offset=s]
            var end = panels[unsafe_offset=s + 1]
            var start_row = row_ptr[unsafe_offset=s]
            var count = row_ptr[unsafe_offset=s + 1] - start_row
            for j in range(start, end):
                var pivot_rhs = y[unsafe_offset=j]
                var base = col_start[unsafe_offset=j] - j
                for i in range(j + 1, end):
                    y[unsafe_offset=i] -= factor[unsafe_offset=base + i] * pivot_rhs
            if count == 0:
                continue
            var index = rows.unsafe_offset(start_row)
            var direct = (
                count >= 16
                and Int(index[unsafe_offset=count - 1]) - Int(index[unsafe_offset=0]) == count - 1
            )
            var buffered = not direct and count >= 24 and end - start >= 4
            if direct or buffered:
                var tail = y.unsafe_offset(Int(index[unsafe_offset=0])) if direct else scratch
                if buffered:
                    for i in range(count):
                        tail[unsafe_offset=i] = y[unsafe_offset=Int(index[unsafe_offset=i])]
                var j = start
                while j + 4 <= end:
                    _update_columns[4, DType.float32](
                        tail,
                        factor.unsafe_offset(col_start[unsafe_offset=j] - j + end),
                        factor.unsafe_offset(col_start[unsafe_offset=j + 1] - (j + 1) + end),
                        factor.unsafe_offset(col_start[unsafe_offset=j + 2] - (j + 2) + end),
                        factor.unsafe_offset(col_start[unsafe_offset=j + 3] - (j + 3) + end),
                        count,
                        -y[unsafe_offset=j],
                        -y[unsafe_offset=j + 1],
                        -y[unsafe_offset=j + 2],
                        -y[unsafe_offset=j + 3],
                    )
                    j += 4
                while j < end:
                    var external = factor.unsafe_offset(col_start[unsafe_offset=j] - j + end)
                    _update_columns[1, DType.float32](
                        tail,
                        external,
                        external,
                        external,
                        external,
                        count,
                        -y[unsafe_offset=j],
                        Float32(0.0),
                        Float32(0.0),
                        Float32(0.0),
                    )
                    j += 1
                if buffered:
                    for i in range(count):
                        y[unsafe_offset=Int(index[unsafe_offset=i])] = tail[unsafe_offset=i]
            else:
                for j in range(start, end):
                    var pivot_rhs = y[unsafe_offset=j]
                    var external = factor.unsafe_offset(col_start[unsafe_offset=j] - j + end)
                    for i in range(count):
                        y[unsafe_offset=Int(index[unsafe_offset=i])] -= (
                            external[unsafe_offset=i] * pivot_rhs
                        )

        if self._parallel_backward:
            self._backward_parallel_f32(y)
        else:
            for s in range(self.supernode_count() - 1, -1, -1):
                _backward_panel[DType.float32](
                    factor, col_start, panels, row_ptr, rows, y, scratch, s
                )
        for i in range(n):
            output[unsafe_offset=order[unsafe_offset=i]] = Float64(y[unsafe_offset=i])

    def _gmres_spmv_equil(
        self,
        row_start: List[Int],
        col_index: List[Int],
        compact_columns: List[UInt32],
        values: List[Float64],
        z_in: Pointer[Float64, ImmUntrackedOrigin],
        w_out: Pointer[Float64, MutUntrackedOrigin],
        tmp: Pointer[Float64, MutUntrackedOrigin],
    ):
        var n = len(self._order)
        var nnz = len(values)
        var scale = unsafe_untrack(self._equil_scale.unsafe_ptr())
        var rs = unsafe_untrack(row_start.unsafe_ptr())
        var vals = unsafe_untrack(values.unsafe_ptr())
        var use_compact = len(compact_columns) == nnz
        var cols32 = unsafe_untrack(compact_columns.unsafe_ptr())
        var cols64 = unsafe_untrack(col_index.unsafe_ptr())
        var workers = max(1, min(self._threads, bulk_workers(nnz)))
        if workers > 1 and n >= 16384:

            def scale_tmp(worker: Int) {imm}:
                var i0 = bulk_begin(n, worker, workers)
                var i1 = bulk_begin(n, worker + 1, workers)
                _gmres_mul_vec(
                    tmp.unsafe_offset(i0),
                    scale.unsafe_offset(i0),
                    z_in.unsafe_offset(i0),
                    i1 - i0,
                )

            strut_parallelize(scale_tmp, workers)
        else:
            _gmres_mul_vec(tmp, scale, z_in, n)

        comptime prefetch_nta = PrefetchOptions().for_read().to_data_cache().no_locality()

        def spmv(worker: Int) {imm}:
            var r0 = bulk_begin(n, worker, workers)
            var r1 = bulk_begin(n, worker + 1, workers)
            if use_compact:
                for i in range(r0, r1):
                    var s0 = rs[unsafe_offset=i]
                    var s1 = rs[unsafe_offset=i + 1]
                    if s0 + 48 < nnz:
                        prefetch[prefetch_nta](vals.unsafe_offset(s0 + 32))
                        prefetch[prefetch_nta](vals.unsafe_offset(s0 + 40))
                        prefetch[prefetch_nta](vals.unsafe_offset(s0 + 48))
                        prefetch[prefetch_nta](cols32.unsafe_offset(s0 + 32))
                        prefetch[prefetch_nta](cols32.unsafe_offset(s0 + 48))
                    var acc = 0.0
                    for s in range(s0, s1):
                        acc += (
                            vals[unsafe_offset=s] * tmp[unsafe_offset=Int(cols32[unsafe_offset=s])]
                        )
                    w_out[unsafe_offset=i] = scale[unsafe_offset=i] * acc
            else:
                for i in range(r0, r1):
                    var s0 = rs[unsafe_offset=i]
                    var s1 = rs[unsafe_offset=i + 1]
                    if s0 + 48 < nnz:
                        prefetch[prefetch_nta](vals.unsafe_offset(s0 + 32))
                        prefetch[prefetch_nta](vals.unsafe_offset(s0 + 40))
                    var acc = 0.0
                    for s in range(s0, s1):
                        acc += vals[unsafe_offset=s] * tmp[unsafe_offset=cols64[unsafe_offset=s]]
                    w_out[unsafe_offset=i] = scale[unsafe_offset=i] * acc

        strut_parallelize(spmv, workers)

    def _gmres_spmv_equil_sym(
        mut self,
        lo_row_start: List[Int],
        lo_col: List[UInt32],
        lo_val: List[Float64],
        diag_val: List[Float64],
        chunk_rows: List[Int],
        z_in: Pointer[Float64, ImmUntrackedOrigin],
        w_out: Pointer[Float64, MutUntrackedOrigin],
        tmp: Pointer[Float64, MutUntrackedOrigin],
    ):
        """Deterministic symmetric lower-triangle equilibrated FP64 SpMV.

        Accumulates strict-lower + upper-transpose products into `GMRES_SYM_SPMV_CHUNKS`
        fixed row chunks and reduces in fixed chunk order, so results are bit-identical
        across thread counts while reading half the matrix bytes of full CSR.
        """
        var n = len(self._order)
        var lo_nnz = len(lo_val)
        var scale = unsafe_untrack(self._equil_scale.unsafe_ptr())
        var lo_rs = unsafe_untrack(lo_row_start.unsafe_ptr())
        var cols = unsafe_untrack(lo_col.unsafe_ptr())
        var vals = unsafe_untrack(lo_val.unsafe_ptr())
        var diag = unsafe_untrack(diag_val.unsafe_ptr())
        comptime chunks = GMRES_SYM_SPMV_CHUNKS
        comptime prefetch_nta = PrefetchOptions().for_read().to_data_cache().no_locality()

        if len(chunk_rows) != chunks + 1 or n < chunks * 16:
            _gmres_mul_vec(tmp, scale, z_in, n)
            for i in range(n):
                w_out[unsafe_offset=i] = diag[unsafe_offset=i] * tmp[unsafe_offset=i]
            for i in range(n):
                var xi = tmp[unsafe_offset=i]
                var acc = 0.0
                for s in range(lo_rs[unsafe_offset=i], lo_rs[unsafe_offset=i + 1]):
                    var col = Int(cols[unsafe_offset=s])
                    var v = vals[unsafe_offset=s]
                    acc += v * tmp[unsafe_offset=col]
                    w_out[unsafe_offset=col] += v * xi
                w_out[unsafe_offset=i] += acc
            _gmres_mul_vec(w_out, scale, w_out, n)
            return

        if len(self._gmres_sym_y) != chunks * n:
            resize_huge(self._gmres_sym_y, chunks * n, 0.0)
        var sym_y = unsafe_untrack(self._gmres_sym_y.unsafe_ptr())
        var cr = unsafe_untrack(chunk_rows.unsafe_ptr())
        var workers = max(1, min(self._threads, chunks))

        if workers > 1 and n >= 16384:

            def scale_tmp(worker: Int) {imm}:
                var i0 = bulk_begin(n, worker, workers)
                var i1 = bulk_begin(n, worker + 1, workers)
                _gmres_mul_vec(
                    tmp.unsafe_offset(i0),
                    scale.unsafe_offset(i0),
                    z_in.unsafe_offset(i0),
                    i1 - i0,
                )

            strut_parallelize(scale_tmp, workers)
        else:
            _gmres_mul_vec(tmp, scale, z_in, n)

        def accum_chunks(worker: Int) {imm}:
            var c_begin = chunks * worker // workers
            var c_end = chunks * (worker + 1) // workers
            for c in range(c_begin, c_end):
                var r0 = cr[unsafe_offset=c]
                var r1 = cr[unsafe_offset=c + 1]
                var yc = sym_y.unsafe_offset(c * n)
                if r1 > 0:
                    unsafe_memset_zero(yc, r1)
                for i in range(r0, r1):
                    var xi = tmp[unsafe_offset=i]
                    var acc = diag[unsafe_offset=i] * xi
                    var s0 = lo_rs[unsafe_offset=i]
                    var s1 = lo_rs[unsafe_offset=i + 1]
                    if s0 + 40 < lo_nnz:
                        prefetch[prefetch_nta](vals.unsafe_offset(s0 + 24))
                        prefetch[prefetch_nta](vals.unsafe_offset(s0 + 32))
                        prefetch[prefetch_nta](vals.unsafe_offset(s0 + 40))
                        prefetch[prefetch_nta](cols.unsafe_offset(s0 + 32))
                    for s in range(s0, s1):
                        var col = Int(cols[unsafe_offset=s])
                        var v = vals[unsafe_offset=s]
                        acc += v * tmp[unsafe_offset=col]
                        yc[unsafe_offset=col] += v * xi
                    yc[unsafe_offset=i] += acc

        strut_parallelize(accum_chunks, workers)

        comptime width = FLOAT64_SIMD_WIDTH

        def reduce_chunks(worker: Int) {imm}:
            for c0 in range(chunks):
                var r0 = cr[unsafe_offset=c0]
                var r1 = cr[unsafe_offset=c0 + 1]
                var span = r1 - r0
                if span <= 0:
                    continue
                var i0 = r0 + bulk_begin(span, worker, workers, width)
                var i1 = r0 + bulk_begin(span, worker + 1, workers, width)
                var i = i0
                while i + width <= i1:
                    var acc = sym_y.unsafe_offset(c0 * n).unsafe_load[width=width, alignment=1](i)
                    for c in range(c0 + 1, chunks):
                        acc += sym_y.unsafe_offset(c * n).unsafe_load[width=width, alignment=1](i)
                    w_out.unsafe_store[width=width, alignment=1](
                        i, scale.unsafe_load[width=width, alignment=1](i) * acc
                    )
                    i += width
                for k in range(i, i1):
                    var acc = sym_y[unsafe_offset=c0 * n + k]
                    for c in range(c0 + 1, chunks):
                        acc += sym_y[unsafe_offset=c * n + k]
                    w_out[unsafe_offset=k] = scale[unsafe_offset=k] * acc

        strut_parallelize(reduce_chunks, workers)

    def try_solve_gmres_fp32(
        mut self,
        row_start: List[Int],
        col_index: List[Int],
        compact_columns: List[UInt32],
        k_effective: List[Float64],
        rhs: List[Float64],
        mut x: List[Float64],
        max_iters: Int,
        tol: Float64,
    ) -> Tuple[Bool, Int]:
        """Right-preconditioned equilibrated FP64 GMRES with the cached FP32/Int16 LDL^T factor."""
        var empty_i: List[Int] = []
        var empty_u: List[UInt32] = []
        var empty_f: List[Float64] = []
        return self._try_solve_gmres_fp32_impl[False](
            row_start,
            col_index,
            compact_columns,
            k_effective,
            empty_i,
            empty_u,
            empty_f,
            empty_f,
            empty_i,
            rhs,
            x,
            max_iters,
            tol,
        )

    def try_solve_gmres_fp32_sym(
        mut self,
        lo_row_start: List[Int],
        lo_col: List[UInt32],
        lo_val: List[Float64],
        diag_val: List[Float64],
        chunk_rows: List[Int],
        rhs: List[Float64],
        mut x: List[Float64],
        max_iters: Int,
        tol: Float64,
    ) -> Tuple[Bool, Int]:
        """Right-preconditioned equilibrated FP64 GMRES using lower-triangle symmetric SpMV."""
        var empty_i: List[Int] = []
        var empty_u: List[UInt32] = []
        var empty_f: List[Float64] = []
        return self._try_solve_gmres_fp32_impl[True](
            empty_i,
            empty_i,
            empty_u,
            empty_f,
            lo_row_start,
            lo_col,
            lo_val,
            diag_val,
            chunk_rows,
            rhs,
            x,
            max_iters,
            tol,
        )

    def _try_solve_gmres_fp32_impl[
        symmetric: Bool
    ](
        mut self,
        row_start: List[Int],
        col_index: List[Int],
        compact_columns: List[UInt32],
        k_effective: List[Float64],
        lo_row_start: List[Int],
        lo_col: List[UInt32],
        lo_val: List[Float64],
        diag_val: List[Float64],
        chunk_rows: List[Int],
        rhs: List[Float64],
        mut x: List[Float64],
        max_iters: Int,
        tol: Float64,
    ) -> Tuple[Bool, Int]:
        """Shared GMRES core for full CSR and deterministic symmetric lower-triangle CSR.

        Deterministic across thread counts: deterministic parallel FP64 SpMV,
        serial AVX-512 orthogonalization, and deterministic supernodal FP32/Int16 trsv.
        Returns `(converged, iterations_used)`.
        """
        if not self._factor32_valid or not self._valid:
            return (False, 0)
        var n = len(self._order)
        var m = max(1, max_iters)
        if self._gmres_capacity_m < m or len(self._gmres_w) != n:
            resize_huge(self._gmres_v, (m + 1) * n, 0.0)
            resize_huge(self._gmres_z, m * n, 0.0)
            resize_huge(self._gmres_w, n, 0.0)
            resize_huge(self._gmres_tmp, n, 0.0)
            self._gmres_capacity_m = m

        var scale = unsafe_untrack(self._equil_scale.unsafe_ptr())
        var v_base = unsafe_untrack(self._gmres_v.unsafe_ptr())
        var z_base = unsafe_untrack(self._gmres_z.unsafe_ptr())
        var w_ptr = unsafe_untrack(self._gmres_w.unsafe_ptr())
        var tmp_ptr = unsafe_untrack(self._gmres_tmp.unsafe_ptr())
        var b_ptr = unsafe_untrack(rhs.unsafe_ptr())
        var x_ptr = unsafe_untrack(x.unsafe_ptr())

        # v_0 = S * b
        _gmres_mul_vec(v_base, scale, b_ptr, n)
        var beta = sqrt(_gmres_dot(v_base, v_base, n))
        if not isfinite(beta):
            return (False, 0)
        if beta == 0.0:
            unsafe_memset_zero(x_ptr, n)
            return (True, 0)
        var inv_beta = 1.0 / beta
        _gmres_scale_copy(v_base, v_base, inv_beta, n)

        var H = List[Float64](length=(m + 1) * m, fill=0.0)
        var g = List[Float64](length=m + 1, fill=0.0)
        var cs = List[Float64](length=m, fill=0.0)
        var sn = List[Float64](length=m, fill=0.0)
        g[0] = beta

        for j in range(m):
            var vj = v_base.unsafe_offset(j * n)
            var zj = z_base.unsafe_offset(j * n)
            self._solve_fp32_single_ptr(vj, zj)
            comptime if symmetric:
                self._gmres_spmv_equil_sym(
                    lo_row_start, lo_col, lo_val, diag_val, chunk_rows, zj, w_ptr, tmp_ptr
                )
            else:
                self._gmres_spmv_equil(
                    row_start, col_index, compact_columns, k_effective, zj, w_ptr, tmp_ptr
                )

            # Two-pass Modified Gram-Schmidt for full FP64 orthogonality.
            for _ in range(2):
                for i in range(j + 1):
                    var vi = v_base.unsafe_offset(i * n)
                    var hij = _gmres_dot(w_ptr, vi, n)
                    H[i * m + j] += hij
                    _gmres_axpy(w_ptr, vi, -hij, n)

            var h_next = sqrt(_gmres_dot(w_ptr, w_ptr, n))
            H[(j + 1) * m + j] = h_next
            if not isfinite(h_next):
                return (False, j + 1)
            if h_next > 0.0:
                var inv_h = 1.0 / h_next
                var v_next = v_base.unsafe_offset((j + 1) * n)
                _gmres_scale_copy(v_next, w_ptr, inv_h, n)

            # Apply previous Givens rotations to column j.
            for i in range(j):
                var t = cs[i] * H[i * m + j] + sn[i] * H[(i + 1) * m + j]
                H[(i + 1) * m + j] = -sn[i] * H[i * m + j] + cs[i] * H[(i + 1) * m + j]
                H[i * m + j] = t

            var a = H[j * m + j]
            var b = H[(j + 1) * m + j]
            var r = sqrt(a * a + b * b)
            if r == 0.0 or not isfinite(r):
                return (False, j + 1)
            cs[j] = a / r
            sn[j] = b / r
            H[j * m + j] = r
            H[(j + 1) * m + j] = 0.0
            g[j + 1] = -sn[j] * g[j]
            g[j] = cs[j] * g[j]

            var rel = abs(g[j + 1]) / beta
            if rel <= tol or h_next == 0.0:
                var k = j + 1
                var y = List[Float64](length=k, fill=0.0)
                var y_sq = 0.0
                for row in range(k - 1, -1, -1):
                    var rhs_val = g[row]
                    for col in range(row + 1, k):
                        rhs_val -= H[row * m + col] * y[col]
                    var diag = H[row * m + row]
                    if diag == 0.0 or not isfinite(diag):
                        return (False, k)
                    var yv = rhs_val / diag
                    y[row] = yv
                    y_sq += yv * yv

                unsafe_memset_zero(w_ptr, n)
                for col in range(k):
                    _gmres_axpy(w_ptr, z_base.unsafe_offset(col * n), y[col], n)
                _gmres_mul_vec(x_ptr, scale, w_ptr, n)
                var spread = 0.0
                for i in range(n):
                    var xi = x_ptr[unsafe_offset=i]
                    spread += xi - xi
                if spread != 0.0:
                    return (False, k)

                # With 2-pass FP64 MGS over <= 10 Krylov vectors, the Givens residual
                # matches the true FP64 residual to ~1e-15 * ||y|| / beta unless H is
                # poorly conditioned or tol is near roundoff. Skip the extra SpMV when safe.
                var y_norm = sqrt(y_sq)
                if k <= 10 and tol >= 1.0e-9 and h_next > 0.0 and y_norm <= 1.0e3 * beta:
                    return (True, k)

                # Verify true FP64 equilibrated residual: ||S(b - A x)||_2 / ||S b||_2.
                # z_in is fully consumed into tmp_ptr before w_out is written.
                comptime if symmetric:
                    self._gmres_spmv_equil_sym(
                        lo_row_start, lo_col, lo_val, diag_val, chunk_rows, w_ptr, w_ptr, tmp_ptr
                    )
                else:
                    self._gmres_spmv_equil(
                        row_start, col_index, compact_columns, k_effective, w_ptr, w_ptr, tmp_ptr
                    )
                for i in range(n):
                    w_ptr[unsafe_offset=i] = (
                        scale[unsafe_offset=i] * b_ptr[unsafe_offset=i] - w_ptr[unsafe_offset=i]
                    )
                var true_rel = sqrt(_gmres_dot(w_ptr, w_ptr, n)) / beta
                if isfinite(true_rel) and true_rel <= max(10.0 * tol, 1.0e-12):
                    return (True, k)
                if j + 1 == m:
                    return (False, k)
        return (False, m)

    def solve_block(
        mut self,
        rhs: List[Float64],
        mut x: List[Float64],
        rhs_count: Int,
        rhs_offset: Int = 0,
        x_offset: Int = 0,
    ):
        """Solve `rhs_count` column-major right-hand sides with identical per-RHS arithmetic."""
        var n = len(self._order)
        debug_assert(
            self._valid
            and rhs_count >= 0
            and rhs_offset >= 0
            and x_offset >= 0
            and rhs_offset + rhs_count * n <= len(rhs)
            and x_offset + rhs_count * n <= len(x),
            "invalid sparse LDLT block solve",
        )
        var b_ptr = unsafe_untrack(rhs.unsafe_ptr()).unsafe_offset(rhs_offset)
        var x_ptr = unsafe_untrack(x.unsafe_ptr()).unsafe_offset(x_offset)
        var done = 0
        while n > 0 and done < rhs_count:
            var rem = rhs_count - done
            if rem == 1:
                self._solve_single_ptr(b_ptr.unsafe_offset(done * n), x_ptr.unsafe_offset(done * n))
                done += 1
            elif rem <= 4:
                self._solve_block_fixed[4](
                    b_ptr.unsafe_offset(done * n), x_ptr.unsafe_offset(done * n), rem
                )
                done += rem
            else:
                var batch = min(8, rem)
                self._solve_block_fixed[8](
                    b_ptr.unsafe_offset(done * n), x_ptr.unsafe_offset(done * n), batch
                )
                done += batch
        # Leave the trace records of `rhs_count` single solves, so a replay
        # still covers every right-hand side that block Lanczos solves.
        self._trace.solutions(rhs, x, n, rhs_count, rhs_offset, x_offset)

    def _solve_block_fixed[
        nrhs: Int
    ](
        mut self,
        b: Pointer[Float64, ImmUntrackedOrigin],
        output: Pointer[Float64, MutUntrackedOrigin],
        active: Int,
    ):
        comptime Vec = SIMD[DType.float64, nrhs]
        var n = len(self._order)
        if len(self._work_block) < n * nrhs:
            self._work_block.resize(n * nrhs, 0.0)
        if len(self._solve_tail_block) < self._max_front * nrhs:
            self._solve_tail_block.resize(self._max_front * nrhs, 0.0)
        var order = self._order.unsafe_ptr()
        var col_start = self._col_start.unsafe_ptr()
        var panels = self._panel_start.unsafe_ptr()
        var row_ptr = self._panel_row_ptr.unsafe_ptr()
        var rows = unsafe_untrack(self._panel_rows.unsafe_ptr())
        var factor = self._factor_data()
        var y = unsafe_untrack(self._work_block.unsafe_ptr())
        var scratch = unsafe_untrack(self._solve_tail_block.unsafe_ptr())

        for i in range(n):
            var src_row = order[unsafe_offset=i]
            var dst_row = y.unsafe_offset(i * nrhs)
            for r in range(active):
                dst_row[unsafe_offset=r] = b[unsafe_offset=r * n + src_row]
            for r in range(active, nrhs):
                dst_row[unsafe_offset=r] = 0.0

        for s in range(self.supernode_count()):
            var start = panels[unsafe_offset=s]
            var end = panels[unsafe_offset=s + 1]
            var start_row = row_ptr[unsafe_offset=s]
            var count = row_ptr[unsafe_offset=s + 1] - start_row
            for j in range(start, end):
                var pivot_rhs = y.unsafe_load[width=nrhs, alignment=1](j * nrhs)
                var base = col_start[unsafe_offset=j] - j
                for i in range(j + 1, end):
                    var yi = y.unsafe_load[width=nrhs, alignment=1](i * nrhs)
                    y.unsafe_store[width=nrhs, alignment=1](
                        i * nrhs, yi - Vec(factor[unsafe_offset=base + i]) * pivot_rhs
                    )
            if count == 0:
                continue
            var index = rows.unsafe_offset(start_row)
            var direct = (
                count >= 16
                and Int(index[unsafe_offset=count - 1]) - Int(index[unsafe_offset=0]) == count - 1
            )
            var buffered = not direct and count >= 24 and end - start >= 4
            if direct or buffered:
                var tail = y.unsafe_offset(
                    Int(index[unsafe_offset=0]) * nrhs
                ) if direct else scratch
                if buffered:
                    for i in range(count):
                        tail.unsafe_store[width=nrhs, alignment=1](
                            i * nrhs,
                            y.unsafe_load[width=nrhs, alignment=1](
                                Int(index[unsafe_offset=i]) * nrhs
                            ),
                        )
                var j = start
                while j + 4 <= end:
                    _update_columns_block[4, nrhs](
                        tail,
                        factor.unsafe_offset(col_start[unsafe_offset=j] - j + end),
                        factor.unsafe_offset(col_start[unsafe_offset=j + 1] - (j + 1) + end),
                        factor.unsafe_offset(col_start[unsafe_offset=j + 2] - (j + 2) + end),
                        factor.unsafe_offset(col_start[unsafe_offset=j + 3] - (j + 3) + end),
                        count,
                        -y.unsafe_load[width=nrhs, alignment=1](j * nrhs),
                        -y.unsafe_load[width=nrhs, alignment=1]((j + 1) * nrhs),
                        -y.unsafe_load[width=nrhs, alignment=1]((j + 2) * nrhs),
                        -y.unsafe_load[width=nrhs, alignment=1]((j + 3) * nrhs),
                    )
                    j += 4
                while j < end:
                    var external = factor.unsafe_offset(col_start[unsafe_offset=j] - j + end)
                    _update_columns_block[1, nrhs](
                        tail,
                        external,
                        external,
                        external,
                        external,
                        count,
                        -y.unsafe_load[width=nrhs, alignment=1](j * nrhs),
                        Vec(0.0),
                        Vec(0.0),
                        Vec(0.0),
                    )
                    j += 1
                if buffered:
                    for i in range(count):
                        y.unsafe_store[width=nrhs, alignment=1](
                            Int(index[unsafe_offset=i]) * nrhs,
                            tail.unsafe_load[width=nrhs, alignment=1](i * nrhs),
                        )
            else:
                for j in range(start, end):
                    var pivot_rhs = y.unsafe_load[width=nrhs, alignment=1](j * nrhs)
                    var external = factor.unsafe_offset(col_start[unsafe_offset=j] - j + end)
                    for i in range(count):
                        var row = Int(index[unsafe_offset=i]) * nrhs
                        var yi = y.unsafe_load[width=nrhs, alignment=1](row)
                        y.unsafe_store[width=nrhs, alignment=1](
                            row, yi - Vec(external[unsafe_offset=i]) * pivot_rhs
                        )

        for s in range(self.supernode_count() - 1, -1, -1):
            var start = panels[unsafe_offset=s]
            var end = panels[unsafe_offset=s + 1]
            var start_row = row_ptr[unsafe_offset=s]
            var count = row_ptr[unsafe_offset=s + 1] - start_row
            var index = rows.unsafe_offset(start_row)
            var direct = (
                count >= 16
                and Int(index[unsafe_offset=count - 1]) - Int(index[unsafe_offset=0]) == count - 1
            )
            var buffered = not direct and count >= 24 and end - start >= 4
            if direct or buffered:
                var tail = y.unsafe_offset(
                    Int(index[unsafe_offset=0]) * nrhs
                ) if direct else scratch
                if buffered:
                    for i in range(count):
                        tail.unsafe_store[width=nrhs, alignment=1](
                            i * nrhs,
                            y.unsafe_load[width=nrhs, alignment=1](
                                Int(index[unsafe_offset=i]) * nrhs
                            ),
                        )
                var j = end - 1

                comptime if FLOAT64_SIMD_WIDTH >= 8:
                    while j - 1 >= start:
                        var dots = _dot_tail2_block[nrhs](
                            factor.unsafe_offset(col_start[unsafe_offset=j] - j + end),
                            factor.unsafe_offset(col_start[unsafe_offset=j - 1] - (j - 1) + end),
                            tail,
                            count,
                        )
                        var p0 = y.unsafe_load[width=nrhs, alignment=1](j * nrhs) / Vec(
                            factor[unsafe_offset=col_start[unsafe_offset=j]]
                        )
                        var base0 = col_start[unsafe_offset=j] - j
                        for i in range(j + 1, end):
                            p0 -= Vec(factor[unsafe_offset=base0 + i]) * y.unsafe_load[
                                width=nrhs, alignment=1
                            ](i * nrhs)
                        y.unsafe_store[width=nrhs, alignment=1](j * nrhs, p0 - dots[0])

                        var col1 = j - 1
                        var p1 = y.unsafe_load[width=nrhs, alignment=1](col1 * nrhs) / Vec(
                            factor[unsafe_offset=col_start[unsafe_offset=col1]]
                        )
                        var base1 = col_start[unsafe_offset=col1] - col1
                        for i in range(col1 + 1, end):
                            p1 -= Vec(factor[unsafe_offset=base1 + i]) * y.unsafe_load[
                                width=nrhs, alignment=1
                            ](i * nrhs)
                        y.unsafe_store[width=nrhs, alignment=1](col1 * nrhs, p1 - dots[1])
                        j -= 2
                while j >= start:
                    var pivot_rhs = y.unsafe_load[width=nrhs, alignment=1](j * nrhs) / Vec(
                        factor[unsafe_offset=col_start[unsafe_offset=j]]
                    )
                    var base = col_start[unsafe_offset=j] - j
                    for i in range(j + 1, end):
                        pivot_rhs -= Vec(factor[unsafe_offset=base + i]) * y.unsafe_load[
                            width=nrhs, alignment=1
                        ](i * nrhs)
                    var external = factor.unsafe_offset(base).unsafe_offset(end)
                    y.unsafe_store[width=nrhs, alignment=1](
                        j * nrhs, pivot_rhs - _dot_tail_block[nrhs](external, tail, count)
                    )
                    j -= 1
            else:
                for j in range(end - 1, start - 1, -1):
                    var pivot_rhs = y.unsafe_load[width=nrhs, alignment=1](j * nrhs) / Vec(
                        factor[unsafe_offset=col_start[unsafe_offset=j]]
                    )
                    var base = col_start[unsafe_offset=j] - j
                    for i in range(j + 1, end):
                        pivot_rhs -= Vec(factor[unsafe_offset=base + i]) * y.unsafe_load[
                            width=nrhs, alignment=1
                        ](i * nrhs)
                    var external = factor.unsafe_offset(base).unsafe_offset(end)
                    for i in range(count):
                        pivot_rhs -= Vec(external[unsafe_offset=i]) * y.unsafe_load[
                            width=nrhs, alignment=1
                        ](Int(index[unsafe_offset=i]) * nrhs)
                    y.unsafe_store[width=nrhs, alignment=1](j * nrhs, pivot_rhs)

        for i in range(n):
            var dst_row = order[unsafe_offset=i]
            var src_row = y.unsafe_offset(i * nrhs)
            for r in range(active):
                output[unsafe_offset=r * n + dst_row] = src_row[unsafe_offset=r]
