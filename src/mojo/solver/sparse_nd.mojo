"""Deterministic weighted multilevel vertex separators for sparse LDLT."""

from tuning.sparse import (
    ND_HUB_MIN_DEGREE,
    ND_HUB_MEAN_MULTIPLIER,
    ND_MATCH_WEIGHT_DIVISOR,
    ND_LAYER_TRIALS,
    ND_BALANCE_PARTS,
    ND_MIN_SIDE_PARTS,
    ND_MAX_SIDE_PARTS,
    ND_COARSEN_RETAINED,
    ND_COARSEN_TOTAL,
    ND_MATCH_DEGREE_LIMIT,
    ND_GREEDY_IMBALANCE_PERCENT,
    ND_GREEDY_SWEEPS,
    ND_FM_PATIENCE,
    ND_BFS_TRIALS,
    ND_COARSEN_MIN_VERTICES,
    ND_LARGE_SPLIT_MIN_VERTICES,
    ND_SPLIT_MIN_VERTICES,
    ND_PARALLEL_MIN_VERTICES,
)
from solver.parallel import strut_parallelize, unsafe_untrack
from std.collections import Dict


def _ints(n: Int, value: Int = 0) -> List[Int]:
    return List[Int](length=n, fill=value)


struct _Graph(Movable):
    var ptr: List[Int]
    var rows: List[Int32]
    var edges: List[Int]
    var weight: List[Int]

    def __init__(out self, n: Int):
        self.ptr = _ints(n + 1)
        self.rows = []
        self.edges = []
        self.weight = _ints(n)


def _contract(
    ptr: List[Int],
    rows: List[Int32],
    weights: List[Int],
    edges: List[Int],
    labels: List[Int],
    count: Int,
) -> _Graph:
    # Collect the members of each group, then merge their incident edges.
    var graph = _Graph(count)
    var head = _ints(count, -1)
    var next = _ints(len(labels))
    for i in range(len(labels) - 1, -1, -1):
        var j = labels[i]
        if j >= 0:
            next[i] = head[j]
            head[j] = i
            graph.weight[j] += weights[i] if len(weights) else 1
    var seen = _ints(count, -1)
    for j in range(count):
        var i = head[j]
        while i >= 0:
            for p in range(ptr[i], ptr[i + 1]):
                var k = labels[Int(rows[p])]
                if k < 0 or k == j:
                    continue
                var w = edges[p] if len(edges) else 1
                var q = seen[k]
                if q < graph.ptr[j]:
                    seen[k] = len(graph.rows)
                    graph.rows.append(Int32(k))
                    graph.edges.append(w)
                else:
                    graph.edges[q] += w
            i = next[i]
        graph.ptr[j + 1] = len(graph.rows)
    return graph^


def _same_closed_neighbors(ptr: List[Int], rows: List[Int32], a: Int, b: Int) -> Bool:
    if ptr[a + 1] - ptr[a] != ptr[b + 1] - ptr[b]:
        return False
    var p = ptr[a]
    var q = ptr[b]
    var adjacent = False
    while p < ptr[a + 1] and q < ptr[b + 1]:
        if Int(rows[p]) == b:
            adjacent = True
            p += 1
        elif Int(rows[q]) == a:
            q += 1
        elif rows[p] == rows[q]:
            p += 1
            q += 1
        else:
            return False
    if p + 1 == ptr[a + 1] and Int(rows[p]) == b:
        adjacent = True
        p += 1
    if q + 1 == ptr[b + 1] and Int(rows[q]) == a:
        q += 1
    return adjacent and p == ptr[a + 1] and q == ptr[b + 1]


def _mix(i: Int) -> UInt64:
    var x = UInt64(i) + UInt64(0x9E3779B97F4A7C15)
    x = (x ^ (x >> 30)) * UInt64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> 27)) * UInt64(0x94D049BB133111EB)
    return x ^ (x >> 31)


def _compress(ptr: List[Int], rows: List[Int32], limit: Int) -> Tuple[List[Int], Int]:
    var n = len(ptr) - 1
    var labels = _ints(n, -1)
    var fingerprints = Dict[UInt64, Int]()
    var hashes = List[UInt64](length=n, fill=UInt64(0))
    for i in range(n):
        hashes[i] = _mix(i)
    var count = 0
    for i in range(n):
        if ptr[i + 1] - ptr[i] > limit:
            continue
        var key = hashes[i]
        for p in range(ptr[i], ptr[i + 1]):
            key += hashes[Int(rows[p])]
        var rep = fingerprints.get(key, -1)
        if rep >= 0 and _same_closed_neighbors(ptr, rows, i, rep):
            labels[i] = labels[rep]
        else:
            fingerprints[key] = i
            labels[i] = count
            count += 1
    return (labels^, count)


def _match(graph: _Graph, max_weight: Int) -> Tuple[List[Int], Int]:
    var n = len(graph.weight)
    var labels = _ints(n, -1)
    # Sort into coarse degree buckets so low-degree vertices get first pick.
    var head = _ints(ND_MATCH_DEGREE_LIMIT + 1, -1)
    var next = _ints(n)
    for i in range(n - 1, -1, -1):
        var degree = min(ND_MATCH_DEGREE_LIMIT, graph.ptr[i + 1] - graph.ptr[i])
        next[i] = head[degree]
        head[degree] = i
    var count = 0
    for degree in range(len(head)):
        var i = head[degree]
        while i >= 0:
            if labels[i] < 0:
                labels[i] = count
                var best = -1
                var strength = 0
                for p in range(graph.ptr[i], graph.ptr[i + 1]):
                    var j = Int(graph.rows[p])
                    var edge = graph.edges[p]
                    if (
                        labels[j] < 0
                        and edge > strength
                        and (graph.weight[i] + graph.weight[j] <= max_weight)
                    ):
                        strength = edge
                        best = j
                if best >= 0:
                    labels[best] = count
                count += 1
            i = next[i]
    return (labels^, count)


def _refine(graph: _Graph, mut side: List[Int], total: Int) -> Int:
    # Move a separator vertex into an interior and promote all its neighbors
    # in the opposite interior. Accept improving moves and neutral moves
    # toward balance. Each vertex moves at most once in each sweep.
    var n = len(side)
    var size = _ints(3)
    for i in range(n):
        size[side[i]] += graph.weight[i]
    var limit = max(max(size[0], size[1]), total * ND_GREEDY_IMBALANCE_PERCENT // 100)
    var locked = _ints(n, -1)
    for sweep in range(ND_GREEDY_SWEEPS):
        var changed = False
        for i in range(n):
            if side[i] != 2 or locked[i] == sweep:
                continue
            var best = -1
            var best_gain = -1
            var best_balance = total + 1
            for dest in range(2):
                if size[dest] + graph.weight[i] > limit:
                    continue
                var other = 1 - dest
                var cost = 0
                for p in range(graph.ptr[i], graph.ptr[i + 1]):
                    var j = Int(graph.rows[p])
                    if side[j] == other:
                        if locked[j] == sweep:
                            cost = total
                            break
                        cost += graph.weight[j]
                var gain = graph.weight[i] - cost
                var balance = abs(size[dest] + graph.weight[i] - size[other] + cost)
                if gain < 0 or (gain == 0 and balance >= abs(size[0] - size[1])):
                    continue
                if gain > best_gain or (gain == best_gain and balance < best_balance):
                    best = dest
                    best_gain = gain
                    best_balance = balance
            if best >= 0:
                for p in range(graph.ptr[i], graph.ptr[i + 1]):
                    var j = Int(graph.rows[p])
                    if side[j] == 1 - best:
                        size[1 - best] -= graph.weight[j]
                        side[j] = 2
                        locked[j] = sweep
                side[i] = best
                locked[i] = sweep
                size[best] += graph.weight[i]
                changed = True
        if not changed:
            break
    return total - size[0] - size[1]


def _fm_pass(graph: _Graph, mut side: List[Int], total: Int, dest: Int) -> Bool:
    # Sweep the boundary toward one interior. A vertex can be promoted and
    # then moved across the separator, but cannot cross back in this pass.
    var n = len(side)
    var other = 1 - dest
    var size = _ints(3)
    var max_weight = 0
    var max_cost = 0
    for i in range(n):
        size[side[i]] += graph.weight[i]
        max_weight = max(max_weight, graph.weight[i])
        var cost = 0
        for p in range(graph.ptr[i], graph.ptr[i + 1]):
            cost += graph.weight[Int(graph.rows[p])]
        max_cost = max(max_cost, cost)
    var buckets = _ints(max_cost + max_weight + 1, -1)
    var next = _ints(n, -1)
    var previous = _ints(n, -1)
    var gain = _ints(n)
    var top = 0
    for i in range(n):
        if side[i] == 2:
            var key = max_cost + graph.weight[i]
            for p in range(graph.ptr[i], graph.ptr[i + 1]):
                var j = Int(graph.rows[p])
                if side[j] == other:
                    key -= graph.weight[j]
            gain[i] = key
            var head = buckets[key]
            next[i] = head
            if head >= 0:
                previous[head] = i
            buckets[key] = i
            top = max(top, key)
    var limit = max(size[dest], total * ND_MAX_SIDE_PARTS // ND_BALANCE_PARTS)
    var initial = size[2]
    var best = initial
    var best_prefix = 0
    var journal = List[Int]()
    var since_best = 0
    while top >= 0 and since_best < ND_FM_PATIENCE:
        var i = buckets[top]
        if i < 0:
            top -= 1
            continue
        buckets[top] = next[i]
        if next[i] >= 0:
            previous[next[i]] = -1
        if size[dest] + graph.weight[i] > limit:
            # The destination only grows, so this vertex cannot move later.
            gain[i] = -1
            continue
        side[i] = dest
        size[dest] += graph.weight[i]
        size[2] -= top - max_cost
        journal.append(i)
        for p in range(graph.ptr[i], graph.ptr[i + 1]):
            var j = Int(graph.rows[p])
            if side[j] != other:
                continue
            side[j] = 2
            journal.append(~j)
            var key = max_cost + graph.weight[j]
            for q in range(graph.ptr[j], graph.ptr[j + 1]):
                var k = Int(graph.rows[q])
                if side[k] == other:
                    key -= graph.weight[k]
                elif k != j and side[k] == 2 and gain[k] >= 0:
                    var old = gain[k]
                    var before = previous[k]
                    var after = next[k]
                    if before < 0:
                        buckets[old] = after
                    else:
                        next[before] = after
                    if after >= 0:
                        previous[after] = before
                    var updated = old + graph.weight[j]
                    gain[k] = updated
                    var head = buckets[updated]
                    previous[k] = -1
                    next[k] = head
                    if head >= 0:
                        previous[head] = k
                    buckets[updated] = k
                    top = max(top, updated)
            gain[j] = key
            var head = buckets[key]
            previous[j] = -1
            next[j] = head
            if head >= 0:
                previous[head] = j
            buckets[key] = j
            top = max(top, key)
        since_best += 1
        if size[2] < best:
            best = size[2]
            best_prefix = len(journal)
            since_best = 0
    for p in range(len(journal) - 1, best_prefix - 1, -1):
        var j = journal[p]
        if j < 0:
            side[~j] = other
        else:
            side[j] = 2
    return best < initial


def _bisect(graph: _Graph, total: Int) -> List[Int]:
    var n = len(graph.weight)
    var best = _ints(n, 2)
    var best_cost = total
    var seen = _ints(n, -1)
    var queue = List[Int](capacity=n)
    var seed = 0
    for trial in range(ND_BFS_TRIALS):
        queue.clear()
        seen[seed] = trial
        queue.append(seed)
        var head = 0
        while head < len(queue):
            var i = queue[head]
            head += 1
            for p in range(graph.ptr[i], graph.ptr[i + 1]):
                var j = Int(graph.rows[p])
                if seen[j] != trial:
                    seen[j] = trial
                    queue.append(j)
        var far = queue[len(queue) - 1]
        for i in range(n):
            if seen[i] != trial:
                queue.append(i)
        var cut = _ints(n, 1)
        var left = 0
        for k in range(n):
            var i = queue[k]
            if left >= total // 2:
                break
            left += graph.weight[i]
            cut[i] = 0
        for boundary in range(2):
            var side = cut.copy()
            for i in range(n):
                if cut[i] != boundary:
                    continue
                for p in range(graph.ptr[i], graph.ptr[i + 1]):
                    if cut[Int(graph.rows[p])] != boundary:
                        side[i] = 2
                        break
            var cost = _refine(graph, side, total)
            var size = _ints(3)
            for i in range(n):
                size[side[i]] += graph.weight[i]
            if min(size[0], size[1]) >= total // 3 and cost < best_cost:
                best_cost = cost
                best = side^
        seed = far if trial % 2 == 0 else Int(_mix(trial) % UInt64(n))
    return best^


def _layer_cut(
    graph: _Graph, total: Int, mut best: List[Int], best_cost: Int, trials: Int
) -> List[Int]:
    # Try actual BFS layers as well as the projected multilevel separator.
    var n = len(graph.weight)
    var cost = best_cost
    var minimum = total * ND_MIN_SIDE_PARTS // ND_BALANCE_PARTS
    var distance = _ints(n)
    var queue = List[Int](capacity=n)
    var seed = 0
    for trial in range(trials):
        for i in range(n):
            distance[i] = -1
        queue.clear()
        queue.append(seed)
        distance[seed] = 0
        var head = 0
        var left = 0
        var level = 0
        var level_end = 1
        var cutoff = -1
        var lightest = cost
        while head < len(queue):
            var weight = 0
            while head < level_end:
                var i = queue[head]
                head += 1
                weight += graph.weight[i]
                for p in range(graph.ptr[i], graph.ptr[i + 1]):
                    var j = Int(graph.rows[p])
                    if distance[j] < 0:
                        distance[j] = level + 1
                        queue.append(j)
            if min(left, total - left - weight) >= minimum and weight < lightest:
                cutoff = level
                lightest = weight
            left += weight
            level += 1
            level_end = len(queue)
        if cutoff >= 0 or (
            left >= total * ND_MIN_SIDE_PARTS // ND_BALANCE_PARTS
            and left <= total * ND_MAX_SIDE_PARTS // ND_BALANCE_PARTS
        ):
            var side = _ints(n, 1)
            for i in range(n):
                if distance[i] >= 0:
                    if cutoff < 0 or distance[i] < cutoff:
                        side[i] = 0
                    elif distance[i] == cutoff:
                        side[i] = 2
            var refined = _refine(graph, side, total)
            if refined < cost:
                best = side^
                cost = refined
        seed = queue[len(queue) - 1] if trial % 2 == 0 else Int(_mix(trial) % UInt64(n))
    return best.copy()


def _multilevel(graph: _Graph, total: Int) -> List[Int]:
    var n = len(graph.weight)
    if n <= ND_COARSEN_MIN_VERTICES:
        return _bisect(graph, total)
    var matching = _match(graph, max(2, total // ND_MATCH_WEIGHT_DIVISOR))
    if matching[1] * ND_COARSEN_TOTAL >= n * ND_COARSEN_RETAINED:
        return _bisect(graph, total)
    var coarse = _contract(
        graph.ptr, graph.rows, graph.weight, graph.edges, matching[0], matching[1]
    )
    var cut = _multilevel(coarse, total)
    var side = _ints(n)
    for i in range(n):
        side[i] = cut[matching[0][i]]
    _ = _fm_pass(graph, side, total, 0)
    _ = _fm_pass(graph, side, total, 1)
    var cost = _refine(graph, side, total)
    if n < ND_LARGE_SPLIT_MIN_VERTICES:
        return _layer_cut(graph, total, side, cost, ND_LAYER_TRIALS)
    return side^


struct _Split(Movable):
    """How `_partition` splits a subgraph: both sides as contracted graphs with
    their vertices, then the separator vertices. No sides means the subgraph
    stays one region."""

    var sides: List[_Graph]
    var vertices: List[List[Int]]
    var separator: List[Int]

    def __init__(out self):
        self.sides = []
        self.vertices = []
        self.separator = []


def _split(graph: _Graph, vertices: List[Int]) -> _Split:
    var result = _Split()
    var n = len(vertices)
    if n < ND_SPLIT_MIN_VERTICES:
        return result^
    var total = 0
    for i in range(n):
        total += graph.weight[i]
    var side = _multilevel(graph, total)
    var cost = 0
    for i in range(n):
        if side[i] == 2:
            cost += graph.weight[i]
    side = _layer_cut(graph, total, side, cost, ND_LAYER_TRIALS)
    var size = _ints(3)
    for i in range(n):
        size[side[i]] += 1
    if min(size[0], size[1]) <= 0:
        return result^
    for part in range(2):
        var labels = _ints(n, -1)
        var interior = List[Int](capacity=size[part])
        for i in range(n):
            if side[i] == part:
                labels[i] = len(interior)
                interior.append(vertices[i])
        result.sides.append(
            _contract(graph.ptr, graph.rows, graph.weight, graph.edges, labels, len(interior))
        )
        result.vertices.append(interior^)
    result.separator = List[Int](capacity=size[2])
    for i in range(n):
        if side[i] == 2:
            result.separator.append(vertices[i])
    return result^


def _leaf_region(
    vertices: List[Int], mut regions: List[Int], mut parents: List[Int], mut starts: List[Int]
) -> Int:
    var region = len(parents)
    for i in range(len(vertices)):
        regions[vertices[i]] = region
    parents.append(-1)
    starts.append(region)
    return region


def _separator_region(
    separator: List[Int],
    child0: Int,
    child1: Int,
    start: Int,
    mut regions: List[Int],
    mut parents: List[Int],
    mut starts: List[Int],
) -> Int:
    """Close a split whose two subtrees end in regions `child0` and `child1`.
    The subtrees occupy regions `start` up to here."""
    var region = len(parents)
    parents[child0] = region
    parents[child1] = region
    for i in range(len(separator)):
        regions[separator[i]] = region
    parents.append(-1)
    starts.append(start)
    return region


def _partition(
    graph: _Graph,
    vertices: List[Int],
    mut regions: List[Int],
    mut parents: List[Int],
    mut starts: List[Int],
):
    # Regions are numbered in postorder; `starts` holds each subtree's first.
    var start = len(parents)
    var split = _split(graph, vertices)
    if len(split.sides) == 0:
        _ = _leaf_region(vertices, regions, parents, starts)
        return
    _partition(split.sides[0], split.vertices[0], regions, parents, starts)
    var child0 = len(parents) - 1
    _partition(split.sides[1], split.vertices[1], regions, parents, starts)
    var child1 = len(parents) - 1
    _ = _separator_region(split.separator, child0, child1, start, regions, parents, starts)


struct _Subtree(Movable):
    """`_partition` of one subgraph with its own region numbers from 0.
    `regions[i]` is the region of the subgraph's vertex `i`."""

    var regions: List[Int]
    var parents: List[Int]
    var starts: List[Int]

    def __init__(out self):
        self.regions = []
        self.parents = []
        self.starts = []

    def __init__(out self, graph: _Graph):
        var n = len(graph.weight)
        self.regions = _ints(n)
        self.parents = []
        self.starts = []
        var local = _ints(n)
        for i in range(n):
            local[i] = i
        _partition(graph, local, self.regions, self.parents, self.starts)


def _append_subtree(
    subtree: _Subtree,
    vertices: List[Int],
    mut regions: List[Int],
    mut parents: List[Int],
    mut starts: List[Int],
) -> Int:
    """Append `subtree` where `_partition` would have numbered it, and return
    its last region. `_partition` labels nothing outside the subgraph, so
    shifting its numbers reproduces the regions of the whole."""
    var base = len(parents)
    for i in range(len(subtree.parents)):
        var parent = subtree.parents[i]
        parents.append(parent + base if parent >= 0 else -1)
        starts.append(subtree.starts[i] + base)
    for i in range(len(vertices)):
        regions[vertices[i]] = subtree.regions[i] + base
    return len(parents) - 1


def _partition_parallel(
    graph: _Graph,
    vertices: List[Int],
    mut regions: List[Int],
    mut parents: List[Int],
    mut starts: List[Int],
    threads: Int,
    first_worker: Int,
):
    """`_partition` with the same result. With 2 or 3 threads the subtrees of
    the top split run side by side. With 4 or more, the two halves split side
    by side, then all four quarters."""
    if threads < 2 or len(vertices) < ND_PARALLEL_MIN_VERTICES:
        _partition(graph, vertices, regions, parents, starts)
        return
    var start = len(parents)
    var top = _split(graph, vertices)
    if len(top.sides) == 0:
        _ = _leaf_region(vertices, regions, parents, starts)
        return
    var halves = List[_Split](capacity=2)
    if threads >= 4:
        halves.append(_Split())
        halves.append(_Split())
        var halves_out = unsafe_untrack(halves.unsafe_ptr())

        def split_half(half: Int) {imm}:
            halves_out[unsafe_offset=half] = _split(top.sides[half], top.vertices[half])

        strut_parallelize(split_half, 2, first_worker)
    # Subgraph 2 * half + side is a side of a split half. A half that was not
    # split again is the whole subgraph 2 * half.
    var graphs = List[Pointer[_Graph, MutUntrackedOrigin]](capacity=4)
    var jobs = List[Int](capacity=4)
    for half in range(2):
        if len(halves) == 0:
            graphs.append(unsafe_untrack(Pointer(to=top.sides[half])))
            jobs.append(2 * half)
        elif len(halves[half].sides) != 0:
            for side in range(2):
                graphs.append(unsafe_untrack(Pointer(to=halves[half].sides[side])))
                jobs.append(2 * half + side)
    var subtrees = List[_Subtree](capacity=4)
    for _ in range(4):
        subtrees.append(_Subtree())
    var subtrees_out = unsafe_untrack(subtrees.unsafe_ptr())
    var job_graphs = unsafe_untrack(graphs.unsafe_ptr())
    var job_ids = unsafe_untrack(jobs.unsafe_ptr())

    def partition_job(job: Int) {imm}:
        subtrees_out[unsafe_offset=job_ids[unsafe_offset=job]] = _Subtree(
            job_graphs[unsafe_offset=job][]
        )

    strut_parallelize(partition_job, len(jobs), first_worker)
    _ = len(graphs) + len(jobs)

    # Number the regions in the postorder `_partition` uses.
    var children = List[Int](capacity=2)
    for half in range(2):
        if len(halves) == 0:
            children.append(
                _append_subtree(subtrees[2 * half], top.vertices[half], regions, parents, starts)
            )
        elif len(halves[half].sides) == 0:
            children.append(_leaf_region(top.vertices[half], regions, parents, starts))
        else:
            var half_start = len(parents)
            var first = _append_subtree(
                subtrees[2 * half], halves[half].vertices[0], regions, parents, starts
            )
            var second = _append_subtree(
                subtrees[2 * half + 1], halves[half].vertices[1], regions, parents, starts
            )
            children.append(
                _separator_region(
                    halves[half].separator, first, second, half_start, regions, parents, starts
                )
            )
    _ = _separator_region(top.separator, children[0], children[1], start, regions, parents, starts)


def nested_dissection_regions(
    ptr: List[Int], rows: List[Int32], threads: Int = 1, first_worker: Int = 0
) -> Tuple[List[Int], List[Int]]:
    """Order vertices by region. `threads` and `first_worker` only set how the
    partition runs; see `_partition_parallel`."""
    var n = len(ptr) - 1
    # Keep high-degree hubs out of matching and breadth-first walks.
    var limit = max(ND_HUB_MIN_DEGREE, ND_HUB_MEAN_MULTIPLIER * (len(rows) // max(1, n)))
    var compressed = _compress(ptr, rows, limit)
    var count = compressed[1]
    var graph = _contract(ptr, rows, [], [], compressed[0], count)
    var vertices = _ints(count)
    for i in range(count):
        vertices[i] = i
    var groups = _ints(count)
    var parents = List[Int]()
    var starts = List[Int]()
    _partition_parallel(graph, vertices, groups, parents, starts, threads, first_worker)
    var top = len(parents)
    var offsets = _ints(top + 1)
    var regions = _ints(n, top)
    for i in range(n):
        if compressed[0][i] >= 0:
            regions[i] = groups[compressed[0][i]]
        else:
            # Place the hub at the lowest region containing its mesh neighbors.
            var first = top
            var last = -1
            for p in range(ptr[i], ptr[i + 1]):
                var j = compressed[0][Int(rows[p])]
                if j >= 0:
                    first = min(first, groups[j])
                    last = max(last, groups[j])
            if last >= 0:
                while starts[last] > first:
                    last = parents[last]
                regions[i] = last
        offsets[regions[i]] += 1
    var position = 0
    for j in range(len(offsets)):
        var size = offsets[j]
        offsets[j] = position
        position += size
    var order = _ints(n)
    for i in range(n):
        var j = regions[i]
        order[offsets[j]] = i
        offsets[j] += 1
    return (order^, regions^)
