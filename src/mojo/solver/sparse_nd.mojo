"""Deterministic weighted multilevel vertex separators for sparse LDLT."""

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
    var head = _ints(65, -1)
    var next = _ints(n)
    for i in range(n - 1, -1, -1):
        var degree = min(64, graph.ptr[i + 1] - graph.ptr[i])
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
    var limit = max(max(size[0], size[1]), total * 55 // 100)
    var locked = _ints(n, -1)
    for sweep in range(6):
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


def _bisect(graph: _Graph, total: Int) -> List[Int]:
    var n = len(graph.weight)
    var best = _ints(n, 2)
    var best_cost = total
    var seen = _ints(n, -1)
    var queue = List[Int](capacity=n)
    var seed = 0
    for trial in range(8):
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


def _multilevel(graph: _Graph, total: Int) -> List[Int]:
    var n = len(graph.weight)
    if n <= 1000:
        return _bisect(graph, total)
    var matching = _match(graph, max(2, total // 40))
    if matching[1] * 5 >= n * 4:
        return _bisect(graph, total)
    var coarse = _contract(
        graph.ptr, graph.rows, graph.weight, graph.edges, matching[0], matching[1]
    )
    var cut = _multilevel(coarse, total)
    var side = _ints(n)
    for i in range(n):
        side[i] = cut[matching[0][i]]
    _ = _refine(graph, side, total)
    return side^


def _partition(graph: _Graph, vertices: List[Int], mut regions: List[Int], mut region: Int):
    var n = len(vertices)
    if n >= 1024:
        var total = 0
        for i in range(n):
            total += graph.weight[i]
        var side = _multilevel(graph, total)
        var size = _ints(3)
        for i in range(n):
            size[side[i]] += 1
        if min(size[0], size[1]) > 0:
            for part in range(2):
                var labels = _ints(n, -1)
                var interior = List[Int](capacity=size[part])
                for i in range(n):
                    if side[i] == part:
                        labels[i] = len(interior)
                        interior.append(vertices[i])
                var child = _contract(
                    graph.ptr, graph.rows, graph.weight, graph.edges, labels, len(interior)
                )
                _partition(child, interior, regions, region)
            for i in range(n):
                if side[i] == 2:
                    regions[vertices[i]] = region
            region += 1
            return
    for i in range(n):
        regions[vertices[i]] = region
    region += 1


def nested_dissection_regions(ptr: List[Int], rows: List[Int32]) -> Tuple[List[Int], List[Int]]:
    var n = len(ptr) - 1
    # Defer the highest-degree hubs to a common root separator, so matching
    # and growing parts work on the underlying mesh.
    var limit = max(64, 32 * (len(rows) // max(1, n)))
    var compressed = _compress(ptr, rows, limit)
    var count = compressed[1]
    var graph = _contract(ptr, rows, [], [], compressed[0], count)
    var vertices = _ints(count)
    for i in range(count):
        vertices[i] = i
    var groups = _ints(count)
    var top = 0
    _partition(graph, vertices, groups, top)
    var offsets = _ints(top + 1)
    var regions = _ints(n, top)
    for i in range(n):
        if compressed[0][i] >= 0:
            regions[i] = groups[compressed[0][i]]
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
