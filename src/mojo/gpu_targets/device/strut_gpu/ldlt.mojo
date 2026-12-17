"""Numeric LDLᵀ on a Mojo device, using the CPU solver's packed supernodes."""

from tuning.gpu import (
    GPU_LDLT_THREADS as _THREADS,
    GPU_LDLT_UPDATE_COLUMNS as _UPDATE_COLUMNS,
    GPU_LDLT_PIVOTS as _PIVOTS,
    GPU_LDLT_TILE_ROWS as _TILE_ROWS,
    GPU_LDLT_TILE_COLS as _TILE_COLS,
    GPU_LDLT_SCATTER_ROWS as _SCATTER_ROWS,
    GPU_LDLT_DENSE_MIN_PIVOTS as _DENSE_MIN_PIVOTS,
    GPU_LDLT_DENSE_MIN_COLUMNS as _DENSE_MIN_COLUMNS,
    GPU_LDLT_DENSE_MIN_ROWS as _DENSE_MIN_ROWS,
    GPU_LDLT_TILED_MIN_PIVOTS as _TILED_MIN_PIVOTS,
    GPU_LDLT_TILED_MIN_ROWS as _TILED_MIN_ROWS,
)
from max.gpu import WARP_SIZE, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext, DeviceGraph, DeviceGraphBuilder
from max.gpu.sync import barrier
from max.gpu.primitives import warp
from solver.huge_pages import make_huge_list
from solver.panel_update import PanelUpdate
from std.atomic import Atomic, Ordering
from std.collections import Array, List
from std.math import fma, isfinite
from std.memory import AddressSpace, unsafe_stack_allocation
from std.os import getenv, abort

comptime _SCATTER_SEGMENTS = _THREADS // _SCATTER_ROWS

# Entries of a _PIVOTS-square tile that each thread of a workgroup owns.
comptime _TILE_SLOTS = _PIVOTS * _PIVOTS // _THREADS

comptime _SCATTER_UPDATES = 0
comptime _FACTOR = 1
comptime _SOLVE_ROWS = 2
comptime _UPDATE_TAIL = 3
comptime _DENSE_UPDATES = 4


@fieldwise_init
struct _Batch(ImplicitlyCopyable, Movable):
    var kind: Int
    var offset: Int
    var blocks: Int


struct _Round(Copyable, Movable):
    var diagonal: List[Int32]
    var solve_rows: List[Int32]
    var tail: List[Int32]

    def __init__(out self):
        self.diagonal = []
        self.solve_rows = []
        self.tail = []


struct _Level(Copyable, Movable):
    var updates: List[Int32]
    var dense_updates: List[Int32]
    var small_panels: List[Int32]
    var rounds: List[_Round]

    def __init__(out self):
        self.updates = []
        self.dense_updates = []
        self.small_panels = []
        self.rounds = []


def _add_batch(
    mut batches: List[_Batch],
    mut jobs: List[Int32],
    kind: Int,
    width: Int,
    data: List[Int32],
):
    if len(data) > 0:
        batches.append(_Batch(kind, len(jobs), len(data) // width))
        for value in data:
            jobs.append(value)


def _upload(context: DeviceContext, data: List[Int32]) raises -> DeviceBuffer[DType.int32]:
    # Empty lists may have a null host pointer even when no copy is needed.
    var buf = context.enqueue_create_buffer[DType.int32](max(1, len(data)))
    if len(data) > 0:
        buf.enqueue_copy_from(Span(data))
        context.synchronize()
    return buf^


def _int32_list(values: List[Int]) -> List[Int32]:
    var result = List[Int32](capacity=len(values))
    for i in range(len(values)):
        result.append(Int32(values[i]))
    return result^


def _row_maxima(
    n: Int32,
    starts: Pointer[Int32, MutAnyOrigin],
    order: Pointer[Int32, MutAnyOrigin],
    transpose: Pointer[Int32, MutAnyOrigin],
    indices: Pointer[Int32, MutAnyOrigin],
    values: Pointer[Float64, MutAnyOrigin],
    scale: Pointer[Float64, MutAnyOrigin],
    status: Pointer[Int32, MutAnyOrigin],
):
    # Each warp reads one column of the stored lower triangle and the
    # incident entries from the transpose. Return scales in pivot order.
    var row = (block_idx.x * _THREADS + thread_idx.x) // WARP_SIZE
    if row >= Int(n):
        return
    var lane = thread_idx.x % WARP_SIZE
    var col = Int(order[unsafe_offset=row])
    var largest = Float64(0.0)
    for i in range(
        Int(starts[unsafe_offset=col]) + lane, Int(starts[unsafe_offset=col + 1]), WARP_SIZE
    ):
        var x = abs(values[unsafe_offset=i])
        if not isfinite(x):
            _ = Atomic[Int32].fetch_add[ordering=Ordering.RELAXED](status, 1)
        largest = max(largest, x)
    for j in range(
        Int(transpose[unsafe_offset=row]) + lane, Int(transpose[unsafe_offset=row + 1]), WARP_SIZE
    ):
        largest = max(largest, abs(values[unsafe_offset=Int(indices[unsafe_offset=j])]))
    largest = warp.max(largest)
    if lane == 0:
        scale[unsafe_offset=row] = largest


def _scatter_values(
    count: Int32,
    input: Pointer[UInt32, MutAnyOrigin],
    scatter: Pointer[UInt32, MutAnyOrigin],
    values: Pointer[Float64, MutAnyOrigin],
    factor: Pointer[Float64, MutAnyOrigin],
):
    var i = block_idx.x * _THREADS + thread_idx.x
    if i < Int(count):
        factor[unsafe_offset=Int(scatter[unsafe_offset=i])] = values[
            unsafe_offset=Int(input[unsafe_offset=i])
        ]


def _scatter_updates(
    jobs: Pointer[Int32, MutAnyOrigin],
    offset: Int32,
    panels: Pointer[Int32, MutAnyOrigin],
    rows: Pointer[Int32, MutAnyOrigin],
    columns: Pointer[Int32, MutAnyOrigin],
    updates: Pointer[Int32, MutAnyOrigin],
    destinations: Pointer[Int32, MutAnyOrigin],
    factor: Pointer[Float64, MutAnyOrigin],
):
    # Each lane segment owns one source update, one group of its columns and
    # a run of its rows. Every lane is a row the source really holds, so no
    # lane searches for a row or waits on an update that misses it.
    var lane = thread_idx.x
    var job = jobs.unsafe_offset(
        Int(offset) + 3 * (_SCATTER_SEGMENTS * block_idx.x + lane // _SCATTER_ROWS)
    )
    var update_index = Int(job[unsafe_offset=0])
    if update_index < 0:
        return
    var update = updates.unsafe_offset(update_index)
    var source = panels.unsafe_offset(4 * Int(update[unsafe_offset=0]))
    var row = Int(job[unsafe_offset=2]) + lane % _SCATTER_ROWS
    if row >= Int(source[unsafe_offset=3]):
        return
    var first = Int(update[unsafe_offset=1])
    var split = Int(update[unsafe_offset=2])
    var col_base = Int(job[unsafe_offset=1])
    var source_end = Int(source[unsafe_offset=1])
    var external = source_end - Int(source[unsafe_offset=2])
    var value = Array[Float64, _UPDATE_COLUMNS](fill=0.0)

    # Columns past the split reread the last one, which keeps this loop free
    # of branches. Their sums are never stored.
    for k in range(Int(source[unsafe_offset=0]), source_end):
        var diag = Int(columns[unsafe_offset=k])
        var base = diag + external - k
        var d = -factor[unsafe_offset=diag]
        var left = factor[unsafe_offset=base + row]

        comptime for i in range(_UPDATE_COLUMNS):
            value[i] = fma(
                d * factor[unsafe_offset=base + min(col_base + i, split - 1)], left, value[i]
            )

    var map_start = Int(update[unsafe_offset=3])
    var dest_row = Int(destinations[unsafe_offset=map_start + row - first])

    # Different source panels may share a destination.
    comptime for i in range(_UPDATE_COLUMNS):
        var col = col_base + i
        if col < split and col <= row:
            var dest_col = Int(rows[unsafe_offset=col])
            var entry = Int(columns[unsafe_offset=dest_col]) + dest_row - dest_col
            _ = Atomic[Float64].fetch_add[ordering=Ordering.RELAXED](
                factor.unsafe_offset(entry), value[i]
            )


def _add_dense_updates(
    jobs: Pointer[Int32, MutAnyOrigin],
    offset: Int32,
    panels: Pointer[Int32, MutAnyOrigin],
    rows: Pointer[Int32, MutAnyOrigin],
    columns: Pointer[Int32, MutAnyOrigin],
    destinations: Pointer[Int32, MutAnyOrigin],
    factor: Pointer[Float64, MutAnyOrigin],
):
    var job = jobs.unsafe_offset(Int(offset) + 6 * block_idx.x)
    var source = panels.unsafe_offset(4 * Int(job[unsafe_offset=0]))
    var split = Int(job[unsafe_offset=1])
    var map_base = Int(job[unsafe_offset=2])
    var row_base = Int(job[unsafe_offset=3])
    var col_base = Int(job[unsafe_offset=4])
    var first_slot = Int(job[unsafe_offset=5])
    var source_end = Int(source[unsafe_offset=1])
    var rows_end = Int(source[unsafe_offset=3])
    var base = source_end - Int(source[unsafe_offset=2])
    var lane = thread_idx.x
    var local_row = lane % _TILE_ROWS
    var row = row_base + local_row
    var col_group = lane // _TILE_ROWS
    comptime _COLUMNS_PER_THREAD = _TILE_COLS // (_THREADS // _TILE_ROWS)
    var left = unsafe_stack_allocation[
        _PIVOTS * _TILE_ROWS, Float64, address_space=AddressSpace.SHARED
    ]()
    var right = unsafe_stack_allocation[
        _PIVOTS * _TILE_COLS, Float64, address_space=AddressSpace.SHARED
    ]()
    var update = Array[Float64, _COLUMNS_PER_THREAD](fill=0.0)

    # Each workgroup computes one lower-triangle tile of the source's
    # Schur complement. Different source panels may share a destination.
    for rank in range(Int(source[unsafe_offset=0]), source_end, _PIVOTS):
        for i in range(lane, _PIVOTS * _TILE_ROWS, _THREADS):
            var k = rank + i // _TILE_ROWS
            var r = row_base + i % _TILE_ROWS
            left[unsafe_offset=i] = (
                factor[unsafe_offset=Int(columns[unsafe_offset=k]) + base + r - k] if k < source_end
                and r < rows_end else 0.0
            )
        for i in range(lane, _PIVOTS * _TILE_COLS, _THREADS):
            var k = rank + i // _TILE_COLS
            var c = col_base + i % _TILE_COLS
            var weighted = 0.0
            if k < source_end and c < split:
                var diag = Int(columns[unsafe_offset=k])
                weighted = -factor[unsafe_offset=diag] * factor[unsafe_offset=diag + base + c - k]
            right[unsafe_offset=i] = weighted
        barrier()

        comptime for k in range(_PIVOTS):
            comptime for i in range(_COLUMNS_PER_THREAD):
                var col = col_group + i * (_THREADS // _TILE_ROWS)
                update[i] = fma(
                    left[unsafe_offset=k * _TILE_ROWS + local_row],
                    right[unsafe_offset=k * _TILE_COLS + col],
                    update[i],
                )
        barrier()

    if row >= rows_end:
        return
    var dest_row = Int(destinations[unsafe_offset=map_base + row - first_slot])

    comptime for i in range(_COLUMNS_PER_THREAD):
        var col = col_base + col_group + i * (_THREADS // _TILE_ROWS)
        if col < split and col <= row:
            var dest_col = Int(rows[unsafe_offset=col])
            var entry = Int(columns[unsafe_offset=dest_col]) + dest_row - dest_col
            _ = Atomic[Float64].fetch_add[ordering=Ordering.RELAXED](
                factor.unsafe_offset(entry), update[i]
            )


def _factor_pivots(
    jobs: Pointer[Int32, MutAnyOrigin],
    offset: Int32,
    columns: Pointer[Int32, MutAnyOrigin],
    scale: Pointer[Float64, MutAnyOrigin],
    factor: Pointer[Float64, MutAnyOrigin],
    status: Pointer[Int32, MutAnyOrigin],
):
    var job = jobs.unsafe_offset(Int(offset) + 3 * block_idx.x)
    var first = Int(job[unsafe_offset=0])
    var end = Int(job[unsafe_offset=1])
    var row_end = Int(job[unsafe_offset=2])
    var lane = thread_idx.x
    var shared_pivot = unsafe_stack_allocation[1, Float64, address_space=AddressSpace.SHARED]()
    var tile = unsafe_stack_allocation[
        _PIVOTS * _PIVOTS, Float64, address_space=AddressSpace.SHARED
    ]()
    var thresholds = unsafe_stack_allocation[_PIVOTS, Float64, address_space=AddressSpace.SHARED]()
    var tile_rows = row_end - first
    if tile_rows <= _PIVOTS:
        # The whole panel fits one tile. Each thread keeps its entries in
        # registers and publishes only the next pivot column, so a pivot
        # costs one barrier and no global memory access.
        var width = end - first
        var r = lane % _PIVOTS
        var value = Array[Float64, _TILE_SLOTS](fill=0.0)
        var entry = Array[Int, _TILE_SLOTS](fill=-1)

        comptime for i in range(_TILE_SLOTS):
            var c = lane // _PIVOTS + i * (_THREADS // _PIVOTS)
            if c < width and c <= r and r < tile_rows:
                entry[i] = Int(columns[unsafe_offset=first + c]) + r - c
                value[i] = factor[unsafe_offset=entry[i]]
                if c == 0:
                    tile[unsafe_offset=r] = value[i]
        if lane < width:
            thresholds[unsafe_offset=lane] = max(1e-300, 1e-14 * scale[unsafe_offset=first + lane])
        barrier()

        for k in range(width):
            var pivot = tile[unsafe_offset=k * _PIVOTS + k]
            # Every thread sees the same pivot, so they all stop together.
            if not isfinite(pivot) or abs(pivot) <= thresholds[unsafe_offset=k]:
                if lane == 0:
                    _ = Atomic[Int32].fetch_add[ordering=Ordering.RELAXED](status, 1)
                break
            var reciprocal = 1.0 / pivot

            comptime for i in range(_TILE_SLOTS):
                var c = lane // _PIVOTS + i * (_THREADS // _PIVOTS)
                if entry[i] >= 0:
                    if c == k:
                        if r > k:
                            value[i] *= reciprocal
                    elif c > k:
                        var weight = -pivot * (tile[unsafe_offset=k * _PIVOTS + c] * reciprocal)
                        value[i] = fma(
                            weight, tile[unsafe_offset=k * _PIVOTS + r] * reciprocal, value[i]
                        )
                        if c == k + 1:
                            tile[unsafe_offset=c * _PIVOTS + r] = value[i]
            if k + 1 < width:
                barrier()

        comptime for i in range(_TILE_SLOTS):
            if entry[i] >= 0:
                factor[unsafe_offset=entry[i]] = value[i]
        return

    for col in range(first, end):
        var diag = Int(columns[unsafe_offset=col])
        if lane == 0:
            var pivot = factor[unsafe_offset=diag]
            if not isfinite(pivot) or abs(pivot) <= max(1e-300, 1e-14 * scale[unsafe_offset=col]):
                _ = Atomic[Int32].fetch_add[ordering=Ordering.RELAXED](status, 1)
                pivot = 0.0
            shared_pivot[unsafe_offset=0] = pivot
        barrier()
        var pivot = shared_pivot[unsafe_offset=0]
        if pivot == 0.0:
            return
        var reciprocal = 1.0 / pivot
        for row in range(col + 1 + lane, row_end, _THREADS):
            factor[unsafe_offset=diag + row - col] *= reciprocal
        barrier()
        for target in range(col + 1 + lane // WARP_SIZE, end, _THREADS // WARP_SIZE):
            var dest = Int(columns[unsafe_offset=target])
            var weight = -pivot * factor[unsafe_offset=diag + target - col]
            for row in range(target + lane % WARP_SIZE, row_end, WARP_SIZE):
                var entry = dest + row - target
                factor[unsafe_offset=entry] = fma(
                    weight, factor[unsafe_offset=diag + row - col], factor[unsafe_offset=entry]
                )
        barrier()


def _solve_rows(
    jobs: Pointer[Int32, MutAnyOrigin],
    offset: Int32,
    columns: Pointer[Int32, MutAnyOrigin],
    factor: Pointer[Float64, MutAnyOrigin],
):
    var job = jobs.unsafe_offset(Int(offset) + 4 * block_idx.x)
    var first = Int(job[unsafe_offset=0])
    var width = Int(job[unsafe_offset=1]) - first
    var lane = thread_idx.x
    var row = Int(job[unsafe_offset=2]) + lane
    var weights = unsafe_stack_allocation[
        _PIVOTS * _PIVOTS, Float64, address_space=AddressSpace.SHARED
    ]()
    var reciprocals = unsafe_stack_allocation[_PIVOTS, Float64, address_space=AddressSpace.SHARED]()
    if lane < width:
        reciprocals[unsafe_offset=lane] = (
            1.0 / factor[unsafe_offset=Int(columns[unsafe_offset=first + lane])]
        )
    for i in range(lane, _PIVOTS * _PIVOTS, _THREADS):
        var k = i // _PIVOTS
        var j = i % _PIVOTS
        if j < width and k < j:
            var diag = Int(columns[unsafe_offset=first + k])
            weights[unsafe_offset=i] = (
                -factor[unsafe_offset=diag] * factor[unsafe_offset=diag + j - k]
            )
    barrier()
    if row >= Int(job[unsafe_offset=3]):
        return
    var solved = Array[Float64, _PIVOTS](fill=0.0)

    comptime for j in range(_PIVOTS):
        if j < width:
            var col = first + j
            var entry = Int(columns[unsafe_offset=col]) + row - col
            var value = factor[unsafe_offset=entry]

            comptime for k in range(j):
                value = fma(weights[unsafe_offset=k * _PIVOTS + j], solved[k], value)
            solved[j] = value * reciprocals[unsafe_offset=j]
            factor[unsafe_offset=entry] = solved[j]


def _update_tail(
    jobs: Pointer[Int32, MutAnyOrigin],
    offset: Int32,
    columns: Pointer[Int32, MutAnyOrigin],
    factor: Pointer[Float64, MutAnyOrigin],
):
    var job = jobs.unsafe_offset(Int(offset) + 6 * block_idx.x)
    var first = Int(job[unsafe_offset=0])
    var end = Int(job[unsafe_offset=1])
    var row_base = Int(job[unsafe_offset=2])
    var col_base = Int(job[unsafe_offset=3])
    var row_end = Int(job[unsafe_offset=4])
    var col_end = Int(job[unsafe_offset=5])
    var lane = thread_idx.x
    var row = row_base + lane % _TILE_ROWS
    var column_group = lane // _TILE_ROWS
    var left = unsafe_stack_allocation[
        _PIVOTS * _TILE_ROWS, Float64, address_space=AddressSpace.SHARED
    ]()
    var right = unsafe_stack_allocation[
        _PIVOTS * _TILE_COLS, Float64, address_space=AddressSpace.SHARED
    ]()
    for i in range(lane, _PIVOTS * _TILE_ROWS, _THREADS):
        var k = first + i // _TILE_ROWS
        var r = row_base + i % _TILE_ROWS
        left[unsafe_offset=i] = (
            factor[unsafe_offset=Int(columns[unsafe_offset=k]) + r - k] if k < end
            and r < row_end else 0.0
        )
    for i in range(lane, _PIVOTS * _TILE_COLS, _THREADS):
        var k = first + i // _TILE_COLS
        var c = col_base + i % _TILE_COLS
        var weighted = 0.0
        if k < end and c < col_end:
            var diag = Int(columns[unsafe_offset=k])
            weighted = -factor[unsafe_offset=diag] * factor[unsafe_offset=diag + c - k]
        right[unsafe_offset=i] = weighted
    barrier()
    if row >= row_end:
        return

    comptime for i in range(_TILE_COLS // (_THREADS // _TILE_ROWS)):
        var local_col = column_group + i * (_THREADS // _TILE_ROWS)
        var col = col_base + local_col
        if col < col_end and col <= row:
            var entry = Int(columns[unsafe_offset=col]) + row - col
            var value = factor[unsafe_offset=entry]

            comptime for k in range(_PIVOTS):
                value = fma(
                    left[unsafe_offset=k * _TILE_ROWS + lane % _TILE_ROWS],
                    right[unsafe_offset=k * _TILE_COLS + local_col],
                    value,
                )
            factor[unsafe_offset=entry] = value


def _enqueue_factorization(
    ctx: DeviceContext,
    batches: List[_Batch],
    value_count: Int,
    jobs: DeviceBuffer[DType.int32],
    panels: DeviceBuffer[DType.int32],
    rows: DeviceBuffer[DType.int32],
    columns: DeviceBuffer[DType.int32],
    updates: DeviceBuffer[DType.int32],
    destinations: DeviceBuffer[DType.int32],
    input: DeviceBuffer[DType.uint32],
    scatter: DeviceBuffer[DType.uint32],
    values: DeviceBuffer[DType.float64],
    scale: DeviceBuffer[DType.float64],
    factor: DeviceBuffer[DType.float64],
    status: DeviceBuffer[DType.int32],
) raises:
    """Enqueue one numeric factorization of `values` into `factor`."""
    # Clear on the recording stream too. Buffer.enqueue_fill would run
    # on the owning context only once, outside the captured graph.
    ctx.enqueue_memset(factor, 0.0)

    ctx.enqueue_function[_scatter_values](
        Int32(value_count),
        input,
        scatter,
        values,
        factor,
        grid_dim=(value_count + _THREADS - 1) // _THREADS,
        block_dim=_THREADS,
    )
    for i in range(len(batches)):
        var batch = batches[i]
        var offset = Int32(batch.offset)
        if batch.kind == _DENSE_UPDATES:
            ctx.enqueue_function[_add_dense_updates](
                jobs,
                offset,
                panels,
                rows,
                columns,
                destinations,
                factor,
                grid_dim=batch.blocks,
                block_dim=_THREADS,
            )
        elif batch.kind == _SCATTER_UPDATES:
            ctx.enqueue_function[_scatter_updates](
                jobs,
                offset,
                panels,
                rows,
                columns,
                updates,
                destinations,
                factor,
                grid_dim=batch.blocks,
                block_dim=_THREADS,
            )
        elif batch.kind == _FACTOR:
            ctx.enqueue_function[_factor_pivots](
                jobs,
                offset,
                columns,
                scale,
                factor,
                status,
                grid_dim=batch.blocks,
                block_dim=_THREADS,
            )
        elif batch.kind == _SOLVE_ROWS:
            ctx.enqueue_function[_solve_rows](
                jobs,
                offset,
                columns,
                factor,
                grid_dim=batch.blocks,
                block_dim=_THREADS,
            )
        else:
            ctx.enqueue_function[_update_tail](
                jobs,
                offset,
                columns,
                factor,
                grid_dim=batch.blocks,
                block_dim=_THREADS,
            )


struct GpuStartup(Movable):
    var context: Optional[DeviceContext]
    var error: String

    def __init__(out self):
        self.context = None
        self.error = ""

    @staticmethod
    def prepare(raw: Pointer[UInt8, MutUntrackedOrigin], lane: Int):
        _ = lane
        var state = raw.unsafe_bitcast[GpuStartup]()
        try:
            state[].context = DeviceContext()
        except error:
            state[].error = String(error)


struct GpuLdlt(Movable):
    var context: DeviceContext
    var batches: List[_Batch]
    var value_count: Int
    var jobs: DeviceBuffer[DType.int32]
    var panels: DeviceBuffer[DType.int32]
    var rows: DeviceBuffer[DType.int32]
    var columns: DeviceBuffer[DType.int32]
    var updates: DeviceBuffer[DType.int32]
    var destinations: DeviceBuffer[DType.int32]
    var input: DeviceBuffer[DType.uint32]
    var scatter: DeviceBuffer[DType.uint32]
    var values: DeviceBuffer[DType.float64]
    var scale: DeviceBuffer[DType.float64]
    var factor: DeviceBuffer[DType.float64]
    var status: DeviceBuffer[DType.int32]
    var starts: DeviceBuffer[DType.int32]
    var order: DeviceBuffer[DType.int32]
    var transpose: DeviceBuffer[DType.int32]
    var indices: DeviceBuffer[DType.int32]
    var host: List[Float64]
    var pinned: Optional[DeviceBuffer[DType.float64]]
    var graph: Optional[DeviceGraph]

    def __init__(
        out self,
        mut startup: GpuStartup,
        count: Int,
        value_count: Int,
        starts: List[Int],
        order: List[Int],
        scale_row: List[Int32],
        panels: List[Int],
        row_ptr: List[Int],
        rows: List[Int32],
        columns: List[Int],
        incoming_ptr: List[Int],
        incoming: List[PanelUpdate],
        input: List[UInt32],
        scatter: List[UInt32],
    ) raises:
        if startup.error != "":
            raise Error(startup.error)
        var context = startup.context.take() if startup.context else DeviceContext()

        var depths = List[Int](length=count, fill=0)
        var levels = List[_Level]()
        var descriptors = List[Int32](capacity=4 * count)
        var updates = List[Int32]()
        var destinations = List[Int32]()
        var mapped = List[Int32](length=len(columns), fill=-1)
        for panel in range(count):
            var first = panels[panel]
            var end = panels[panel + 1]
            var row_end = end + row_ptr[panel + 1] - row_ptr[panel]
            descriptors.extend(
                [Int32(first), Int32(end), Int32(row_ptr[panel]), Int32(row_ptr[panel + 1])]
            )
            var depth = 0
            var in_first = incoming_ptr[panel]
            var in_end = incoming_ptr[panel + 1]
            for i in range(in_first, in_end):
                depth = max(depth, depths[incoming[i].source] + 1)
            depths[panel] = depth
            while len(levels) <= depth:
                levels.append(_Level())
            ref level = levels[depth]

            if end - first < _TILED_MIN_PIVOTS or row_end - first < _TILED_MIN_ROWS:
                level.small_panels.extend([Int32(first), Int32(end), Int32(row_end)])
            else:
                for p in range(first, end, _PIVOTS):
                    var round_index = (p - first) // _PIVOTS
                    while len(level.rounds) <= round_index:
                        level.rounds.append(_Round())
                    ref round = level.rounds[round_index]
                    var stop = min(p + _PIVOTS, end)
                    var p32 = Int32(p)
                    var stop32 = Int32(stop)
                    var row_end32 = Int32(row_end)
                    round.diagonal.extend([p32, stop32, stop32])
                    for row in range(stop, row_end, _THREADS):
                        round.solve_rows.extend([p32, stop32, Int32(row), row_end32])
                    for col in range(stop, end, _TILE_COLS):
                        for row in range(col, row_end, _TILE_ROWS):
                            round.tail.extend(
                                [p32, stop32, Int32(row), Int32(col), row_end32, Int32(end)]
                            )

            var row_start = row_ptr[panel]
            var end_slot = row_ptr[panel + 1]
            for slot in range(row_start, end_slot):
                mapped[Int(rows[slot])] = Int32(end + slot - row_start)
            for i in range(in_first, in_end):
                var entry = incoming[i]
                var source_end = panels[entry.source + 1]
                var source_row_end = row_ptr[entry.source + 1]

                # Where each source row lands in this panel's packed columns.
                var dense = (
                    source_end - panels[entry.source] >= _DENSE_MIN_PIVOTS
                    and entry.split - entry.first >= _DENSE_MIN_COLUMNS
                    and source_row_end - entry.first >= _DENSE_MIN_ROWS
                )
                # Schedule at the first level after the source is factored.
                # This spreads the updates into large separators across levels.
                var update_depth = depths[entry.source] + 1
                if len(destinations) + source_row_end - entry.first > 2_147_483_647:
                    raise Error("GPU LDLT row map exceeds signed 32-bit indexing")
                var map_start = Int32(len(destinations))
                for slot in range(entry.first, source_row_end):
                    var label = Int(rows[slot])
                    destinations.append(Int32(label) if label < end else mapped[label])
                if dense:
                    for col in range(entry.first, entry.split, _TILE_COLS):
                        for row in range(col, source_row_end, _TILE_ROWS):
                            levels[update_depth].dense_updates.extend(
                                [
                                    Int32(entry.source),
                                    Int32(entry.split),
                                    map_start,
                                    Int32(row),
                                    Int32(col),
                                    Int32(entry.first),
                                ]
                            )
                    continue
                var update = Int32(len(updates))
                updates.extend(
                    [
                        Int32(entry.source),
                        Int32(entry.first),
                        Int32(entry.split),
                        map_start,
                    ]
                )
                for col in range(entry.first, entry.split, _UPDATE_COLUMNS):
                    for row in range(col, source_row_end, _SCATTER_ROWS):
                        levels[update_depth].updates.extend([update, Int32(col), Int32(row)])

        var batches = List[_Batch]()
        var jobs = List[Int32]()
        for depth in range(len(levels)):
            ref level = levels[depth]
            _add_batch(batches, jobs, _DENSE_UPDATES, 6, level.dense_updates)
            # Unused lane segments of the last workgroup carry no update.
            while (len(level.updates) // 3) % _SCATTER_SEGMENTS != 0:
                level.updates.extend([Int32(-1), Int32(0), Int32(0)])
            _add_batch(batches, jobs, _SCATTER_UPDATES, 3 * _SCATTER_SEGMENTS, level.updates)
            if len(level.rounds) > 0:
                level.small_panels.extend(level.rounds[0].diagonal.copy())
            _add_batch(batches, jobs, _FACTOR, 3, level.small_panels)
            for i in range(len(level.rounds)):
                ref round = level.rounds[i]
                if i > 0:
                    _add_batch(batches, jobs, _FACTOR, 3, round.diagonal)
                _add_batch(batches, jobs, _SOLVE_ROWS, 4, round.solve_rows)
                _add_batch(batches, jobs, _UPDATE_TAIL, 6, round.tail)

        self.context = context
        self.batches = batches^
        self.value_count = value_count
        self.jobs = _upload(context, jobs)
        self.panels = _upload(context, descriptors)
        self.rows = _upload(context, rows)
        self.columns = _upload(context, _int32_list(columns))
        self.updates = _upload(context, updates)
        self.destinations = _upload(context, destinations)
        self.input = context.enqueue_create_buffer[DType.uint32](value_count)
        self.scatter = context.enqueue_create_buffer[DType.uint32](value_count)
        self.values = context.enqueue_create_buffer[DType.float64](len(input))
        self.scale = context.enqueue_create_buffer[DType.float64](len(columns) - 1)
        self.factor = context.enqueue_create_buffer[DType.float64](columns[panels[count]])
        self.status = context.enqueue_create_buffer[DType.int32](1)
        self.input.enqueue_copy_from(Span(input)[:value_count])
        self.scatter.enqueue_copy_from(Span(scatter)[:value_count])
        self.host = make_huge_list(columns[len(columns) - 1], Float64(0))
        self.pinned = None
        var n = len(order)
        # Transpose the lower CSC pattern once. Filling each row backward
        # turns its exclusive end into the start used by the scaling kernel.
        var ends = List[Int32](length=n + 1, fill=0)
        for r in scale_row:
            ends[Int(r)] += 1
        for i in range(1, n + 1):
            ends[i] += ends[i - 1]
        var indices = List[Int32](length=len(scale_row), fill=0)
        for i in range(len(scale_row)):
            var r = Int(scale_row[i])
            ends[r] -= 1
            indices[Int(ends[r])] = Int32(i)
        self.starts = _upload(context, _int32_list(starts))
        self.order = _upload(context, _int32_list(order))
        self.transpose = _upload(context, ends)
        self.indices = _upload(context, indices)
        self.graph = None
        context.synchronize()
        if getenv("STRUT_GPU_GRAPH") != "0":
            self.graph = self._record()
        # Register just the contiguous prefix used for asynchronous readback.
        self.pinned = context.wrap_host_memory[DType.float64](
            self.host.unsafe_ptr(), len(self.factor)
        )

    def __deinit__(deinit self):
        # Deregistration is queued. Drain it before releasing the backing list.
        self.pinned = None
        try:
            self.context.synchronize()
        except:
            abort("GPU factor host memory release failed")
        _ = len(self.host)

    def _record(self) raises -> DeviceGraph:
        """Capture the launch sequence once; every refactorization replays it."""

        def build(mut builder: DeviceGraphBuilder) raises {imm}:
            with builder.recording_context() as recording:
                self._enqueue(recording)

        return DeviceGraph.create(self.context, build)

    def _enqueue(self, ctx: DeviceContext) raises:
        _enqueue_factorization(
            ctx,
            self.batches,
            self.value_count,
            self.jobs,
            self.panels,
            self.rows,
            self.columns,
            self.updates,
            self.destinations,
            self.input,
            self.scatter,
            self.values,
            self.scale,
            self.factor,
            self.status,
        )

    def begin(self, values: List[Float64], mut scale: List[Float64]) raises:
        self.values.enqueue_copy_from(Span(values))
        self.status.enqueue_fill(0)
        self.context.enqueue_function[_row_maxima](
            Int32(len(scale)),
            self.starts,
            self.order,
            self.transpose,
            self.indices,
            self.values,
            self.scale,
            self.status,
            grid_dim=(len(scale) * WARP_SIZE + _THREADS - 1) // _THREADS,
            block_dim=_THREADS,
        )
        self.scale.enqueue_copy_to(Span(scale))
        self.context.synchronize()
        if self.graph:
            self.graph.value().replay()
        else:
            self._enqueue(self.context)

        # Only the device prefix is copied. Workers can write the disjoint
        # suffix of the pinned host factor while this transfer is in flight.
        self.factor.enqueue_copy_to(self.pinned.value())

    def finish(self) raises -> Bool:
        var invalid = List[Int32](length=1, fill=0)
        self.status.enqueue_copy_to(Span(invalid))

        self.context.synchronize()
        return invalid[0] == 0
