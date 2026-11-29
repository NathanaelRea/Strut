"""Numeric LDLᵀ on a Mojo device, using the CPU solver's packed supernodes."""

from max.gpu import WARP_SIZE, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext, DeviceGraph, DeviceGraphBuilder
from max.gpu.sync import barrier
from solver.panel_update import PanelUpdate
from std.atomic import Atomic, Ordering
from std.collections import Array, List
from std.math import fma, isfinite
from std.memory import AddressSpace, unsafe_stack_allocation
from std.os import getenv

comptime _THREADS = 128
comptime _UPDATE_COLUMNS = 4
comptime _PIVOTS = 16
comptime _TILE_ROWS = 32
comptime _TILE_COLS = 16

comptime _ADD_UPDATES = 0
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


@always_inline
def _find_row(rows: Pointer[Int32, MutAnyOrigin], first: Int, end: Int, row: Int) -> Int:
    var lo = first
    var hi = end
    var first_row = Int(rows[unsafe_offset=first])
    var last_row = Int(rows[unsafe_offset=end - 1])
    if row < first_row or row > last_row:
        return -1
    if last_row - first_row == end - first - 1:
        return first + row - first_row
    while lo < hi:
        var mid = lo + (hi - lo) // 2
        if Int(rows[unsafe_offset=mid]) < row:
            lo = mid + 1
        else:
            hi = mid
    return lo if lo < end and Int(rows[unsafe_offset=lo]) == row else -1


def _add_updates(
    jobs: Pointer[Int32, MutAnyOrigin],
    offset: Int32,
    panels: Pointer[Int32, MutAnyOrigin],
    rows: Pointer[Int32, MutAnyOrigin],
    columns: Pointer[Int32, MutAnyOrigin],
    updates: Pointer[Int32, MutAnyOrigin],
    factor: Pointer[Float64, MutAnyOrigin],
):
    var job = jobs.unsafe_offset(Int(offset) + 5 * block_idx.x)
    var panel = panels.unsafe_offset(4 * Int(job[unsafe_offset=0]))
    var end = Int(panel[unsafe_offset=1])
    var row_start = Int(panel[unsafe_offset=2])
    var row_offset = Int(job[unsafe_offset=2]) + thread_idx.x
    if row_offset >= end + Int(panel[unsafe_offset=3]) - row_start:
        return
    var row = row_offset if row_offset < end else Int(
        rows[unsafe_offset=row_start + row_offset - end]
    )
    var col_base = Int(job[unsafe_offset=1])
    var value = Array[Float64, _UPDATE_COLUMNS](fill=0.0)
    var destination = Array[Int, _UPDATE_COLUMNS](fill=-1)

    comptime for i in range(_UPDATE_COLUMNS):
        var col = col_base + i
        if col < end and col <= row_offset:
            destination[i] = Int(columns[unsafe_offset=col]) + row_offset - col
            value[i] = factor[unsafe_offset=destination[i]]

    # A workgroup owns these destinations. It can accumulate all incoming
    # contributions in registers without global floating-point atomics.
    for u in range(Int(job[unsafe_offset=3]), Int(job[unsafe_offset=4]), 2 + _UPDATE_COLUMNS):
        var source = panels.unsafe_offset(4 * Int(updates[unsafe_offset=u]))
        var slot = _find_row(
            rows, Int(updates[unsafe_offset=u + 1]), Int(source[unsafe_offset=3]), row
        )
        if slot < 0:
            continue
        var external = Int(source[unsafe_offset=1]) - Int(source[unsafe_offset=2])
        for k in range(Int(source[unsafe_offset=0]), Int(source[unsafe_offset=1])):
            var diag = Int(columns[unsafe_offset=k])
            var base = diag + external - k
            var d = -factor[unsafe_offset=diag]
            var left = factor[unsafe_offset=base + slot]

            comptime for i in range(_UPDATE_COLUMNS):
                var col_slot = Int(updates[unsafe_offset=u + 2 + i])
                if destination[i] >= 0 and col_slot >= 0:
                    value[i] = fma(d * factor[unsafe_offset=base + col_slot], left, value[i])

    comptime for i in range(_UPDATE_COLUMNS):
        if destination[i] >= 0:
            factor[unsafe_offset=destination[i]] = value[i]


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
    dense_destinations: DeviceBuffer[DType.int32],
    input: DeviceBuffer[DType.uint32],
    scatter: DeviceBuffer[DType.uint32],
    values: DeviceBuffer[DType.float64],
    scale: DeviceBuffer[DType.float64],
    factor: DeviceBuffer[DType.float64],
    status: DeviceBuffer[DType.int32],
) raises:
    """Enqueue one numeric factorization of `values` into `factor`."""
    factor.enqueue_fill(0.0)
    status.enqueue_fill(0)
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
                dense_destinations,
                factor,
                grid_dim=batch.blocks,
                block_dim=_THREADS,
            )
        elif batch.kind == _ADD_UPDATES:
            ctx.enqueue_function[_add_updates](
                jobs,
                offset,
                panels,
                rows,
                columns,
                updates,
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


struct GpuLdlt(Copyable, Movable):
    var context: DeviceContext
    var batches: List[_Batch]
    var value_count: Int
    var jobs: DeviceBuffer[DType.int32]
    var panels: DeviceBuffer[DType.int32]
    var rows: DeviceBuffer[DType.int32]
    var columns: DeviceBuffer[DType.int32]
    var updates: DeviceBuffer[DType.int32]
    var dense_destinations: DeviceBuffer[DType.int32]
    var input: DeviceBuffer[DType.uint32]
    var scatter: DeviceBuffer[DType.uint32]
    var values: DeviceBuffer[DType.float64]
    var scale: DeviceBuffer[DType.float64]
    var factor: DeviceBuffer[DType.float64]
    var status: DeviceBuffer[DType.int32]
    var graph: Optional[DeviceGraph]

    def __init__(
        out self,
        panels: List[Int],
        row_ptr: List[Int],
        rows: List[Int32],
        columns: List[Int],
        incoming_ptr: List[Int],
        incoming: List[PanelUpdate],
        input: List[UInt32],
        scatter: List[UInt32],
    ) raises:
        var context = DeviceContext()
        var count = len(panels) - 1
        var depths = List[Int](length=count, fill=0)
        var levels = List[_Level]()
        var descriptors = List[Int32](capacity=4 * count)
        var updates = List[Int32]()
        var dense_destinations = List[Int32]()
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

            if end - first < 32 or row_end - first < 96:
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

            var sparse_incoming = List[PanelUpdate]()
            for i in range(in_first, in_end):
                var entry = incoming[i]
                var source_end = panels[entry.source + 1]
                var source_row_end = row_ptr[entry.source + 1]
                if (
                    source_end - panels[entry.source] < 16
                    or entry.split - entry.first < 12
                    or source_row_end - entry.first < 64
                ):
                    sparse_incoming.append(entry)
                    continue
                var map_start = Int32(len(dense_destinations))
                var cursor = row_ptr[panel]
                var end_slot = row_ptr[panel + 1]
                for slot in range(entry.first, source_row_end):
                    var label = Int(rows[slot])
                    if label < end:
                        dense_destinations.append(Int32(label))
                    else:
                        while cursor < end_slot and Int(rows[cursor]) < label:
                            cursor += 1
                        if cursor == end_slot or Int(rows[cursor]) != label:
                            raise Error("Invalid row in GPU LDLT dense update")
                        dense_destinations.append(Int32(end + cursor - row_ptr[panel]))
                for col in range(entry.first, entry.split, _TILE_COLS):
                    for row in range(col, source_row_end, _TILE_ROWS):
                        level.dense_updates.extend(
                            [
                                Int32(entry.source),
                                Int32(entry.split),
                                map_start,
                                Int32(row),
                                Int32(col),
                                Int32(entry.first),
                            ]
                        )

            for col in range(first, end, _UPDATE_COLUMNS):
                var update_start = len(updates)
                for entry in sparse_incoming:
                    if (
                        Int(rows[entry.first]) >= col + _UPDATE_COLUMNS
                        or Int(rows[entry.split - 1]) < col
                    ):
                        continue
                    var slots = Array[Int32, _UPDATE_COLUMNS](fill=-1)
                    var overlapping = False
                    for k in range(entry.first, entry.split):
                        var label = Int(rows[k])
                        if label >= col + _UPDATE_COLUMNS:
                            break
                        if label >= col:
                            slots[label - col] = Int32(k)
                            overlapping = True
                    if overlapping:
                        updates.append(Int32(entry.source))
                        updates.append(Int32(entry.first))
                        for k in range(_UPDATE_COLUMNS):
                            updates.append(slots[k])
                if update_start < len(updates):
                    for row in range(col, row_end, _THREADS):
                        level.updates.extend(
                            [
                                Int32(panel),
                                Int32(col),
                                Int32(row),
                                Int32(update_start),
                                Int32(len(updates)),
                            ]
                        )

        var batches = List[_Batch]()
        var jobs = List[Int32]()
        for depth in range(len(levels)):
            ref level = levels[depth]
            _add_batch(batches, jobs, _DENSE_UPDATES, 6, level.dense_updates)
            _add_batch(batches, jobs, _ADD_UPDATES, 5, level.updates)
            _add_batch(batches, jobs, _FACTOR, 3, level.small_panels)
            for i in range(len(level.rounds)):
                ref round = level.rounds[i]
                _add_batch(batches, jobs, _FACTOR, 3, round.diagonal)
                _add_batch(batches, jobs, _SOLVE_ROWS, 4, round.solve_rows)
                _add_batch(batches, jobs, _UPDATE_TAIL, 6, round.tail)

        self.context = context
        self.batches = batches^
        self.value_count = len(input)
        self.jobs = _upload(context, jobs)
        self.panels = _upload(context, descriptors)
        self.rows = _upload(context, rows)
        self.columns = _upload(context, _int32_list(columns))
        self.updates = _upload(context, updates)
        self.dense_destinations = _upload(context, dense_destinations)
        self.input = context.enqueue_create_buffer[DType.uint32](len(input))
        self.scatter = context.enqueue_create_buffer[DType.uint32](len(scatter))
        self.values = context.enqueue_create_buffer[DType.float64](len(input))
        self.scale = context.enqueue_create_buffer[DType.float64](len(columns) - 1)
        self.factor = context.enqueue_create_buffer[DType.float64](columns[len(columns) - 1])
        self.status = context.enqueue_create_buffer[DType.int32](1)
        self.input.enqueue_copy_from(Span(input))
        self.scatter.enqueue_copy_from(Span(scatter))
        self.graph = None
        context.synchronize()
        if getenv("STRUT_GPU_GRAPH") != "0":
            self.graph = self._record()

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
            self.dense_destinations,
            self.input,
            self.scatter,
            self.values,
            self.scale,
            self.factor,
            self.status,
        )

    def factorize(
        self, values: List[Float64], scale: List[Float64], mut result: List[Float64]
    ) raises -> Bool:
        self.values.enqueue_copy_from(Span(values))
        self.scale.enqueue_copy_from(Span(scale))
        if self.graph:
            self.graph.value().replay()
        else:
            self._enqueue(self.context)
        var invalid = List[Int32](length=1, fill=0)
        self.status.enqueue_copy_to(Span(invalid))
        self.factor.enqueue_copy_to(Span(result))
        self.context.synchronize()
        return invalid[0] == 0
