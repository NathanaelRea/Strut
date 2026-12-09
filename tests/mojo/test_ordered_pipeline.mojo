"""The ordered element pipeline scatters every element once, in order, from its own slot.

`ordered_element_pipeline` scatters batch k on the calling thread while workers
compute batch k + 1 into the other half of the result slots. These checks
record which element each slot holds when the scatter reads it, for sweeps of
zero to several batches at 1 to 8 workers. The scatter frees each slot it
reads, so reading the wrong half, or a slot twice, shows up as a mismatch.
Many short rounds repeat the hand-off between the halves under contention.

Run with `-D ASSERT=safe`, so a slot outside the result buffers fails loudly.
test_parallel_lifetime covers the lifetime of the closures the workers run.
"""

from std.testing import TestSuite, assert_equal, assert_true

from solver.assembly.parallel_elements import (
    ElementWorkPlan,
    ParallelElementWork,
    ordered_element_pipeline,
)
from solver.parallel import unsafe_untrack

comptime _FREE = -1
comptime _MATRIX_SIZE = 3
comptime _FORCE_SIZE = 2
comptime _STRESS_ROUNDS = 2_000


def _uneven_plan(length: Int, threads: Int) -> ElementWorkPlan:
    # Minimum work 1, so every sweep of two or more elements uses min(threads, length) workers.
    var plan = ElementWorkPlan(1)
    plan.threads = threads
    for index in range(length):
        plan.append(1 + (index * 7) % 5)
    return plan^


def _label(length: Int, capacity: Int, threads: Int) -> String:
    return (
        "length "
        + String(length)
        + ", capacity "
        + String(capacity)
        + ", threads "
        + String(threads)
    )


@inline(.never)
def _run_pipeline(length: Int, capacity: Int, threads: Int) -> Int:
    """Return the number of mismatches the sweep produced."""
    var plan = _uneven_plan(length, threads)
    var slots = List[Int](length=2 * capacity, fill=_FREE)
    var evaluations = List[Int](length=length, fill=0)
    var high_worker = List[Int](length=length, fill=0)
    var next_element = 0
    var mismatches = 0
    var slot_values = unsafe_untrack(Pointer(to=slots))
    var evaluation_counts = unsafe_untrack(Pointer(to=evaluations))
    var workers_seen = unsafe_untrack(Pointer(to=high_worker))
    var next_ptr = unsafe_untrack(Pointer(to=next_element))
    var mismatch_ptr = unsafe_untrack(Pointer(to=mismatches))

    def evaluate(index: Int, worker: Int, slot: Int) {imm}:
        slot_values[][slot] = index
        evaluation_counts[][index] += 1
        workers_seen[][index] = worker

    def scatter(start: Int, count: Int, first_slot: Int) {imm}:
        if start != next_ptr[]:
            mismatch_ptr[] += 1
        for local in range(count):
            if slot_values[][first_slot + local] != start + local:
                mismatch_ptr[] += 1
            slot_values[][first_slot + local] = _FREE
        next_ptr[] = start + count

    var times = ordered_element_pipeline(plan, length, capacity, evaluate, scatter, True)
    # The workers write `slots` through an untracked pointer, so this use after
    # the sweep is what keeps it alive until the join. Every slot written must
    # also have been scattered.
    for value in slots:
        if value != _FREE:
            mismatches += 1
    if next_element != length:
        mismatches += 1
    for index in range(length):
        if evaluations[index] != 1 or high_worker[index] >= threads:
            mismatches += 1
    if times.overlapped_ns < 0 or times.overlapped_ns > times.scatter_ns:
        mismatches += 1
    return mismatches


def test_pipeline_scatters_each_element_in_order() raises:
    for threads in [1, 2, 3, 8]:
        for capacity in [1, 3, 64]:
            for length in [
                0,
                1,
                capacity - 1,
                capacity,
                capacity + 1,
                2 * capacity,
                5 * capacity + 3,
            ]:
                assert_equal(
                    _run_pipeline(length, capacity, threads), 0, _label(length, capacity, threads)
                )


def test_pipeline_rounds_hand_off_halves() raises:
    var mismatches = 0
    for round in range(_STRESS_ROUNDS):
        mismatches += _run_pipeline(9 + round % 4, 2, 8)
    assert_equal(mismatches, 0)


@fieldwise_init
struct _Values(ImplicitlyCopyable):
    var scratch_errors: Pointer[Int, MutUntrackedOrigin]


def _compute_values(
    ctx: _Values,
    index: Int,
    worker: Int,
    matrix: Pointer[Float64, MutUntrackedOrigin],
    force: Pointer[Float64, MutUntrackedOrigin],
    scratch: Pointer[Float64, MutUntrackedOrigin],
):
    # Scratch belongs to one worker at a time; another worker writing it shows up here.
    scratch[unsafe_offset=0] = Float64(worker)
    scratch[unsafe_offset=1] = Float64(index)
    for entry in range(_MATRIX_SIZE):
        matrix[unsafe_offset=entry] = Float64(1000 * index + entry)
    for entry in range(_FORCE_SIZE):
        force[unsafe_offset=entry] = Float64(100 * index + entry)
    if scratch[unsafe_offset=0] != Float64(worker) or scratch[unsafe_offset=1] != Float64(index):
        ctx.scratch_errors[] += 1


@fieldwise_init
struct _Collector(ImplicitlyCopyable):
    var matrices: Pointer[List[Float64], ImmUntrackedOrigin]
    var forces: Pointer[List[Float64], ImmUntrackedOrigin]
    var next_element: Pointer[Int, MutUntrackedOrigin]
    var mismatches: Pointer[Int, MutUntrackedOrigin]


def _add_values(ctx: _Collector, index: Int, matrix_offset: Int, force_offset: Int):
    if index != ctx.next_element[]:
        ctx.mismatches[] += 1
    ctx.next_element[] = index + 1
    for entry in range(_MATRIX_SIZE):
        if ctx.matrices[][matrix_offset + entry] != Float64(1000 * index + entry):
            ctx.mismatches[] += 1
    for entry in range(_FORCE_SIZE):
        if ctx.forces[][force_offset + entry] != Float64(100 * index + entry):
            ctx.mismatches[] += 1


@inline(.never)
def _run_work(length: Int, capacity: Int, threads: Int) raises:
    var work = ParallelElementWork(capacity, _MATRIX_SIZE, _FORCE_SIZE, 2, 1)
    work.plan = _uneven_plan(length, threads)
    work.finish_plan()
    var label = _label(length, capacity, threads)
    assert_equal(work.pipelined, length > capacity and threads > 1, label)
    var slots = 2 * capacity if work.pipelined else capacity
    assert_equal(len(work.matrices), slots * _MATRIX_SIZE, label)
    assert_equal(len(work.forces), slots * _FORCE_SIZE, label)

    # The counters are reached through untracked pointers, so the checks after
    # the sweep are what keep them alive until the join.
    var scratch_errors = 0
    var next_element = 0
    var mismatches = 0
    var values = _Values(unsafe_untrack(Pointer(to=scratch_errors)))
    var collector = _Collector(
        unsafe_untrack(Pointer(to=work.matrices)),
        unsafe_untrack(Pointer(to=work.forces)),
        unsafe_untrack(Pointer(to=next_element)),
        unsafe_untrack(Pointer(to=mismatches)),
    )
    _ = work.compute_and_scatter[_Values, _compute_values, _Collector, _add_values](
        values, collector, length
    )
    assert_equal(next_element, length, label)
    assert_equal(mismatches, 0, label)
    assert_equal(scratch_errors, 0, label)


def test_parallel_work_pipelines_only_planned_sweeps() raises:
    for threads in [1, 2, 8]:
        for capacity in [1, 4, 16]:
            for length in [1, capacity, capacity + 1, 3 * capacity + 2]:
                _run_work(length, capacity, threads)


def test_parallel_work_counts_scatter_time() raises:
    var work = ParallelElementWork(4, _MATRIX_SIZE, _FORCE_SIZE, 2, 1)
    work.plan = _uneven_plan(30, 4)
    work.finish_plan()
    assert_true(work.pipelined)
    var scratch_errors = 0
    var next_element = 0
    var mismatches = 0
    var values = _Values(unsafe_untrack(Pointer(to=scratch_errors)))
    var collector = _Collector(
        unsafe_untrack(Pointer(to=work.matrices)),
        unsafe_untrack(Pointer(to=work.forces)),
        unsafe_untrack(Pointer(to=next_element)),
        unsafe_untrack(Pointer(to=mismatches)),
    )
    var times = work.compute_and_scatter[_Values, _compute_values, _Collector, _add_values](
        values, collector, 30, True
    )
    # Using every counter after the sweep keeps it alive until the join.
    assert_equal(next_element, 30)
    assert_equal(mismatches, 0)
    assert_equal(scratch_errors, 0)
    assert_true(times.scatter_ns > 0)
    assert_true(times.overlapped_ns > 0 and times.overlapped_ns <= times.scatter_ns)


def test_parallel_work_serial_tail_counts_no_overlap() raises:
    # Five elements in batches of four: the second batch holds one element, so
    # one worker computes it after the first batch's scatter and nothing overlaps.
    var work = ParallelElementWork(4, _MATRIX_SIZE, _FORCE_SIZE, 2, 1)
    work.plan = _uneven_plan(5, 4)
    work.finish_plan()
    assert_true(work.pipelined)
    var scratch_errors = 0
    var next_element = 0
    var mismatches = 0
    var values = _Values(unsafe_untrack(Pointer(to=scratch_errors)))
    var collector = _Collector(
        unsafe_untrack(Pointer(to=work.matrices)),
        unsafe_untrack(Pointer(to=work.forces)),
        unsafe_untrack(Pointer(to=next_element)),
        unsafe_untrack(Pointer(to=mismatches)),
    )
    var times = work.compute_and_scatter[_Values, _compute_values, _Collector, _add_values](
        values, collector, 5, True
    )
    # Using every counter after the sweep keeps it alive until the join.
    assert_equal(next_element, 5)
    assert_equal(mismatches, 0)
    assert_equal(scratch_errors, 0)
    assert_true(times.scatter_ns > 0)
    assert_equal(times.overlapped_ns, 0)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
