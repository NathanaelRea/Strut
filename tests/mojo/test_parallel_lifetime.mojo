"""Parallel tasks must only read storage that lives until the join.

`strut_parallelize` used to start each task from a local closure that captured
`func`. Every task frame then pointed at that closure's captures, a local whose
lifetime ended once the last task had started. Bounds-checked builds reused its
stack slot for index-check temporaries in the caller's own chunk, so workers
read garbage and crashed. Run this file with `-D ASSERT=safe`: release code
generation happened not to reuse the slot.

`strut_parallelize_overlapped` runs the caller's own work before its chunk, and
crashed the same way when it started tasks from such a closure.
"""

from std.testing import assert_equal, TestSuite

from solver.parallel import strut_parallelize, strut_parallelize_overlapped, unsafe_untrack

comptime _ROUNDS = 50_000
comptime _OVERLAPPED_ROUNDS = 5_000


@inline(.never)
def _run_rounds(mut counts: List[Int], tasks: Int):
    var counts_ptr = unsafe_untrack(Pointer(to=counts))
    for _ in range(_ROUNDS):

        def bump(task: Int) {imm}:
            # The bounds-checked index gives the caller's chunk stack temporaries.
            counts_ptr[][task] += 1

        strut_parallelize(bump, tasks)


@inline(.never)
def _run_overlapped_rounds(mut counts: List[Int], tasks: Int):
    var counts_ptr = unsafe_untrack(Pointer(to=counts))
    for _ in range(_OVERLAPPED_ROUNDS):

        def bump(task: Int) {imm}:
            counts_ptr[][task] += 1

        def first() {imm}:
            # Runs on the caller while the workers run, before its own chunk.
            counts_ptr[][tasks] += 1

        strut_parallelize_overlapped(bump, tasks, first)


def test_overlapped_tasks_outlive_caller_work() raises:
    var task_counts: List[Int] = [2, 8]
    for tasks in task_counts:
        var counts = List[Int](length=tasks + 1, fill=0)
        _run_overlapped_rounds(counts, tasks)
        for task in range(tasks + 1):
            assert_equal(counts[task], _OVERLAPPED_ROUNDS)


def test_tasks_outlive_caller_chunk() raises:
    var task_counts: List[Int] = [2, 8]
    for tasks in task_counts:
        var counts = List[Int](length=tasks, fill=0)
        _run_rounds(counts, tasks)
        for task in range(tasks):
            assert_equal(counts[task], _ROUNDS)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
