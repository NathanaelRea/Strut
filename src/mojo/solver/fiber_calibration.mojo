"""Measure complete FP64 fiber sweeps on the installed host and GPU.

The analytic section is independent of the user's model. Each family and
size gets fresh device state and a matching CPU section. Timings exclude
allocation and parity checks but include transfers, commit and synchronization.
"""

from tuning.calibration import (
    FIBER_CALIBRATION_TOLERANCE,
    FIBER_CALIBRATION_WARMUP,
    FIBER_CALIBRATION_STEPS,
    FIBER_CALIBRATION_SECTION_SIZE,
    fiber_calibration_slots,
)
from std.collections import List
from std.math import isfinite
from solver.threads import positive_hint, solver_thread_count
from std.time import perf_counter_ns
from tuning.gpu import GPU_FIBER_LANES, gpu_pool_bytes
from materials import UniMaterialDef
from sections.fiber2d import FiberCell
from sections.fiber3d import (
    CONCRETE01_BANKED_SLOT_BYTES,
    CONCRETE02_BANKED_SLOT_BYTES,
    STEEL02_BANKED_SLOT_BYTES,
    FiberSection3dDef,
    _build_fiber_section3d_def,
    fiber_section3d_commit_runtime_all,
    fiber_section3d_revert_trial_runtime_all,
    fiber_section3d_runtime_alloc_instances,
    fiber_section3d_runtime_reserve_instances,
    fiber_section3d_set_trial_instance,
)
from sections.fiber_kernels import fiber_same_bits
from solver.parallel import strut_parallelize, unsafe_untrack
from strut_fibers import FiberDevice
from tag_types import UniMaterialTypeTag

comptime _SUMS = 9


def _family_name(family: Int) -> String:
    if family == 0:
        return "steel02"
    if family == 1:
        return "concrete01"
    return "concrete02"


def _family_params(family: Int) -> List[Float64]:
    """p0 to p10 of the family's material definition."""
    if family == 0:
        # fy, E0, b, R0, cR1, cR2, a1, a2, a3, a4, sigInit.
        return [66.8, 29000.0, 0.01, 18.0, 0.925, 0.15, 0.0, 1.0, 0.0, 1.0, 0.0]
    if family == 1:
        # fpc, epsc0, fpcu, epscu.
        return [-6.0, -0.003, -1.2, -0.012, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    # fpc, epsc0, fpcu, epscu, rat, ft, Ets.
    return [-6.0, -0.003, -1.2, -0.012, 0.1, 0.6, 300.0, 0.0, 0.0, 0.0, 0.0]


def _family_tag(family: Int) -> Int:
    if family == 0:
        return UniMaterialTypeTag.Steel02
    if family == 1:
        return UniMaterialTypeTag.Concrete01
    return UniMaterialTypeTag.Concrete02


def _calibration_material(family: Int) -> UniMaterialDef:
    var params = _family_params(family)
    return UniMaterialDef(
        _family_tag(family),
        params[0],
        params[1],
        params[2],
        params[3],
        params[4],
        params[5],
        params[6],
        params[7],
        params[8],
        params[9],
        params[10],
    )


def _family_stride(sec: FiberSection3dDef, family: Int) -> Int:
    if family == 0:
        return sec.steel02_instance_stride
    if family == 1:
        return sec.concrete01_instance_stride
    return sec.concrete02_instance_stride


def _family_geometry(sec: FiberSection3dDef, family: Int, stride: Int) -> List[Float64]:
    """y_rel, z_rel, area of every fiber slot, in the host's packed order."""
    var geometry: List[Float64] = []
    geometry.reserve(3 * stride)
    for i in range(stride):
        if family == 0:
            geometry.append(sec.steel02_y_rel[i])
            geometry.append(sec.steel02_z_rel[i])
            geometry.append(sec.steel02_area[i])
        elif family == 1:
            geometry.append(sec.concrete01_y_rel[i])
            geometry.append(sec.concrete01_z_rel[i])
            geometry.append(sec.concrete01_area[i])
        else:
            geometry.append(sec.concrete02_y_rel[i])
            geometry.append(sec.concrete02_z_rel[i])
            geometry.append(sec.concrete02_area[i])
    return geometry^


def _fill_deformations(mut inputs: List[Float64], count: Int, step: Int):
    """Yielding, crushing and reversals, different in every instance."""
    var path: List[Float64] = [-0.004, -0.001, 0.004, 0.001, -0.005, 0.003, -0.001, 0.002]
    var strain = path[step % len(path)] * (1.0 + 0.1 * Float64(step // len(path)))
    for j in range(count):
        inputs[3 * j] = strain * (1.0 + Float64(j % 50) * 0.02)
        inputs[3 * j + 1] = Float64(j % 19 - 9) * 0.00003
        inputs[3 * j + 2] = Float64(step % 7 - 3) * 0.00013


def _host_trial(
    mut defs: List[FiberSection3dDef],
    inputs: List[Float64],
    mut responses: List[Float64],
    count: Int,
    workers: Int,
):
    ref sec_def = defs[0]
    var section = unsafe_untrack(Pointer(to=sec_def))
    var source = unsafe_untrack(inputs.unsafe_ptr())
    var target = unsafe_untrack(responses.unsafe_ptr())

    def run(worker: Int) {imm}:
        var start = worker * count // workers
        var end = (worker + 1) * count // workers
        ref data = section[]
        for j in range(start, end):
            var r = fiber_section3d_set_trial_instance(
                data,
                j,
                source[unsafe_offset=3 * j],
                source[unsafe_offset=3 * j + 1],
                source[unsafe_offset=3 * j + 2],
            )
            var row = target.unsafe_offset(_SUMS * j)
            row[unsafe_offset=0] = r.axial_force
            row[unsafe_offset=1] = r.moment_y
            row[unsafe_offset=2] = r.moment_z
            row[unsafe_offset=3] = r.k11
            row[unsafe_offset=4] = r.k12
            row[unsafe_offset=5] = r.k13
            row[unsafe_offset=6] = r.k22
            row[unsafe_offset=7] = r.k23
            row[unsafe_offset=8] = r.k33

    strut_parallelize(run, workers)


def _ms(ns: Int) -> Float64:
    return Float64(ns) * 1e-6


def measure_fiber_case(
    family: Int, fibers: Int, target_slots: Int, warmup: Int, steps: Int, workers: Int
) raises -> Bool:
    """Time one family at one size. Returns whether the device matched the host."""
    var params = _family_params(family)
    var materials: List[UniMaterialDef] = [_calibration_material(family)]
    var cells: List[FiberCell] = []
    var rows = fibers // 8
    for i in range(fibers):
        cells.append(
            FiberCell(
                Float64(i % 8) - 3.5,
                Float64(i // 8) - 0.5 * Float64(rows - 1),
                1.0 + Float64(i) * 0.01,
                0,
            )
        )
    var defs: List[FiberSection3dDef] = []
    defs.append(_build_fiber_section3d_def(0, fibers, 0.0, 0.0, cells, materials))
    var stride = _family_stride(defs[0], family)
    if stride < fibers or stride % GPU_FIBER_LANES != 0:
        raise Error("section did not take the compiled SIMD path of its family")
    var count = max(1, target_slots // stride)
    var active = min(workers, count)
    # Deferred history is what a model of this size selects on the host.
    fiber_section3d_runtime_reserve_instances(defs[0], count, True)
    _ = fiber_section3d_runtime_alloc_instances(defs[0], count)

    var groups = List[Int32](length=count, fill=0)
    var gpu = FiberDevice(
        count, stride, groups, params, _family_geometry(defs[0], family, stride), family
    )
    var inputs = List[Float64](length=3 * count, fill=0.0)
    var expected = List[Float64](length=_SUMS * count, fill=0.0)

    var cpu_trial = Int(0)
    var cpu_commit = Int(0)
    var gpu_trial = Int(0)
    var gpu_commit = Int(0)
    var cpu_min = Int(0)
    var gpu_min = Int(0)
    var worst = 0.0
    var mismatches = 0
    for step in range(warmup + steps):
        _fill_deformations(inputs, count, step)

        var t0 = perf_counter_ns()
        gpu.trial(inputs)
        gpu.finish()
        var t1 = perf_counter_ns()
        _host_trial(defs, inputs, expected, count, active)
        var t2 = perf_counter_ns()

        for k in range(_SUMS * count):
            var value = gpu.output[k]
            var error = abs(value - expected[k]) / max(1.0, abs(expected[k]))
            if not isfinite(value) or not error < FIBER_CALIBRATION_TOLERANCE:
                mismatches += 1
            if error > worst:
                worst = error

        var t3 = perf_counter_ns()
        gpu.commit()
        gpu.finish()
        var t4 = perf_counter_ns()
        fiber_section3d_commit_runtime_all(defs)
        var t5 = perf_counter_ns()

        if step >= warmup:
            var gpu_step = (t1 - t0) + (t4 - t3)
            var cpu_step = (t2 - t1) + (t5 - t4)
            gpu_trial += t1 - t0
            gpu_commit += t4 - t3
            cpu_trial += t2 - t1
            cpu_commit += t5 - t4
            if step == warmup or gpu_step < gpu_min:
                gpu_min = gpu_step
            if step == warmup or cpu_step < cpu_min:
                cpu_min = cpu_step

    # Untimed. An unchanged strain uses the previous trial response for
    # Concrete02 until a revert, after which it uses the committed response.
    var accepted = inputs.copy()
    for retry in range(2):
        _fill_deformations(inputs, count, warmup + steps)
        gpu.trial(inputs)
        gpu.finish()
        _host_trial(defs, inputs, expected, count, active)
        if retry == 1:
            gpu.revert()
            fiber_section3d_revert_trial_runtime_all(defs)
        gpu.trial(accepted)
        gpu.finish()
        _host_trial(defs, accepted, expected, count, active)
        for k in range(_SUMS * count):
            var value = gpu.output[k]
            var error = abs(value - expected[k]) / max(1.0, abs(expected[k]))
            if not isfinite(value) or not error < FIBER_CALIBRATION_TOLERANCE:
                mismatches += 1
            worst = max(worst, error)
        gpu.revert()
        fiber_section3d_revert_trial_runtime_all(defs)

    var scale = 1.0 / Float64(steps)
    var cpu_ms = _ms(cpu_trial + cpu_commit) * scale
    var gpu_ms = _ms(gpu_trial + gpu_commit) * scale
    var valid = mismatches == 0
    print(
        "crossover"
        + " family="
        + _family_name(family)
        + " fibers="
        + String(fibers)
        + " stride="
        + String(stride)
        + " instances="
        + String(count)
        + " slots="
        + String(count * stride)
        + " workers="
        + String(workers)
        + " steps="
        + String(steps)
        + " cpu_trial_ms="
        + String(_ms(cpu_trial) * scale)
        + " cpu_commit_ms="
        + String(_ms(cpu_commit) * scale)
        + " cpu_ms="
        + String(cpu_ms)
        + " cpu_min_ms="
        + String(_ms(cpu_min))
        + " gpu_trial_ms="
        + String(_ms(gpu_trial) * scale)
        + " gpu_commit_ms="
        + String(_ms(gpu_commit) * scale)
        + " gpu_ms="
        + String(gpu_ms)
        + " gpu_min_ms="
        + String(_ms(gpu_min))
        + " ratio="
        + String(cpu_ms / gpu_ms)
        + " max_rel_err="
        + String(worst)
        + " mismatches="
        + String(mismatches)
        + " valid="
        + String(1 if valid else 0)
    )
    return valid


def calibrate_gpu() raises:
    var workers = solver_thread_count()
    # The calibration device is alone in the pool. Leave space for metadata,
    # uploads and allocator overhead, including when the guard shrinks the pool.
    var pool = gpu_pool_bytes()
    var budget = pool - pool // 4
    # Keep the largest sample within the solver's normal 4M-slot working set.
    # Round down to complete sections. Report the actual sizes to the cache.
    for family in range(3):
        for slots in fiber_calibration_slots():
            if pool > 0 and slots > budget // 96:
                continue
            if not measure_fiber_case(
                family,
                FIBER_CALIBRATION_SECTION_SIZE,
                slots,
                FIBER_CALIBRATION_WARMUP,
                FIBER_CALIBRATION_STEPS,
                workers,
            ):
                raise Error("GPU fiber calibration disagrees with CPU responses")


comptime _CPU_FIBER_WARMUP = 2
comptime _CPU_FIBER_SAMPLES = 3


def _cpu_fiber_section() -> FiberSection3dDef:
    var materials: List[UniMaterialDef] = [
        _calibration_material(0),
        _calibration_material(1),
        _calibration_material(2),
    ]
    var cells: List[FiberCell] = []
    # One row of steel, four rows of core concrete and a row of cover concrete.
    for i in range(48):
        var row = i // 8
        var material = 0 if row == 0 else (2 if row == 5 else 1)
        cells.append(FiberCell(Float64(i % 8) - 3.5, Float64(row) - 2.5, 1.0, material))
    return _build_fiber_section3d_def(0, len(cells), 0.0, 0.0, cells, materials)


def _cpu_fiber_pass(
    count: Int, workers: Int, defer_history: Bool, mut elapsed: List[Int]
) raises -> List[Float64]:
    var defs: List[FiberSection3dDef] = [_cpu_fiber_section()]
    fiber_section3d_runtime_reserve_instances(defs[0], count, defer_history)
    _ = fiber_section3d_runtime_alloc_instances(defs[0], count)
    var inputs = List[Float64](length=3 * count, fill=0.0)
    var response = List[Float64](length=_SUMS * count, fill=0.0)
    for step in range(_CPU_FIBER_WARMUP + _CPU_FIBER_SAMPLES):
        _fill_deformations(inputs, count, 2 * step)
        var start = perf_counter_ns()
        _host_trial(defs, inputs, response, count, workers)
        var trial_ns = perf_counter_ns() - start
        _fill_deformations(inputs, count, 2 * step + 1)
        start = perf_counter_ns()
        _host_trial(defs, inputs, response, count, workers)
        fiber_section3d_commit_runtime_all(defs)
        if step >= _CPU_FIBER_WARMUP:
            elapsed.append(trial_ns + (perf_counter_ns() - start))

    # Check the response after the last commit with a different load.
    _fill_deformations(inputs, count, 2 * (_CPU_FIBER_WARMUP + _CPU_FIBER_SAMPLES))
    _host_trial(defs, inputs, response, count, workers)
    return response^


def calibrate_cpu_fiber() raises:
    var target = positive_hint["STRUT_FIBER_CALIBRATION_BYTES", 128 * 1024 * 1024](0)
    if target == 0:
        raise Error("Missing or invalid fiber calibration footprint")
    var section = _cpu_fiber_section()
    var bytes_per_instance = (
        section.steel02_instance_stride * STEEL02_BANKED_SLOT_BYTES
        + section.concrete01_instance_stride * CONCRETE01_BANKED_SLOT_BYTES
        + section.concrete02_instance_stride * CONCRETE02_BANKED_SLOT_BYTES
    )
    if (
        section.steel02_instance_stride == 0
        or section.concrete01_instance_stride == 0
        or section.concrete02_instance_stride == 0
    ):
        raise Error("CPU fiber calibration did not select the expected SIMD material paths")
    var count = max(1, target // bytes_per_instance)
    var workers = min(count, solver_thread_count())
    for round in range(2):
        var first_defer = round == 1
        var first_ns: List[Int] = []
        var second_ns: List[Int] = []
        var first = _cpu_fiber_pass(count, workers, first_defer, first_ns)
        var second = _cpu_fiber_pass(count, workers, not first_defer, second_ns)
        for i in range(len(first)):
            if not isfinite(first[i]) or not fiber_same_bits(first[i], second[i]):
                raise Error("CPU fiber history layouts produced different responses")
        for sample in range(_CPU_FIBER_SAMPLES):
            var banks = second_ns[sample] if first_defer else first_ns[sample]
            var defer = first_ns[sample] if first_defer else second_ns[sample]
            print("fiber-history", count * bytes_per_instance, round, banks, defer)
