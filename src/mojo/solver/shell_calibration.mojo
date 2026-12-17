"""Time representative layered shell trials with the solver's material banks.

The installed calibration and standalone benchmark share this fixture.
Model1 supplies the two section geometries and the layer count distribution.
Only the standalone benchmark repeats trials to time individual transfer phases.
"""

from tuning.calibration import (
    SHELL_CALIBRATION_TOLERANCE,
    SHELL_CALIBRATION_POINTS_PER_WORKER,
    SHELL_CALIBRATION_WARMUP,
    SHELL_CALIBRATION_STEPS,
    shell_calibration_points,
)
from tuning.gpu import GPU_SHELL_BUDGET_BYTES, gpu_pool_bytes
from std.collections import Array, List
from std.math import isfinite
from solver.threads import solver_thread_count
from std.time import perf_counter_ns

from strut_shells import SHELL_STRAINS, SHELL_TERMS
from solver.assembly.shell_plan import ShellPlan
from materials import UniMaterialDef, UniMaterialState
from materials.concrete_s import ConcreteSDef, ConcreteSState
from materials.uniaxial.catalogue import lower_steel02
from sections.shell_layered import (
    LayeredShellSectionDef,
    ShellConcreteLayer,
    ShellRebarLayer,
    layered_shell_runtime_alloc_instances,
)
from sections.shell_layered_batch import layered_shell_set_trial_batch
from sections.shell_rebar_bank import ShellRebarBank
from solver.huge_pages import reserve_huge
from solver.parallel import strut_parallelize, unsafe_untrack
from solver.threads import element_worker_count

comptime _GROUPS = 2
# Layer material codes: ConcreteS, or the index of a Steel02 definition.
comptime _CONCRETE = -1
comptime _STEEL_400 = 0
comptime _STEEL_345 = 1


def _definitions() -> List[UniMaterialDef]:
    """Model1 uniaxialMaterial Steel02 77997 and 76997."""
    var definitions = List[UniMaterialDef]()
    definitions.append(
        lower_steel02[False](400000000.0, 199999995900.0, 0.0, (18.5, 0.925, 0.15), None, None)
    )
    definitions.append(
        lower_steel02[False](345000000.0, 199999995900.0, 0.0, (18.5, 0.925, 0.15), None, None)
    )
    return definitions^


def _add_layers(
    mut materials: List[Int],
    mut angles: List[Float64],
    mut thicknesses: List[Float64],
    material: Int,
    angle: Float64,
    thickness: Float64,
    repeat: Int = 1,
):
    for _ in range(repeat):
        materials.append(material)
        angles.append(angle)
        thicknesses.append(thickness)


def _build_section(group: Int) -> LayeredShellSectionDef:
    """Model1 section 8501 (group 0) or 9101 (group 1)."""
    var materials: List[Int] = []
    var angles: List[Float64] = []
    var thicknesses: List[Float64] = []
    # nDMaterial ConcreteS: E, nu, fc, ft, Es, then the plate wrapper's shear modulus.
    var grade: List[Float64] = [37999999200.0, 0.2, 50200000.0, 3110000.0, 3799999813.0]
    var shear = 15833333000.0
    if group == 0:
        _add_layers(materials, angles, thicknesses, _CONCRETE, 0.0, 0.020004)
        _add_layers(materials, angles, thicknesses, _STEEL_400, 90.0, 0.012)
        _add_layers(materials, angles, thicknesses, _STEEL_400, 0.0, 0.006)
        _add_layers(materials, angles, thicknesses, _CONCRETE, 0.0, 0.110004, 5)
        _add_layers(materials, angles, thicknesses, _STEEL_345, 0.0, 0.024)
        _add_layers(materials, angles, thicknesses, _STEEL_345, 90.0, 0.024)
        _add_layers(materials, angles, thicknesses, _CONCRETE, 0.0, 0.110004, 5)
        _add_layers(materials, angles, thicknesses, _STEEL_400, 0.0, 0.006)
        _add_layers(materials, angles, thicknesses, _STEEL_400, 90.0, 0.012)
        _add_layers(materials, angles, thicknesses, _CONCRETE, 0.0, 0.020004)
    else:
        grade = [37000000080.0, 0.2, 44500000.0, 2990000.0, 3700000086.0]
        shear = 15416666700.0
        _add_layers(materials, angles, thicknesses, _CONCRETE, 0.0, 0.020004)
        _add_layers(materials, angles, thicknesses, _STEEL_400, 90.0, 0.009)
        _add_layers(materials, angles, thicknesses, _STEEL_400, 0.0, 0.006)
        _add_layers(materials, angles, thicknesses, _CONCRETE, 0.0, 0.113004, 10)
        _add_layers(materials, angles, thicknesses, _STEEL_400, 0.0, 0.006)
        _add_layers(materials, angles, thicknesses, _STEEL_400, 90.0, 0.009)
        _add_layers(materials, angles, thicknesses, _CONCRETE, 0.0, 0.020004)

    var definition = ConcreteSDef(grade[0], grade[1], grade[2], grade[3], grade[4])
    var section = LayeredShellSectionDef()
    var total = 0.0
    for thickness in thicknesses:
        total += thickness
    # The operation order of `append_layered_shell_section_from_input`.
    var location = 0.0
    var inverse = 1.0 / total
    for i in range(len(materials)):
        var weight = thicknesses[i]
        location += weight
        var z = 0.5 * total * (location * inverse - 1.0)
        location += weight
        if materials[i] == _CONCRETE:
            section.concretes.append(ShellConcreteLayer(definition, z, weight))
            # The plate wrapper's two elastic transverse shear terms.
            section.elastic_tangent[54] += shear * weight
            section.elastic_tangent[63] += shear * weight
        else:
            section.rebars.append(ShellRebarLayer(materials[i], angles[i], weight, z))
    return section^


def _element_group(element: Int) -> Int:
    # Keep runs of nearby elements in one group while preserving the model
    # proportions for smaller sweeps (1,360 / 16,616 = 170 / 2,077).
    return 0 if (element * 17) % 2077 < 170 else 1


struct _Host(Movable):
    """The host states of every element, allocated as model build does."""

    var sections: List[LayeredShellSectionDef]
    var generic: List[UniMaterialState]
    var generic_defs: List[Int]
    var offsets: List[Int]
    var bank: ShellRebarBank
    var concrete: List[ConcreteSState]
    # Per element: section group, and its first ConcreteS state and rebar point.
    var groups: List[Int]
    var concrete_offsets: List[Int]
    var rebar_offsets: List[Int]

    def __init__(
        out self,
        sections: List[LayeredShellSectionDef],
        definitions: List[UniMaterialDef],
        elements: Int,
        points: Int,
    ):
        self.sections = sections.copy()
        self.generic = []
        self.generic_defs = []
        self.offsets = []
        self.bank = ShellRebarBank()
        self.concrete = []
        self.groups = []
        self.concrete_offsets = []
        self.rebar_offsets = []

        var counts = List[Int](length=len(sections), fill=0)
        for element in range(elements):
            counts[_element_group(element)] += points
        _ = layered_shell_runtime_alloc_instances(
            self.sections,
            counts,
            definitions,
            self.generic,
            self.generic_defs,
            self.offsets,
            self.bank,
        )

        var used = List[Int](length=len(sections), fill=0)
        var concrete_count = 0
        for element in range(elements):
            var group = _element_group(element)
            self.groups.append(group)
            self.concrete_offsets.append(concrete_count)
            self.rebar_offsets.append(
                self.offsets[group] + used[group] * points * len(self.sections[group].rebars)
            )
            used[group] += 1
            concrete_count += points * len(self.sections[group].concretes)
        # The shell cache reserves its ConcreteS states the same way.
        reserve_huge(self.concrete, concrete_count)
        self.concrete.resize(concrete_count, ConcreteSState())

    def commit(mut self):
        """`ShellRebarBank.commit` and the ConcreteS loop of `commit_layered_states`."""
        self.bank.commit()
        var count = len(self.concrete)
        if count == 0:
            return
        var threads = 0
        var workers = element_worker_count(
            count, count, SHELL_CALIBRATION_POINTS_PER_WORKER, threads
        )
        var states = unsafe_untrack(self.concrete.unsafe_ptr())

        def commit_points(w: Int) {imm}:
            for i in range(count * w // workers, count * (w + 1) // workers):
                states[unsafe_offset=i].commit()

        if workers == 1:
            commit_points(0)
        else:
            strut_parallelize(commit_points, workers)

    def revert(mut self):
        # ConcreteS has no revert: OpenSees' revertToLastCommit() is a no-op.
        self.bank.revert()


def _fill_strains(
    mut host: List[Float64], mut device: List[Float64], count: Int, points: Int, step: Int
):
    """Cyclic wall strains that differ in every Gauss point.

    `host` gets the eight shell strains and `device` the first six. Cracking
    starts near 8e-5, crushing near 1.3e-3 and rebar yield near 2e-3.
    """
    var path: List[Float64] = [-0.0003, -0.001, 0.0004, 0.0016, -0.0014, 0.0008, -0.0022, 0.0024]
    var growth = 1.0 + 0.1 * Float64(step // len(path))
    var a = path[step % len(path)] * growth
    var b = path[(step + 3) % len(path)] * growth
    var c = path[(step + 5) % len(path)] * growth
    for j in range(count):
        var scale = 1.0 + Float64(j % 50) * 0.02
        var element = j // points
        var strain = host.unsafe_ptr().unsafe_offset(8 * j)
        # Gravity precompression under the cyclic vertical strain.
        strain[unsafe_offset=0] = -0.25 * a * scale - 0.00002
        strain[unsafe_offset=1] = a * scale - 0.00015
        strain[unsafe_offset=2] = 0.6 * b * (1.0 + Float64(element % 19) * 0.03)
        strain[unsafe_offset=3] = 0.3 * c * scale
        strain[unsafe_offset=4] = 0.8 * c * (1.0 + Float64(j % 11) * 0.05)
        strain[unsafe_offset=5] = 0.25 * a * Float64(j % 5 - 2)
        strain[unsafe_offset=6] = 0.0001 * Float64(j % 3 - 1)
        strain[unsafe_offset=7] = 0.00005 * Float64(step % 3 - 1)
        for k in range(SHELL_STRAINS):
            device[SHELL_STRAINS * j + k] = strain[unsafe_offset=k]


def _host_trial[
    points: Int
](
    mut model: _Host,
    definitions: List[UniMaterialDef],
    strains: List[Float64],
    mut responses: List[Float64],
    workers: Int,
):
    """One solver batch call per element, stored as the device's 33 terms per point."""
    var elements = len(model.groups)
    var sections = unsafe_untrack(model.sections.unsafe_ptr())
    var materials = unsafe_untrack(definitions.unsafe_ptr())
    var rebars = model.bank.states(model.generic)
    var concrete = unsafe_untrack(model.concrete.unsafe_ptr())
    var groups = unsafe_untrack(model.groups.unsafe_ptr())
    var concrete_offsets = unsafe_untrack(model.concrete_offsets.unsafe_ptr())
    var rebar_offsets = unsafe_untrack(model.rebar_offsets.unsafe_ptr())
    var source = unsafe_untrack(strains.unsafe_ptr())
    var target = unsafe_untrack(responses.unsafe_ptr())

    def run(worker: Int) {imm}:
        # The element kernels keep these in per-thread scratch.
        var stresses = Array[Float64, 8 * points](fill=0.0)
        var tangents = Array[Float64, 64 * points](fill=0.0)
        var stress = Pointer(to=stresses[0])
        var ds = Pointer(to=tangents[0])
        var start = worker * elements // workers
        var end = (worker + 1) * elements // workers
        for element in range(start, end):
            layered_shell_set_trial_batch[True, points](
                sections[unsafe_offset=groups[unsafe_offset=element]],
                materials,
                rebars.unsafe_offset(rebar_offsets[unsafe_offset=element]),
                concrete.unsafe_offset(concrete_offsets[unsafe_offset=element]),
                source.unsafe_offset(8 * points * element),
                stress,
                ds,
            )
            for gp in range(points):
                var row = target.unsafe_offset(SHELL_TERMS * (points * element + gp))
                var s = stress.unsafe_offset(8 * gp)
                var d = ds.unsafe_offset(64 * gp)

                comptime for p in range(3):
                    row[unsafe_offset=p] = s[unsafe_offset=p]
                    row[unsafe_offset=3 + p] = s[unsafe_offset=p + 3]

                    comptime for q in range(3):
                        row[unsafe_offset=6 + 3 * p + q] = d[unsafe_offset=p * 8 + q]
                        row[unsafe_offset=15 + 3 * p + q] = d[unsafe_offset=(p + 3) * 8 + q]
                        row[unsafe_offset=24 + 3 * p + q] = -d[unsafe_offset=(p + 3) * 8 + q + 3]

    strut_parallelize(run, workers)


def _compare(
    output: Pointer[Float64, _], expected: List[Float64], count: Int, mut worst: Float64
) -> Int:
    """Count terms that differ, each relative to its point's largest stress or tangent term."""
    var mismatches = 0
    for j in range(count):
        var base = SHELL_TERMS * j
        var tangent_scale = 1.0
        for k in range(6, SHELL_TERMS):
            tangent_scale = max(tangent_scale, abs(expected[base + k]))
        # A stress no smaller than the tangent at one microstrain.
        var stress_scale = 1.0e-6 * tangent_scale
        for k in range(6):
            stress_scale = max(stress_scale, abs(expected[base + k]))
        for k in range(SHELL_TERMS):
            var value = output[unsafe_offset=base + k]
            var scale = stress_scale if k < 6 else tangent_scale
            var error = abs(value - expected[base + k]) / scale
            if not isfinite(value) or not error < SHELL_CALIBRATION_TOLERANCE:
                mismatches += 1
            if error > worst:
                worst = error
    return mismatches


def _ms(ns: Int) -> Float64:
    return Float64(ns) * 1e-6


def measure_shell_case[
    points: Int, phases: Bool
](target_points: Int, warmup: Int, steps: Int, workers: Int) raises -> Bool:
    """Time one Gauss point count. Returns whether the device matched the host."""
    var elements = max(1, target_points // points)
    var count = elements * points
    var active = min(workers, elements)
    var definitions = _definitions()

    var sections: List[LayeredShellSectionDef] = []
    for group in range(_GROUPS):
        sections.append(_build_section(group))
    # This calibration has no sparse factor or fiber plan resident. Bound
    # standalone samples so a small pool can still measure the lower sizes.
    var pool = gpu_pool_bytes()
    var budget = (
        min(GPU_SHELL_BUDGET_BYTES, pool - pool // 4) if pool > 0 else GPU_SHELL_BUDGET_BYTES
    )
    var nc = 0
    var nr = 0
    for section in sections:
        nc = max(nc, len(section.concretes))
        nr = max(nr, len(section.rebars))
    if not ShellPlan.fits(count, len(sections), nc, nr, budget):
        print("Skipping shell calibration sample outside the GPU pool:", count)
        return True

    var model = _Host(sections, definitions, elements, points)
    for group in range(_GROUPS):
        if not model.sections[group].batch:
            raise Error("a section did not take the solver's batch path")
    if model.bank.compact_count != len(model.bank.points):
        raise Error("a rebar point did not take the compact Steel02 path")
    var concrete_points = len(model.concrete)
    var rebar_points = len(model.bank.points)

    var plan = ShellPlan()
    plan.prepare(model.groups, model.sections, definitions, points, Optional[Int](budget))
    if not plan.active():
        raise Error("shell calibration exceeds the device budget or is unsupported")
    ref gpu = plan.device.value()
    var strains = List[Float64](length=8 * count, fill=0.0)
    var inputs = List[Float64](length=SHELL_STRAINS * count, fill=0.0)
    var expected = List[Float64](length=SHELL_TERMS * count, fill=0.0)

    var cpu_trial = Int(0)
    var cpu_commit = Int(0)
    var gpu_upload = Int(0)
    var gpu_sweep = Int(0)
    var gpu_download = Int(0)
    var gpu_trial = Int(0)
    var gpu_commit = Int(0)
    var cpu_min = Int(0)
    var gpu_min = Int(0)
    var worst = 0.0
    var mismatches = 0
    for step in range(warmup + steps):
        _fill_strains(strains, inputs, count, points, step)

        var t0 = perf_counter_ns()
        gpu.trial(inputs)
        gpu.finish()
        var t1 = perf_counter_ns()
        _host_trial[points](model, definitions, strains, expected, active)
        var t2 = perf_counter_ns()

        mismatches += _compare(gpu.output.unsafe_ptr(), expected, count, worst)

        comptime if phases:
            var phase_times = gpu.time_phases(inputs)
            if step >= warmup:
                gpu_upload += phase_times[0]
                gpu_sweep += phase_times[1]
                gpu_download += phase_times[2]
            _host_trial[points](model, definitions, strains, expected, active)
            mismatches += _compare(gpu.output.unsafe_ptr(), expected, count, worst)

        var t3 = perf_counter_ns()
        gpu.commit()
        gpu.finish()
        var t4 = perf_counter_ns()
        model.commit()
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

    var cracked = 0
    for i in range(concrete_points):
        if model.concrete[i].crack_strain_c > 0.0:
            cracked += 1
    var reversed = 0
    for i in range(rebar_points):
        if model.bank.points[i].committed_history.epsr != 0.0:
            reversed += 1

    # Untimed. Abandon a trial, then repeat the committed strain: first with
    # the abandoned trial still in place, then after a revert.
    var accepted = strains.copy()
    var accepted_inputs = inputs.copy()
    for retry in range(2):
        _fill_strains(strains, inputs, count, points, warmup + steps)
        gpu.trial(inputs)
        gpu.finish()
        _host_trial[points](model, definitions, strains, expected, active)
        mismatches += _compare(gpu.output.unsafe_ptr(), expected, count, worst)
        if retry == 1:
            gpu.revert()
            model.revert()
        gpu.trial(accepted_inputs)
        gpu.finish()
        _host_trial[points](model, definitions, accepted, expected, active)
        mismatches += _compare(gpu.output.unsafe_ptr(), expected, count, worst)
        gpu.revert()
        model.revert()

    var scale = 1.0 / Float64(steps)
    var cpu_ms = _ms(cpu_trial + cpu_commit) * scale
    var gpu_ms = _ms(gpu_trial + gpu_commit) * scale
    var valid = mismatches == 0
    print(
        "crossover family=shell"
        + " slots="
        + String(count)
        + " points="
        + String(count)
        + " elements="
        + String(elements)
        + " element_points="
        + String(points)
        + " concrete_points="
        + String(concrete_points)
        + " rebar_points="
        + String(rebar_points)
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
        + " gpu_upload_ms="
        + String(_ms(gpu_upload) * scale)
        + " gpu_sweep_ms="
        + String(_ms(gpu_sweep) * scale)
        + " gpu_download_ms="
        + String(_ms(gpu_download) * scale)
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
        + " ratio_trial="
        + String(Float64(cpu_trial) / Float64(gpu_trial))
        + " cracked="
        + String(cracked)
        + " reversed="
        + String(reversed)
        + " max_rel_err="
        + String(worst)
        + " mismatches="
        + String(mismatches)
        + " valid="
        + String(1 if valid else 0)
    )
    return valid


def calibrate_shells() raises:
    var workers = solver_thread_count()
    for count in shell_calibration_points():
        if not measure_shell_case[4, False](
            count, SHELL_CALIBRATION_WARMUP, SHELL_CALIBRATION_STEPS, workers
        ):
            raise Error("GPU layered shell calibration disagrees with CPU responses")


def calibrate_cpu_shells() raises:
    """Measure the first two-worker crossover with identical serial and parallel trials."""
    from tuning.assembly import SHELL_LAYERED_BASE_WORK, SHELL_LAYER_WORK

    var definitions = _definitions()
    for exponent in range(1, 9):
        var elements = 1 << exponent
        var count = 4 * elements
        var sections: List[LayeredShellSectionDef] = []
        for group in range(_GROUPS):
            sections.append(_build_section(group))
        var model = _Host(sections, definitions, elements, 4)
        var work = 0
        for i in range(elements):
            ref section = model.sections[model.groups[i]]
            work += SHELL_LAYERED_BASE_WORK + SHELL_LAYER_WORK * (
                len(section.concretes) + len(section.rebars)
            )
        var strains = List[Float64](length=8 * count, fill=0.0)
        var inputs = List[Float64](length=SHELL_STRAINS * count, fill=0.0)
        var serial = List[Float64](length=SHELL_TERMS * count, fill=0.0)
        var parallel = serial.copy()
        for step in range(SHELL_CALIBRATION_WARMUP + SHELL_CALIBRATION_STEPS):
            _fill_strains(strains, inputs, count, 4, step)
            # Alternate order to share the cost of the first touch.
            for turn in range(2):
                var workers = 1 + ((step + turn) % 2)
                var start = perf_counter_ns()
                if workers == 1:
                    _host_trial[4](model, definitions, strains, serial, workers)
                else:
                    _host_trial[4](model, definitions, strains, parallel, workers)
                var elapsed = perf_counter_ns() - start
                if step >= SHELL_CALIBRATION_WARMUP:
                    print("shell", work, workers, elapsed)
            var worst = 0.0
            if _compare(parallel.unsafe_ptr(), serial, count, worst) != 0:
                raise Error("Parallel CPU shell calibration disagrees with serial")
            model.commit()
