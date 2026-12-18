"""Two-worker CPU crossover probes for element evaluation and result staging."""

from std.math import isfinite
from std.time import perf_counter_ns

from elements.continuum import ContinuumVector, isotropic_continuum_tangent, prepare_continuum
from elements.disp_beam_column2d import disp_beam_column2d_global_tangent_and_internal
from elements.disp_beam_column3d import disp_beam_column3d_global_tangent_and_internal
from elements.quad4 import QuadVector, QuadMatrix
from materials import UniMaterialDef, UniMaterialState
from materials.uniaxial.catalogue import lower_elastic
from sections.fiber2d import (
    FiberCell,
    _build_fiber_section2d_def,
    fiber_section2d_runtime_alloc_instances,
)
from solver.assembly.surface_cache import QuadAssemblyEntry
from solver.parallel import strut_parallelize, unsafe_untrack
from solver.run_case.input_types import ElementInput, MaterialInput, NodeInput
from tuning.assembly import FRAME3D_BASE_WORK, SURFACE_MATRIX_WORK_DIVISOR
from tuning.calibration import SHELL_CALIBRATION_STEPS, SHELL_CALIBRATION_WARMUP


def _probe[
    F: def(Int, Int, Pointer[Float64, MutUntrackedOrigin]) -> None
](family: String, elements: Int, work: Int, width: Int, evaluate: F) raises:
    var serial = List[Float64](length=elements * width, fill=0.0)
    var parallel = serial.copy()
    for step in range(SHELL_CALIBRATION_WARMUP + SHELL_CALIBRATION_STEPS):
        for turn in range(2):
            var workers = 1 + ((step + turn) % 2)
            var result = unsafe_untrack(
                serial.unsafe_ptr() if workers == 1 else parallel.unsafe_ptr()
            )

            def run(worker: Int) {imm}:
                for i in range(elements * worker // workers, elements * (worker + 1) // workers):
                    evaluate(i, worker, result.unsafe_offset(i * width))

            var start = perf_counter_ns()
            strut_parallelize(run, workers)
            var elapsed = perf_counter_ns() - start
            if step >= SHELL_CALIBRATION_WARMUP:
                print(family, work, workers, elapsed)
        for i in range(len(serial)):
            if not isfinite(serial[i]) or serial[i] != parallel[i]:
                raise Error("Parallel CPU assembly calibration disagrees with serial: " + family)


def _copy_frame_result(
    matrix: List[List[Float64]],
    force: List[Float64],
    result: Pointer[Float64, MutUntrackedOrigin],
):
    var dofs = len(force)
    for i in range(dofs):
        result[unsafe_offset=i] = force[i]
        for j in range(dofs):
            result[unsafe_offset=dofs + i * dofs + j] = matrix[i][j]


def _frame[dimensions: Int](elements: Int) raises:
    comptime dofs = 6 if dimensions == 2 else 12
    comptime fibers_per_point = 8
    comptime points = 3
    comptime states_per_element = points * fibers_per_point
    var fibers: List[FiberCell] = []
    for i in range(fibers_per_point):
        fibers.append(FiberCell(Float64(i) * 0.01 - 0.035, 0.0, 0.01, 0))
    var definitions: List[UniMaterialDef] = [lower_elastic(2.0e8, 0.0, 0.0, False)]
    var sections = List(
        length=2, fill=_build_fiber_section2d_def(0, fibers_per_point, 0.0, fibers, definitions)
    )
    if dimensions == 2:
        for worker in range(2):
            _ = fiber_section2d_runtime_alloc_instances(sections[worker], points * elements)
    var states = List[List[UniMaterialState]](length=2, fill=[])
    var state_ids: List[Int] = []
    var displacement = List[Float64](length=dofs, fill=0.0)
    displacement[dofs // 2] = 0.0001
    displacement[dofs - 1] = 0.0002
    var matrices = List[List[List[Float64]]](
        length=2, fill=List[List[Float64]](length=dofs, fill=List[Float64](length=dofs, fill=0.0))
    )
    var forces = List[List[Float64]](length=2, fill=List[Float64](length=dofs, fill=0.0))
    var section_ptr = unsafe_untrack(sections.unsafe_ptr())
    var state_ptr = unsafe_untrack(states.unsafe_ptr())
    var matrix_ptr = unsafe_untrack(matrices.unsafe_ptr())
    var force_ptr = unsafe_untrack(forces.unsafe_ptr())

    def evaluate(i: Int, worker: Int, out_values: Pointer[Float64, MutUntrackedOrigin]) {imm}:
        ref matrix = matrix_ptr[unsafe_offset=worker]
        ref force = force_ptr[unsafe_offset=worker]
        comptime if dimensions == 2:
            disp_beam_column2d_global_tangent_and_internal(
                0.0,
                0.0,
                3.0,
                0.5,
                displacement,
                section_ptr[unsafe_offset=worker],
                fibers,
                definitions,
                state_ptr[unsafe_offset=worker],
                state_ids,
                i * states_per_element,
                states_per_element,
                "Linear",
                "Lobatto",
                points,
                matrix,
                force,
            )
        else:
            disp_beam_column3d_global_tangent_and_internal(
                0.0,
                0.0,
                0.0,
                3.0,
                0.5,
                0.25,
                displacement,
                "Linear",
                2.0e8,
                0.08,
                0.001,
                0.002,
                8.0e7,
                0.001,
                matrix,
                force,
            )
        _copy_frame_result(matrix, force, out_values)

    comptime if dimensions == 2:
        _probe("frame2d", elements, elements * states_per_element, dofs * (1 + dofs), evaluate)
    else:
        _probe("frame3d", elements, elements * FRAME3D_BASE_WORK, dofs * (1 + dofs), evaluate)
    # Keep the owners of the untracked worker pointers alive through the join.
    _ = sections^
    _ = states^
    _ = matrices^
    _ = forces^


def _continuum(elements: Int) raises:
    var coords: List[ContinuumVector] = [
        [0.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [1.0, 0.0, 1.0, 0.0],
        [1.0, 1.0, 1.0, 0.0],
        [0.0, 1.0, 1.0, 0.0],
    ]
    var brick = prepare_continuum(
        "stdBrick",
        coords,
        1.0,
        0.0,
        ContinuumVector(),
        0.0,
        isotropic_continuum_tangent(1000.0, 0.25, 6, True),
    )
    var bricks = List(length=elements, fill=brick)
    var brick_ptr = unsafe_untrack(bricks.unsafe_ptr())
    var displacement = List[Float64](length=24, fill=0.0)
    displacement[3] = 0.001

    def evaluate(i: Int, _worker: Int, out_values: Pointer[Float64, MutUntrackedOrigin]) {imm}:
        var force = brick_ptr[unsafe_offset=i].elastic_brick_resisting_force(displacement)
        for j in range(24):
            out_values[unsafe_offset=j] = force[j]

    _probe("continuum", elements, elements * 24 * 24, 24, evaluate)
    _ = bricks^


def _surface(elements: Int) raises:
    var nodes = List[NodeInput](length=4, fill=NodeInput())
    nodes[1].x = 1.0
    nodes[2].x = 1.0
    nodes[2].y = 1.0
    nodes[3].y = 1.0
    var input = ElementInput()
    input.node_index_1 = 0
    input.node_index_2 = 1
    input.node_index_3 = 2
    input.node_index_4 = 3
    input.thickness = 1.0
    input.formulation = "PlaneStrain"
    var material = MaterialInput()
    material.type = "ElasticIsotropic"
    material.E = 1000.0
    material.nu = 0.25
    var quads = List(length=elements, fill=QuadAssemblyEntry(input, nodes, material, [], []))
    var quad_ptr = unsafe_untrack(quads.unsafe_ptr())
    var displacement = QuadVector(fill=0.0)
    displacement[2] = 0.001

    def evaluate(i: Int, _worker: Int, out_values: Pointer[Float64, MutUntrackedOrigin]) {imm}:
        var force = QuadVector(fill=0.0)
        var matrix = QuadMatrix(fill=0.0)
        quad_ptr[unsafe_offset=i].evaluate([], [], displacement, True, force, matrix)
        for j in range(8):
            out_values[unsafe_offset=j] = force[j]
        for j in range(64):
            out_values[unsafe_offset=8 + j] = matrix[j]

    _probe("surface", elements, elements * (64 // SURFACE_MATRIX_WORK_DIVISOR), 72, evaluate)
    _ = quads^


def calibrate_cpu_assembly() raises:
    for exponent in range(1, 9):
        var elements = 1 << exponent
        _frame[2](elements)
        _frame[3](elements)
        _continuum(elements)
        _surface(elements)
