from calibration_defaults import GPU_FIBER_MAX_SLOTS
from tuning.assembly import (
    FRAME3D_BASE_WORK,
)
from tuning.gpu import (
    GPU_FIBER_MAX_GROUP_STRIDE,
    GPU_FIBER_LANES,
    gpu_material_budget_bytes,
)
from solver.assembly.pipe_loads import pipe_member_loads
from elements.pipe_kernel import pipe_update
from solver.assembly.context import (
    ActiveElementLoadState,
    AssemblyModel,
    AssemblyState,
)
from elements.elastic_timoshenko import add_timoshenko_uniform_load
from elements.elastic_timoshenko import elastic_timoshenko_3d
from solver.parallel import strut_parallelize, unsafe_untrack
from std.atomic import Atomic, Ordering
from std.collections import List
from std.os import abort, getenv
from std.math import inf, isfinite
from std.memory import bitcast
from sections.fiber_kernels import fiber_same_bits
from solver.simd_contiguous import copy_float64_contiguous
from solver.assembly.fiber_plan import Beam, FiberBatch, FiberDevice
from elements.force_beam_column3d import _ensure_force_beam_column3d_geometry_cache
from elements.beam_integration import beam_integration_cache_ensure
from std.time import perf_counter_ns

from elements import (
    ForceBeamColumn3dScratch,
    beam_column3d_fiber_global_tangent_and_internal,
    disp_beam_column3d_global_tangent_and_internal,
    force_beam_column3d_fiber_global_tangent_and_internal,
    force_beam_column3d_global_tangent_and_internal,
)
from materials import UniMaterialDef, UniMaterialState
from solver.assembly.frame3d_scratch import (
    FRAME3D_DOFS,
    FRAME3D_MATRIX_SIZE,
    Frame3dAssemblyScratch,
    PredictorFrame,
)
from solver.assembly.parallel_elements import (
    element_work_boundary,
    ordered_element_pipeline_flushed,
)
from solver.assembly.stiffness_internal_shared import (
    _beam_integration_name_from_tag,
    _geom_transf_name_from_tag,
    _profile_scope_close,
    _profile_scope_open,
    _scatter_add_row,
)
from solver.profile import (
    AnalysisProfile,
    PROFILE_FRAME_ASSEMBLE_FIBER,
    PROFILE_FRAME_ASSEMBLE_FIBER_GEOMETRY,
    PROFILE_FRAME_ASSEMBLE_FIBER_INTERNAL_FORCE,
    PROFILE_FRAME_ASSEMBLE_FIBER_MATRIX_SCATTER,
    PROFILE_FRAME_ASSEMBLE_FIBER_SECTION_RESPONSE,
    _profile_metrics_note_element_timing,
)
from solver.sparse_pattern import ElementMatrixSink
from solver.run_case.input_types import (
    ElementInput,
    ElementLoadInput,
    NodeInput,
    SectionInput,
)
from sections import FiberCell, FiberSection3dDef
from tag_types import ElementTypeTag, GeomTransfTag


def _frame3d_element_tangent_and_force[
    use_cached_tangent: Bool = False
](
    e: Int,
    elements: List[ElementInput],
    node_x: List[Float64],
    node_y: List[Float64],
    node_z: List[Float64],
    elem_dof_offsets: List[Int],
    elem_dof_pool: List[Int],
    elem_node_offsets: List[Int],
    elem_node_pool: List[Int],
    elem_type_tags: List[Int],
    elem_geom_tags: List[Int],
    elem_section_ids: List[Int],
    elem_integration_tags: List[Int],
    elem_num_int_pts: List[Int],
    element_loads: List[ElementLoadInput],
    elem_load_offsets: List[Int],
    elem_load_pool: List[Int],
    load_scale: Float64,
    sections_by_id: List[SectionInput],
    u: List[Float64],
    uniaxial_defs: List[UniMaterialDef],
    mut uniaxial_states: List[UniMaterialState],
    elem_uniaxial_offsets: List[Int],
    elem_uniaxial_counts: List[Int],
    elem_uniaxial_state_ids: List[Int],
    force_basic_offsets: List[Int],
    force_basic_counts: List[Int],
    mut force_basic_q: List[Float64],
    mut fiber_section3d_defs: List[FiberSection3dDef],
    fiber_section3d_cells: List[FiberCell],
    fiber_section3d_index_by_id: List[Int],
    mut scratch: ForceBeamColumn3dScratch,
    mut u_elem12: List[Float64],
    mut k_elem12: List[List[Float64]],
    mut f_elem12: List[Float64],
):
    """Global tangent and internal force of one 3D beam-column element.

    Touches only this element's state (its fiber instances and basic forces)
    plus the scratch and output buffers passed in, so distinct elements may be
    evaluated concurrently when each caller brings its own scratch and buffers.
    """
    ref elem = elements[e]
    var node_offset = elem_node_offsets[e]
    var i1 = elem_node_pool[node_offset]
    var i2 = elem_node_pool[node_offset + 1]
    var x1 = node_x[i1]
    var y1 = node_y[i1]
    var z1 = node_z[i1]
    var x2 = node_x[i2]
    var y2 = node_y[i2]
    var z2 = node_z[i2]
    ref sec = sections_by_id[elem_section_ids[e]]
    var dof_offset = elem_dof_offsets[e]
    for i in range(FRAME3D_DOFS):
        u_elem12[i] = u[elem_dof_pool[dof_offset + i]]
    var elem_type = elem_type_tags[e]
    var geom_name = _geom_transf_name_from_tag(elem_geom_tags[e])
    if elem.pipe:
        pipe_update(elem.pipe.value(), u_elem12, k_elem12, f_elem12)
        _ = pipe_member_loads(
            elem.pipe.value(),
            element_loads,
            elem_load_offsets,
            elem_load_pool,
            e,
            load_scale,
            f_elem12,
        )
    elif elem_type == ElementTypeTag.ElasticBeamColumn3d and sec.timoshenko:
        elastic_timoshenko_3d(
            sec,
            x2 - x1,
            y2 - y1,
            z2 - z1,
            elem.has_geom_vecxz,
            elem.geom_vecxz_1,
            elem.geom_vecxz_2,
            elem.geom_vecxz_3,
            u_elem12,
            k_elem12,
            f_elem12,
        )
        add_timoshenko_uniform_load(
            element_loads,
            elem_load_offsets,
            elem_load_pool,
            e,
            load_scale,
            x2 - x1,
            y2 - y1,
            z2 - z1,
            f_elem12,
            elem.has_geom_vecxz,
            elem.geom_vecxz_1,
            elem.geom_vecxz_2,
            elem.geom_vecxz_3,
        )
    elif elem_type == ElementTypeTag.ElasticBeamColumn3d:
        if sec.type != "ElasticSection3d":
            abort("elasticBeamColumn3d requires ElasticSection3d")
        force_beam_column3d_global_tangent_and_internal(
            e,
            x1,
            y1,
            z1,
            x2,
            y2,
            z2,
            u_elem12,
            geom_name,
            elem.has_geom_vecxz,
            elem.geom_vecxz_1,
            elem.geom_vecxz_2,
            elem.geom_vecxz_3,
            element_loads,
            elem_load_offsets,
            elem_load_pool,
            load_scale,
            sec.E,
            sec.A,
            sec.Iy,
            sec.Iz,
            sec.beam_shear_modulus(elem_type),
            sec.J,
            scratch,
            k_elem12,
            f_elem12,
            bending_y=sec.bending_y,
            bending_z=sec.bending_z,
            elastic_beam=True,
        )
    elif sec.type == "ElasticSection3d":
        if elem_type == ElementTypeTag.ForceBeamColumn3d:
            force_beam_column3d_global_tangent_and_internal(
                e,
                x1,
                y1,
                z1,
                x2,
                y2,
                z2,
                u_elem12,
                geom_name,
                elem.has_geom_vecxz,
                elem.geom_vecxz_1,
                elem.geom_vecxz_2,
                elem.geom_vecxz_3,
                element_loads,
                elem_load_offsets,
                elem_load_pool,
                load_scale,
                sec.E,
                sec.A,
                sec.Iy,
                sec.Iz,
                sec.beam_shear_modulus(elem_type),
                sec.J,
                scratch,
                k_elem12,
                f_elem12,
                sec.shear_rigidity_y,
                sec.shear_rigidity_z,
                elem.integration,
                elem.num_int_pts,
                elem.cbdi,
                sec.elastic_force,
                sec.mixed_elastic,
                sec.mixed_geom_nonlinear,
                section_load_quadrature=True,
                bending_y=sec.bending_y,
                bending_z=sec.bending_z,
            )
        else:
            disp_beam_column3d_global_tangent_and_internal(
                e,
                x1,
                y1,
                z1,
                x2,
                y2,
                z2,
                u_elem12,
                geom_name,
                elem.has_geom_vecxz,
                elem.geom_vecxz_1,
                elem.geom_vecxz_2,
                elem.geom_vecxz_3,
                element_loads,
                elem_load_offsets,
                elem_load_pool,
                load_scale,
                sec.E,
                sec.A,
                sec.Iy,
                sec.Iz,
                sec.beam_shear_modulus(elem_type),
                sec.J,
                scratch,
                k_elem12,
                f_elem12,
                integrated_shear=elem.type == "timoshenkoBeamColumn3d",
                geometric=elem.type == "dispBeamColumnNL3d",
                shear_y=sec.shear_rigidity_y,
                shear_z=sec.shear_rigidity_z,
                integration=elem.integration,
                points=elem.num_int_pts,
            )
    elif sec.type == "FiberSection3d":
        var sec_index = fiber_section3d_index_by_id[elem_section_ids[e]]
        if sec_index < 0 or sec_index >= len(fiber_section3d_defs):
            abort("fiber section not found")
        var integration_name = _beam_integration_name_from_tag(elem_integration_tags[e])
        if elem_type == ElementTypeTag.ForceBeamColumn3d:
            force_beam_column3d_fiber_global_tangent_and_internal[use_cached_tangent](
                e,
                x1,
                y1,
                z1,
                x2,
                y2,
                z2,
                u_elem12,
                geom_name,
                elem.has_geom_vecxz,
                elem.geom_vecxz_1,
                elem.geom_vecxz_2,
                elem.geom_vecxz_3,
                element_loads,
                elem_load_offsets,
                elem_load_pool,
                load_scale,
                fiber_section3d_defs[sec_index],
                fiber_section3d_cells,
                uniaxial_defs,
                uniaxial_states,
                elem_uniaxial_state_ids,
                elem_uniaxial_offsets[e],
                elem_uniaxial_counts[e],
                integration_name,
                elem_num_int_pts[e],
                sec.beam_shear_modulus(elem_type),
                sec.J,
                force_basic_q,
                force_basic_offsets[e],
                force_basic_counts[e],
                scratch,
                k_elem12,
                f_elem12,
                iterations=elem.force_beam_iterations,
            )
        else:
            beam_column3d_fiber_global_tangent_and_internal(
                e,
                x1,
                y1,
                z1,
                x2,
                y2,
                z2,
                u_elem12,
                geom_name,
                elem.has_geom_vecxz,
                elem.geom_vecxz_1,
                elem.geom_vecxz_2,
                elem.geom_vecxz_3,
                element_loads,
                elem_load_offsets,
                elem_load_pool,
                load_scale,
                fiber_section3d_defs[sec_index],
                fiber_section3d_cells,
                uniaxial_defs,
                uniaxial_states,
                elem_uniaxial_state_ids,
                elem_uniaxial_offsets[e],
                elem_uniaxial_counts[e],
                integration_name,
                elem_num_int_pts[e],
                sec.beam_shear_modulus(elem_type),
                sec.J,
                scratch,
                k_elem12,
                f_elem12,
                integrated_shear=elem.type == "timoshenkoBeamColumn3d",
                geometric=elem.type == "dispBeamColumnNL3d",
                disp_asym_center=elem.disp_asym_center,
                mixed_asymmetric=elem.type == "mixedBeamColumnAsym3d",
            )
    else:
        abort("beam-column 3d requires ElasticSection3d or FiberSection3d")


def prepare_predictor_frames(
    model: AssemblyModel, state: AssemblyState, mut scratch: Frame3dAssemblyScratch
) -> Bool:
    scratch.predictor_frames.clear()
    scratch.predictor_valid.clear()
    # Bounds for both transverse coordinates and the Steel02 strain offset.
    var bounds: List[SIMD[DType.float64, 4]] = []
    var eligible_count = 0
    for sec in state.fiber_section3d_defs:
        var bound = SIMD[DType.float64, 4](0.0)
        if (
            sec.fiber_count == 0
            or len(sec.runtime_s2_c1_pending) == 0
            or len(sec.mixed_points) != 0
            or sec.nd_section
            or sec.gpu_fibers
            or sec.steel02_count + sec.concrete01_count != sec.fiber_count
        ):
            bounds.append(SIMD[DType.float64, 4](inf[DType.float64]()))
            continue
        for y in sec.steel02_y_rel:
            bound[0] = max(bound[0], abs(y)) if isfinite(y) else inf[DType.float64]()
        for y in sec.concrete01_y_rel:
            bound[0] = max(bound[0], abs(y)) if isfinite(y) else inf[DType.float64]()
        for z in sec.steel02_z_rel:
            bound[1] = max(bound[1], abs(z)) if isfinite(z) else inf[DType.float64]()
        for z in sec.concrete01_z_rel:
            bound[1] = max(bound[1], abs(z)) if isfinite(z) else inf[DType.float64]()
        if sec.steel02_single_definition:
            ref mat = sec.steel02_single_mat_def
            if mat.p10 != 0.0:
                bound[2] = abs(mat.p10 / mat.p1)
        else:
            for mat in sec.steel02_group_mat_defs:
                if mat.p10 != 0.0:
                    var offset = mat.p10 / mat.p1
                    bound[2] = max(bound[2], abs(offset)) if isfinite(offset) else inf[
                        DType.float64
                    ]()
        bounds.append(bound)

    for e in model.frame3d_elem_indices:
        ref elem = model.typed_elements[e]
        var frame = PredictorFrame(False, -1, 0, 0, 0.0, 0.0, 0.0)
        var geom = model.elem_geom_tags[e]
        if geom == GeomTransfTag.Linear or geom == GeomTransfTag.PDelta:
            var section_id = model.elem_section_ids[e]
            ref sec_input = model.typed_sections_by_id[section_id]
            if elem.type == "elasticBeamColumn3d" and not elem.pipe and not sec_input.timoshenko:
                frame.eligible = sec_input.type == "ElasticSection3d"
            elif elem.type == "dispBeamColumn3d" and sec_input.type == "FiberSection3d":
                var section = model.fiber_section3d_index_by_id[section_id]
                if section >= 0 and isfinite(
                    bounds[section][0] + bounds[section][1] + bounds[section][2]
                ):
                    ref sec = state.fiber_section3d_defs[section]
                    var offset = model.elem_uniaxial_offsets[e] - sec.runtime_state_offset_base
                    var first = offset // sec.fiber_count
                    var points = model.elem_num_int_pts[e]
                    frame = PredictorFrame(
                        offset >= 0
                        and offset % sec.fiber_count == 0
                        and points > 0
                        and first + points <= len(sec.trial_response),
                        section,
                        first,
                        points,
                        bounds[section][0],
                        bounds[section][1],
                        bounds[section][2],
                    )
        scratch.predictor_frames.append(frame)
        eligible_count += Int(frame.eligible)
    scratch.predictor_valid.resize(len(scratch.predictor_frames), False)
    return eligible_count > 0


@always_inline
def _predictor_frame_valid(frame: PredictorFrame, sections: List[FiberSection3dDef]) -> Bool:
    if not frame.eligible:
        return False
    if frame.section < 0:
        return True
    ref section = sections[frame.section]
    for i in range(frame.first_instance, frame.first_instance + frame.points):
        ref trial = section.trial_response[i]
        var deformation = bitcast[DType.float64, 4](trial.deformation)
        # At the same finite strain Steel02 stays on the committed branch
        # and Concrete01 retains committed stress and tangent. Bound each
        # fiber's strain in evaluation order without traversing the fibers.
        if not trial.valid or not isfinite(
            abs(deformation[0])
            + frame.z_bound * abs(deformation[1])
            + frame.y_bound * abs(deformation[2])
            + frame.initial_strain_bound
        ):
            return False
    return True


def matches_predictor_displacement(scratch: Frame3dAssemblyScratch, u: List[Float64]) -> Bool:
    if len(scratch.predictor_displacement) != len(u):
        return False
    for i in range(len(u)):
        if not fiber_same_bits(scratch.predictor_displacement[i], u[i]):
            return False
    return True


@always_inline
def _copy_frame3d_matrix(k: List[List[Float64]], destination: Pointer[Float64, MutUntrackedOrigin]):
    for row in range(FRAME3D_DOFS):
        var source = k[row].unsafe_ptr()
        var target = destination.unsafe_offset(row * FRAME3D_DOFS)
        for col in range(FRAME3D_DOFS):
            target[unsafe_offset=col] = source[unsafe_offset=col]


@fieldwise_init
struct _Frame3dComputeContext(ImplicitlyCopyable):
    """Borrowed model and state arrays for one threaded sweep.

    The pointers stay valid because the sweep runs synchronously inside the
    function that owns the borrows.
    """

    var indices: Pointer[Int, ImmUntrackedOrigin]
    var elements: Pointer[List[ElementInput], ImmUntrackedOrigin]
    var node_x: Pointer[List[Float64], ImmUntrackedOrigin]
    var node_y: Pointer[List[Float64], ImmUntrackedOrigin]
    var node_z: Pointer[List[Float64], ImmUntrackedOrigin]
    var elem_dof_offsets: Pointer[List[Int], ImmUntrackedOrigin]
    var elem_dof_pool: Pointer[List[Int], ImmUntrackedOrigin]
    var elem_node_offsets: Pointer[List[Int], ImmUntrackedOrigin]
    var elem_node_pool: Pointer[List[Int], ImmUntrackedOrigin]
    var elem_type_tags: Pointer[List[Int], ImmUntrackedOrigin]
    var elem_geom_tags: Pointer[List[Int], ImmUntrackedOrigin]
    var elem_section_ids: Pointer[List[Int], ImmUntrackedOrigin]
    var elem_integration_tags: Pointer[List[Int], ImmUntrackedOrigin]
    var elem_num_int_pts: Pointer[List[Int], ImmUntrackedOrigin]
    var element_loads: Pointer[List[ElementLoadInput], ImmUntrackedOrigin]
    var elem_load_offsets: Pointer[List[Int], ImmUntrackedOrigin]
    var elem_load_pool: Pointer[List[Int], ImmUntrackedOrigin]
    var load_scale: Float64
    var sections_by_id: Pointer[List[SectionInput], ImmUntrackedOrigin]
    var u: Pointer[List[Float64], ImmUntrackedOrigin]
    var uniaxial_defs: Pointer[List[UniMaterialDef], ImmUntrackedOrigin]
    var uniaxial_states: Pointer[List[UniMaterialState], MutUntrackedOrigin]
    var elem_uniaxial_offsets: Pointer[List[Int], ImmUntrackedOrigin]
    var elem_uniaxial_counts: Pointer[List[Int], ImmUntrackedOrigin]
    var elem_uniaxial_state_ids: Pointer[List[Int], ImmUntrackedOrigin]
    var force_basic_offsets: Pointer[List[Int], ImmUntrackedOrigin]
    var force_basic_counts: Pointer[List[Int], ImmUntrackedOrigin]
    var force_basic_q: Pointer[List[Float64], MutUntrackedOrigin]
    var fiber_section3d_defs: Pointer[List[FiberSection3dDef], MutUntrackedOrigin]
    var fiber_section3d_cells: Pointer[List[FiberCell], ImmUntrackedOrigin]
    var fiber_section3d_index_by_id: Pointer[List[Int], ImmUntrackedOrigin]


@fieldwise_init
struct _Frame3dKernel[use_cached_tangent: Bool](ImplicitlyCopyable):
    """Evaluates one element with a worker's scratch into a result slot.

    Each worker uses its own scratch, and each element owns its fiber
    instances, basic-force slots and result slot. Worker scratch caches
    geometry and fixed-end forces by element index. Those values do not
    depend on the worker, and every load change invalidates them on every
    worker together (`invalidate_frame3d_assembly_load_cache`), so any worker
    may evaluate any element.
    """

    var ctx: _Frame3dComputeContext
    var worker_scratch: Pointer[ForceBeamColumn3dScratch, MutUntrackedOrigin]
    var worker_u: Pointer[List[Float64], MutUntrackedOrigin]
    var worker_k: Pointer[List[List[Float64]], MutUntrackedOrigin]
    var worker_f: Pointer[List[Float64], MutUntrackedOrigin]
    var matrices: Pointer[Float64, MutUntrackedOrigin]
    var forces: Pointer[Float64, MutUntrackedOrigin]
    var tangent: Bool
    var capture_predictor: Bool
    var reuse_predictor: Bool
    var predictor_frames: Pointer[PredictorFrame, ImmUntrackedOrigin]
    var predictor_valid: Pointer[Bool, MutUntrackedOrigin]

    @staticmethod
    def borrow(
        ctx: _Frame3dComputeContext,
        mut scratch: Frame3dAssemblyScratch,
        tangent: Bool,
        capture_predictor: Bool,
        reuse_predictor: Bool,
    ) -> Self:
        """The caller keeps `scratch` and its buffer sizes fixed while the kernel runs."""
        return Self(
            ctx,
            unsafe_untrack(scratch.workers.unsafe_ptr()),
            unsafe_untrack(scratch.worker_u.unsafe_ptr()),
            unsafe_untrack(scratch.worker_k.unsafe_ptr()),
            unsafe_untrack(scratch.worker_f.unsafe_ptr()),
            unsafe_untrack(scratch.matrices.unsafe_ptr()),
            unsafe_untrack(scratch.forces.unsafe_ptr()),
            tangent,
            capture_predictor,
            reuse_predictor,
            unsafe_untrack(scratch.predictor_frames.unsafe_ptr()).as_imm(),
            unsafe_untrack(scratch.predictor_valid.unsafe_ptr()),
        )

    @always_inline
    def evaluate(self, index: Int, worker: Int, slot: Int):
        """Evaluate element `index` into `slot`; without `tangent`, only its force."""
        if self.reuse_predictor and self.predictor_valid[unsafe_offset=index]:
            return
        ref ctx = self.ctx
        _frame3d_element_tangent_and_force[Self.use_cached_tangent](
            ctx.indices[unsafe_offset=index],
            ctx.elements[],
            ctx.node_x[],
            ctx.node_y[],
            ctx.node_z[],
            ctx.elem_dof_offsets[],
            ctx.elem_dof_pool[],
            ctx.elem_node_offsets[],
            ctx.elem_node_pool[],
            ctx.elem_type_tags[],
            ctx.elem_geom_tags[],
            ctx.elem_section_ids[],
            ctx.elem_integration_tags[],
            ctx.elem_num_int_pts[],
            ctx.element_loads[],
            ctx.elem_load_offsets[],
            ctx.elem_load_pool[],
            ctx.load_scale,
            ctx.sections_by_id[],
            ctx.u[],
            ctx.uniaxial_defs[],
            ctx.uniaxial_states[],
            ctx.elem_uniaxial_offsets[],
            ctx.elem_uniaxial_counts[],
            ctx.elem_uniaxial_state_ids[],
            ctx.force_basic_offsets[],
            ctx.force_basic_counts[],
            ctx.force_basic_q[],
            ctx.fiber_section3d_defs[],
            ctx.fiber_section3d_cells[],
            ctx.fiber_section3d_index_by_id[],
            self.worker_scratch[unsafe_offset=worker],
            self.worker_u[unsafe_offset=worker],
            self.worker_k[unsafe_offset=worker],
            self.worker_f[unsafe_offset=worker],
        )
        var result_slot = index if self.capture_predictor or self.reuse_predictor else slot
        if self.capture_predictor:
            self.predictor_valid[unsafe_offset=index] = _predictor_frame_valid(
                self.predictor_frames[unsafe_offset=index], ctx.fiber_section3d_defs[]
            )
        if self.tangent:
            _copy_frame3d_matrix(
                self.worker_k[unsafe_offset=worker],
                self.matrices.unsafe_offset(result_slot * FRAME3D_MATRIX_SIZE),
            )
        var force = self.forces.unsafe_offset(result_slot * FRAME3D_DOFS)
        var force_source = self.worker_f[unsafe_offset=worker].unsafe_ptr()
        for a in range(FRAME3D_DOFS):
            force[unsafe_offset=a] = force_source[unsafe_offset=a]


def _frame3d_compute_batch[
    use_cached_tangent: Bool = False
](
    ctx: _Frame3dComputeContext,
    mut scratch: Frame3dAssemblyScratch,
    start: Int,
    count: Int,
    workers: Int,
    tangent: Bool = True,
    capture_predictor: Bool = False,
    reuse_predictor: Bool = False,
):
    """Evaluate elements [start, start + count) into scratch.matrices/forces.

    Without `tangent`, only the forces are copied out.

    Large batches use contiguous ranges. Small batches assign elements as
    workers finish.
    """
    var kernel = _Frame3dKernel[use_cached_tangent].borrow(
        ctx, scratch, tangent, capture_predictor, reuse_predictor
    )
    var cumulative = scratch.plan.cumulative.unsafe_ptr()

    def evaluate(index: Int, worker: Int) {imm}:
        kernel.evaluate(index, worker, index - start)

    def run(worker: Int) {imm}:
        var first = element_work_boundary(cumulative, start, count, worker, workers)
        var end = element_work_boundary(cumulative, start, count, worker + 1, workers)
        for index in range(first, end):
            evaluate(index, worker)

    if workers == 1:
        run(0)
    elif count <= 8 * workers:
        # With only a few elements per worker, differences in local iteration
        # counts can be larger than differences in the fiber-count estimates.
        # Allow workers to take another element as soon as their current one
        # finishes. The queue assigns indices; scatter still follows source order.
        var next_index = Int64(start + workers)
        var cursor = Pointer(to=next_index)
        var end = start + count

        def run_small_batch(worker: Int) {imm}:
            var index = start + worker
            while index < end:
                evaluate(index, worker)
                index = Int(Atomic[Int64].fetch_add[ordering=Ordering.RELAXED](cursor, Int64(1)))

        strut_parallelize(run_small_batch, workers)
    else:
        strut_parallelize(run, workers)


@always_inline
def _frame3d_scatter_batch[
    S: ElementMatrixSink
](
    frame3d_elem_indices: List[Int],
    elem_dof_offsets: List[Int],
    elem_dof_pool: List[Int],
    elem_free_offsets: List[Int],
    elem_free_pool: List[Int],
    matrices: List[Float64],
    forces: List[Float64],
    start: Int,
    count: Int,
    first_slot: Int,
    tangent: Bool,
    mut backend: S,
    mut F_int: List[Float64],
):
    """Add elements [start, start + count) from slots first_slot onward, in element order.

    Run on the sweep's own thread, so sums match the serial loop.
    """
    for local_idx in range(count):
        var e = frame3d_elem_indices[start + local_idx]
        var slot = first_slot + local_idx
        if tangent:
            backend.add_element_matrix_flat(
                e,
                elem_free_pool,
                elem_free_offsets[e],
                FRAME3D_DOFS,
                matrices,
                slot * FRAME3D_MATRIX_SIZE,
            )
        var dof_offset = elem_dof_offsets[e]
        var force_offset = slot * FRAME3D_DOFS
        for a in range(FRAME3D_DOFS):
            F_int[elem_dof_pool[dof_offset + a]] += forces[force_offset + a]


def _assemble_frame3d_pipelined[
    S: ElementMatrixSink, use_cached_tangent: Bool
](
    ctx: _Frame3dComputeContext,
    mut scratch: Frame3dAssemblyScratch,
    frame3d_elem_indices: List[Int],
    elem_dof_offsets: List[Int],
    elem_dof_pool: List[Int],
    elem_free_offsets: List[Int],
    elem_free_pool: List[Int],
    tangent: Bool,
    capture_predictor: Bool,
    reuse_predictor: Bool,
    mut backend: S,
    mut F_int: List[Float64],
):
    """Assemble a sweep of several batches through `ordered_element_pipeline`.

    The pool computes batch k + 1 while this thread scatters batch k, so the
    result buffers must hold two batches.
    """
    if (
        len(scratch.forces) < 2 * scratch.batch_capacity * FRAME3D_DOFS
        or len(scratch.matrices) < 2 * scratch.batch_capacity * FRAME3D_MATRIX_SIZE
    ):
        abort("frame3d pipeline needs result room for two batches")
    var kernel = _Frame3dKernel[use_cached_tangent].borrow(
        ctx, scratch, tangent, capture_predictor, reuse_predictor
    )
    var indices = unsafe_untrack(Pointer(to=frame3d_elem_indices))
    var dof_offsets = unsafe_untrack(Pointer(to=elem_dof_offsets))
    var dof_pool = unsafe_untrack(Pointer(to=elem_dof_pool))
    var free_offsets = unsafe_untrack(Pointer(to=elem_free_offsets))
    var free_pool = unsafe_untrack(Pointer(to=elem_free_pool))
    var matrices = unsafe_untrack(Pointer(to=scratch.matrices))
    var forces = unsafe_untrack(Pointer(to=scratch.forces))
    var sink = unsafe_untrack(Pointer(to=backend))
    var f_int = unsafe_untrack(Pointer(to=F_int))

    def evaluate(index: Int, worker: Int, slot: Int) {imm}:
        kernel.evaluate(index, worker, slot)

    def scatter(start: Int, count: Int, first_slot: Int) {imm}:
        # The sink may hold the matrices until `flush`; the forces go now.
        if tangent:
            sink[].begin_scatter_batch()
        _frame3d_scatter_batch(
            indices[],
            dof_offsets[],
            dof_pool[],
            free_offsets[],
            free_pool[],
            matrices[],
            forces[],
            start,
            count,
            start if capture_predictor or reuse_predictor else first_slot,
            tangent,
            sink[],
            f_int[],
        )

    def flush() {imm}:
        if tangent:
            sink[].flush_scatter_batch()

    _ = ordered_element_pipeline_flushed(
        scratch.plan, len(frame3d_elem_indices), scratch.batch_capacity, evaluate, scatter, flush
    )


def _assemble_frame3d_native_soa_indices[
    S: ElementMatrixSink, use_cached_tangent: Bool = False
](
    assembly_model: AssemblyModel,
    mut assembly_state: AssemblyState,
    mut profile: AnalysisProfile,
    active_loads: ActiveElementLoadState,
    frame3d_elem_indices: List[Int],
    elem_free_offsets: List[Int],
    elem_free_pool: List[Int],
    load_scale: Float64,
    u: List[Float64],
    mut force_beam_column3d_scratch: Frame3dAssemblyScratch,
    mut backend: S,
    mut F_int: List[Float64],
    record_events: Bool = True,
    capture_predictor: Bool = False,
    reuse_predictor: Bool = False,
) raises:
    ref elements = assembly_model.typed_elements
    ref node_x = assembly_model.node_x
    ref node_y = assembly_model.node_y
    ref node_z = assembly_model.node_z
    ref elem_dof_offsets = assembly_model.elem_dof_offsets
    ref elem_dof_pool = assembly_model.elem_dof_pool
    ref elem_node_offsets = assembly_model.elem_node_offsets
    ref elem_node_pool = assembly_model.elem_node_pool
    ref elem_type_tags = assembly_model.elem_type_tags
    ref elem_geom_tags = assembly_model.elem_geom_tags
    ref elem_section_ids = assembly_model.elem_section_ids
    ref elem_integration_tags = assembly_model.elem_integration_tags
    ref elem_num_int_pts = assembly_model.elem_num_int_pts
    ref element_loads = active_loads.element_loads
    ref elem_load_offsets = active_loads.elem_load_offsets
    ref elem_load_pool = active_loads.elem_load_pool
    ref sections_by_id = assembly_model.typed_sections_by_id
    ref uniaxial_defs = assembly_model.uniaxial_defs
    ref uniaxial_states = assembly_state.uniaxial_states
    ref elem_uniaxial_offsets = assembly_model.elem_uniaxial_offsets
    ref elem_uniaxial_counts = assembly_model.elem_uniaxial_counts
    ref elem_uniaxial_state_ids = assembly_model.elem_uniaxial_state_ids
    ref force_basic_offsets = assembly_model.force_basic_offsets
    ref force_basic_counts = assembly_model.force_basic_counts
    ref force_basic_q = assembly_state.force_basic_q
    ref fiber_section3d_defs = assembly_state.fiber_section3d_defs
    ref fiber_section3d_cells = assembly_model.fiber_section3d_cells
    ref fiber_section3d_index_by_id = assembly_model.fiber_section3d_index_by_id
    var do_profile = record_events and profile.enabled
    var t0 = profile.t0
    ref events = profile.events
    ref events_need_comma = profile.events_need_comma
    var frame_assemble_fiber = PROFILE_FRAME_ASSEMBLE_FIBER
    ref runtime_metrics = profile.metrics
    var element_count = len(frame3d_elem_indices)
    if element_count == 0:
        return
    # Event profiling records one scope per element, which only the serial loop can do.
    var workers = 1
    ref scratch = force_beam_column3d_scratch
    if not do_profile and element_count > 1:
        if len(scratch.plan.cumulative) != element_count + 1:
            scratch.plan.cumulative.resize(1, 0)
            scratch.plan.cumulative.reserve(element_count + 1)
            scratch.has_corotational = False
            for e in frame3d_elem_indices:
                scratch.has_corotational |= elem_geom_tags[e] == GeomTransfTag.Corotational
                # The material-state count includes all points of a fiber element.
                scratch.plan.append(FRAME3D_BASE_WORK + elem_uniaxial_counts[e])
        if not scratch.has_corotational:
            workers = scratch.plan.worker_count(0, element_count)

    var tangent = backend.accepts_element_matrices()
    if capture_predictor or reuse_predictor:
        # Use element-indexed slots for these two sweeps. The accepted sweep
        # writes directly to the storage that both sweeps scatter from.
        scratch.ensure_results(element_count)
    if capture_predictor:
        scratch.predictor_displacement.resize(len(u), 0.0)
        copy_float64_contiguous(scratch.predictor_displacement, u, len(u))
    if workers > 1:
        # A sweep of several batches scatters each one while the next computes,
        # so it keeps results for two batches.
        var pipelined = element_count > scratch.batch_capacity
        scratch.ensure_workers(
            workers,
            2 * scratch.batch_capacity if pipelined else min(scratch.batch_capacity, element_count),
        )
        var ctx = _Frame3dComputeContext(
            unsafe_untrack(frame3d_elem_indices.unsafe_ptr()),
            unsafe_untrack(Pointer(to=elements)),
            unsafe_untrack(Pointer(to=node_x)),
            unsafe_untrack(Pointer(to=node_y)),
            unsafe_untrack(Pointer(to=node_z)),
            unsafe_untrack(Pointer(to=elem_dof_offsets)),
            unsafe_untrack(Pointer(to=elem_dof_pool)),
            unsafe_untrack(Pointer(to=elem_node_offsets)),
            unsafe_untrack(Pointer(to=elem_node_pool)),
            unsafe_untrack(Pointer(to=elem_type_tags)),
            unsafe_untrack(Pointer(to=elem_geom_tags)),
            unsafe_untrack(Pointer(to=elem_section_ids)),
            unsafe_untrack(Pointer(to=elem_integration_tags)),
            unsafe_untrack(Pointer(to=elem_num_int_pts)),
            unsafe_untrack(Pointer(to=element_loads)),
            unsafe_untrack(Pointer(to=elem_load_offsets)),
            unsafe_untrack(Pointer(to=elem_load_pool)),
            load_scale,
            unsafe_untrack(Pointer(to=sections_by_id)),
            unsafe_untrack(Pointer(to=u)),
            unsafe_untrack(Pointer(to=uniaxial_defs)),
            unsafe_untrack(Pointer(to=uniaxial_states)),
            unsafe_untrack(Pointer(to=elem_uniaxial_offsets)),
            unsafe_untrack(Pointer(to=elem_uniaxial_counts)),
            unsafe_untrack(Pointer(to=elem_uniaxial_state_ids)),
            unsafe_untrack(Pointer(to=force_basic_offsets)),
            unsafe_untrack(Pointer(to=force_basic_counts)),
            unsafe_untrack(Pointer(to=force_basic_q)),
            unsafe_untrack(Pointer(to=fiber_section3d_defs)),
            unsafe_untrack(Pointer(to=fiber_section3d_cells)),
            unsafe_untrack(Pointer(to=fiber_section3d_index_by_id)),
        )
        var t_sweep_start = 0
        if runtime_metrics.enabled:
            t_sweep_start = Int(perf_counter_ns())
        if pipelined:
            _assemble_frame3d_pipelined[S, use_cached_tangent](
                ctx,
                force_beam_column3d_scratch,
                frame3d_elem_indices,
                elem_dof_offsets,
                elem_dof_pool,
                elem_free_offsets,
                elem_free_pool,
                tangent,
                capture_predictor,
                reuse_predictor,
                backend,
                F_int,
            )
        else:
            _frame3d_compute_batch[use_cached_tangent](
                ctx,
                force_beam_column3d_scratch,
                0,
                element_count,
                workers,
                tangent,
                capture_predictor,
                reuse_predictor,
            )
            if tangent:
                backend.begin_scatter_batch()
            _frame3d_scatter_batch(
                frame3d_elem_indices,
                elem_dof_offsets,
                elem_dof_pool,
                elem_free_offsets,
                elem_free_pool,
                force_beam_column3d_scratch.matrices,
                force_beam_column3d_scratch.forces,
                0,
                element_count,
                0,
                tangent,
                backend,
                F_int,
            )
            if tangent:
                backend.flush_scatter_batch()
        if runtime_metrics.enabled:
            # Wall time of the sweep split evenly; per-element time is not observable here.
            var per_element_ns = (Int(perf_counter_ns()) - t_sweep_start) // element_count
            for idx in range(element_count):
                _profile_metrics_note_element_timing(
                    runtime_metrics,
                    elem_type_tags[frame3d_elem_indices[idx]],
                    per_element_ns,
                )
        return

    var u_elem12: List[Float64] = []
    u_elem12.resize(FRAME3D_DOFS, 0.0)
    var k_elem12: List[List[Float64]] = []
    for _ in range(FRAME3D_DOFS):
        var row: List[Float64] = []
        row.resize(FRAME3D_DOFS, 0.0)
        k_elem12.append(row^)
    var f_elem12: List[Float64] = []
    f_elem12.resize(FRAME3D_DOFS, 0.0)
    for idx in range(element_count):
        var e = frame3d_elem_indices[idx]
        var elem_type = elem_type_tags[e]
        if reuse_predictor and scratch.predictor_valid[idx]:
            _frame3d_scatter_batch(
                frame3d_elem_indices,
                elem_dof_offsets,
                elem_dof_pool,
                elem_free_offsets,
                elem_free_pool,
                scratch.matrices,
                scratch.forces,
                idx,
                1,
                idx,
                tangent,
                backend,
                F_int,
            )
            continue
        var t_elem_start = 0
        if runtime_metrics.enabled:
            t_elem_start = Int(perf_counter_ns())
        var profile_fiber = (
            do_profile
            and elem_type != ElementTypeTag.ElasticBeamColumn3d
            and sections_by_id[elem_section_ids[e]].type == "FiberSection3d"
        )
        if profile_fiber:
            _profile_scope_open(do_profile, events, events_need_comma, frame_assemble_fiber, t0)
            _profile_scope_open(
                do_profile,
                events,
                events_need_comma,
                PROFILE_FRAME_ASSEMBLE_FIBER_SECTION_RESPONSE,
                t0,
            )
        _frame3d_element_tangent_and_force[use_cached_tangent](
            e,
            elements,
            node_x,
            node_y,
            node_z,
            elem_dof_offsets,
            elem_dof_pool,
            elem_node_offsets,
            elem_node_pool,
            elem_type_tags,
            elem_geom_tags,
            elem_section_ids,
            elem_integration_tags,
            elem_num_int_pts,
            element_loads,
            elem_load_offsets,
            elem_load_pool,
            load_scale,
            sections_by_id,
            u,
            uniaxial_defs,
            uniaxial_states,
            elem_uniaxial_offsets,
            elem_uniaxial_counts,
            elem_uniaxial_state_ids,
            force_basic_offsets,
            force_basic_counts,
            force_basic_q,
            fiber_section3d_defs,
            fiber_section3d_cells,
            fiber_section3d_index_by_id,
            force_beam_column3d_scratch.main,
            u_elem12,
            k_elem12,
            f_elem12,
        )
        if profile_fiber:
            _profile_scope_close(
                do_profile,
                events,
                events_need_comma,
                PROFILE_FRAME_ASSEMBLE_FIBER_SECTION_RESPONSE,
                t0,
            )
            _profile_scope_close(do_profile, events, events_need_comma, frame_assemble_fiber, t0)
        if capture_predictor:
            scratch.predictor_valid[idx] = _predictor_frame_valid(
                scratch.predictor_frames[idx], fiber_section3d_defs
            )
            if scratch.predictor_valid[idx]:
                _copy_frame3d_matrix(
                    k_elem12,
                    unsafe_untrack(scratch.matrices.unsafe_ptr()).unsafe_offset(
                        idx * FRAME3D_MATRIX_SIZE
                    ),
                )
                for a in range(FRAME3D_DOFS):
                    scratch.forces[idx * FRAME3D_DOFS + a] = f_elem12[a]
        if tangent:
            backend.add_element_matrix(
                e, elem_free_pool, elem_free_offsets[e], FRAME3D_DOFS, k_elem12
            )
        var dof_offset = elem_dof_offsets[e]
        for a in range(FRAME3D_DOFS):
            F_int[elem_dof_pool[dof_offset + a]] += f_elem12[a]
        if runtime_metrics.enabled:
            _profile_metrics_note_element_timing(
                runtime_metrics,
                elem_type,
                Int(perf_counter_ns()) - t_elem_start,
            )


def _assemble_frame3d_soa_indices(
    assembly_model: AssemblyModel,
    mut assembly_state: AssemblyState,
    mut profile: AnalysisProfile,
    active_loads: ActiveElementLoadState,
    load_scale: Float64,
    u: List[Float64],
    mut force_beam_column3d_scratch: Frame3dAssemblyScratch,
    mut dof_map12: List[Int],
    mut K: List[List[Float64]],
    mut F_int: List[Float64],
    record_events: Bool = True,
) raises:
    ref frame3d_elem_indices = assembly_model.frame3d_elem_indices
    ref elements = assembly_model.typed_elements
    ref node_x = assembly_model.node_x
    ref node_y = assembly_model.node_y
    ref node_z = assembly_model.node_z
    ref elem_dof_offsets = assembly_model.elem_dof_offsets
    ref elem_dof_pool = assembly_model.elem_dof_pool
    ref elem_node_offsets = assembly_model.elem_node_offsets
    ref elem_node_pool = assembly_model.elem_node_pool
    ref elem_type_tags = assembly_model.elem_type_tags
    ref elem_geom_tags = assembly_model.elem_geom_tags
    ref elem_section_ids = assembly_model.elem_section_ids
    ref elem_integration_tags = assembly_model.elem_integration_tags
    ref elem_num_int_pts = assembly_model.elem_num_int_pts
    ref element_loads = active_loads.element_loads
    ref elem_load_offsets = active_loads.elem_load_offsets
    ref elem_load_pool = active_loads.elem_load_pool
    ref sections_by_id = assembly_model.typed_sections_by_id
    ref uniaxial_defs = assembly_model.uniaxial_defs
    ref uniaxial_states = assembly_state.uniaxial_states
    ref elem_uniaxial_offsets = assembly_model.elem_uniaxial_offsets
    ref elem_uniaxial_counts = assembly_model.elem_uniaxial_counts
    ref elem_uniaxial_state_ids = assembly_model.elem_uniaxial_state_ids
    ref force_basic_offsets = assembly_model.force_basic_offsets
    ref force_basic_counts = assembly_model.force_basic_counts
    ref force_basic_q = assembly_state.force_basic_q
    ref fiber_section3d_defs = assembly_state.fiber_section3d_defs
    ref fiber_section3d_cells = assembly_model.fiber_section3d_cells
    ref fiber_section3d_index_by_id = assembly_model.fiber_section3d_index_by_id
    var do_profile = record_events and profile.enabled
    var t0 = profile.t0
    ref events = profile.events
    ref events_need_comma = profile.events_need_comma
    var frame_assemble_fiber = PROFILE_FRAME_ASSEMBLE_FIBER
    ref runtime_metrics = profile.metrics
    var u_elem12: List[Float64] = []
    u_elem12.resize(12, 0.0)
    var k_elem12: List[List[Float64]] = []
    for _ in range(12):
        var row: List[Float64] = []
        row.resize(12, 0.0)
        k_elem12.append(row^)
    var f_elem12: List[Float64] = []
    f_elem12.resize(12, 0.0)
    for idx in range(len(frame3d_elem_indices)):
        var e = frame3d_elem_indices[idx]
        ref elem = elements[e]
        var t_elem_start = 0
        if runtime_metrics.enabled:
            t_elem_start = Int(perf_counter_ns())
        _profile_scope_open(
            do_profile,
            events,
            events_need_comma,
            PROFILE_FRAME_ASSEMBLE_FIBER_GEOMETRY,
            t0,
        )
        var node_offset = elem_node_offsets[e]
        var i1 = elem_node_pool[node_offset]
        var i2 = elem_node_pool[node_offset + 1]
        var x1 = node_x[i1]
        var y1 = node_y[i1]
        var z1 = node_z[i1]
        var x2 = node_x[i2]
        var y2 = node_y[i2]
        var z2 = node_z[i2]
        ref sec = sections_by_id[elem_section_ids[e]]
        var dof_offset = elem_dof_offsets[e]
        for i in range(12):
            dof_map12[i] = elem_dof_pool[dof_offset + i]
            u_elem12[i] = u[dof_map12[i]]
        var elem_type = elem_type_tags[e]
        var geom_name = _geom_transf_name_from_tag(elem_geom_tags[e])
        _profile_scope_close(
            do_profile,
            events,
            events_need_comma,
            PROFILE_FRAME_ASSEMBLE_FIBER_GEOMETRY,
            t0,
        )
        if elem.pipe:
            pipe_update(elem.pipe.value(), u_elem12, k_elem12, f_elem12)
            _ = pipe_member_loads(
                elem.pipe.value(),
                element_loads,
                elem_load_offsets,
                elem_load_pool,
                e,
                load_scale,
                f_elem12,
            )
        elif elem_type == ElementTypeTag.ElasticBeamColumn3d and sec.timoshenko:
            elastic_timoshenko_3d(
                sec,
                x2 - x1,
                y2 - y1,
                z2 - z1,
                elem.has_geom_vecxz,
                elem.geom_vecxz_1,
                elem.geom_vecxz_2,
                elem.geom_vecxz_3,
                u_elem12,
                k_elem12,
                f_elem12,
            )
            add_timoshenko_uniform_load(
                element_loads,
                elem_load_offsets,
                elem_load_pool,
                e,
                load_scale,
                x2 - x1,
                y2 - y1,
                z2 - z1,
                f_elem12,
                elem.has_geom_vecxz,
                elem.geom_vecxz_1,
                elem.geom_vecxz_2,
                elem.geom_vecxz_3,
            )
        elif elem_type == ElementTypeTag.ElasticBeamColumn3d:
            if sec.type != "ElasticSection3d":
                abort("elasticBeamColumn3d requires ElasticSection3d")
            force_beam_column3d_global_tangent_and_internal(
                e,
                x1,
                y1,
                z1,
                x2,
                y2,
                z2,
                u_elem12,
                geom_name,
                elem.has_geom_vecxz,
                elem.geom_vecxz_1,
                elem.geom_vecxz_2,
                elem.geom_vecxz_3,
                element_loads,
                elem_load_offsets,
                elem_load_pool,
                load_scale,
                sec.E,
                sec.A,
                sec.Iy,
                sec.Iz,
                sec.beam_shear_modulus(elem_type),
                sec.J,
                force_beam_column3d_scratch.main,
                k_elem12,
                f_elem12,
                bending_y=sec.bending_y,
                bending_z=sec.bending_z,
                elastic_beam=True,
            )
        else:
            if sec.type == "ElasticSection3d":
                if elem_type == ElementTypeTag.ForceBeamColumn3d:
                    force_beam_column3d_global_tangent_and_internal(
                        e,
                        x1,
                        y1,
                        z1,
                        x2,
                        y2,
                        z2,
                        u_elem12,
                        geom_name,
                        elem.has_geom_vecxz,
                        elem.geom_vecxz_1,
                        elem.geom_vecxz_2,
                        elem.geom_vecxz_3,
                        element_loads,
                        elem_load_offsets,
                        elem_load_pool,
                        load_scale,
                        sec.E,
                        sec.A,
                        sec.Iy,
                        sec.Iz,
                        sec.beam_shear_modulus(elem_type),
                        sec.J,
                        force_beam_column3d_scratch.main,
                        k_elem12,
                        f_elem12,
                        sec.shear_rigidity_y,
                        sec.shear_rigidity_z,
                        elem.integration,
                        elem.num_int_pts,
                        elem.cbdi,
                        sec.elastic_force,
                        sec.mixed_elastic,
                        sec.mixed_geom_nonlinear,
                        section_load_quadrature=True,
                        bending_y=sec.bending_y,
                        bending_z=sec.bending_z,
                    )
                else:
                    disp_beam_column3d_global_tangent_and_internal(
                        e,
                        x1,
                        y1,
                        z1,
                        x2,
                        y2,
                        z2,
                        u_elem12,
                        geom_name,
                        elem.has_geom_vecxz,
                        elem.geom_vecxz_1,
                        elem.geom_vecxz_2,
                        elem.geom_vecxz_3,
                        element_loads,
                        elem_load_offsets,
                        elem_load_pool,
                        load_scale,
                        sec.E,
                        sec.A,
                        sec.Iy,
                        sec.Iz,
                        sec.beam_shear_modulus(elem_type),
                        sec.J,
                        force_beam_column3d_scratch.main,
                        k_elem12,
                        f_elem12,
                        integrated_shear=elem.type == "timoshenkoBeamColumn3d",
                        geometric=elem.type == "dispBeamColumnNL3d",
                        shear_y=sec.shear_rigidity_y,
                        shear_z=sec.shear_rigidity_z,
                        integration=elem.integration,
                        points=elem.num_int_pts,
                    )
            elif sec.type == "FiberSection3d":
                var sec_index = fiber_section3d_index_by_id[elem_section_ids[e]]
                if sec_index < 0 or sec_index >= len(fiber_section3d_defs):
                    abort("fiber section not found")
                var integration_name = _beam_integration_name_from_tag(elem_integration_tags[e])
                _profile_scope_open(
                    do_profile,
                    events,
                    events_need_comma,
                    frame_assemble_fiber,
                    t0,
                )
                _profile_scope_open(
                    do_profile,
                    events,
                    events_need_comma,
                    PROFILE_FRAME_ASSEMBLE_FIBER_SECTION_RESPONSE,
                    t0,
                )
                if elem_type == ElementTypeTag.ForceBeamColumn3d:
                    force_beam_column3d_fiber_global_tangent_and_internal(
                        e,
                        x1,
                        y1,
                        z1,
                        x2,
                        y2,
                        z2,
                        u_elem12,
                        geom_name,
                        elem.has_geom_vecxz,
                        elem.geom_vecxz_1,
                        elem.geom_vecxz_2,
                        elem.geom_vecxz_3,
                        element_loads,
                        elem_load_offsets,
                        elem_load_pool,
                        load_scale,
                        fiber_section3d_defs[sec_index],
                        fiber_section3d_cells,
                        uniaxial_defs,
                        uniaxial_states,
                        elem_uniaxial_state_ids,
                        elem_uniaxial_offsets[e],
                        elem_uniaxial_counts[e],
                        integration_name,
                        elem_num_int_pts[e],
                        sec.beam_shear_modulus(elem_type),
                        sec.J,
                        force_basic_q,
                        force_basic_offsets[e],
                        force_basic_counts[e],
                        force_beam_column3d_scratch.main,
                        k_elem12,
                        f_elem12,
                        iterations=elem.force_beam_iterations,
                    )
                else:
                    beam_column3d_fiber_global_tangent_and_internal(
                        e,
                        x1,
                        y1,
                        z1,
                        x2,
                        y2,
                        z2,
                        u_elem12,
                        geom_name,
                        elem.has_geom_vecxz,
                        elem.geom_vecxz_1,
                        elem.geom_vecxz_2,
                        elem.geom_vecxz_3,
                        element_loads,
                        elem_load_offsets,
                        elem_load_pool,
                        load_scale,
                        fiber_section3d_defs[sec_index],
                        fiber_section3d_cells,
                        uniaxial_defs,
                        uniaxial_states,
                        elem_uniaxial_state_ids,
                        elem_uniaxial_offsets[e],
                        elem_uniaxial_counts[e],
                        integration_name,
                        elem_num_int_pts[e],
                        sec.beam_shear_modulus(elem_type),
                        sec.J,
                        force_beam_column3d_scratch.main,
                        k_elem12,
                        f_elem12,
                        integrated_shear=elem.type == "timoshenkoBeamColumn3d",
                        geometric=elem.type == "dispBeamColumnNL3d",
                        disp_asym_center=elem.disp_asym_center,
                        mixed_asymmetric=elem.type == "mixedBeamColumnAsym3d",
                    )
                _profile_scope_close(
                    do_profile,
                    events,
                    events_need_comma,
                    PROFILE_FRAME_ASSEMBLE_FIBER_SECTION_RESPONSE,
                    t0,
                )
                _profile_scope_open(
                    do_profile,
                    events,
                    events_need_comma,
                    PROFILE_FRAME_ASSEMBLE_FIBER_MATRIX_SCATTER,
                    t0,
                )
            else:
                abort("3d beam requires ElasticSection3d or FiberSection3d")
        for a in range(12):
            var Aidx = dof_map12[a]
            _scatter_add_row[12](K, Aidx, k_elem12[a], dof_map12)
        if sec.type == "FiberSection3d":
            _profile_scope_close(
                do_profile,
                events,
                events_need_comma,
                PROFILE_FRAME_ASSEMBLE_FIBER_MATRIX_SCATTER,
                t0,
            )
            _profile_scope_open(
                do_profile,
                events,
                events_need_comma,
                PROFILE_FRAME_ASSEMBLE_FIBER_INTERNAL_FORCE,
                t0,
            )
        for a in range(12):
            var Aidx = dof_map12[a]
            F_int[Aidx] += f_elem12[a]
        if sec.type == "FiberSection3d":
            _profile_scope_close(
                do_profile,
                events,
                events_need_comma,
                PROFILE_FRAME_ASSEMBLE_FIBER_INTERNAL_FORCE,
                t0,
            )
            _profile_scope_close(
                do_profile,
                events,
                events_need_comma,
                frame_assemble_fiber,
                t0,
            )
        if runtime_metrics.enabled:
            _profile_metrics_note_element_timing(
                runtime_metrics,
                elem_type,
                Int(perf_counter_ns()) - t_elem_start,
            )


def _assemble_frame3d_element[
    use_cached_tangent: Bool
](
    e: Int,
    elem: ElementInput,
    nodes: List[NodeInput],
    elem_dof_offsets: List[Int],
    elem_dof_pool: List[Int],
    element_loads: List[ElementLoadInput],
    elem_load_offsets: List[Int],
    elem_load_pool: List[Int],
    load_scale: Float64,
    sections_by_id: List[SectionInput],
    u: List[Float64],
    uniaxial_defs: List[UniMaterialDef],
    mut uniaxial_states: List[UniMaterialState],
    elem_uniaxial_offsets: List[Int],
    elem_uniaxial_counts: List[Int],
    elem_uniaxial_state_ids: List[Int],
    force_basic_offsets: List[Int],
    force_basic_counts: List[Int],
    mut force_basic_q: List[Float64],
    mut fiber_section3d_defs: List[FiberSection3dDef],
    fiber_section3d_cells: List[FiberCell],
    fiber_section3d_index_by_id: List[Int],
    mut force_beam_column3d_scratch: Frame3dAssemblyScratch,
    mut dof_map12: List[Int],
    mut K: List[List[Float64]],
    mut F_int: List[Float64],
) raises:
    var elem_type = elem.type_tag
    if (
        elem_type != ElementTypeTag.ElasticBeamColumn3d
        and elem_type != ElementTypeTag.ForceBeamColumn3d
        and elem_type != ElementTypeTag.DispBeamColumn3d
    ):
        return

    ref node1 = nodes[elem.node_index_1]
    ref node2 = nodes[elem.node_index_2]
    ref sec = sections_by_id[elem.section]
    var dof_offset = elem_dof_offsets[e]
    var u_elem12: List[Float64] = []
    u_elem12.resize(12, 0.0)
    for i in range(12):
        dof_map12[i] = elem_dof_pool[dof_offset + i]
        u_elem12[i] = u[dof_map12[i]]
    var k_elem12: List[List[Float64]] = []
    var f_elem12: List[Float64] = []
    if elem.pipe:
        pipe_update(elem.pipe.value(), u_elem12, k_elem12, f_elem12)
        _ = pipe_member_loads(
            elem.pipe.value(),
            element_loads,
            elem_load_offsets,
            elem_load_pool,
            e,
            load_scale,
            f_elem12,
        )
    elif elem_type == ElementTypeTag.ElasticBeamColumn3d and sec.timoshenko:
        elastic_timoshenko_3d(
            sec,
            node2.x - node1.x,
            node2.y - node1.y,
            node2.z - node1.z,
            elem.has_geom_vecxz,
            elem.geom_vecxz_1,
            elem.geom_vecxz_2,
            elem.geom_vecxz_3,
            u_elem12,
            k_elem12,
            f_elem12,
        )
        add_timoshenko_uniform_load(
            element_loads,
            elem_load_offsets,
            elem_load_pool,
            e,
            load_scale,
            node2.x - node1.x,
            node2.y - node1.y,
            node2.z - node1.z,
            f_elem12,
            elem.has_geom_vecxz,
            elem.geom_vecxz_1,
            elem.geom_vecxz_2,
            elem.geom_vecxz_3,
        )
    elif elem_type == ElementTypeTag.ElasticBeamColumn3d:
        if sec.type != "ElasticSection3d":
            abort("elasticBeamColumn3d requires ElasticSection3d")
        force_beam_column3d_global_tangent_and_internal(
            e,
            node1.x,
            node1.y,
            node1.z,
            node2.x,
            node2.y,
            node2.z,
            u_elem12,
            elem.geom_transf,
            elem.has_geom_vecxz,
            elem.geom_vecxz_1,
            elem.geom_vecxz_2,
            elem.geom_vecxz_3,
            element_loads,
            elem_load_offsets,
            elem_load_pool,
            load_scale,
            sec.E,
            sec.A,
            sec.Iy,
            sec.Iz,
            sec.beam_shear_modulus(elem_type),
            sec.J,
            force_beam_column3d_scratch.main,
            k_elem12,
            f_elem12,
            bending_y=sec.bending_y,
            bending_z=sec.bending_z,
            elastic_beam=True,
        )
    else:
        if sec.type == "ElasticSection3d":
            if elem_type == ElementTypeTag.ForceBeamColumn3d:
                force_beam_column3d_global_tangent_and_internal(
                    e,
                    node1.x,
                    node1.y,
                    node1.z,
                    node2.x,
                    node2.y,
                    node2.z,
                    u_elem12,
                    elem.geom_transf,
                    elem.has_geom_vecxz,
                    elem.geom_vecxz_1,
                    elem.geom_vecxz_2,
                    elem.geom_vecxz_3,
                    element_loads,
                    elem_load_offsets,
                    elem_load_pool,
                    load_scale,
                    sec.E,
                    sec.A,
                    sec.Iy,
                    sec.Iz,
                    sec.beam_shear_modulus(elem_type),
                    sec.J,
                    force_beam_column3d_scratch.main,
                    k_elem12,
                    f_elem12,
                    sec.shear_rigidity_y,
                    sec.shear_rigidity_z,
                    elem.integration,
                    elem.num_int_pts,
                    elem.cbdi,
                    sec.elastic_force,
                    sec.mixed_elastic,
                    sec.mixed_geom_nonlinear,
                    section_load_quadrature=True,
                    bending_y=sec.bending_y,
                    bending_z=sec.bending_z,
                )
            else:
                disp_beam_column3d_global_tangent_and_internal(
                    e,
                    node1.x,
                    node1.y,
                    node1.z,
                    node2.x,
                    node2.y,
                    node2.z,
                    u_elem12,
                    elem.geom_transf,
                    elem.has_geom_vecxz,
                    elem.geom_vecxz_1,
                    elem.geom_vecxz_2,
                    elem.geom_vecxz_3,
                    element_loads,
                    elem_load_offsets,
                    elem_load_pool,
                    load_scale,
                    sec.E,
                    sec.A,
                    sec.Iy,
                    sec.Iz,
                    sec.beam_shear_modulus(elem_type),
                    sec.J,
                    force_beam_column3d_scratch.main,
                    k_elem12,
                    f_elem12,
                    integrated_shear=elem.type == "timoshenkoBeamColumn3d",
                    geometric=elem.type == "dispBeamColumnNL3d",
                    shear_y=sec.shear_rigidity_y,
                    shear_z=sec.shear_rigidity_z,
                    integration=elem.integration,
                    points=elem.num_int_pts,
                )
        elif sec.type == "FiberSection3d":
            var sec_index = fiber_section3d_index_by_id[elem.section]
            if sec_index < 0 or sec_index >= len(fiber_section3d_defs):
                abort(elem.type + " fiber section not found")
            if elem_type == ElementTypeTag.ForceBeamColumn3d:
                force_beam_column3d_fiber_global_tangent_and_internal[use_cached_tangent](
                    e,
                    node1.x,
                    node1.y,
                    node1.z,
                    node2.x,
                    node2.y,
                    node2.z,
                    u_elem12,
                    elem.geom_transf,
                    elem.has_geom_vecxz,
                    elem.geom_vecxz_1,
                    elem.geom_vecxz_2,
                    elem.geom_vecxz_3,
                    element_loads,
                    elem_load_offsets,
                    elem_load_pool,
                    load_scale,
                    fiber_section3d_defs[sec_index],
                    fiber_section3d_cells,
                    uniaxial_defs,
                    uniaxial_states,
                    elem_uniaxial_state_ids,
                    elem_uniaxial_offsets[e],
                    elem_uniaxial_counts[e],
                    elem.integration,
                    elem.num_int_pts,
                    sec.beam_shear_modulus(elem_type),
                    sec.J,
                    force_basic_q,
                    force_basic_offsets[e],
                    force_basic_counts[e],
                    force_beam_column3d_scratch.main,
                    k_elem12,
                    f_elem12,
                    iterations=elem.force_beam_iterations,
                )
            else:
                beam_column3d_fiber_global_tangent_and_internal(
                    e,
                    node1.x,
                    node1.y,
                    node1.z,
                    node2.x,
                    node2.y,
                    node2.z,
                    u_elem12,
                    elem.geom_transf,
                    elem.has_geom_vecxz,
                    elem.geom_vecxz_1,
                    elem.geom_vecxz_2,
                    elem.geom_vecxz_3,
                    element_loads,
                    elem_load_offsets,
                    elem_load_pool,
                    load_scale,
                    fiber_section3d_defs[sec_index],
                    fiber_section3d_cells,
                    uniaxial_defs,
                    uniaxial_states,
                    elem_uniaxial_state_ids,
                    elem_uniaxial_offsets[e],
                    elem_uniaxial_counts[e],
                    elem.integration,
                    elem.num_int_pts,
                    sec.beam_shear_modulus(elem_type),
                    sec.J,
                    force_beam_column3d_scratch.main,
                    k_elem12,
                    f_elem12,
                    integrated_shear=elem.type == "timoshenkoBeamColumn3d",
                    geometric=elem.type == "dispBeamColumnNL3d",
                    disp_asym_center=elem.disp_asym_center,
                    mixed_asymmetric=elem.type == "mixedBeamColumnAsym3d",
                )
        else:
            abort(elem.type + " requires ElasticSection3d or FiberSection3d")
    for a in range(12):
        var Aidx = dof_map12[a]
        _scatter_add_row[12](K, Aidx, k_elem12[a], dof_map12)
        F_int[Aidx] += f_elem12[a]


def _fiber_floor(key: String) -> Int:
    var raw = getenv(key)
    if not raw:
        return GPU_FIBER_MAX_SLOTS + 1
    try:
        var floor = atol(StringSpan(raw))
        if floor > 0:
            return floor
    except:
        pass
    return GPU_FIBER_MAX_SLOTS + 1


@fieldwise_init
struct FiberThresholds(ImplicitlyCopyable, Movable):
    var steel: Int
    var concrete01: Int
    var concrete02: Int
    var overlap: Int


struct _FiberLayout(Movable):
    """One device sweep per material definition, in CPU reduction order."""

    var widths: List[Int]
    var steel: Int
    var concrete02: Int
    var sections: List[Int]
    var instances: Int
    var slots: Int

    def __init__(out self, sec: FiberSection3dDef):
        self.widths = sec.steel02_group_padded_counts.copy()
        self.steel = len(self.widths)
        self.concrete02 = len(sec.concrete02_group_padded_counts)
        self.widths.extend(sec.concrete02_group_padded_counts.copy())
        self.widths.extend(sec.concrete01_group_padded_counts.copy())
        self.sections = []
        self.instances = 0
        self.slots = 0

    def matches(self, other: Self) -> Bool:
        return (
            self.steel == other.steel
            and self.concrete02 == other.concrete02
            and self.widths == other.widths
        )

    def family(self, part: Int) -> Int:
        if part < self.steel:
            return 0
        return 2 if part < self.steel + self.concrete02 else 1

    def device_bytes(self) -> Int:
        # Conservative across families: Steel02 has the largest slot history
        # and parameter table. Concrete02 also stores four deformation fields.
        var stride = 0
        for width in self.widths:
            stride += width
        return (
            76 * self.slots
            + 132 * self.instances * len(self.widths)
            + len(self.sections) * (24 * stride + 128 * len(self.widths))
        )

    def eligible(self, mode: String, active: Bool, floors: FiberThresholds) -> Bool:
        if mode == "all":
            return True
        if mode == "steel":
            return self.steel == 1 and len(self.widths) == 1
        var steel_slots = 0
        var c2_slots = 0
        for part in range(self.steel):
            steel_slots += self.instances * self.widths[part]
        for part in range(self.steel, self.steel + self.concrete02):
            c2_slots += self.instances * self.widths[part]
        var c1_slots = self.slots - steel_slots - c2_slots
        # Never select an unprofitable family just because a different one
        # was fast. A section's history cannot be split across backends.
        if (
            (steel_slots > 0 and floors.steel > GPU_FIBER_MAX_SLOTS)
            or (c1_slots > 0 and floors.concrete01 > GPU_FIBER_MAX_SLOTS)
            or (c2_slots > 0 and floors.concrete02 > GPU_FIBER_MAX_SLOTS)
        ):
            return False
        # The mixed-section measurements include overlap with other elements
        # once a large batch has already moved the frame pass to the end.
        if active and floors.overlap <= GPU_FIBER_MAX_SLOTS and steel_slots >= floors.overlap:
            return True
        # Each definition launches its own sweep. Require at least one
        # family to cross its measured floor on average per launch.
        return (
            (steel_slots > 0 and steel_slots // self.steel >= floors.steel)
            or (
                c1_slots > 0
                and c1_slots // (len(self.widths) - self.steel - self.concrete02)
                >= floors.concrete01
            )
            or (c2_slots > 0 and c2_slots // self.concrete02 >= floors.concrete02)
        )

    def append_tables(
        self,
        part: Int,
        sec: FiberSection3dDef,
        mut params: List[Float64],
        mut geometry: List[Float64],
    ):
        if part < self.steel:
            _append_fiber_group(
                sec.steel02_group_mat_defs[part],
                sec.steel02_group_offsets[part],
                self.widths[part],
                sec.steel02_y_rel,
                sec.steel02_z_rel,
                sec.steel02_area,
                params,
                geometry,
            )
        elif part < self.steel + self.concrete02:
            var i = part - self.steel
            _append_fiber_group(
                sec.concrete02_group_mat_defs[i],
                sec.concrete02_group_offsets[i],
                self.widths[part],
                sec.concrete02_y_rel,
                sec.concrete02_z_rel,
                sec.concrete02_area,
                params,
                geometry,
            )
        else:
            var i = part - self.steel - self.concrete02
            _append_fiber_group(
                sec.concrete01_group_mat_defs[i],
                sec.concrete01_group_offsets[i],
                self.widths[part],
                sec.concrete01_y_rel,
                sec.concrete01_z_rel,
                sec.concrete01_area,
                params,
                geometry,
            )


def _append_fiber_group(
    material: UniMaterialDef,
    start: Int,
    width: Int,
    y: List[Float64],
    z: List[Float64],
    areas: List[Float64],
    mut params: List[Float64],
    mut geometry: List[Float64],
):
    var p = material.params()
    params.extend([p.p0, p.p1, p.p2, p.p3, p.p4, p.p5, p.p6, p.p7, p.p8, p.p9, p.p10])
    for i in range(start, start + width):
        geometry.append(y[i])
        geometry.append(z[i])
        geometry.append(areas[i])


def prepare_gpu_fibers(model: AssemblyModel, mut state: AssemblyState) raises:
    state.gpu_fibers.pending = False
    var mode = getenv("STRUT_GPU_FIBERS")
    if mode == "off":
        return
    if mode not in ["", "auto", "all", "steel"]:
        raise Error("STRUT_GPU_FIBERS must be auto, steel, all or off")
    var floors = FiberThresholds(
        _fiber_floor("STRUT_GPU_MIN_STEEL02"),
        _fiber_floor("STRUT_GPU_MIN_CONCRETE01"),
        _fiber_floor("STRUT_GPU_MIN_CONCRETE02"),
        _fiber_floor("STRUT_GPU_MIN_OVERLAP"),
    )
    if mode in ["", "auto"] and getenv("STRUT_VERBOSE") == "1":
        print(
            "GPU fiber minimum slots: Steel02",
            floors.steel,
            "Concrete01",
            floors.concrete01,
            "Concrete02",
            floors.concrete02,
        )
    var layouts = List[_FiberLayout]()
    for g in range(len(state.fiber_section3d_defs)):
        ref sec = state.fiber_section3d_defs[g]
        if (
            sec.runtime_instance_count <= 0
            or sec.fiber_count <= 0
            or sec.steel02_count + sec.concrete01_count + sec.concrete02_count != sec.fiber_count
            or sec.track_fiber_energy
            or sec.track_beam_energy
            or sec.nd_section
            or len(sec.trial_response) != sec.runtime_instance_count
            or True in sec.runtime_c2_has_trial
        ):
            continue
        var layout = _FiberLayout(sec)
        var stride = 0
        for width in layout.widths:
            if width <= 0 or width > GPU_FIBER_MAX_GROUP_STRIDE or width % GPU_FIBER_LANES != 0:
                stride = 0
                break
            stride += width
        if stride == 0:
            continue
        var index = 0
        while index < len(layouts) and not layouts[index].matches(layout):
            index += 1
        if index == len(layouts):
            layouts.append(layout^)
        layouts[index].sections.append(g)
        layouts[index].instances += sec.runtime_instance_count
        layouts[index].slots += stride * sec.runtime_instance_count

    # Reserve complete layouts, largest first. Never split a section's
    # committed state across CPU and GPU or move it after the first trial.
    var budget = gpu_material_budget_bytes()
    var remaining_bytes = budget.or_else(0)
    var remaining_slots = 2_147_483_647 if budget else GPU_FIBER_MAX_SLOTS
    while len(layouts) > 0:
        var largest = 0
        for i in range(1, len(layouts)):
            if layouts[i].slots > layouts[largest].slots:
                largest = i
        var layout = layouts.pop(largest)
        var device_bytes = layout.device_bytes()
        if (
            layout.slots <= remaining_slots
            and (not budget or device_bytes <= remaining_bytes)
            and layout.eligible(mode, Bool(state.gpu_fibers.batches), floors)
            and _prepare_fiber_batch(model, state, layout)
        ):
            remaining_slots -= layout.slots
            remaining_bytes -= device_bytes


def _prepare_fiber_batch(
    model: AssemblyModel, mut state: AssemblyState, layout: _FiberLayout
) raises -> Bool:
    ref defs = state.fiber_section3d_defs
    var plan = FiberBatch()
    var group = List[Int](length=len(defs), fill=-1)
    var groups: List[Int32] = []
    var scratch = ForceBeamColumn3dScratch()
    var offsets = List[Int](length=len(defs), fill=0)
    var seen = List[Bool]()
    for g in layout.sections:
        group[g] = len(plan.groups)
        plan.groups.append(g)
        offsets[g] = len(seen)
        seen.resize(len(seen) + defs[g].runtime_instance_count, False)
    for e in model.frame3d_elem_indices:
        ref elem = model.typed_elements[e]
        if (
            elem.disp_asym_center
            or elem.type != "dispBeamColumn3d"
            or (elem.geom_transf != "PDelta" and elem.geom_transf != "Linear")
        ):
            continue
        var sid = model.elem_section_ids[e]
        if model.typed_sections_by_id[sid].type != "FiberSection3d":
            continue
        var g = model.fiber_section3d_index_by_id[sid]
        if g < 0 or group[g] < 0:
            continue
        ref sec = defs[g]
        var first = (
            model.elem_uniaxial_offsets[e] - sec.runtime_state_offset_base
        ) // sec.fiber_count
        var count = model.elem_num_int_pts[e]
        if (
            first < 0
            or count <= 0
            or first + count > sec.runtime_instance_count
            or model.elem_uniaxial_counts[e] != count * sec.fiber_count
        ):
            return False
        var a = model.elem_node_pool[model.elem_node_offsets[e]]
        var b = model.elem_node_pool[model.elem_node_offsets[e] + 1]
        _ensure_force_beam_column3d_geometry_cache(
            e,
            model.node_x[a],
            model.node_y[a],
            model.node_z[a],
            model.node_x[b],
            model.node_y[b],
            model.node_z[b],
            elem.has_geom_vecxz,
            elem.geom_vecxz_1,
            elem.geom_vecxz_2,
            elem.geom_vecxz_3,
            scratch,
        )
        beam_integration_cache_ensure(
            scratch.integration_cache,
            _beam_integration_name_from_tag(model.elem_integration_tags[e]),
            count,
        )
        plan.beams.append(
            Beam(
                model.elem_dof_offsets[e],
                scratch.rotation_cache[e],
                scratch.cached_inv_length[e],
                g,
                first,
                len(groups),
                count,
            )
        )
        for i in range(count):
            var slot = offsets[g] + first + i
            if seen[slot]:
                return False
            seen[slot] = True
            groups.append(Int32(group[g]))
            plan.xi.append(scratch.integration_cache.xis[i])
    # No duplicate slots were accepted, so equal cardinality proves complete coverage.
    if len(groups) != layout.instances:
        return False
    plan.inputs.resize(3 * len(groups), 0.0)
    for part in range(len(layout.widths)):
        var params = List[Float64]()
        var geometry = List[Float64]()
        for g in plan.groups:
            layout.append_tables(part, defs[g], params, geometry)
        plan.devices.append(
            FiberDevice(
                len(groups), layout.widths[part], groups, params, geometry, layout.family(part)
            )
        )
    if getenv("STRUT_VERBOSE") == "1":
        print(
            "GPU Fiber instances",
            len(groups),
            "beams",
            len(plan.beams),
            "sections",
            len(plan.groups),
            "slots",
            layout.slots,
            "Steel02 groups",
            layout.steel,
            "Concrete02 groups",
            layout.concrete02,
            "Concrete01 groups",
            len(layout.widths) - layout.steel - layout.concrete02,
        )
    for g in plan.groups:
        defs[g].gpu_fibers = True
    state.gpu_fibers.batches.append(plan^)
    return True
