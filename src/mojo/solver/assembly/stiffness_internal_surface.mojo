from solver.assembly.context import (
    AssemblyModel,
    AssemblyState,
)
from elements.shell_asd_t3 import ASDShellT3State
from elements.shell_mitc9 import SHELL9_DOFS, shell9_response
from std.collections import Array, List
from elements.lysmer_triangle import LysmerTriangleVector
from elements.quad4 import QuadMatrix, QuadVector
from elements.quad_up import QuadUPVector
from elements.ssp_brick_up import BrickUPVector
from elements.shell4 import (
    SHELL4_DEVICE_TERMS,
    SHELL4_DOFS,
    SHELL4_MATRIX_SIZE,
    SHELL4_SCRATCH_SIZE,
    compact_shell_matrix,
    shell4_dot_row,
    shell4_layered_from_device_sums,
    shell4_layered_stiffness_and_residual,
)
from elements.shell_asd_transform import ASDCorotational, asd_corotational_response
from elements.shell_nldkgq import ShellNLDKGQState
from elements.tri31 import tri31_elastic_stiffness
from materials import UniMaterialDef, UniMaterialState
from materials.concrete_s import ConcreteSState
from sections.shell_layered import ShellConcreteStates, ShellNDLayerState
from sections import LayeredShellSectionDef
from sections.shell_rebar_bank import ShellRebarStates
from solver.parallel import unsafe_untrack
from solver.assembly.parallel_elements import PipelineTimes
from solver.assembly.shell_cache import ShellAssemblyCache, ShellAssemblyEntry
from solver.assembly.surface_cache import SurfaceAssemblyCache
from solver.assembly.stiffness_internal_shared import (
    _dot_row_simd,
    _scatter_add_and_dot_row_simd,
    _elem_dof,
)
from solver.profile import (
    AnalysisProfile,
    _profile_metrics_note_element_batch,
    _profile_metrics_note_element_timing,
)
from solver.run_case.input_types import ElementInput, MaterialInput, NodeInput
from solver.sparse_pattern import ElementMatrixSink, NullMatrixSink
from tag_types import ElementTypeTag
from std.time import perf_counter_ns


@fieldwise_init
struct _ShellComputeData(ImplicitlyCopyable):
    var section_defs: Pointer[LayeredShellSectionDef, ImmUntrackedOrigin]
    var definitions: Pointer[UniMaterialDef, ImmUntrackedOrigin]
    var states: ShellRebarStates
    var concrete_states: Pointer[ConcreteSState, MutUntrackedOrigin]
    var dt: Float64
    var j2_states: Pointer[ShellNDLayerState, MutUntrackedOrigin]
    var geometry: Pointer[Float64, ImmUntrackedOrigin]
    var elastic: Pointer[Float64, ImmUntrackedOrigin]
    var nonlinear: Pointer[ShellNLDKGQState, MutUntrackedOrigin]
    var corotational: Pointer[ASDCorotational, MutUntrackedOrigin]
    var asd_triangles: Pointer[ASDShellT3State, MutUntrackedOrigin]

    @always_inline
    def evaluate_special[
        tangent: Bool,
        initial: Bool = False,
    ](
        self,
        entry: ShellAssemblyEntry,
        u: Pointer[Float64, _],
        matrix: MutPointer[Float64, _],
        force: MutPointer[Float64, _],
        scratch: MutPointer[Float64, _],
    ) -> Bool:
        if entry.asd_triangle_index >= 0:
            ref state = self.asd_triangles[unsafe_offset=entry.asd_triangle_index]
            if entry.section < 0:
                state.evaluate_for_assembly[tangent](
                    state.elastic.copy(),
                    self.definitions,
                    self.states,
                    self.concrete_states,
                    self.j2_states,
                    u,
                    matrix,
                    force,
                    dt=self.dt,
                )
            else:
                state.evaluate_for_assembly[tangent](
                    self.section_defs[unsafe_offset=entry.section],
                    self.definitions,
                    self.states.unsafe_offset(entry.state_offset),
                    self.concrete_states.unsafe_offset(entry.concrete_offset),
                    self.j2_states.unsafe_offset(entry.j2_offset),
                    u,
                    matrix,
                    force,
                    dt=self.dt,
                )
            return True
        if entry.nonlinear_index >= 0:
            ref state = self.nonlinear[unsafe_offset=entry.nonlinear_index]
            if entry.section < 0:
                state.evaluate[tangent, initial](
                    state.elastic_section.copy(),
                    self.definitions,
                    self.states,
                    self.concrete_states,
                    self.j2_states,
                    u,
                    matrix,
                    force,
                    scratch,
                    self.dt,
                )
            else:
                state.evaluate[tangent, initial](
                    self.section_defs[unsafe_offset=entry.section],
                    self.definitions,
                    self.states.unsafe_offset(entry.state_offset),
                    self.concrete_states.unsafe_offset(entry.concrete_offset),
                    self.j2_states.unsafe_offset(entry.j2_offset),
                    u,
                    matrix,
                    force,
                    scratch,
                    self.dt,
                )
            comptime if tangent:
                if entry.dof_count != SHELL4_DOFS:
                    compact_shell_matrix(matrix, entry.dof_count)
            return True
        if entry.corotational_index >= 0:
            var local = Array[Float64, SHELL4_DOFS](fill=0.0)
            var local_u = Pointer(to=local[0])
            ref transform = self.corotational[unsafe_offset=entry.corotational_index]
            var frame = transform.local_displacement(u, local_u)
            asd_corotational_response[tangent](
                frame, local_u, self.elastic.unsafe_offset(entry.offset), matrix, force
            )
            comptime if tangent and not initial:
                for i in range(len(transform.rayleigh_trial_tangent)):
                    transform.rayleigh_trial_tangent[i] = matrix[unsafe_offset=i]
            return True
        return False

    @always_inline
    def evaluate[
        tangent: Bool,
        standard: Bool = False,
    ](
        self,
        entry: ShellAssemblyEntry,
        u: Pointer[Float64, _],
        matrix: MutPointer[Float64, _],
        force: MutPointer[Float64, _],
        scratch: MutPointer[Float64, _],
        concrete_banks: ShellConcreteStates,
        plastic_flag: Optional[Pointer[UInt8, MutUntrackedOrigin]] = None,
        cached_tangents: Optional[Pointer[UInt64, MutUntrackedOrigin]] = None,
        cached_valid: Optional[Pointer[UInt8, MutUntrackedOrigin]] = None,
    ):
        comptime if not standard:
            if self.evaluate_special[tangent](entry, u, matrix, force, scratch):
                return
        if entry.section < 0:
            var stiffness = self.elastic.unsafe_offset(entry.offset)

            comptime if not standard:
                if entry.dof_count != SHELL4_DOFS:
                    for row in range(entry.dof_count):
                        var value = 0.0
                        for col in range(entry.dof_count):
                            value += (
                                stiffness[unsafe_offset=row * entry.dof_count + col]
                                * u[unsafe_offset=col]
                            )
                        force[unsafe_offset=row] = value
                    return
            for row in range(SHELL4_DOFS):
                force[unsafe_offset=row] = shell4_dot_row(
                    stiffness.unsafe_offset(row * SHELL4_DOFS), u
                )
        else:
            comptime if not standard:
                if entry.dof_count == SHELL9_DOFS:
                    shell9_response[tangent](
                        self.section_defs[unsafe_offset=entry.section],
                        self.definitions,
                        self.states.unsafe_offset(entry.state_offset),
                        self.concrete_states.unsafe_offset(entry.concrete_offset),
                        self.j2_states.unsafe_offset(entry.j2_offset),
                        self.geometry.unsafe_offset(entry.offset),
                        u,
                        matrix,
                        force,
                        dt=self.dt,
                    )
                    return
            var bank = Optional[ShellConcreteStates]()
            if entry.concrete_gauss_offset >= 0:
                bank = concrete_banks.unsafe_offset(
                    entry.concrete_gauss_offset, entry.concrete_offset
                )
            shell4_layered_stiffness_and_residual[tangent](
                self.section_defs[unsafe_offset=entry.section],
                self.definitions,
                self.states.unsafe_offset(entry.state_offset),
                self.concrete_states.unsafe_offset(0 if bank else entry.concrete_offset),
                self.j2_states.unsafe_offset(entry.j2_offset),
                self.geometry.unsafe_offset(entry.offset),
                u,
                matrix,
                force,
                scratch,
                dt=self.dt,
                bank=bank,
                plastic_flag=plastic_flag,
                cached_tangents=cached_tangents,
                cached_valid=cached_valid,
            )

            comptime if tangent and not standard:
                if entry.dof_count != SHELL4_DOFS:
                    compact_shell_matrix(matrix, entry.dof_count)


def record_shell_resisting_force(
    index: Int,
    elem: ElementInput,
    mut cache: ShellAssemblyCache,
    section_defs: List[LayeredShellSectionDef],
    definitions: List[UniMaterialDef],
    mut states: List[UniMaterialState],
    u: List[Float64],
) -> List[Float64]:
    var entry = cache.entries[cache.entry_by_element[index]]
    var data = _ShellComputeData(
        unsafe_untrack(section_defs.unsafe_ptr()),
        unsafe_untrack(definitions.unsafe_ptr()),
        cache.rebars.states(states),
        unsafe_untrack(cache.concrete_states.unsafe_ptr()),
        cache.material_dt,
        unsafe_untrack(cache.j2_states.unsafe_ptr()),
        unsafe_untrack(cache.layered_geometry.unsafe_ptr()),
        unsafe_untrack(cache.elastic_matrices.unsafe_ptr()),
        unsafe_untrack(cache.nonlinear.unsafe_ptr()),
        unsafe_untrack(cache.corotational.unsafe_ptr()),
        unsafe_untrack(cache.asd_triangles.unsafe_ptr()),
    )
    var local = Array[Float64, SHELL9_DOFS](fill=0.0)
    var scratch = Array[Float64, SHELL4_SCRATCH_SIZE](fill=0.0)
    var force = Array[Float64, SHELL9_DOFS](fill=0.0)
    for i in range(entry.dof_count):
        local[i] = u[_elem_dof(elem, i)]
    data.evaluate[False](
        entry,
        Pointer(to=local[0]),
        cache.work.matrices.unsafe_ptr(),
        Pointer(to=force[0]),
        Pointer(to=scratch[0]),
        cache.concrete_banks(),
    )
    var values = List[Float64](capacity=entry.dof_count)
    for i in range(entry.dof_count):
        values.append(force[i])
    return values^


@always_inline
def _scatter_shell_dense(
    mut K: List[List[Float64]],
    dofs: Pointer[Int, _],
    matrix: Pointer[Float64, _],
    dof_count: Int,
):
    for row in range(dof_count):
        var destination = K[dofs[unsafe_offset=row]].unsafe_ptr()
        var source = matrix.unsafe_offset(row * dof_count)
        for col in range(dof_count):
            destination[unsafe_offset=dofs[unsafe_offset=col]] += source[unsafe_offset=col]


@fieldwise_init
struct _ShellElementMaps(ImplicitlyCopyable):
    var indices: Pointer[Int, ImmUntrackedOrigin]
    var entry_by_element: Pointer[Int, ImmUntrackedOrigin]
    var entries: Pointer[ShellAssemblyEntry, ImmUntrackedOrigin]
    var dof_offsets: Pointer[Int, ImmUntrackedOrigin]
    var dof_pool: Pointer[Int, ImmUntrackedOrigin]

    @always_inline
    def entry(self, e: Int) -> ShellAssemblyEntry:
        return self.entries[unsafe_offset=self.entry_by_element[unsafe_offset=e]]

    @always_inline
    def dofs(self, e: Int) -> Pointer[Int, ImmUntrackedOrigin]:
        return self.dof_pool.unsafe_offset(self.dof_offsets[unsafe_offset=e])


@fieldwise_init
struct _ShellComputeContext(ImplicitlyCopyable):
    var maps: _ShellElementMaps
    var data: _ShellComputeData
    var displacements: Pointer[Float64, ImmUntrackedOrigin]
    var concrete_banks: ShellConcreteStates
    var worker_plastic: Pointer[UInt8, MutUntrackedOrigin]
    var use_cached_matrices: Bool
    var cached_tangents: Pointer[UInt64, MutUntrackedOrigin]
    var cached_matrices: Pointer[Float64, MutUntrackedOrigin]
    var cached_valid: Pointer[UInt8, MutUntrackedOrigin]


@always_inline
def _compute_shell[
    tangent: Bool,
    standard: Bool,
](
    ctx: _ShellComputeContext,
    idx: Int,
    worker: Int,
    matrix: Pointer[Float64, MutUntrackedOrigin],
    force: Pointer[Float64, MutUntrackedOrigin],
    scratch: Pointer[Float64, MutUntrackedOrigin],
):
    var e = ctx.maps.indices[unsafe_offset=idx]
    var dofs = ctx.maps.dofs(e)
    var slot = ctx.maps.entry_by_element[unsafe_offset=e]
    var entry = ctx.maps.entries[unsafe_offset=slot]
    var dof_count = SHELL4_DOFS

    comptime if not standard:
        dof_count = entry.dof_count
        for a in range(dof_count, SHELL4_DOFS):
            scratch[unsafe_offset=a] = 0.0
    for a in range(dof_count):
        scratch[unsafe_offset=a] = ctx.displacements[unsafe_offset=dofs[unsafe_offset=a]]
    comptime if tangent and standard:
        if ctx.use_cached_matrices and entry.section >= 0:
            ctx.data.evaluate[tangent, standard](
                entry,
                scratch,
                ctx.cached_matrices.unsafe_offset(slot * SHELL4_MATRIX_SIZE),
                force,
                scratch.unsafe_offset(SHELL4_DOFS),
                ctx.concrete_banks,
                ctx.worker_plastic.unsafe_offset((worker & 63) * 64),
                ctx.cached_tangents.unsafe_offset(slot * 256),
                ctx.cached_valid.unsafe_offset(slot),
            )
            return
    ctx.data.evaluate[tangent, standard](
        entry,
        scratch,
        matrix,
        force,
        scratch.unsafe_offset(max(dof_count, SHELL4_DOFS)),
        ctx.concrete_banks,
        ctx.worker_plastic.unsafe_offset((worker & 63) * 64),
    )


@fieldwise_init
struct _ShellDeviceComputeContext(ImplicitlyCopyable):
    var host: _ShellComputeContext
    # Four Gauss points of `SHELL4_DEVICE_TERMS` sums per cache entry.
    var sums: Pointer[Float64, MutUntrackedOrigin]


@always_inline
def _compute_shell_device[
    tangent: Bool
](
    ctx: _ShellDeviceComputeContext,
    idx: Int,
    _worker: Int,
    matrix: Pointer[Float64, MutUntrackedOrigin],
    force: Pointer[Float64, MutUntrackedOrigin],
    scratch: Pointer[Float64, MutUntrackedOrigin],
):
    """`_compute_shell[tangent, True]` with the layer sums of the device."""
    ref maps = ctx.host.maps
    var e = maps.indices[unsafe_offset=idx]
    var dofs = maps.dofs(e)
    var slot = maps.entry_by_element[unsafe_offset=e]
    var entry = maps.entries[unsafe_offset=slot]
    for a in range(SHELL4_DOFS):
        scratch[unsafe_offset=a] = ctx.host.displacements[unsafe_offset=dofs[unsafe_offset=a]]
    var section_scratch = scratch.unsafe_offset(SHELL4_DOFS)
    if entry.section < 0:
        # A cached elastic matrix has no layers on the device.
        ctx.host.data.evaluate[tangent, True](
            entry, scratch, matrix, force, section_scratch, ctx.host.concrete_banks
        )
        return
    shell4_layered_from_device_sums[tangent](
        ctx.host.data.section_defs[unsafe_offset=entry.section],
        ctx.host.data.geometry.unsafe_offset(entry.offset),
        ctx.sums.unsafe_offset(4 * SHELL4_DEVICE_TERMS * slot),
        scratch,
        matrix,
        force,
        section_scratch,
    )


@fieldwise_init
struct _ShellScatterContext[S: ElementMatrixSink](ImplicitlyCopyable):
    var maps: _ShellElementMaps
    var tangent: Bool
    var matrix_results: Pointer[List[Float64], ImmUntrackedOrigin]
    var elastic_results: Pointer[List[Float64], ImmUntrackedOrigin]
    var use_cached_matrices: Bool
    var cached_results: Pointer[List[Float64], ImmUntrackedOrigin]
    var forces: Pointer[Float64, ImmUntrackedOrigin]
    var force_out: Pointer[Float64, MutUntrackedOrigin]
    var dense_sink: Pointer[List[List[Float64]], MutUntrackedOrigin]
    var matrix_sink: Pointer[Self.S, MutUntrackedOrigin]
    var free_offsets: Pointer[Int, ImmUntrackedOrigin]
    var free_pool: Pointer[List[Int], ImmUntrackedOrigin]


@always_inline
def _scatter_shell[
    S: ElementMatrixSink,
    dense: Bool,
    standard: Bool,
](ctx: _ShellScatterContext[S], idx: Int, matrix_offset: Int, force_offset: Int,):
    var e = ctx.maps.indices[unsafe_offset=idx]
    var dofs = ctx.maps.dofs(e)
    var result = ctx.forces.unsafe_offset(force_offset)
    var slot = ctx.maps.entry_by_element[unsafe_offset=e]
    var entry = ctx.maps.entries[unsafe_offset=slot]
    var dof_count = SHELL4_DOFS

    comptime if not standard:
        dof_count = entry.dof_count
    if ctx.tangent:
        var matrix = ctx.matrix_results
        var offset = matrix_offset
        var use_cached = entry.section < 0

        comptime if not standard:
            use_cached = entry.uses_cached_matrix()
        if use_cached:
            matrix = ctx.elastic_results
            offset = entry.offset
        elif standard and ctx.use_cached_matrices and entry.section >= 0:
            matrix = ctx.cached_results
            offset = slot * SHELL4_MATRIX_SIZE

        comptime if dense:
            _scatter_shell_dense(
                ctx.dense_sink[], dofs, matrix[].unsafe_ptr().unsafe_offset(offset), dof_count
            )
        else:
            ctx.matrix_sink[].add_element_matrix_flat(
                e,
                ctx.free_pool[],
                ctx.free_offsets[unsafe_offset=e],
                dof_count,
                matrix[],
                offset,
            )
    for a in range(dof_count):
        ctx.force_out[unsafe_offset=dofs[unsafe_offset=a]] += result[unsafe_offset=a]


def _begin_shell_scatter[S: ElementMatrixSink, dense: Bool](ctx: _ShellScatterContext[S]):
    comptime if dense:
        pass
    else:
        if ctx.tangent:
            ctx.matrix_sink[].begin_scatter_batch()


def _flush_shell_scatter[S: ElementMatrixSink, dense: Bool](ctx: _ShellScatterContext[S]):
    comptime if dense:
        pass
    else:
        if ctx.tangent:
            ctx.matrix_sink[].flush_scatter_batch()


def _assemble_shell_soa[
    S: ElementMatrixSink, dense: Bool
](
    assembly_model: AssemblyModel,
    mut assembly_state: AssemblyState,
    mut profile: AnalysisProfile,
    shell_indices: List[Int],
    elem_free_offsets: List[Int],
    elem_free_pool: List[Int],
    u: List[Float64],
    mut backend: S,
    mut K: List[List[Float64]],
    mut F_int: List[Float64],
):
    ref elem_dof_offsets = assembly_model.elem_dof_offsets
    ref elem_dof_pool = assembly_model.elem_dof_pool
    ref cache = assembly_state.shell_cache.shell
    ref section_defs = assembly_model.layered_shell_section_defs
    ref definitions = assembly_model.uniaxial_defs
    ref states = assembly_state.uniaxial_states
    ref runtime_metrics = profile.metrics
    var length = len(shell_indices)
    if length == 0:
        return
    var data = _ShellComputeData(
        unsafe_untrack(section_defs.unsafe_ptr()),
        unsafe_untrack(definitions.unsafe_ptr()),
        cache.rebars.states(states),
        unsafe_untrack(cache.concrete_states.unsafe_ptr()),
        cache.material_dt,
        unsafe_untrack(cache.j2_states.unsafe_ptr()),
        unsafe_untrack(cache.layered_geometry.unsafe_ptr()),
        unsafe_untrack(cache.elastic_matrices.unsafe_ptr()),
        unsafe_untrack(cache.nonlinear.unsafe_ptr()),
        unsafe_untrack(cache.corotational.unsafe_ptr()),
        unsafe_untrack(cache.asd_triangles.unsafe_ptr()),
    )
    var maps = _ShellElementMaps(
        unsafe_untrack(shell_indices.unsafe_ptr()),
        unsafe_untrack(cache.entry_by_element.unsafe_ptr()),
        unsafe_untrack(cache.entries.unsafe_ptr()),
        unsafe_untrack(elem_dof_offsets.unsafe_ptr()),
        unsafe_untrack(elem_dof_pool.unsafe_ptr()),
    )
    var tangent = dense or backend.accepts_element_matrices()
    var use_cached_matrices = (
        tangent
        and not cache.has_alternative_shells
        and not cache.gpu_shells.active()
        and len(cache.entries) >= 64
    )
    if use_cached_matrices:
        cache.ensure_cached_shell_matrices()
    var worker_plastic = List[UInt8](length=64 * 64, fill=0)
    var compute = _ShellComputeContext(
        maps,
        data,
        unsafe_untrack(u.unsafe_ptr()),
        cache.concrete_banks(),
        unsafe_untrack(worker_plastic.unsafe_ptr()),
        use_cached_matrices,
        unsafe_untrack(cache.cached_shell_tangents.unsafe_ptr()),
        unsafe_untrack(cache.cached_shell_matrices.unsafe_ptr()),
        unsafe_untrack(cache.cached_shell_valid.unsafe_ptr()),
    )
    # The result buffers keep their size from model build, so these stay valid.
    var scatter = _ShellScatterContext[S](
        maps,
        tangent,
        unsafe_untrack(Pointer(to=cache.work.matrices)),
        unsafe_untrack(Pointer(to=cache.elastic_matrices)),
        use_cached_matrices,
        unsafe_untrack(Pointer(to=cache.cached_shell_matrices)),
        unsafe_untrack(cache.work.forces.unsafe_ptr()),
        unsafe_untrack(F_int.unsafe_ptr()),
        unsafe_untrack(Pointer(to=K)),
        unsafe_untrack(Pointer(to=backend)),
        unsafe_untrack(elem_free_offsets.unsafe_ptr()),
        unsafe_untrack(Pointer(to=elem_free_pool)),
    )
    var timed = runtime_metrics.enabled
    var sweep_start = 0
    if timed:
        sweep_start = Int(perf_counter_ns())
    var times: PipelineTimes
    # Inside the timed sweep, so waiting for the device counts as shell compute.
    cache.gpu_shells.finish()
    if cache.gpu_shells.active():
        var device = _ShellDeviceComputeContext(compute, cache.gpu_shells.output())
        if tangent:
            times = cache.work.compute_and_scatter_batched[
                _ShellDeviceComputeContext,
                _compute_shell_device[True],
                _ShellScatterContext[S],
                _scatter_shell[S, dense, True],
                _begin_shell_scatter[S, dense],
                _flush_shell_scatter[S, dense],
            ](device, scatter, length, timed)
        else:
            times = cache.work.compute_and_scatter_batched[
                _ShellDeviceComputeContext,
                _compute_shell_device[False],
                _ShellScatterContext[S],
                _scatter_shell[S, dense, True],
                _begin_shell_scatter[S, dense],
                _flush_shell_scatter[S, dense],
            ](device, scatter, length, timed)
    elif cache.has_alternative_shells:
        if tangent:
            times = cache.work.compute_and_scatter_batched[
                _ShellComputeContext,
                _compute_shell[True, False],
                _ShellScatterContext[S],
                _scatter_shell[S, dense, False],
                _begin_shell_scatter[S, dense],
                _flush_shell_scatter[S, dense],
            ](compute, scatter, length, timed)
        else:
            times = cache.work.compute_and_scatter_batched[
                _ShellComputeContext,
                _compute_shell[False, False],
                _ShellScatterContext[S],
                _scatter_shell[S, dense, False],
                _begin_shell_scatter[S, dense],
                _flush_shell_scatter[S, dense],
            ](compute, scatter, length, timed)
    elif tangent:
        times = cache.work.compute_and_scatter_batched[
            _ShellComputeContext,
            _compute_shell[True, True],
            _ShellScatterContext[S],
            _scatter_shell[S, dense, True],
            _begin_shell_scatter[S, dense],
            _flush_shell_scatter[S, dense],
        ](compute, scatter, length, timed)
    else:
        times = cache.work.compute_and_scatter_batched[
            _ShellComputeContext,
            _compute_shell[False, True],
            _ShellScatterContext[S],
            _scatter_shell[S, dense, True],
            _begin_shell_scatter[S, dense],
            _flush_shell_scatter[S, dense],
        ](compute, scatter, length, timed)
    var any_plastic = False
    for lane in range(64):
        if worker_plastic[lane * 64] != 0:
            any_plastic = True
    cache.concrete_s_yielded_in_sweep = (
        any_plastic or cache.gpu_shells.active() or cache.has_alternative_shells
    )
    if timed:
        # Compute is the rest of the sweep: computing, and waiting for workers.
        # A pipelined sweep overlaps most of its scatter with that compute.
        var elapsed = Int(perf_counter_ns()) - sweep_start
        runtime_metrics.shell_compute_ns += elapsed - times.scatter_ns
        runtime_metrics.shell_scatter_ns += times.scatter_ns
        runtime_metrics.shell_scatter_overlapped_ns += times.overlapped_ns
        _profile_metrics_note_element_batch(runtime_metrics, ElementTypeTag.Shell, length, elapsed)


def _triangle_stiffness(
    elem: ElementInput,
    mat: MaterialInput,
    thickness: Float64,
    x: List[Float64],
    y: List[Float64],
) -> List[List[Float64]]:
    return tri31_elastic_stiffness(
        mat.E, mat.nu, thickness, elem.formulation == "PlaneStrain", x, y
    )


@fieldwise_init
struct _SurfaceComputeContext(ImplicitlyCopyable):
    var elements: Pointer[ElementInput, ImmUntrackedOrigin]
    var indices: Pointer[Int, ImmUntrackedOrigin]
    var node_x: Pointer[List[Float64], ImmUntrackedOrigin]
    var node_y: Pointer[List[Float64], ImmUntrackedOrigin]
    var dof_offsets: Pointer[Int, ImmUntrackedOrigin]
    var dof_pool: Pointer[List[Int], ImmUntrackedOrigin]
    var node_offsets: Pointer[Int, ImmUntrackedOrigin]
    var node_pool: Pointer[Int, ImmUntrackedOrigin]
    var material_ids: Pointer[Int, ImmUntrackedOrigin]
    var cache: Pointer[SurfaceAssemblyCache, MutUntrackedOrigin]
    var thickness: Pointer[Float64, ImmUntrackedOrigin]
    var materials: Pointer[MaterialInput, ImmUntrackedOrigin]
    var displacements: Pointer[List[Float64], ImmUntrackedOrigin]
    var tangent: Bool
    var initial: Bool


def _compute_surface_element(
    ctx: _SurfaceComputeContext,
    idx: Int,
    _worker: Int,
    matrix: Pointer[Float64, MutUntrackedOrigin],
    force: Pointer[Float64, MutUntrackedOrigin],
    _scratch: Pointer[Float64, MutUntrackedOrigin],
):
    var e = ctx.indices[unsafe_offset=idx]
    ref elem = ctx.elements[unsafe_offset=e]
    ref cache = ctx.cache[]
    var dof_offset = ctx.dof_offsets[unsafe_offset=e]
    ref u = ctx.displacements[]
    ref dofs = ctx.dof_pool[]
    var tangent = ctx.tangent
    var flat: List[Float64] = []
    if elem.type_tag == ElementTypeTag.QuadBeamEmbedContact:
        var result = cache.quad_beam_contacts[cache.quad_beam_contact_index[e]].evaluate(
            u, tangent, flat
        )
        for i in range(14):
            force[unsafe_offset=i] = result[i]
            if tangent:
                for j in range(14):
                    matrix[unsafe_offset=14 * i + j] = flat[14 * i + j]
        return
    if (
        elem.acoustic_matrices
        or elem.type_tag == ElementTypeTag.PileToe3D
        or elem.type_tag == ElementTypeTag.ASDEmbeddedNode
    ):
        ref stiffness = cache.penalty_matrices[cache.penalty_matrix_index[e]]
        var size = elem.dof_count
        for i in range(size):
            var total = 0.0
            for j in range(size):
                var k = stiffness[i * size + j]
                total += k * u[dofs[dof_offset + j]]
                if tangent:
                    matrix[unsafe_offset=i * size + j] = k
            force[unsafe_offset=i] = total
        return
    if elem.type_tag == ElementTypeTag.Tri31:
        var node_offset = ctx.node_offsets[unsafe_offset=e]
        ref mat = ctx.materials[unsafe_offset=ctx.material_ids[unsafe_offset=e]]
        var x: List[Float64] = []
        var y: List[Float64] = []
        for i in range(elem.node_count):
            var n = ctx.node_pool[unsafe_offset=node_offset + i]
            x.append(ctx.node_x[][n])
            y.append(ctx.node_y[][n])
        var local_matrix = _triangle_stiffness(elem, mat, ctx.thickness[unsafe_offset=e], x, y)
        var local_dofs: List[Int] = []
        for a in range(elem.dof_count):
            local_dofs.append(dofs[dof_offset + a])
        for a in range(elem.dof_count):
            force[unsafe_offset=a] = _dot_row_simd(local_matrix[a], local_dofs, u, elem.dof_count)
            if tangent:
                for b in range(elem.dof_count):
                    matrix[unsafe_offset=a * elem.dof_count + b] = local_matrix[a][b]
        return
    if (
        elem.type_tag == ElementTypeTag.ZeroLengthContactNTS2D
        or elem.type_tag == ElementTypeTag.ZeroLengthInterface2D
    ):
        var local_force = cache.evaluate_segment_contact(e, u, tangent, flat)
        for j in range(elem.dof_count):
            force[unsafe_offset=j] = local_force[j]
    elif (
        elem.type_tag == ElementTypeTag.ZeroLengthContact2D
        or elem.type_tag == ElementTypeTag.ZeroLengthContact3D
        or elem.type_tag == ElementTypeTag.ZeroLengthContactASDimplex
    ):
        var local_force = cache.evaluate_zero_length_contact(e, u, tangent, flat, ctx.initial)
        for a in range(elem.dof_count):
            force[unsafe_offset=a] = local_force[a]
    elif elem.type_tag == ElementTypeTag.BeamContact3D:
        var local_force = cache.beam_contacts_3d[cache.beam_contact_3d_index[e]].evaluate(
            u, cache.contact_friction, tangent, flat
        )
        for a in range(elem.dof_count):
            force[unsafe_offset=a] = local_force[a]
    elif elem.type_tag == ElementTypeTag.SimpleContact3D:
        var local_force = cache.simple_contacts_3d[cache.simple_contact_index[e]].evaluate(
            u, cache.contact_friction, tangent, flat
        )
        for a in range(elem.dof_count):
            force[unsafe_offset=a] = local_force[a]
    elif elem.type_tag in [ElementTypeTag.SimpleContact2D, ElementTypeTag.BeamContact2D]:
        var local_force = cache.evaluate_contact(e, u, tangent, flat)
        for a in range(elem.dof_count):
            force[unsafe_offset=a] = local_force[a]
    elif elem.type_tag == ElementTypeTag.PML:
        ref entry = cache.pml_elements[cache.pml_index[e]]
        var local_force = entry.force(u, dofs, dof_offset, history=True)
        for a in range(entry.dofs):
            force[unsafe_offset=a] = local_force[a]
        if tangent:
            flat = entry.tangent.copy()
    elif elem.type_tag == ElementTypeTag.ASDAbsorbingBoundary:
        var local_force = cache.evaluate_asd_boundary(e, dof_offset, dofs, u, tangent, flat)
        for a in range(elem.dof_count):
            force[unsafe_offset=a] = local_force[a]
    elif elem.type_tag == ElementTypeTag.LysmerTriangle:
        var local_force = LysmerTriangleVector(fill=0.0)
        cache.evaluate_lysmer_triangle(e, dof_offset, dofs, u, tangent, local_force, flat)
        for a in range(9):
            force[unsafe_offset=a] = local_force[a]
    elif elem.type_tag == ElementTypeTag.SSPBrickUP:
        var local_force = BrickUPVector(fill=0.0)
        cache.evaluate_brick_up(e, dof_offset, dofs, u, tangent, local_force, flat)
        for a in range(elem.dof_count):
            force[unsafe_offset=a] = local_force[a]
    elif elem.type_tag == ElementTypeTag.QuadUP:
        var local_force = QuadUPVector(fill=0.0)
        cache.evaluate_up(e, dof_offset, dofs, u, tangent, local_force, flat)
        for a in range(elem.dof_count):
            force[unsafe_offset=a] = local_force[a]
    else:
        var local_u = QuadVector(fill=0.0)
        for a in range(8):
            local_u[a] = u[dofs[dof_offset + a]]
        var local_force = QuadVector(fill=0.0)
        var local_matrix = QuadMatrix(fill=0.0)
        cache.quads[cache.quad_index[e]].evaluate(
            cache.pimy_definitions,
            cache.pdmy_definitions,
            local_u,
            tangent,
            local_force,
            local_matrix,
        )
        for a in range(8):
            force[unsafe_offset=a] = local_force[a]
        if tangent:
            for i in range(64):
                matrix[unsafe_offset=i] = local_matrix[i]
        return
    if tangent:
        var local = flat.unsafe_ptr()
        for i in range(len(flat)):
            matrix[unsafe_offset=i] = local[unsafe_offset=i]


@fieldwise_init
struct _QuadScatterContext[S: ElementMatrixSink](ImplicitlyCopyable):
    var indices: Pointer[List[Int], ImmUntrackedOrigin]
    var elements: Pointer[List[ElementInput], ImmUntrackedOrigin]
    var dof_offsets: Pointer[List[Int], ImmUntrackedOrigin]
    var dof_pool: Pointer[List[Int], ImmUntrackedOrigin]
    var matrices: Pointer[List[Float64], ImmUntrackedOrigin]
    var forces: Pointer[List[Float64], ImmUntrackedOrigin]
    var force_out: Pointer[List[Float64], MutUntrackedOrigin]
    var dense_sink: Pointer[List[List[Float64]], MutUntrackedOrigin]
    var matrix_sink: Pointer[Self.S, MutUntrackedOrigin]
    var free_offsets: Pointer[List[Int], ImmUntrackedOrigin]
    var free_pool: Pointer[List[Int], ImmUntrackedOrigin]
    var tangent: Bool


def _scatter_quad[
    S: ElementMatrixSink, dense: Bool
](ctx: _QuadScatterContext[S], idx: Int, matrix_offset: Int, force_offset: Int):
    var e = ctx.indices[][idx]
    var dof_count = ctx.elements[][e].dof_count
    var dof_offset = ctx.dof_offsets[][e]
    ref dof_pool = ctx.dof_pool[]
    var force = ctx.forces[].unsafe_ptr().unsafe_offset(force_offset)

    comptime if dense:
        ref K = ctx.dense_sink[]
        var matrix = ctx.matrices[].unsafe_ptr().unsafe_offset(matrix_offset)
        for a in range(dof_count):
            var row = dof_pool[dof_offset + a]
            for b in range(dof_count):
                K[row][dof_pool[dof_offset + b]] += matrix[unsafe_offset=a * dof_count + b]
    else:
        if ctx.tangent:
            ctx.matrix_sink[].add_element_matrix_flat(
                e,
                ctx.free_pool[],
                ctx.free_offsets[][e],
                dof_count,
                ctx.matrices[],
                matrix_offset,
            )
    ref F_int = ctx.force_out[]
    for a in range(dof_count):
        F_int[dof_pool[dof_offset + a]] += force[unsafe_offset=a]


def _assemble_quad_family[
    S: ElementMatrixSink, dense: Bool
](
    assembly_model: AssemblyModel,
    mut assembly_state: AssemblyState,
    mut profile: AnalysisProfile,
    indices: List[Int],
    elem_free_offsets: List[Int],
    elem_free_pool: List[Int],
    u: List[Float64],
    mut backend: S,
    mut K: List[List[Float64]],
    mut F_int: List[Float64],
    initial: Bool = False,
):
    ref elements = assembly_model.typed_elements
    ref node_x = assembly_model.node_x
    ref node_y = assembly_model.node_y
    ref elem_dof_offsets = assembly_model.elem_dof_offsets
    ref elem_dof_pool = assembly_model.elem_dof_pool
    ref elem_node_offsets = assembly_model.elem_node_offsets
    ref elem_node_pool = assembly_model.elem_node_pool
    ref elem_primary_material_ids = assembly_model.elem_primary_material_ids
    ref cache = assembly_state.shell_cache
    ref elem_thickness = assembly_model.elem_thickness
    ref materials_by_id = assembly_model.typed_materials_by_id
    ref runtime_metrics = profile.metrics
    var length = len(indices)
    if length == 0:
        return
    var tangent = dense or backend.accepts_element_matrices()
    var ctx = _SurfaceComputeContext(
        unsafe_untrack(elements.unsafe_ptr()),
        unsafe_untrack(indices.unsafe_ptr()),
        unsafe_untrack(Pointer(to=node_x)),
        unsafe_untrack(Pointer(to=node_y)),
        unsafe_untrack(elem_dof_offsets.unsafe_ptr()),
        unsafe_untrack(Pointer(to=elem_dof_pool)),
        unsafe_untrack(elem_node_offsets.unsafe_ptr()),
        unsafe_untrack(elem_node_pool.unsafe_ptr()),
        unsafe_untrack(elem_primary_material_ids.unsafe_ptr()),
        unsafe_untrack(Pointer(to=cache)),
        unsafe_untrack(elem_thickness.unsafe_ptr()),
        unsafe_untrack(materials_by_id.unsafe_ptr()),
        unsafe_untrack(Pointer(to=u)),
        tangent,
        initial,
    )
    ref work = cache.quad_work
    var scatter = _QuadScatterContext[S](
        unsafe_untrack(Pointer(to=indices)),
        unsafe_untrack(Pointer(to=elements)),
        unsafe_untrack(Pointer(to=elem_dof_offsets)),
        unsafe_untrack(Pointer(to=elem_dof_pool)),
        unsafe_untrack(Pointer(to=work.matrices)),
        unsafe_untrack(Pointer(to=work.forces)),
        unsafe_untrack(Pointer(to=F_int)),
        unsafe_untrack(Pointer(to=K)),
        unsafe_untrack(Pointer(to=backend)),
        unsafe_untrack(Pointer(to=elem_free_offsets)),
        unsafe_untrack(Pointer(to=elem_free_pool)),
        tangent,
    )
    if runtime_metrics.enabled:
        # One element per batch, so the profile times each element on its own.
        for start in range(length):
            var element_start = Int(perf_counter_ns())
            work.compute[_SurfaceComputeContext, _compute_surface_element](ctx, start, 1)
            work.scatter[_QuadScatterContext[S], _scatter_quad[S, dense]](scatter, start, 1)
            _profile_metrics_note_element_timing(
                runtime_metrics,
                elements[indices[start]].type_tag,
                Int(perf_counter_ns()) - element_start,
            )
        return
    _ = work.compute_and_scatter[
        _SurfaceComputeContext,
        _compute_surface_element,
        _QuadScatterContext[S],
        _scatter_quad[S, dense],
    ](ctx, scatter, length)


def _assemble_surface_native_soa_indices[
    S: ElementMatrixSink
](
    assembly_model: AssemblyModel,
    mut assembly_state: AssemblyState,
    mut profile: AnalysisProfile,
    quad_elem_indices: List[Int],
    elem_free_offsets: List[Int],
    elem_free_pool: List[Int],
    u: List[Float64],
    mut backend: S,
    mut F_int: List[Float64],
    initial: Bool = False,
) raises:
    ref shell_elem_indices = assembly_model.shell_elem_indices
    ref shell_cache = assembly_state.shell_cache
    var K: List[List[Float64]] = []
    _assemble_quad_family[S, False](
        assembly_model,
        assembly_state,
        profile,
        quad_elem_indices,
        elem_free_offsets,
        elem_free_pool,
        u,
        backend,
        K,
        F_int,
        initial,
    )

    var continuum_start = 0
    if profile.metrics.enabled:
        continuum_start = Int(perf_counter_ns())
    shell_cache.continuum.assemble_native[S](elem_free_offsets, elem_free_pool, u, backend, F_int)
    if profile.metrics.enabled:
        _profile_metrics_note_element_batch(
            profile.metrics,
            ElementTypeTag.Continuum,
            len(shell_cache.continuum.entries),
            Int(perf_counter_ns()) - continuum_start,
        )
    _assemble_shell_soa[S, False](
        assembly_model,
        assembly_state,
        profile,
        shell_elem_indices,
        elem_free_offsets,
        elem_free_pool,
        u,
        backend,
        K,
        F_int,
    )


def _assemble_surface_soa_indices(
    assembly_model: AssemblyModel,
    mut assembly_state: AssemblyState,
    mut profile: AnalysisProfile,
    quad_elem_indices: List[Int],
    u: List[Float64],
    mut K: List[List[Float64]],
    mut F_int: List[Float64],
) raises:
    ref shell_elem_indices = assembly_model.shell_elem_indices
    ref shell_cache = assembly_state.shell_cache
    if shell_cache.shell.gpu_shells.active():
        shell_cache.shell.gpu_shells.trial(
            shell_elem_indices,
            assembly_model.elem_dof_offsets,
            assembly_model.elem_dof_pool,
            shell_cache.shell.layered_geometry,
            u,
        )
    var unused_sink = NullMatrixSink()
    var unused_free: List[Int] = []
    _assemble_quad_family[NullMatrixSink, True](
        assembly_model,
        assembly_state,
        profile,
        quad_elem_indices,
        unused_free,
        unused_free,
        u,
        unused_sink,
        K,
        F_int,
    )

    var continuum_start = 0
    if profile.metrics.enabled:
        continuum_start = Int(perf_counter_ns())
    shell_cache.continuum.assemble_dense(u, K, F_int)
    if profile.metrics.enabled:
        _profile_metrics_note_element_batch(
            profile.metrics,
            ElementTypeTag.Continuum,
            len(shell_cache.continuum.entries),
            Int(perf_counter_ns()) - continuum_start,
        )
    _assemble_shell_soa[NullMatrixSink, True](
        assembly_model,
        assembly_state,
        profile,
        shell_elem_indices,
        unused_free,
        unused_free,
        u,
        unused_sink,
        K,
        F_int,
    )


def _assemble_surface_element(
    e: Int,
    elem: ElementInput,
    nodes: List[NodeInput],
    materials_by_id: List[MaterialInput],
    mut shell_cache: SurfaceAssemblyCache,
    layered_shell_section_defs: List[LayeredShellSectionDef],
    uniaxial_defs: List[UniMaterialDef],
    mut uniaxial_states: List[UniMaterialState],
    u: List[Float64],
    mut K: List[List[Float64]],
    mut F_int: List[Float64],
) raises:
    if elem.type_tag == ElementTypeTag.QuadBeamEmbedContact:
        var flat: List[Float64] = []
        var result = shell_cache.quad_beam_contacts[
            shell_cache.quad_beam_contact_index[e]
        ].evaluate(u, True, flat)
        for i in range(14):
            var row = _elem_dof(elem, i)
            F_int[row] += result[i]
            for j in range(14):
                K[row][_elem_dof(elem, j)] += flat[14 * i + j]
        return
    if (
        elem.acoustic_matrices
        or elem.type_tag == ElementTypeTag.PileToe3D
        or elem.type_tag == ElementTypeTag.ASDEmbeddedNode
    ):
        ref stiffness = shell_cache.penalty_matrices[shell_cache.penalty_matrix_index[e]]
        var size = elem.dof_count
        for i in range(size):
            var row = _elem_dof(elem, i)
            for j in range(size):
                var col = _elem_dof(elem, j)
                var k = stiffness[i * size + j]
                K[row][col] += k
                F_int[row] += k * u[col]
        return
    if elem.type_tag == ElementTypeTag.Tri31:
        var node_indices: List[_] = [
            elem.node_index_1,
            elem.node_index_2,
            elem.node_index_3,
            elem.node_index_4,
        ]
        var x: List[Float64] = []
        var y: List[Float64] = []
        for a in range(elem.node_count):
            x.append(nodes[node_indices[a]].x)
            y.append(nodes[node_indices[a]].y)
        var mat = materials_by_id[elem.material]
        var k_global = _triangle_stiffness(elem, mat, elem.thickness, x, y)
        var dof_map: List[Int] = []
        for a in range(elem.dof_count):
            dof_map.append(_elem_dof(elem, a))
        for a in range(elem.dof_count):
            var global_dof = dof_map[a]
            F_int[global_dof] += _scatter_add_and_dot_row_simd(
                K, global_dof, k_global[a], dof_map, u, elem.dof_count
            )
        return

    if (
        elem.type_tag == ElementTypeTag.ZeroLengthContactNTS2D
        or elem.type_tag == ElementTypeTag.ZeroLengthInterface2D
    ):
        var flat: List[Float64] = []
        var force = shell_cache.evaluate_segment_contact(e, u, True, flat)
        for i in range(elem.dof_count):
            var row = _elem_dof(elem, i)
            F_int[row] += force[i]
            for j in range(elem.dof_count):
                K[row][_elem_dof(elem, j)] += flat[i * elem.dof_count + j]
        return
    if (
        elem.type_tag == ElementTypeTag.ZeroLengthContact2D
        or elem.type_tag == ElementTypeTag.ZeroLengthContact3D
        or elem.type_tag == ElementTypeTag.ZeroLengthContactASDimplex
    ):
        var flat: List[Float64] = []
        var force = shell_cache.evaluate_zero_length_contact(e, u, True, flat)
        for i in range(elem.dof_count):
            var row = _elem_dof(elem, i)
            F_int[row] += force[i]
            for j in range(elem.dof_count):
                K[row][_elem_dof(elem, j)] += flat[i * elem.dof_count + j]
        return
    if elem.type_tag == ElementTypeTag.BeamContact3D:
        var flat: List[Float64] = []
        var force = shell_cache.beam_contacts_3d[shell_cache.beam_contact_3d_index[e]].evaluate(
            u, shell_cache.contact_friction, True, flat
        )
        for i in range(elem.dof_count):
            var row = _elem_dof(elem, i)
            F_int[row] += force[i]
            for j in range(elem.dof_count):
                K[row][_elem_dof(elem, j)] += flat[i * elem.dof_count + j]
        return
    if elem.type_tag == ElementTypeTag.SimpleContact3D:
        var flat: List[Float64] = []
        var force = shell_cache.simple_contacts_3d[shell_cache.simple_contact_index[e]].evaluate(
            u, shell_cache.contact_friction, True, flat
        )
        for i in range(elem.dof_count):
            var row = _elem_dof(elem, i)
            F_int[row] += force[i]
            for j in range(elem.dof_count):
                K[row][_elem_dof(elem, j)] += flat[i * elem.dof_count + j]
        return
    if elem.type_tag in [ElementTypeTag.SimpleContact2D, ElementTypeTag.BeamContact2D]:
        var flat: List[Float64] = []
        var force = shell_cache.evaluate_contact(e, u, True, flat)
        for i in range(elem.dof_count):
            var row = _elem_dof(elem, i)
            F_int[row] += force[i]
            for j in range(elem.dof_count):
                K[row][_elem_dof(elem, j)] += flat[i * elem.dof_count + j]
        return

    if elem.type_tag == ElementTypeTag.PML:
        ref entry = shell_cache.pml_elements[shell_cache.pml_index[e]]
        var dof_map: List[Int] = []
        for i in range(entry.dofs):
            dof_map.append(_elem_dof(elem, i))
        var force = entry.force(u, dof_map, 0)
        for i in range(entry.dofs):
            F_int[dof_map[i]] += force[i]
            for j in range(entry.dofs):
                K[dof_map[i]][dof_map[j]] += entry.tangent[entry.dofs * i + j]
        return
    if elem.type_tag == ElementTypeTag.ASDAbsorbingBoundary:
        var dof_map: List[Int] = []
        for i in range(elem.dof_count):
            dof_map.append(_elem_dof(elem, i))
        var flat: List[Float64] = []
        var force = shell_cache.evaluate_asd_boundary(e, 0, dof_map, u, True, flat)
        for i in range(elem.dof_count):
            F_int[dof_map[i]] += force[i]
            for j in range(elem.dof_count):
                K[dof_map[i]][dof_map[j]] += flat[elem.dof_count * i + j]
        return
    if elem.type_tag == ElementTypeTag.LysmerTriangle:
        var dof_map: List[Int] = []
        for i in range(9):
            dof_map.append(_elem_dof(elem, i))
        var force = LysmerTriangleVector(fill=0.0)
        var flat: List[Float64] = []
        shell_cache.evaluate_lysmer_triangle(e, 0, dof_map, u, True, force, flat)
        for i in range(9):
            F_int[dof_map[i]] += force[i]
            for j in range(9):
                K[dof_map[i]][dof_map[j]] += flat[9 * i + j]
        return
    if elem.type_tag == ElementTypeTag.SSPBrickUP:
        var dof_map: List[Int] = []
        for i in range(elem.dof_count):
            dof_map.append(_elem_dof(elem, i))
        var force = BrickUPVector(fill=0.0)
        var flat: List[Float64] = []
        shell_cache.evaluate_brick_up(e, 0, dof_map, u, True, force, flat)
        for i in range(elem.dof_count):
            F_int[dof_map[i]] += force[i]
            for j in range(elem.dof_count):
                K[dof_map[i]][dof_map[j]] += flat[i * elem.dof_count + j]
        return
    if elem.type_tag == ElementTypeTag.QuadUP:
        var dof_map: List[Int] = []
        for i in range(elem.dof_count):
            dof_map.append(_elem_dof(elem, i))
        var force = QuadUPVector(fill=0.0)
        var flat: List[Float64] = []
        shell_cache.evaluate_up(e, 0, dof_map, u, True, force, flat)
        for i in range(elem.dof_count):
            F_int[dof_map[i]] += force[i]
            for j in range(elem.dof_count):
                K[dof_map[i]][dof_map[j]] += flat[i * elem.dof_count + j]
        return

    if elem.type_tag == ElementTypeTag.FourNodeQuad:
        var local_u = QuadVector(fill=0.0)
        for i in range(8):
            local_u[i] = u[_elem_dof(elem, i)]
        var force = QuadVector(fill=0.0)
        var matrix = QuadMatrix(fill=0.0)
        shell_cache.quads[shell_cache.quad_index[e]].evaluate(
            shell_cache.pimy_definitions, shell_cache.pdmy_definitions, local_u, True, force, matrix
        )
        for i in range(8):
            var row = _elem_dof(elem, i)
            F_int[row] += force[i]
            for j in range(8):
                K[row][_elem_dof(elem, j)] += matrix[8 * i + j]
        return

    if elem.type_tag == ElementTypeTag.Shell:
        var data = _ShellComputeData(
            unsafe_untrack(layered_shell_section_defs.unsafe_ptr()),
            unsafe_untrack(uniaxial_defs.unsafe_ptr()),
            shell_cache.shell.rebars.states(uniaxial_states),
            unsafe_untrack(shell_cache.shell.concrete_states.unsafe_ptr()),
            shell_cache.shell.material_dt,
            unsafe_untrack(shell_cache.shell.j2_states.unsafe_ptr()),
            unsafe_untrack(shell_cache.shell.layered_geometry.unsafe_ptr()),
            unsafe_untrack(shell_cache.shell.elastic_matrices.unsafe_ptr()),
            unsafe_untrack(shell_cache.shell.nonlinear.unsafe_ptr()),
            unsafe_untrack(shell_cache.shell.corotational.unsafe_ptr()),
            unsafe_untrack(shell_cache.shell.asd_triangles.unsafe_ptr()),
        )
        var entry = shell_cache.shell.entries[shell_cache.shell.entry_by_element[e]]
        var dof_map = Array[Int, SHELL9_DOFS](fill=0)
        var scratch = Array[Float64, SHELL9_DOFS + SHELL4_SCRATCH_SIZE](fill=0.0)
        for a in range(entry.dof_count):
            dof_map[a] = _elem_dof(elem, a)
            scratch[a] = u[dof_map[a]]
        var force = shell_cache.shell.work.forces.unsafe_ptr()
        var matrix = shell_cache.shell.work.matrices.unsafe_ptr()
        var displacement = Pointer(to=scratch[0])
        data.evaluate[True](
            entry,
            displacement,
            matrix,
            force,
            unsafe_untrack(displacement.unsafe_offset(max(entry.dof_count, SHELL4_DOFS))),
            shell_cache.shell.concrete_banks(),
        )
        var tangent = data.elastic.unsafe_offset(
            entry.offset
        ) if entry.uses_cached_matrix() else matrix.as_imm()
        _scatter_shell_dense(K, Pointer(to=dof_map[0]), tangent, entry.dof_count)
        for a in range(entry.dof_count):
            F_int[dof_map[a]] += force[unsafe_offset=a]
