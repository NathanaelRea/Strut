from std.os.path import dirname
from std.pathlib import Path
from strut_io import make_output_dir
from std.sys import is_defined
from std.time import perf_counter_ns
from tag_types import AnalysisSystemTag, ElementTypeTag, element_type_tag_name

comptime PROFILE_BUILD = is_defined["STRUT_PROFILE"]()

comptime PROFILE_FRAME_TOTAL: Int = 0
comptime PROFILE_FRAME_ASSEMBLE: Int = 1
comptime PROFILE_FRAME_SOLVE: Int = 2
comptime PROFILE_FRAME_OUTPUT: Int = 3
comptime PROFILE_FRAME_ASSEMBLE_STIFFNESS: Int = 4
comptime PROFILE_FRAME_KFF_EXTRACT: Int = 5
comptime PROFILE_FRAME_SOLVE_LINEAR: Int = 6
comptime PROFILE_FRAME_SOLVE_NONLINEAR: Int = 7
comptime PROFILE_FRAME_NONLINEAR_STEP: Int = 8
comptime PROFILE_FRAME_NONLINEAR_ITER: Int = 9
comptime PROFILE_FRAME_TIME_SERIES_EVAL: Int = 10
comptime PROFILE_FRAME_CONSTRAINTS: Int = 11
comptime PROFILE_FRAME_RECORDERS: Int = 12
comptime PROFILE_FRAME_FACTORIZE: Int = 13
comptime PROFILE_FRAME_TRANSIENT_STEP: Int = 14
comptime PROFILE_FRAME_CASE_LOAD_PARSE: Int = 15
comptime PROFILE_FRAME_MODEL_BUILD_DOF_MAP: Int = 16
comptime PROFILE_FRAME_ASSEMBLE_UNIAXIAL: Int = 17
comptime PROFILE_FRAME_ASSEMBLE_FIBER: Int = 18
comptime PROFILE_FRAME_UNIAXIAL_REVERT_ALL: Int = 19
comptime PROFILE_FRAME_UNIAXIAL_COMMIT_ALL: Int = 20
comptime PROFILE_FRAME_ASSEMBLE_FIBER_GEOMETRY: Int = 21
comptime PROFILE_FRAME_ASSEMBLE_FIBER_SECTION_RESPONSE: Int = 22
comptime PROFILE_FRAME_ASSEMBLE_FIBER_MATRIX_SCATTER: Int = 23
comptime PROFILE_FRAME_ASSEMBLE_FIBER_INTERNAL_FORCE: Int = 24
comptime PROFILE_FRAME_UNIAXIAL_TRIAL_UPDATE: Int = 25
comptime PROFILE_FRAME_UNIAXIAL_COPY_RESET: Int = 26

comptime PROFILE_ELEMENT_TYPE_CAPACITY: Int = ElementTypeTag.Count


# Linear solves and factorizations of smaller systems are counted but not
# timed: two clock reads would cost a sizable fraction of the work itself.
comptime LINEAR_TIMING_MIN_EQUATIONS: Int = 16


struct LinearKernel:
    """Factorization routine a linear solver backend last used."""

    comptime Unknown = 0
    comptime Diagonal = 1
    comptime BandLU = 2
    comptime BandLUPivoted = 3
    comptime BandSPD = 4
    comptime ProfileSPD = 5
    comptime DenseLU = 6
    comptime SparseLDLT = 7
    comptime SparseLDLTGPU = 8
    comptime SparseLU = 9
    comptime SparseSymmetricElimination = 10


def linear_kernel_name(kernel: Int) -> StaticString:
    if kernel == LinearKernel.Diagonal:
        return "diagonal"
    if kernel == LinearKernel.BandLU:
        return "band_lu"
    if kernel == LinearKernel.BandLUPivoted:
        return "band_lu_pivoted"
    if kernel == LinearKernel.BandSPD:
        return "band_spd"
    if kernel == LinearKernel.ProfileSPD:
        return "profile_spd"
    if kernel == LinearKernel.DenseLU:
        return "dense_lu"
    if kernel == LinearKernel.SparseLDLT:
        return "sparse_ldlt"
    if kernel == LinearKernel.SparseLDLTGPU:
        return "sparse_ldlt_gpu"
    if kernel == LinearKernel.SparseLU:
        return "sparse_lu"
    if kernel == LinearKernel.SparseSymmetricElimination:
        return "sparse_symmetric_elimination"
    return ""


def linear_system_name(system_tag: Int) -> StaticString:
    if system_tag == AnalysisSystemTag.BandGeneral:
        return "BandGeneral"
    if system_tag == AnalysisSystemTag.BandSPD:
        return "BandSPD"
    if system_tag == AnalysisSystemTag.ProfileSPD:
        return "ProfileSPD"
    if system_tag == AnalysisSystemTag.SuperLU:
        return "SuperLU"
    if system_tag == AnalysisSystemTag.UmfPack:
        return "UmfPack"
    if system_tag == AnalysisSystemTag.FullGeneral:
        return "FullGeneral"
    if system_tag == AnalysisSystemTag.SparseSYM:
        return "SparseSYM"
    if system_tag == AnalysisSystemTag.Diagonal:
        return "Diagonal"
    return ""


struct LinearSolverStats(Copyable, Movable):
    """Linear solver structure and cumulative timings.

    The structure fields describe the last successful factorization. The
    sparse LDLT fields (flops, supernodes, fronts, tree shape) stay 0 on the
    other kernels. Counters and timers accumulate.
    """

    var system_tag: Int
    var kernel: Int
    var equations: Int
    var factor_nnz: Int
    var factor_flops: Int
    var supernodes: Int
    var largest_supernode: Int
    var largest_front: Int
    var etree_height: Int
    var etree_leaves: Int
    var etree_roots: Int
    var symbolic_analyses: Int
    var factorizations: Int
    var solves: Int
    var symbolic_ns: Int
    var factor_ns: Int
    var solve_ns: Int

    def __init__(out self):
        self.system_tag = 0
        self.kernel = LinearKernel.Unknown
        self.equations = 0
        self.factor_nnz = 0
        self.factor_flops = 0
        self.supernodes = 0
        self.largest_supernode = 0
        self.largest_front = 0
        self.etree_height = 0
        self.etree_leaves = 0
        self.etree_roots = 0
        self.symbolic_analyses = 0
        self.factorizations = 0
        self.solves = 0
        self.symbolic_ns = 0
        self.factor_ns = 0
        self.solve_ns = 0

    def set_structure(mut self, system_tag: Int, kernel: Int, equations: Int, factor_nnz: Int):
        """Describe a successful factorization; clear the sparse LDLT fields."""
        self.system_tag = system_tag
        self.kernel = kernel
        self.equations = equations
        self.factor_nnz = factor_nnz
        self.factor_flops = 0
        self.supernodes = 0
        self.largest_supernode = 0
        self.largest_front = 0
        self.etree_height = 0
        self.etree_leaves = 0
        self.etree_roots = 0

    def note_banded_elimination(mut self, n: Int, half_bandwidth: Int, elapsed_ns: Int):
        """Record one combined band LU factor and solve (solver.banded)."""
        self.set_structure(
            AnalysisSystemTag.BandGeneral, LinearKernel.BandLU, n, n * (2 * half_bandwidth + 1)
        )
        self.factorizations += 1
        self.solves += 1
        self.factor_ns += elapsed_ns

    def note_diagonal_solve(mut self, system_tag: Int, n: Int, elapsed_ns: Int):
        """Record one inline diagonal inversion and solve that bypassed the
        backend. The fused loop's time counts as factor time."""
        self.set_structure(system_tag, LinearKernel.Diagonal, n, n)
        self.factorizations += 1
        self.solves += 1
        self.factor_ns += elapsed_ns

    def take_from(mut self, mut other: LinearSolverStats):
        """Add other's counters, adopt its structure if it factored, and
        zero other's counters so a later take does not count them twice."""
        if other.kernel != LinearKernel.Unknown:
            self._adopt_structure(other)
        self._take_counters(other)

    def take_auxiliary_from(mut self, mut other: LinearSolverStats):
        """Add the counters of a helper solve outside the analysis system.

        The structure fields describe the analysis system, so other's
        structure is adopted only when nothing has factored yet; a later
        `take_from` of the analysis backend replaces it.
        """
        if self.kernel == LinearKernel.Unknown and other.kernel != LinearKernel.Unknown:
            self._adopt_structure(other)
        self._take_counters(other)

    def _adopt_structure(mut self, other: LinearSolverStats):
        self.system_tag = other.system_tag
        self.kernel = other.kernel
        self.equations = other.equations
        self.factor_nnz = other.factor_nnz
        self.factor_flops = other.factor_flops
        self.supernodes = other.supernodes
        self.largest_supernode = other.largest_supernode
        self.largest_front = other.largest_front
        self.etree_height = other.etree_height
        self.etree_leaves = other.etree_leaves
        self.etree_roots = other.etree_roots

    def _take_counters(mut self, mut other: LinearSolverStats):
        self.symbolic_analyses += other.symbolic_analyses
        self.factorizations += other.factorizations
        self.solves += other.solves
        self.symbolic_ns += other.symbolic_ns
        self.factor_ns += other.factor_ns
        self.solve_ns += other.solve_ns
        other.symbolic_analyses = 0
        other.factorizations = 0
        other.solves = 0
        other.symbolic_ns = 0
        other.factor_ns = 0
        other.solve_ns = 0


struct RuntimeProfileMetrics(Movable):
    var enabled: Bool
    var global_nonlinear_iterations: Int
    var local_force_beam_column_iterations: Int
    var subdivision_fallback_iterations: Int
    var tangent_factorizations: Int
    # Factorizations skipped because the backend kept identical factors.
    var tangent_factorizations_skipped: Int
    var gpu_factorizations: Int
    var calibrated_cpu_factorizations: Int
    var section_evaluations: Int
    var active_bandwidth: Int
    var active_nnz: Int
    var active_profile_size: Int
    var predictor_section_eval_ns: Int
    var corrector_section_eval_ns: Int
    var local_flexibility_accumulation_ns: Int
    var local_3x3_solve_ns: Int
    var local_commit_revert_ns: Int
    var shell_compute_ns: Int
    var shell_scatter_ns: Int
    # Element sweeps of the nonlinear transient driver by purpose, and the
    # update tangents that a line search move discarded.
    var transient_iteration_sweeps: Int
    var transient_update_force_sweeps: Int
    var transient_update_tangent_sweeps: Int
    var transient_line_search_sweeps: Int
    var transient_accepted_sweeps: Int
    var transient_update_tangent_discarded: Int
    var shell_scatter_overlapped_ns: Int
    var element_type_call_counts: Array[Int, PROFILE_ELEMENT_TYPE_CAPACITY]
    var element_type_total_ns: Array[Int, PROFILE_ELEMENT_TYPE_CAPACITY]
    var linear: LinearSolverStats

    def __init__(out self):
        self.enabled = False
        self.global_nonlinear_iterations = 0
        self.local_force_beam_column_iterations = 0
        self.subdivision_fallback_iterations = 0
        self.tangent_factorizations = 0
        self.tangent_factorizations_skipped = 0
        self.gpu_factorizations = 0
        self.calibrated_cpu_factorizations = 0
        self.section_evaluations = 0
        self.active_bandwidth = 0
        self.active_nnz = 0
        self.active_profile_size = 0
        self.predictor_section_eval_ns = 0
        self.corrector_section_eval_ns = 0
        self.local_flexibility_accumulation_ns = 0
        self.local_3x3_solve_ns = 0
        self.local_commit_revert_ns = 0
        self.shell_compute_ns = 0
        self.shell_scatter_ns = 0
        self.transient_iteration_sweeps = 0
        self.transient_update_force_sweeps = 0
        self.transient_update_tangent_sweeps = 0
        self.transient_line_search_sweeps = 0
        self.transient_accepted_sweeps = 0
        self.transient_update_tangent_discarded = 0
        self.shell_scatter_overlapped_ns = 0
        self.element_type_call_counts = Array[Int, PROFILE_ELEMENT_TYPE_CAPACITY](fill=0)
        self.element_type_total_ns = Array[Int, PROFILE_ELEMENT_TYPE_CAPACITY](fill=0)
        self.linear = LinearSolverStats()


struct AnalysisProfile(Movable):
    var enabled: Bool
    var t0: Int
    var events: String
    var events_need_comma: Bool
    var metrics: RuntimeProfileMetrics

    def __init__(out self, enabled: Bool = False, t0: Int = 0):
        self.enabled = enabled
        self.t0 = t0
        self.events = String()
        self.events_need_comma = False
        self.metrics = RuntimeProfileMetrics()
        self.metrics.enabled = enabled

    @always_inline
    def elapsed_us(self) -> Int:
        if self.enabled:
            return (Int(perf_counter_ns()) - self.t0) // 1000
        return 0

    @always_inline
    def _event(mut self, kind: String, frame: Int, at_us: Int):
        _append_event(self.events, self.events_need_comma, kind, frame, at_us)

    @always_inline
    def record_interval(mut self, frame: Int, start_us: Int):
        if self.enabled:
            var end_us = self.elapsed_us()
            self._event("O", frame, start_us)
            self._event("C", frame, end_us)

    @always_inline
    def open[record_events: Bool = True](mut self, frame: Int):
        comptime if record_events:
            if self.enabled:
                self._event("O", frame, self.elapsed_us())

    @always_inline
    def open_together[record_events: Bool = True](mut self, *frames: Int):
        comptime if record_events:
            if self.enabled:
                var at_us = self.elapsed_us()
                for frame in frames:
                    self._event("O", frame, at_us)

    @always_inline
    def close[record_events: Bool = True](mut self, frame: Int):
        comptime if record_events:
            if self.enabled:
                self._event("C", frame, self.elapsed_us())

    @always_inline
    def close_together[record_events: Bool = True](mut self, *frames: Int):
        comptime if record_events:
            if self.enabled:
                var at_us = self.elapsed_us()
                for frame in frames:
                    self._event("C", frame, at_us)

    @always_inline
    def start(mut self, case_load_us: Int):
        if self.enabled:
            self._event("O", PROFILE_FRAME_TOTAL, 0)
            self._event("O", PROFILE_FRAME_CASE_LOAD_PARSE, 0)
            self._event("C", PROFILE_FRAME_CASE_LOAD_PARSE, case_load_us)
            self._event("O", PROFILE_FRAME_ASSEMBLE, case_load_us)
            self._event("O", PROFILE_FRAME_MODEL_BUILD_DOF_MAP, case_load_us)

    @always_inline
    def start_solve(mut self, now_ns: Int):
        if self.enabled:
            var at_us = (now_ns - self.t0) // 1000
            self._event("C", PROFILE_FRAME_MODEL_BUILD_DOF_MAP, at_us)
            self._event("C", PROFILE_FRAME_ASSEMBLE, at_us)
            self._event("O", PROFILE_FRAME_SOLVE, at_us)

    @always_inline
    def start_output(mut self, now_ns: Int):
        if self.enabled:
            var at_us = (now_ns - self.t0) // 1000
            self._event("C", PROFILE_FRAME_SOLVE, at_us)
            self._event("O", PROFILE_FRAME_OUTPUT, at_us)

    @always_inline
    def finish(mut self, profile_path: String, total_us: Int) raises:
        if self.enabled:
            self._event("C", PROFILE_FRAME_OUTPUT, total_us)
            self._event("C", PROFILE_FRAME_TOTAL, total_us)
            self.write(profile_path, total_us)

    def write(self, profile_path: String, total_us: Int) raises:
        var frames = String()
        var frames_need_comma = False
        _append_frame(frames, frames_need_comma, "total")
        _append_frame(frames, frames_need_comma, "assemble")
        _append_frame(frames, frames_need_comma, "solve")
        _append_frame(frames, frames_need_comma, "output")
        _append_frame(frames, frames_need_comma, "assemble_stiffness")
        _append_frame(frames, frames_need_comma, "kff_extract")
        _append_frame(frames, frames_need_comma, "solve_linear")
        _append_frame(frames, frames_need_comma, "solve_nonlinear")
        _append_frame(frames, frames_need_comma, "nonlinear_step")
        _append_frame(frames, frames_need_comma, "nonlinear_iter")
        _append_frame(frames, frames_need_comma, "time_series_eval")
        _append_frame(frames, frames_need_comma, "constraints")
        _append_frame(frames, frames_need_comma, "recorders")
        _append_frame(frames, frames_need_comma, "factorize")
        _append_frame(frames, frames_need_comma, "transient_step")
        _append_frame(frames, frames_need_comma, "case_load_parse")
        _append_frame(frames, frames_need_comma, "model_build_dof_map")
        _append_frame(frames, frames_need_comma, "assemble_uniaxial")
        _append_frame(frames, frames_need_comma, "assemble_fiber")
        _append_frame(frames, frames_need_comma, "uniaxial_revert_all")
        _append_frame(frames, frames_need_comma, "uniaxial_commit_all")
        _append_frame(frames, frames_need_comma, "assemble_fiber_geometry")
        _append_frame(frames, frames_need_comma, "assemble_fiber_section_response")
        _append_frame(frames, frames_need_comma, "assemble_fiber_matrix_scatter")
        _append_frame(frames, frames_need_comma, "assemble_fiber_internal_force")
        _append_frame(frames, frames_need_comma, "uniaxial_trial_update")
        _append_frame(frames, frames_need_comma, "uniaxial_copy_reset")
        _write_speedscope(profile_path, frames, self.events, total_us)


@always_inline
def _profile_metrics_note_element_timing(
    mut metrics: RuntimeProfileMetrics, element_type: Int, elapsed_ns: Int
):
    _profile_metrics_note_element_batch(metrics, element_type, 1, elapsed_ns)


@always_inline
def _profile_metrics_note_element_batch(
    mut metrics: RuntimeProfileMetrics, element_type: Int, count: Int, elapsed_ns: Int
):
    if not metrics.enabled or count <= 0:
        return
    if element_type < 0 or element_type >= PROFILE_ELEMENT_TYPE_CAPACITY:
        return
    metrics.element_type_call_counts[element_type] += count
    metrics.element_type_total_ns[element_type] += elapsed_ns


def _profile_metrics_element_type_name(element_type: Int) -> String:
    return String(element_type_tag_name(element_type))


def _profile_enabled(profile_path: String) -> Bool:
    comptime if PROFILE_BUILD:
        return profile_path != ""
    else:
        return False


def _append_frame(mut frames: String, mut need_comma: Bool, name: String):
    if need_comma:
        frames += ","
    frames += '{"name":"' + name + '"}'
    need_comma = True


def _append_event(
    mut events: String, mut need_comma: Bool, event_type: String, frame: Int, at_us: Int
):
    if need_comma:
        events += ","
    events += (
        '{"type":"' + event_type + '","frame":' + String(frame) + ',"at":' + String(at_us) + "}"
    )
    need_comma = True


def _write_speedscope(profile_path: String, frames: String, events: String, total_us: Int) raises:
    var json = String()
    json += "{"
    json += '"$schema":"https://www.speedscope.app/file-format-schema.json",'
    json += '"shared":{"frames":[' + frames + "]},"
    json += '"profiles":[{'
    json += '"type":"evented",'
    json += '"name":"strut",'
    json += '"unit":"microseconds",'
    json += '"startValue":0,'
    json += '"endValue":' + String(total_us) + ","
    json += '"events":[' + events + "]"
    json += "}]}" + "\n"

    make_output_dir(dirname(profile_path))
    Path(profile_path).write_text(json)
