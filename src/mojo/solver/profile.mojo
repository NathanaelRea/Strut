from std.os.path import dirname
from std.pathlib import Path
from strut_io import make_output_dir
from std.sys import is_defined
from tag_types import ElementTypeTag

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

comptime PROFILE_ELEMENT_TYPE_CAPACITY: Int = 16


struct RuntimeProfileMetrics(Movable):
    var enabled: Bool
    var global_nonlinear_iterations: Int
    var local_force_beam_column_iterations: Int
    var subdivision_fallback_iterations: Int
    var tangent_factorizations: Int
    var gpu_factorizations: Int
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
    var element_type_call_counts: Array[Int, PROFILE_ELEMENT_TYPE_CAPACITY]
    var element_type_total_ns: Array[Int, PROFILE_ELEMENT_TYPE_CAPACITY]

    def __init__(out self):
        self.enabled = False
        self.global_nonlinear_iterations = 0
        self.local_force_beam_column_iterations = 0
        self.subdivision_fallback_iterations = 0
        self.tangent_factorizations = 0
        self.gpu_factorizations = 0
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
        self.element_type_call_counts = Array[Int, PROFILE_ELEMENT_TYPE_CAPACITY](fill=0)
        self.element_type_total_ns = Array[Int, PROFILE_ELEMENT_TYPE_CAPACITY](fill=0)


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
def _profile_metrics_note_element_timing(
    mut metrics: RuntimeProfileMetrics, element_type: Int, elapsed_ns: Int
):
    if not metrics.enabled:
        return
    if element_type < 0 or element_type >= PROFILE_ELEMENT_TYPE_CAPACITY:
        return
    metrics.element_type_call_counts[element_type] += 1
    metrics.element_type_total_ns[element_type] += elapsed_ns


def _profile_metrics_element_type_name(element_type: Int) -> String:
    if element_type == ElementTypeTag.ElasticBeamColumn2d:
        return "elasticBeamColumn2d"
    if element_type == ElementTypeTag.ForceBeamColumn2d:
        return "forceBeamColumn2d"
    if element_type == ElementTypeTag.DispBeamColumn2d:
        return "dispBeamColumn2d"
    if element_type == ElementTypeTag.ElasticBeamColumn3d:
        return "elasticBeamColumn3d"
    if element_type == ElementTypeTag.Truss:
        return "truss"
    if element_type == ElementTypeTag.ZeroLength:
        return "zeroLength"
    if element_type == ElementTypeTag.FourNodeQuad:
        return "fourNodeQuad"
    if element_type == ElementTypeTag.QuadUP:
        return "quadUP"
    if element_type == ElementTypeTag.SSPBrickUP:
        return "SSPbrickUP"
    if element_type == ElementTypeTag.Continuum:
        return "continuum"
    if element_type == ElementTypeTag.Tri31:
        return "tri31"
    if element_type == ElementTypeTag.Shell:
        return "shell"
    if element_type == ElementTypeTag.ZeroLengthSection:
        return "zeroLengthSection"
    if element_type == ElementTypeTag.ForceBeamColumn3d:
        return "forceBeamColumn3d"
    if element_type == ElementTypeTag.DispBeamColumn3d:
        return "dispBeamColumn3d"
    if element_type == ElementTypeTag.TwoNodeLink:
        return "twoNodeLink"
    return ""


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
