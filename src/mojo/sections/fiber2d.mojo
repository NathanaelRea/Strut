from std.utils import StaticTuple
from sections.fiber_compact_history import (
    CompactKind,
    FiberFallbackPoints,
    fiber_compact_history_enabled,
)
from sections.fiber_flat_history import (
    FlatFiberHistory,
    FlatFiberResponse,
    FlatFiberStrain,
    FlatFiberStress,
    FlatFiberTangent,
    fiber_flat_history_enabled,
)
from sections.interaction import InteractionSection, InteractionStrip, InteractionFiber
from sections.nd_fiber import NDFiberSection, SectionVector
from sections.orbison_yield_section import OrbisonSection, OrbisonSectionPoint
from elements.beam_integration import BeamPointQuadrature
from elements.mixed_beam_section import MixedPointSection
from sections.patch_cells import (
    circ_cell_area_and_centroid,
    circ_layer_effective_angles,
    quad_cell_centroid,
    quad_cell_geometry,
)
from solver.huge_pages import resize_huge
from std.algorithm import vectorize
from std.collections import List
from std.math import acos, cos, sin
from std.memory import ArcPointer
from std.os import abort
from std.python import PythonObject

from materials import (
    UniMaterialDef,
    UniMaterialState,
    uni_mat_is_elastic,
    uni_mat_initial_tangent,
    uniaxial_set_trial_strain,
)
from materials.uniaxial.concrete01 import _concrete01_reload
from materials.uniaxial.concrete02 import _concrete02_compr_envlp, _concrete02_tens_envlp
from materials.uniaxial.core import _abs, _sign, uni_mat_initial_tangent
from materials.uniaxial.concrete02_thermal import (
    concrete02_thermal_set_trial,
    concrete_ec_thermal_set_trial,
)
from materials.uniaxial.thermal_steel import thermal_steel_set_trial
from materials.uniaxial.steel01_thermal import steel01_thermal_set_trial
from materials.uniaxial.steel02 import Steel02History, steel02_trial_response
from materials.uniaxial.ops import elastic_thermal_set_trial
from sections.thermal_profile2d import ThermalProfile2d
from sections.fiber_kernels import (
    CHECK_FIBER_TRIAL_RESPONSE,
    FiberTrialResponse,
    fiber_same_bits,
    _concrete02_eval_simd_step,
    _fiber_copy_float64_range_simd,
    _fiber_copy_int_range,
    _fiber_padded_family_count,
    _steel02_eval_simd_step,
)
from solver.run_case.input_types import (
    FiberInput,
    FiberLayerInput,
    FiberPatchInput,
    SectionInput,
)
from solver.simd_contiguous import (
    FLOAT64_REDUCTION_WIDTH,
    FLOAT64_SIMD_WIDTH,
    load_float64_contiguous_simd,
    store_float64_contiguous_simd,
)
from strut_io import py_len
from tag_types import UniMaterialTypeTag


@always_inline
def _fiber_section2d_padded_family_count(count: Int) -> Int:
    return _fiber_padded_family_count(count)


struct FiberCell(Defaultable, ImplicitlyCopyable, Movable):
    var y: Float64
    var z: Float64
    var area: Float64
    var def_index: Int

    def __init__(out self):
        self.y = 0.0
        self.z = 0.0
        self.area = 0.0
        self.def_index = -1

    def __init__(out self, y: Float64, z: Float64, area: Float64, def_index: Int):
        self.y = y
        self.z = z
        self.area = area
        self.def_index = def_index


struct FiberRecorderSite(ImplicitlyCopyable, Movable):
    var y: Float64
    var cell_index: Int
    var area: Float64
    var material_slot: Int
    var lever: Float64

    def __init__(out self, y: Float64, cell_index: Int, area: Float64):
        self.y = y
        self.cell_index = cell_index
        self.area = area
        self.material_slot = 0
        self.lever = 0.0


struct OrderedFiberFamily:
    comptime ELASTIC = 0
    comptime STEEL02 = 1
    comptime CONCRETE02 = 2
    comptime RUNTIME = 3
    comptime FLAT = 4
    comptime OTHER = 5


@fieldwise_init
struct OrderedFiberRun(ImplicitlyCopyable, Movable):
    var family: Int
    var stop: Int


struct IndexedFiberCell(Defaultable, ImplicitlyCopyable, Movable):
    var cell: FiberCell
    var index: Int

    def __init__(out self):
        self.cell = FiberCell()
        self.index = -1

    def __init__(out self, cell: FiberCell, index: Int):
        self.cell = cell
        self.index = index


struct BeamYieldPoint(ImplicitlyCopyable):
    var definition: OrbisonSection
    var trial: OrbisonSectionPoint
    var committed: OrbisonSectionPoint

    def __init__(out self, definition: OrbisonSection):
        self.definition = definition
        self.trial = OrbisonSectionPoint(definition)
        self.committed = self.trial

    def evaluate(mut self, axial: Float64, bending: Float64) -> FiberSection2dResponse:
        var deformation = SectionVector(fill=0.0)
        deformation[0] = axial
        deformation[1] = bending
        var value = self.trial.evaluate(self.definition, deformation)
        return FiberSection2dResponse(
            value.force[0], value.force[1], value.tangent[0], value.tangent[1], value.tangent[7]
        )

    def commit(mut self):
        self.trial.commit(self.definition)
        self.committed = self.trial


struct FiberSection2dDef(Defaultable, ImplicitlyCopyable, Movable):
    var elastic_force_points: Bool
    var mixed: Bool
    var yield_section: Optional[OrbisonSection]
    var hinge_yield_indices: Dict[Int, Int]
    var yield_points: List[BeamYieldPoint]
    var mixed_points: List[MixedPointSection]
    var mixed_quadrature: BeamPointQuadrature
    var mixed_geom_nonlinear: Bool
    var fiber_offset: Int
    var fiber_count: Int
    var nd_section: Optional[NDFiberSection]
    var recorder_sites: Optional[ArcPointer[List[FiberRecorderSite]]]
    var reference_order: Bool
    var ordered_runs: Optional[ArcPointer[List[OrderedFiberRun]]]
    var elastic_rigidity: Optional[Tuple[Float64, Float64]]
    var y_bar: Float64
    var elastic_count: Int
    var nonlinear_count: Int
    var initial_flex_valid: Bool
    var initial_f00: Float64
    var initial_f01: Float64
    var initial_f10: Float64
    var initial_f11: Float64
    var elastic_y_rel: List[Float64]
    var elastic_area: List[Float64]
    var elastic_modulus: List[Float64]
    var elastic_def_index: List[Int]
    var nonlinear_y_rel: List[Float64]
    var nonlinear_area: List[Float64]
    var nonlinear_def_index: List[Int]
    var nonlinear_mat_defs: List[UniMaterialDef]
    var steel02_y_rel: List[Float64]
    var steel02_area: List[Float64]
    var steel02_mat_defs: List[UniMaterialDef]
    var steel02_single_definition: Bool
    var steel02_single_mat_def: UniMaterialDef
    var steel02_group_offsets: List[Int]
    var steel02_group_counts: List[Int]
    var steel02_group_padded_counts: List[Int]
    var steel02_group_mat_defs: List[UniMaterialDef]
    var steel02_fy: List[Float64]
    var steel02_e0: List[Float64]
    var steel02_b: List[Float64]
    var steel02_r0: List[Float64]
    var steel02_cr1: List[Float64]
    var steel02_cr2: List[Float64]
    var steel02_a1: List[Float64]
    var steel02_a2: List[Float64]
    var steel02_a3: List[Float64]
    var steel02_a4: List[Float64]
    var steel02_sigini: List[Float64]
    var steel02_esh: List[Float64]
    var steel02_epsy: List[Float64]
    var steel02_sigini_over_e0: List[Float64]
    var steel02_pos_inv_denom: List[Float64]
    var steel02_neg_inv_denom: List[Float64]
    var concrete02_y_rel: List[Float64]
    var concrete02_area: List[Float64]
    var concrete02_mat_defs: List[UniMaterialDef]
    var concrete02_single_definition: Bool
    var concrete02_single_mat_def: UniMaterialDef
    var concrete02_group_offsets: List[Int]
    var concrete02_group_counts: List[Int]
    var concrete02_group_padded_counts: List[Int]
    var concrete02_group_mat_defs: List[UniMaterialDef]
    var concrete02_fc: List[Float64]
    var concrete02_epsc0: List[Float64]
    var concrete02_fcu: List[Float64]
    var concrete02_epscu: List[Float64]
    var concrete02_rat: List[Float64]
    var concrete02_ft: List[Float64]
    var concrete02_ets: List[Float64]
    var concrete02_ec0: List[Float64]
    var concrete02_eps0: List[Float64]
    var concrete02_epsu: List[Float64]
    var concrete02_epsr: List[Float64]
    var concrete02_sigmr: List[Float64]
    var steel01_nonlinear_indices: List[Int]
    var concrete01_nonlinear_indices: List[Int]
    var steel02_nonlinear_indices: List[Int]
    var steel02_family_position_by_nonlinear_index: List[Int]
    var steel02_count: Int
    var steel02_padded_count: Int
    var steel02_instance_stride: Int
    var concrete02_nonlinear_indices: List[Int]
    var concrete02_family_position_by_nonlinear_index: List[Int]
    var concrete02_count: Int
    var concrete02_padded_count: Int
    var concrete02_instance_stride: Int
    var flat_history: FlatFiberHistory
    var flat_index_by_nonlinear_index: List[Int]
    var fallback_nonlinear_indices: List[Int]
    var other_nonlinear_indices: List[Int]
    # FiberSection2dThermal remembers the last applied thermal elongation
    # independently of the mechanical strain at material commit.
    var thermal_elongation: List[Float64]
    var runtime_other_states: FiberFallbackPoints
    var axial_equilibrium: List[AxialEquilibriumPoint]
    var trial_response: List[FiberTrialResponse[FiberSection2dResponse, 2]]
    var runtime_state_offset_base: Int
    var track_beam_energy: Bool
    var track_fiber_energy: Bool
    var runtime_work: List[Float64]
    var runtime_state_count: Int
    var runtime_s2_state_count: Int
    var runtime_c2_state_count: Int
    var runtime_energy: List[Float64]
    var runtime_eps_c: List[Float64]
    var runtime_sig_c: List[Float64]
    var runtime_tangent_c: List[Float64]
    var runtime_eps_p_c: List[Float64]
    var runtime_alpha_c: List[Float64]
    var runtime_eps_t: List[Float64]
    var runtime_sig_t: List[Float64]
    var runtime_tangent_t: List[Float64]
    var runtime_eps_p_t: List[Float64]
    var runtime_alpha_t: List[Float64]
    var runtime_min_strain_c: List[Float64]
    var runtime_end_strain_c: List[Float64]
    var runtime_unload_slope_c: List[Float64]
    var runtime_min_strain_t: List[Float64]
    var runtime_end_strain_t: List[Float64]
    var runtime_unload_slope_t: List[Float64]
    var runtime_s2_energy: List[Float64]
    var runtime_s2_eps_c: List[Float64]
    var runtime_s2_sig_c: List[Float64]
    var runtime_s2_tangent_c: List[Float64]
    var runtime_s2_epsmin_c: List[Float64]
    var runtime_s2_epsmax_c: List[Float64]
    var runtime_s2_epspl_c: List[Float64]
    var runtime_s2_epss0_c: List[Float64]
    var runtime_s2_sigs0_c: List[Float64]
    var runtime_s2_epsr_c: List[Float64]
    var runtime_s2_sigr_c: List[Float64]
    var runtime_s2_kon_c: List[Int]
    var runtime_s2_eps_t: List[Float64]
    var runtime_s2_sig_t: List[Float64]
    var runtime_s2_tangent_t: List[Float64]
    var runtime_s2_epsmin_t: List[Float64]
    var runtime_s2_epsmax_t: List[Float64]
    var runtime_s2_epspl_t: List[Float64]
    var runtime_s2_epss0_t: List[Float64]
    var runtime_s2_sigs0_t: List[Float64]
    var runtime_s2_epsr_t: List[Float64]
    var runtime_s2_sigr_t: List[Float64]
    var runtime_s2_kon_t: List[Int]
    var runtime_c2_energy: List[Float64]
    var runtime_c2_eps_c: List[Float64]
    var runtime_c2_sig_c: List[Float64]
    var runtime_c2_tangent_c: List[Float64]
    var runtime_c2_eps_t: List[Float64]
    var runtime_c2_sig_t: List[Float64]
    var runtime_c2_tangent_t: List[Float64]
    var runtime_c2_ecmin_c: List[Float64]
    var runtime_c2_dept_c: List[Float64]
    var runtime_c2_ecmin_t: List[Float64]
    var runtime_c2_dept_t: List[Float64]

    def set_elastic_rigidity(mut self, ea: Float64, ei: Float64):
        # ElasticSection2d computes diagonal flexibility from its current
        # properties, including changes made between reliability samples.
        self.elastic_rigidity = (ea, ei)
        self.initial_flex_valid = True
        self.initial_f00 = 1.0 / ea
        self.initial_f11 = 1.0 / ei

    def __init__(out self):
        self.elastic_force_points = False
        self.mixed = False
        self.mixed_points = []
        self.mixed_quadrature = BeamPointQuadrature()
        self.mixed_geom_nonlinear = False
        self.fiber_offset = 0
        self.fiber_count = 0
        self.yield_section = None
        self.hinge_yield_indices = {}
        self.yield_points = []
        self.nd_section = None
        self.recorder_sites = None
        self.reference_order = False
        self.ordered_runs = None
        self.elastic_rigidity = None
        self.y_bar = 0.0
        self.elastic_count = 0
        self.nonlinear_count = 0
        self.initial_flex_valid = False
        self.initial_f00 = 0.0
        self.initial_f01 = 0.0
        self.initial_f10 = 0.0
        self.initial_f11 = 0.0
        self.elastic_y_rel = []
        self.elastic_area = []
        self.elastic_modulus = []
        self.elastic_def_index = []
        self.nonlinear_y_rel = []
        self.nonlinear_area = []
        self.nonlinear_def_index = []
        self.nonlinear_mat_defs = []
        self.steel02_y_rel = []
        self.steel02_area = []
        self.steel02_mat_defs = []
        self.steel02_single_definition = False
        self.steel02_single_mat_def = UniMaterialDef()
        self.steel02_group_offsets = []
        self.steel02_group_counts = []
        self.steel02_group_padded_counts = []
        self.steel02_group_mat_defs = []
        self.steel02_fy = []
        self.steel02_e0 = []
        self.steel02_b = []
        self.steel02_r0 = []
        self.steel02_cr1 = []
        self.steel02_cr2 = []
        self.steel02_a1 = []
        self.steel02_a2 = []
        self.steel02_a3 = []
        self.steel02_a4 = []
        self.steel02_sigini = []
        self.steel02_esh = []
        self.steel02_epsy = []
        self.steel02_sigini_over_e0 = []
        self.steel02_pos_inv_denom = []
        self.steel02_neg_inv_denom = []
        self.concrete02_y_rel = []
        self.concrete02_area = []
        self.concrete02_mat_defs = []
        self.concrete02_single_definition = False
        self.concrete02_single_mat_def = UniMaterialDef()
        self.concrete02_group_offsets = []
        self.concrete02_group_counts = []
        self.concrete02_group_padded_counts = []
        self.concrete02_group_mat_defs = []
        self.concrete02_fc = []
        self.concrete02_epsc0 = []
        self.concrete02_fcu = []
        self.concrete02_epscu = []
        self.concrete02_rat = []
        self.concrete02_ft = []
        self.concrete02_ets = []
        self.concrete02_ec0 = []
        self.concrete02_eps0 = []
        self.concrete02_epsu = []
        self.concrete02_epsr = []
        self.concrete02_sigmr = []
        self.steel01_nonlinear_indices = []
        self.concrete01_nonlinear_indices = []
        self.steel02_nonlinear_indices = []
        self.steel02_family_position_by_nonlinear_index = []
        self.steel02_count = 0
        self.steel02_padded_count = 0
        self.steel02_instance_stride = 0
        self.concrete02_nonlinear_indices = []
        self.concrete02_family_position_by_nonlinear_index = []
        self.concrete02_count = 0
        self.concrete02_padded_count = 0
        self.concrete02_instance_stride = 0
        self.flat_history = FlatFiberHistory()
        self.flat_index_by_nonlinear_index = []
        self.fallback_nonlinear_indices = []
        self.other_nonlinear_indices = []
        self.runtime_other_states = FiberFallbackPoints()
        self.axial_equilibrium = []
        self.thermal_elongation = []
        self.trial_response = []
        self.runtime_state_offset_base = 0
        self.track_beam_energy = True
        self.track_fiber_energy = True
        self.runtime_work = []
        self.runtime_state_count = 0
        self.runtime_s2_state_count = 0
        self.runtime_c2_state_count = 0
        self.runtime_energy = []
        self.runtime_eps_c = []
        self.runtime_sig_c = []
        self.runtime_tangent_c = []
        self.runtime_eps_p_c = []
        self.runtime_alpha_c = []
        self.runtime_eps_t = []
        self.runtime_sig_t = []
        self.runtime_tangent_t = []
        self.runtime_eps_p_t = []
        self.runtime_alpha_t = []
        self.runtime_min_strain_c = []
        self.runtime_end_strain_c = []
        self.runtime_unload_slope_c = []
        self.runtime_min_strain_t = []
        self.runtime_end_strain_t = []
        self.runtime_unload_slope_t = []
        self.runtime_s2_energy = []
        self.runtime_s2_eps_c = []
        self.runtime_s2_sig_c = []
        self.runtime_s2_tangent_c = []
        self.runtime_s2_epsmin_c = []
        self.runtime_s2_epsmax_c = []
        self.runtime_s2_epspl_c = []
        self.runtime_s2_epss0_c = []
        self.runtime_s2_sigs0_c = []
        self.runtime_s2_epsr_c = []
        self.runtime_s2_sigr_c = []
        self.runtime_s2_kon_c = []
        self.runtime_s2_eps_t = []
        self.runtime_s2_sig_t = []
        self.runtime_s2_tangent_t = []
        self.runtime_s2_epsmin_t = []
        self.runtime_s2_epsmax_t = []
        self.runtime_s2_epspl_t = []
        self.runtime_s2_epss0_t = []
        self.runtime_s2_sigs0_t = []
        self.runtime_s2_epsr_t = []
        self.runtime_s2_sigr_t = []
        self.runtime_s2_kon_t = []
        self.runtime_c2_energy = []
        self.runtime_c2_eps_c = []
        self.runtime_c2_sig_c = []
        self.runtime_c2_tangent_c = []
        self.runtime_c2_eps_t = []
        self.runtime_c2_sig_t = []
        self.runtime_c2_tangent_t = []
        self.runtime_c2_ecmin_c = []
        self.runtime_c2_dept_c = []
        self.runtime_c2_ecmin_t = []
        self.runtime_c2_dept_t = []

    def __init__(out self, fiber_offset: Int, fiber_count: Int, y_bar: Float64):
        self.elastic_force_points = False
        self.mixed = False
        self.mixed_points = []
        self.mixed_quadrature = BeamPointQuadrature()
        self.mixed_geom_nonlinear = False
        self.fiber_offset = fiber_offset
        self.fiber_count = fiber_count
        self.yield_section = None
        self.hinge_yield_indices = {}
        self.yield_points = []
        self.nd_section = None
        self.recorder_sites = None
        self.reference_order = False
        self.ordered_runs = None
        self.elastic_rigidity = None
        self.y_bar = y_bar
        self.elastic_count = 0
        self.nonlinear_count = 0
        self.initial_flex_valid = False
        self.initial_f00 = 0.0
        self.initial_f01 = 0.0
        self.initial_f10 = 0.0
        self.initial_f11 = 0.0
        self.elastic_y_rel = []
        self.elastic_area = []
        self.elastic_modulus = []
        self.elastic_def_index = []
        self.nonlinear_y_rel = []
        self.nonlinear_area = []
        self.nonlinear_def_index = []
        self.nonlinear_mat_defs = []
        self.steel02_y_rel = []
        self.steel02_area = []
        self.steel02_mat_defs = []
        self.steel02_single_definition = False
        self.steel02_single_mat_def = UniMaterialDef()
        self.steel02_group_offsets = []
        self.steel02_group_counts = []
        self.steel02_group_padded_counts = []
        self.steel02_group_mat_defs = []
        self.steel02_fy = []
        self.steel02_e0 = []
        self.steel02_b = []
        self.steel02_r0 = []
        self.steel02_cr1 = []
        self.steel02_cr2 = []
        self.steel02_a1 = []
        self.steel02_a2 = []
        self.steel02_a3 = []
        self.steel02_a4 = []
        self.steel02_sigini = []
        self.steel02_esh = []
        self.steel02_epsy = []
        self.steel02_sigini_over_e0 = []
        self.steel02_pos_inv_denom = []
        self.steel02_neg_inv_denom = []
        self.concrete02_y_rel = []
        self.concrete02_area = []
        self.concrete02_mat_defs = []
        self.concrete02_single_definition = False
        self.concrete02_single_mat_def = UniMaterialDef()
        self.concrete02_group_offsets = []
        self.concrete02_group_counts = []
        self.concrete02_group_padded_counts = []
        self.concrete02_group_mat_defs = []
        self.concrete02_fc = []
        self.concrete02_epsc0 = []
        self.concrete02_fcu = []
        self.concrete02_epscu = []
        self.concrete02_rat = []
        self.concrete02_ft = []
        self.concrete02_ets = []
        self.concrete02_ec0 = []
        self.concrete02_eps0 = []
        self.concrete02_epsu = []
        self.concrete02_epsr = []
        self.concrete02_sigmr = []
        self.steel01_nonlinear_indices = []
        self.concrete01_nonlinear_indices = []
        self.steel02_nonlinear_indices = []
        self.steel02_family_position_by_nonlinear_index = []
        self.steel02_count = 0
        self.steel02_padded_count = 0
        self.steel02_instance_stride = 0
        self.concrete02_nonlinear_indices = []
        self.concrete02_family_position_by_nonlinear_index = []
        self.concrete02_count = 0
        self.concrete02_padded_count = 0
        self.concrete02_instance_stride = 0
        self.flat_history = FlatFiberHistory()
        self.flat_index_by_nonlinear_index = []
        self.fallback_nonlinear_indices = []
        self.other_nonlinear_indices = []
        self.runtime_other_states = FiberFallbackPoints()
        self.axial_equilibrium = []
        self.thermal_elongation = []
        self.trial_response = []
        self.runtime_state_offset_base = 0
        self.track_beam_energy = True
        self.track_fiber_energy = True
        self.runtime_work = []
        self.runtime_state_count = 0
        self.runtime_s2_state_count = 0
        self.runtime_c2_state_count = 0
        self.runtime_energy = []
        self.runtime_eps_c = []
        self.runtime_sig_c = []
        self.runtime_tangent_c = []
        self.runtime_eps_p_c = []
        self.runtime_alpha_c = []
        self.runtime_eps_t = []
        self.runtime_sig_t = []
        self.runtime_tangent_t = []
        self.runtime_eps_p_t = []
        self.runtime_alpha_t = []
        self.runtime_min_strain_c = []
        self.runtime_end_strain_c = []
        self.runtime_unload_slope_c = []
        self.runtime_min_strain_t = []
        self.runtime_end_strain_t = []
        self.runtime_unload_slope_t = []
        self.runtime_s2_energy = []
        self.runtime_s2_eps_c = []
        self.runtime_s2_sig_c = []
        self.runtime_s2_tangent_c = []
        self.runtime_s2_epsmin_c = []
        self.runtime_s2_epsmax_c = []
        self.runtime_s2_epspl_c = []
        self.runtime_s2_epss0_c = []
        self.runtime_s2_sigs0_c = []
        self.runtime_s2_epsr_c = []
        self.runtime_s2_sigr_c = []
        self.runtime_s2_kon_c = []
        self.runtime_s2_eps_t = []
        self.runtime_s2_sig_t = []
        self.runtime_s2_tangent_t = []
        self.runtime_s2_epsmin_t = []
        self.runtime_s2_epsmax_t = []
        self.runtime_s2_epspl_t = []
        self.runtime_s2_epss0_t = []
        self.runtime_s2_sigs0_t = []
        self.runtime_s2_epsr_t = []
        self.runtime_s2_sigr_t = []
        self.runtime_s2_kon_t = []
        self.runtime_c2_energy = []
        self.runtime_c2_eps_c = []
        self.runtime_c2_sig_c = []
        self.runtime_c2_tangent_c = []
        self.runtime_c2_eps_t = []
        self.runtime_c2_sig_t = []
        self.runtime_c2_tangent_t = []
        self.runtime_c2_ecmin_c = []
        self.runtime_c2_dept_c = []
        self.runtime_c2_ecmin_t = []
        self.runtime_c2_dept_t = []

    def __init__(out self, *, copy: Self):
        self.elastic_force_points = copy.elastic_force_points
        self.mixed = copy.mixed
        self.mixed_points = copy.mixed_points.copy()
        self.mixed_quadrature = copy.mixed_quadrature
        self.mixed_geom_nonlinear = copy.mixed_geom_nonlinear
        self.fiber_offset = copy.fiber_offset
        self.fiber_count = copy.fiber_count
        self.yield_section = copy.yield_section
        self.hinge_yield_indices = copy.hinge_yield_indices.copy()
        self.yield_points = copy.yield_points.copy()
        self.nd_section = copy.nd_section
        self.recorder_sites = copy.recorder_sites
        self.reference_order = copy.reference_order
        self.ordered_runs = copy.ordered_runs
        self.elastic_rigidity = copy.elastic_rigidity
        self.y_bar = copy.y_bar
        self.elastic_count = copy.elastic_count
        self.nonlinear_count = copy.nonlinear_count
        self.initial_flex_valid = copy.initial_flex_valid
        self.initial_f00 = copy.initial_f00
        self.initial_f01 = copy.initial_f01
        self.initial_f10 = copy.initial_f10
        self.initial_f11 = copy.initial_f11
        self.elastic_y_rel = copy.elastic_y_rel.copy()
        self.elastic_area = copy.elastic_area.copy()
        self.elastic_modulus = copy.elastic_modulus.copy()
        self.elastic_def_index = copy.elastic_def_index.copy()
        self.nonlinear_y_rel = copy.nonlinear_y_rel.copy()
        self.nonlinear_area = copy.nonlinear_area.copy()
        self.nonlinear_def_index = copy.nonlinear_def_index.copy()
        self.nonlinear_mat_defs = copy.nonlinear_mat_defs.copy()
        self.steel02_y_rel = copy.steel02_y_rel.copy()
        self.steel02_area = copy.steel02_area.copy()
        self.steel02_mat_defs = copy.steel02_mat_defs.copy()
        self.steel02_single_definition = copy.steel02_single_definition
        self.steel02_single_mat_def = copy.steel02_single_mat_def
        self.steel02_group_offsets = copy.steel02_group_offsets.copy()
        self.steel02_group_counts = copy.steel02_group_counts.copy()
        self.steel02_group_padded_counts = copy.steel02_group_padded_counts.copy()
        self.steel02_group_mat_defs = copy.steel02_group_mat_defs.copy()
        self.steel02_fy = copy.steel02_fy.copy()
        self.steel02_e0 = copy.steel02_e0.copy()
        self.steel02_b = copy.steel02_b.copy()
        self.steel02_r0 = copy.steel02_r0.copy()
        self.steel02_cr1 = copy.steel02_cr1.copy()
        self.steel02_cr2 = copy.steel02_cr2.copy()
        self.steel02_a1 = copy.steel02_a1.copy()
        self.steel02_a2 = copy.steel02_a2.copy()
        self.steel02_a3 = copy.steel02_a3.copy()
        self.steel02_a4 = copy.steel02_a4.copy()
        self.steel02_sigini = copy.steel02_sigini.copy()
        self.steel02_esh = copy.steel02_esh.copy()
        self.steel02_epsy = copy.steel02_epsy.copy()
        self.steel02_sigini_over_e0 = copy.steel02_sigini_over_e0.copy()
        self.steel02_pos_inv_denom = copy.steel02_pos_inv_denom.copy()
        self.steel02_neg_inv_denom = copy.steel02_neg_inv_denom.copy()
        self.concrete02_y_rel = copy.concrete02_y_rel.copy()
        self.concrete02_area = copy.concrete02_area.copy()
        self.concrete02_mat_defs = copy.concrete02_mat_defs.copy()
        self.concrete02_single_definition = copy.concrete02_single_definition
        self.concrete02_single_mat_def = copy.concrete02_single_mat_def
        self.concrete02_group_offsets = copy.concrete02_group_offsets.copy()
        self.concrete02_group_counts = copy.concrete02_group_counts.copy()
        self.concrete02_group_padded_counts = copy.concrete02_group_padded_counts.copy()
        self.concrete02_group_mat_defs = copy.concrete02_group_mat_defs.copy()
        self.concrete02_fc = copy.concrete02_fc.copy()
        self.concrete02_epsc0 = copy.concrete02_epsc0.copy()
        self.concrete02_fcu = copy.concrete02_fcu.copy()
        self.concrete02_epscu = copy.concrete02_epscu.copy()
        self.concrete02_rat = copy.concrete02_rat.copy()
        self.concrete02_ft = copy.concrete02_ft.copy()
        self.concrete02_ets = copy.concrete02_ets.copy()
        self.concrete02_ec0 = copy.concrete02_ec0.copy()
        self.concrete02_eps0 = copy.concrete02_eps0.copy()
        self.concrete02_epsu = copy.concrete02_epsu.copy()
        self.concrete02_epsr = copy.concrete02_epsr.copy()
        self.concrete02_sigmr = copy.concrete02_sigmr.copy()
        self.steel01_nonlinear_indices = copy.steel01_nonlinear_indices.copy()
        self.concrete01_nonlinear_indices = copy.concrete01_nonlinear_indices.copy()
        self.steel02_nonlinear_indices = copy.steel02_nonlinear_indices.copy()
        self.steel02_family_position_by_nonlinear_index = (
            copy.steel02_family_position_by_nonlinear_index.copy()
        )
        self.steel02_count = copy.steel02_count
        self.steel02_padded_count = copy.steel02_padded_count
        self.steel02_instance_stride = copy.steel02_instance_stride
        self.concrete02_nonlinear_indices = copy.concrete02_nonlinear_indices.copy()
        self.concrete02_family_position_by_nonlinear_index = (
            copy.concrete02_family_position_by_nonlinear_index.copy()
        )
        self.concrete02_count = copy.concrete02_count
        self.concrete02_padded_count = copy.concrete02_padded_count
        self.concrete02_instance_stride = copy.concrete02_instance_stride
        self.flat_history = copy.flat_history
        self.flat_index_by_nonlinear_index = copy.flat_index_by_nonlinear_index.copy()
        self.fallback_nonlinear_indices = copy.fallback_nonlinear_indices.copy()
        self.other_nonlinear_indices = copy.other_nonlinear_indices.copy()
        self.runtime_other_states = copy.runtime_other_states
        self.axial_equilibrium = copy.axial_equilibrium.copy()
        self.thermal_elongation = copy.thermal_elongation.copy()
        self.trial_response = copy.trial_response.copy()
        self.runtime_state_offset_base = copy.runtime_state_offset_base
        self.track_beam_energy = copy.track_beam_energy
        self.track_fiber_energy = copy.track_fiber_energy
        self.runtime_work = copy.runtime_work.copy()
        self.runtime_state_count = copy.runtime_state_count
        self.runtime_s2_state_count = copy.runtime_s2_state_count
        self.runtime_c2_state_count = copy.runtime_c2_state_count
        self.runtime_energy = copy.runtime_energy.copy()
        self.runtime_eps_c = copy.runtime_eps_c.copy()
        self.runtime_sig_c = copy.runtime_sig_c.copy()
        self.runtime_tangent_c = copy.runtime_tangent_c.copy()
        self.runtime_eps_p_c = copy.runtime_eps_p_c.copy()
        self.runtime_alpha_c = copy.runtime_alpha_c.copy()
        self.runtime_eps_t = copy.runtime_eps_t.copy()
        self.runtime_sig_t = copy.runtime_sig_t.copy()
        self.runtime_tangent_t = copy.runtime_tangent_t.copy()
        self.runtime_eps_p_t = copy.runtime_eps_p_t.copy()
        self.runtime_alpha_t = copy.runtime_alpha_t.copy()
        self.runtime_min_strain_c = copy.runtime_min_strain_c.copy()
        self.runtime_end_strain_c = copy.runtime_end_strain_c.copy()
        self.runtime_unload_slope_c = copy.runtime_unload_slope_c.copy()
        self.runtime_min_strain_t = copy.runtime_min_strain_t.copy()
        self.runtime_end_strain_t = copy.runtime_end_strain_t.copy()
        self.runtime_unload_slope_t = copy.runtime_unload_slope_t.copy()
        self.runtime_s2_energy = copy.runtime_s2_energy.copy()
        self.runtime_s2_eps_c = copy.runtime_s2_eps_c.copy()
        self.runtime_s2_sig_c = copy.runtime_s2_sig_c.copy()
        self.runtime_s2_tangent_c = copy.runtime_s2_tangent_c.copy()
        self.runtime_s2_epsmin_c = copy.runtime_s2_epsmin_c.copy()
        self.runtime_s2_epsmax_c = copy.runtime_s2_epsmax_c.copy()
        self.runtime_s2_epspl_c = copy.runtime_s2_epspl_c.copy()
        self.runtime_s2_epss0_c = copy.runtime_s2_epss0_c.copy()
        self.runtime_s2_sigs0_c = copy.runtime_s2_sigs0_c.copy()
        self.runtime_s2_epsr_c = copy.runtime_s2_epsr_c.copy()
        self.runtime_s2_sigr_c = copy.runtime_s2_sigr_c.copy()
        self.runtime_s2_kon_c = copy.runtime_s2_kon_c.copy()
        self.runtime_s2_eps_t = copy.runtime_s2_eps_t.copy()
        self.runtime_s2_sig_t = copy.runtime_s2_sig_t.copy()
        self.runtime_s2_tangent_t = copy.runtime_s2_tangent_t.copy()
        self.runtime_s2_epsmin_t = copy.runtime_s2_epsmin_t.copy()
        self.runtime_s2_epsmax_t = copy.runtime_s2_epsmax_t.copy()
        self.runtime_s2_epspl_t = copy.runtime_s2_epspl_t.copy()
        self.runtime_s2_epss0_t = copy.runtime_s2_epss0_t.copy()
        self.runtime_s2_sigs0_t = copy.runtime_s2_sigs0_t.copy()
        self.runtime_s2_epsr_t = copy.runtime_s2_epsr_t.copy()
        self.runtime_s2_sigr_t = copy.runtime_s2_sigr_t.copy()
        self.runtime_s2_kon_t = copy.runtime_s2_kon_t.copy()
        self.runtime_c2_energy = copy.runtime_c2_energy.copy()
        self.runtime_c2_eps_c = copy.runtime_c2_eps_c.copy()
        self.runtime_c2_sig_c = copy.runtime_c2_sig_c.copy()
        self.runtime_c2_tangent_c = copy.runtime_c2_tangent_c.copy()
        self.runtime_c2_eps_t = copy.runtime_c2_eps_t.copy()
        self.runtime_c2_sig_t = copy.runtime_c2_sig_t.copy()
        self.runtime_c2_tangent_t = copy.runtime_c2_tangent_t.copy()
        self.runtime_c2_ecmin_c = copy.runtime_c2_ecmin_c.copy()
        self.runtime_c2_dept_c = copy.runtime_c2_dept_c.copy()
        self.runtime_c2_ecmin_t = copy.runtime_c2_ecmin_t.copy()
        self.runtime_c2_dept_t = copy.runtime_c2_dept_t.copy()


struct AxialEquilibriumPoint(Defaultable, ImplicitlyCopyable, Movable):
    var tolerance: Float64
    var iterations: Int
    var trial_basic: SIMD[DType.float64, 4]
    var committed_basic: SIMD[DType.float64, 4]
    var trial_eps: Float64
    var committed_eps: Float64
    var trial_curvature: Float64
    var committed_curvature: Float64
    var result: FiberSection2dResponse
    var committed_result: FiberSection2dResponse

    def __init__(out self):
        self.tolerance = 0.0
        self.iterations = 0
        self.trial_basic = 0.0
        self.committed_basic = 0.0
        self.trial_eps = 0.0
        self.committed_eps = 0.0
        self.trial_curvature = 0.0
        self.committed_curvature = 0.0
        self.result = FiberSection2dResponse()
        self.committed_result = FiberSection2dResponse()

    def commit(mut self):
        self.committed_basic = self.trial_basic
        self.committed_eps = self.trial_eps
        self.committed_curvature = self.trial_curvature
        self.committed_result = self.result

    def revert(mut self):
        self.trial_basic = self.committed_basic
        self.trial_eps = self.committed_eps
        self.trial_curvature = self.committed_curvature
        self.result = self.committed_result


struct FiberSection2dResponse(Defaultable, ImplicitlyCopyable, Movable):
    var axial_force: Float64
    var moment_z: Float64
    var k11: Float64
    var k12: Float64
    var k22: Float64

    def __init__(out self):
        self.axial_force = 0.0
        self.moment_z = 0.0
        self.k11 = 0.0
        self.k12 = 0.0
        self.k22 = 0.0

    def __init__(
        out self,
        axial_force: Float64,
        moment_z: Float64,
        k11: Float64,
        k12: Float64,
        k22: Float64,
    ):
        self.axial_force = axial_force
        self.moment_z = moment_z
        self.k11 = k11
        self.k12 = k12
        self.k22 = k22


comptime FIBER_SECTION2D_BATCH_FLAG_PREDICTOR: Int = 1
comptime FIBER_SECTION2D_BATCH_FLAG_CORRECTOR: Int = 2
comptime FIBER_SECTION2D_BATCH_FLAG_RETRY: Int = 4
comptime FIBER_SECTION2D_BATCH_FLAG_CONVERGED: Int = 8


struct FiberSection2dBatchPoint(Defaultable, ImplicitlyCopyable, Movable):
    var section_def_index: Int
    var section_state_offset: Int
    var section_state_count: Int
    var eps0: Float64
    var kappa: Float64
    var lagged_axial_force: Float64
    var lagged_moment_z: Float64
    var lagged_f00: Float64
    var lagged_f01: Float64
    var lagged_f11: Float64
    var flags: Int

    def __init__(out self):
        self.section_def_index = -1
        self.section_state_offset = 0
        self.section_state_count = 0
        self.eps0 = 0.0
        self.kappa = 0.0
        self.lagged_axial_force = 0.0
        self.lagged_moment_z = 0.0
        self.lagged_f00 = 0.0
        self.lagged_f01 = 0.0
        self.lagged_f11 = 0.0
        self.flags = 0

    def __init__(
        out self,
        section_def_index: Int,
        section_state_offset: Int,
        section_state_count: Int,
        eps0: Float64,
        kappa: Float64,
        lagged_axial_force: Float64,
        lagged_moment_z: Float64,
        lagged_f00: Float64,
        lagged_f01: Float64,
        lagged_f11: Float64,
        flags: Int,
    ):
        self.section_def_index = section_def_index
        self.section_state_offset = section_state_offset
        self.section_state_count = section_state_count
        self.eps0 = eps0
        self.kappa = kappa
        self.lagged_axial_force = lagged_axial_force
        self.lagged_moment_z = lagged_moment_z
        self.lagged_f00 = lagged_f00
        self.lagged_f01 = lagged_f01
        self.lagged_f11 = lagged_f11
        self.flags = flags


struct FiberSection2dBatchResult(Defaultable, ImplicitlyCopyable, Movable):
    var response: FiberSection2dResponse
    var flexibility_valid: Bool
    var f00: Float64
    var f01: Float64
    var f10: Float64
    var f11: Float64

    def __init__(out self):
        self.response = FiberSection2dResponse()
        self.flexibility_valid = False
        self.f00 = 0.0
        self.f01 = 0.0
        self.f10 = 0.0
        self.f11 = 0.0

    def __init__(
        out self,
        response: FiberSection2dResponse,
        flexibility_valid: Bool,
        f00: Float64,
        f01: Float64,
        f11: Float64,
    ):
        self.response = response
        self.flexibility_valid = flexibility_valid
        self.f00 = f00
        self.f01 = f01
        self.f10 = f01
        self.f11 = f11


struct FiberSection2dBatchProfile(Defaultable, ImplicitlyCopyable, Movable):
    var batches_total: Int
    var homogeneous_batches: Int
    var irregular_batches: Int
    var scalar_fallback_batches: Int
    var section_point_evals: Int
    var section_point_reevals: Int
    var predictor_points: Int
    var corrector_points: Int
    var retry_points: Int
    var converged_points: Int
    var batch_hist_1: Int
    var batch_hist_2_4: Int
    var batch_hist_5_8: Int
    var batch_hist_9_plus: Int
    var traced_force_beam_elements: Int
    var traced_integration_points: Int
    var traced_fibers_total: Int
    var traced_max_fibers_per_section: Int
    var traced_elastic_fibers: Int
    var traced_nonlinear_fibers: Int
    var traced_elastic_material_points: Int
    var traced_steel01_material_points: Int
    var traced_concrete01_material_points: Int
    var traced_steel02_material_points: Int
    var traced_concrete02_material_points: Int
    var traced_other_material_points: Int

    def __init__(out self):
        self.batches_total = 0
        self.homogeneous_batches = 0
        self.irregular_batches = 0
        self.scalar_fallback_batches = 0
        self.section_point_evals = 0
        self.section_point_reevals = 0
        self.predictor_points = 0
        self.corrector_points = 0
        self.retry_points = 0
        self.converged_points = 0
        self.batch_hist_1 = 0
        self.batch_hist_2_4 = 0
        self.batch_hist_5_8 = 0
        self.batch_hist_9_plus = 0
        self.traced_force_beam_elements = 0
        self.traced_integration_points = 0
        self.traced_fibers_total = 0
        self.traced_max_fibers_per_section = 0
        self.traced_elastic_fibers = 0
        self.traced_nonlinear_fibers = 0
        self.traced_elastic_material_points = 0
        self.traced_steel01_material_points = 0
        self.traced_concrete01_material_points = 0
        self.traced_steel02_material_points = 0
        self.traced_concrete02_material_points = 0
        self.traced_other_material_points = 0


def fiber_section2d_batch_profile_reset(mut profile: FiberSection2dBatchProfile):
    profile = FiberSection2dBatchProfile()


def _fiber_section2d_batch_profile_note_batch_size(
    batch_size: Int, mut profile: FiberSection2dBatchProfile
):
    profile.batches_total += 1
    if batch_size <= 1:
        profile.batch_hist_1 += 1
    elif batch_size <= 4:
        profile.batch_hist_2_4 += 1
    elif batch_size <= 8:
        profile.batch_hist_5_8 += 1
    else:
        profile.batch_hist_9_plus += 1


def fiber_section2d_batch_profile_note_definition(
    sec_def: FiberSection2dDef,
    num_section_points: Int,
    mut profile: FiberSection2dBatchProfile,
):
    if num_section_points <= 0:
        return
    profile.traced_force_beam_elements += 1
    profile.traced_integration_points += num_section_points
    profile.traced_fibers_total += num_section_points * sec_def.fiber_count
    profile.traced_elastic_fibers += num_section_points * sec_def.elastic_count
    profile.traced_nonlinear_fibers += num_section_points * sec_def.nonlinear_count
    if sec_def.fiber_count > profile.traced_max_fibers_per_section:
        profile.traced_max_fibers_per_section = sec_def.fiber_count
    profile.traced_elastic_material_points += num_section_points * sec_def.elastic_count
    for i in range(sec_def.nonlinear_count):
        var mat_type = sec_def.nonlinear_mat_defs[i].mat_type
        if mat_type == UniMaterialTypeTag.Steel01:
            profile.traced_steel01_material_points += num_section_points
        elif mat_type == UniMaterialTypeTag.Concrete01:
            profile.traced_concrete01_material_points += num_section_points
        elif mat_type == UniMaterialTypeTag.Steel02:
            profile.traced_steel02_material_points += num_section_points
        elif mat_type == UniMaterialTypeTag.Concrete02:
            profile.traced_concrete02_material_points += num_section_points
        else:
            profile.traced_other_material_points += num_section_points


def _fiber_section2d_batch_profile_note_flags(flags: Int, mut profile: FiberSection2dBatchProfile):
    if flags & FIBER_SECTION2D_BATCH_FLAG_PREDICTOR != 0:
        profile.predictor_points += 1
    if flags & FIBER_SECTION2D_BATCH_FLAG_CORRECTOR != 0:
        profile.corrector_points += 1
        profile.section_point_reevals += 1
    if flags & FIBER_SECTION2D_BATCH_FLAG_RETRY != 0:
        profile.retry_points += 1
        profile.section_point_reevals += 1
    if flags & FIBER_SECTION2D_BATCH_FLAG_CONVERGED != 0:
        profile.converged_points += 1


@always_inline
def _fiber_section2d_runtime_local_offset(
    sec_def: FiberSection2dDef, section_state_offset: Int, section_state_count: Int
) -> Int:
    if section_state_count != sec_def.fiber_count:
        abort("FiberSection2d section state count mismatch")
    var local_offset = section_state_offset - sec_def.runtime_state_offset_base
    if local_offset < 0 or local_offset + section_state_count > sec_def.runtime_state_count:
        abort("FiberSection2d section states out of range")
    return local_offset


def _fiber_section2d_runtime_ensure_capacity(mut sec_def: FiberSection2dDef, new_count: Int):
    resize_huge(sec_def.runtime_energy, new_count, 0.0)
    resize_huge(sec_def.runtime_eps_c, new_count, 0.0)
    resize_huge(sec_def.runtime_sig_c, new_count, 0.0)
    resize_huge(sec_def.runtime_tangent_c, new_count, 0.0)
    resize_huge(sec_def.runtime_eps_p_c, new_count, 0.0)
    resize_huge(sec_def.runtime_alpha_c, new_count, 0.0)
    resize_huge(sec_def.runtime_eps_t, new_count, 0.0)
    resize_huge(sec_def.runtime_sig_t, new_count, 0.0)
    resize_huge(sec_def.runtime_tangent_t, new_count, 0.0)
    resize_huge(sec_def.runtime_eps_p_t, new_count, 0.0)
    resize_huge(sec_def.runtime_alpha_t, new_count, 0.0)
    resize_huge(sec_def.runtime_min_strain_c, new_count, 0.0)
    resize_huge(sec_def.runtime_end_strain_c, new_count, 0.0)
    resize_huge(sec_def.runtime_unload_slope_c, new_count, 0.0)
    resize_huge(sec_def.runtime_min_strain_t, new_count, 0.0)
    resize_huge(sec_def.runtime_end_strain_t, new_count, 0.0)
    resize_huge(sec_def.runtime_unload_slope_t, new_count, 0.0)


def _fiber_section2d_runtime_ensure_steel02_capacity(
    mut sec_def: FiberSection2dDef, new_count: Int
):
    resize_huge(sec_def.runtime_s2_energy, new_count, 0.0)
    resize_huge(sec_def.runtime_s2_eps_c, new_count, 0.0)
    resize_huge(sec_def.runtime_s2_sig_c, new_count, 0.0)
    resize_huge(sec_def.runtime_s2_tangent_c, new_count, 0.0)
    resize_huge(sec_def.runtime_s2_epsmin_c, new_count, 0.0)
    resize_huge(sec_def.runtime_s2_epsmax_c, new_count, 0.0)
    resize_huge(sec_def.runtime_s2_epspl_c, new_count, 0.0)
    resize_huge(sec_def.runtime_s2_epss0_c, new_count, 0.0)
    resize_huge(sec_def.runtime_s2_sigs0_c, new_count, 0.0)
    resize_huge(sec_def.runtime_s2_epsr_c, new_count, 0.0)
    resize_huge(sec_def.runtime_s2_sigr_c, new_count, 0.0)
    resize_huge(sec_def.runtime_s2_kon_c, new_count, 0)
    resize_huge(sec_def.runtime_s2_eps_t, new_count, 0.0)
    resize_huge(sec_def.runtime_s2_sig_t, new_count, 0.0)
    resize_huge(sec_def.runtime_s2_tangent_t, new_count, 0.0)
    resize_huge(sec_def.runtime_s2_epsmin_t, new_count, 0.0)
    resize_huge(sec_def.runtime_s2_epsmax_t, new_count, 0.0)
    resize_huge(sec_def.runtime_s2_epspl_t, new_count, 0.0)
    resize_huge(sec_def.runtime_s2_epss0_t, new_count, 0.0)
    resize_huge(sec_def.runtime_s2_sigs0_t, new_count, 0.0)
    resize_huge(sec_def.runtime_s2_epsr_t, new_count, 0.0)
    resize_huge(sec_def.runtime_s2_sigr_t, new_count, 0.0)
    resize_huge(sec_def.runtime_s2_kon_t, new_count, 0)


def _fiber_section2d_runtime_ensure_concrete02_capacity(
    mut sec_def: FiberSection2dDef, new_count: Int
):
    resize_huge(sec_def.runtime_c2_energy, new_count, 0.0)
    resize_huge(sec_def.runtime_c2_eps_c, new_count, 0.0)
    resize_huge(sec_def.runtime_c2_sig_c, new_count, 0.0)
    resize_huge(sec_def.runtime_c2_tangent_c, new_count, 0.0)
    resize_huge(sec_def.runtime_c2_eps_t, new_count, 0.0)
    resize_huge(sec_def.runtime_c2_sig_t, new_count, 0.0)
    resize_huge(sec_def.runtime_c2_tangent_t, new_count, 0.0)
    resize_huge(sec_def.runtime_c2_ecmin_c, new_count, 0.0)
    resize_huge(sec_def.runtime_c2_dept_c, new_count, 0.0)
    resize_huge(sec_def.runtime_c2_ecmin_t, new_count, 0.0)
    resize_huge(sec_def.runtime_c2_dept_t, new_count, 0.0)


def _fiber_section2d_runtime_init_slot(
    mut sec_def: FiberSection2dDef, slot: Int, mat_def: UniMaterialDef
):
    var state = UniMaterialState(mat_def)
    sec_def.runtime_eps_c[slot] = state.eps_c
    sec_def.runtime_sig_c[slot] = state.sig_c
    sec_def.runtime_tangent_c[slot] = state.tangent_c
    sec_def.runtime_eps_p_c[slot] = state.eps_p_c
    sec_def.runtime_alpha_c[slot] = state.alpha_c
    sec_def.runtime_eps_t[slot] = state.eps_t
    sec_def.runtime_sig_t[slot] = state.sig_t
    sec_def.runtime_tangent_t[slot] = state.tangent_t
    sec_def.runtime_eps_p_t[slot] = state.eps_p_t
    sec_def.runtime_alpha_t[slot] = state.alpha_t
    sec_def.runtime_min_strain_c[slot] = state.min_strain_c
    sec_def.runtime_end_strain_c[slot] = state.end_strain_c
    sec_def.runtime_unload_slope_c[slot] = state.unload_slope_c
    sec_def.runtime_min_strain_t[slot] = state.min_strain_t
    sec_def.runtime_end_strain_t[slot] = state.end_strain_t
    sec_def.runtime_unload_slope_t[slot] = state.unload_slope_t


def _fiber_section2d_runtime_init_steel02_slot(
    mut sec_def: FiberSection2dDef, slot: Int, mat_def: UniMaterialDef
):
    var state = UniMaterialState(mat_def)
    sec_def.runtime_s2_eps_c[slot] = state.eps_c
    sec_def.runtime_s2_sig_c[slot] = state.sig_c
    sec_def.runtime_s2_tangent_c[slot] = state.tangent_c
    sec_def.runtime_s2_epsmin_c[slot] = state.s2_epsmin_c
    sec_def.runtime_s2_epsmax_c[slot] = state.s2_epsmax_c
    sec_def.runtime_s2_epspl_c[slot] = state.s2_epspl_c
    sec_def.runtime_s2_epss0_c[slot] = state.s2_epss0_c
    sec_def.runtime_s2_sigs0_c[slot] = state.s2_sigs0_c
    sec_def.runtime_s2_epsr_c[slot] = state.s2_epsr_c
    sec_def.runtime_s2_sigr_c[slot] = state.s2_sigr_c
    sec_def.runtime_s2_kon_c[slot] = state.s2_kon_c
    sec_def.runtime_s2_eps_t[slot] = state.eps_t
    sec_def.runtime_s2_sig_t[slot] = state.sig_t
    sec_def.runtime_s2_tangent_t[slot] = state.tangent_t
    sec_def.runtime_s2_epsmin_t[slot] = state.s2_epsmin_t
    sec_def.runtime_s2_epsmax_t[slot] = state.s2_epsmax_t
    sec_def.runtime_s2_epspl_t[slot] = state.s2_epspl_t
    sec_def.runtime_s2_epss0_t[slot] = state.s2_epss0_t
    sec_def.runtime_s2_sigs0_t[slot] = state.s2_sigs0_t
    sec_def.runtime_s2_epsr_t[slot] = state.s2_epsr_t
    sec_def.runtime_s2_sigr_t[slot] = state.s2_sigr_t
    sec_def.runtime_s2_kon_t[slot] = state.s2_kon_t


def _fiber_section2d_runtime_init_concrete02_slot(
    mut sec_def: FiberSection2dDef, slot: Int, mat_def: UniMaterialDef
):
    var state = UniMaterialState(mat_def)
    sec_def.runtime_c2_eps_c[slot] = state.eps_c
    sec_def.runtime_c2_sig_c[slot] = state.sig_c
    sec_def.runtime_c2_tangent_c[slot] = state.tangent_c
    sec_def.runtime_c2_eps_t[slot] = state.eps_t
    sec_def.runtime_c2_sig_t[slot] = state.sig_t
    sec_def.runtime_c2_tangent_t[slot] = state.tangent_t
    sec_def.runtime_c2_ecmin_c[slot] = state.c2_ecmin_c
    sec_def.runtime_c2_dept_c[slot] = state.c2_dept_c
    sec_def.runtime_c2_ecmin_t[slot] = state.c2_ecmin_t
    sec_def.runtime_c2_dept_t[slot] = state.c2_dept_t


def fiber_section2d_runtime_alloc_instances(
    mut sec_def: FiberSection2dDef, instance_count: Int
) -> Int:
    if sec_def.yield_section:
        var offset = sec_def.runtime_state_count
        for _ in range(instance_count):
            sec_def.yield_points.append(BeamYieldPoint(sec_def.yield_section.value()))
        sec_def.runtime_state_count += instance_count
        return offset
    if sec_def.nd_section:
        return sec_def.nd_section.value().allocate(instance_count)
    if instance_count <= 0:
        return sec_def.runtime_state_offset_base + sec_def.runtime_state_count
    if sec_def.runtime_state_count == 0:
        sec_def.runtime_state_offset_base = 0
    var old_count = sec_def.runtime_state_count
    var new_count = old_count + instance_count * sec_def.fiber_count
    var old_s2_count = sec_def.runtime_s2_state_count
    var new_s2_count = old_s2_count + instance_count * sec_def.steel02_instance_stride
    var old_c2_count = sec_def.runtime_c2_state_count
    var new_c2_count = old_c2_count + instance_count * sec_def.concrete02_instance_stride
    _fiber_section2d_runtime_ensure_capacity(sec_def, new_count)
    _fiber_section2d_runtime_ensure_steel02_capacity(sec_def, new_s2_count)
    _fiber_section2d_runtime_ensure_concrete02_capacity(sec_def, new_c2_count)
    sec_def.runtime_other_states.allocate(instance_count)
    for inst in range(instance_count):
        var instance_offset = old_count + inst * sec_def.fiber_count
        var steel02_instance_offset = old_s2_count + inst * sec_def.steel02_instance_stride
        var concrete02_instance_offset = old_c2_count + inst * sec_def.concrete02_instance_stride
        for i in range(sec_def.nonlinear_count):
            var mat_def = sec_def.nonlinear_mat_defs[i]
            if sec_def.steel02_family_position_by_nonlinear_index[i] >= 0:
                var steel02_pos = sec_def.steel02_family_position_by_nonlinear_index[i]
                _fiber_section2d_runtime_init_steel02_slot(
                    sec_def, steel02_instance_offset + steel02_pos, mat_def
                )
            elif sec_def.concrete02_family_position_by_nonlinear_index[i] >= 0:
                var concrete02_pos = sec_def.concrete02_family_position_by_nonlinear_index[i]
                _fiber_section2d_runtime_init_concrete02_slot(
                    sec_def, concrete02_instance_offset + concrete02_pos, mat_def
                )
            elif sec_def.flat_index_by_nonlinear_index[i] < 0:
                _fiber_section2d_runtime_init_slot(
                    sec_def, instance_offset + sec_def.elastic_count + i, mat_def
                )
    sec_def.flat_history.allocate(old_count // sec_def.fiber_count, instance_count)
    if (
        sec_def.nonlinear_count > 0
        and sec_def.runtime_other_states.cacheable_trial()
        and sec_def.flat_history.rebuildable
    ):
        sec_def.trial_response.resize(
            new_count // sec_def.fiber_count, FiberTrialResponse[FiberSection2dResponse, 2]()
        )
    sec_def.runtime_state_count = new_count
    sec_def.runtime_s2_state_count = new_s2_count
    sec_def.runtime_c2_state_count = new_c2_count
    return sec_def.runtime_state_offset_base + old_count


@always_inline
def _fiber_section2d_runtime_apply_steel01(
    mat_def: UniMaterialDef, mut sec_def: FiberSection2dDef, slot: Int, eps: Float64
):
    # Steel01 restores the committed response before checking the strain increment.
    # Re-evaluating a committed point on the yield surface can pick the elastic tangent.
    var increment = eps - sec_def.runtime_eps_c[slot]
    if abs(increment) <= 2.220446049250313e-16:
        _fiber_section2d_revert_steel01_slot(sec_def, slot)
        return
    var Fy = mat_def.p0
    var E0 = mat_def.p1
    var b = mat_def.p2
    var strain_hardening = b * E0
    var H = strain_hardening / (1.0 - b)
    if sec_def.reference_order:
        # Steel01::determineTrialState uses the committed stress for its
        # predictor and clamps it to the two kinematic-hardening bounds.
        var predictor = sec_def.runtime_sig_c[slot] + E0 * increment
        var center = strain_hardening * eps
        var width = Fy * (1.0 - b)
        var stress = max(center - width, min(center + width, predictor))
        var elastic = abs(stress - predictor) < 2.220446049250313e-16
        var plastic_strain = sec_def.runtime_eps_p_c[slot] if elastic else eps - stress / E0
        sec_def.runtime_eps_t[slot] = eps
        sec_def.runtime_sig_t[slot] = stress
        sec_def.runtime_tangent_t[slot] = E0 if elastic else strain_hardening
        sec_def.runtime_eps_p_t[slot] = plastic_strain
        sec_def.runtime_alpha_t[slot] = H * plastic_strain
        return
    var eps_p = sec_def.runtime_eps_p_c[slot]
    var alpha = sec_def.runtime_alpha_c[slot]
    var sigma_trial = E0 * (eps - eps_p)
    var xi = sigma_trial - alpha
    var f = _abs(xi) - Fy
    sec_def.runtime_eps_t[slot] = eps
    if f <= 0.0:
        sec_def.runtime_sig_t[slot] = sigma_trial
        sec_def.runtime_tangent_t[slot] = E0
        sec_def.runtime_eps_p_t[slot] = eps_p
        sec_def.runtime_alpha_t[slot] = alpha
        return
    var dg = f / (E0 + H)
    var sgn = _sign(xi)
    sec_def.runtime_eps_p_t[slot] = eps_p + dg * sgn
    sec_def.runtime_alpha_t[slot] = alpha + H * dg * sgn
    sec_def.runtime_sig_t[slot] = sigma_trial - E0 * dg * sgn
    sec_def.runtime_tangent_t[slot] = (E0 * H) / (E0 + H)


@always_inline
def _fiber_section2d_runtime_apply_concrete01(
    mat_def: UniMaterialDef, mut sec_def: FiberSection2dDef, slot: Int, eps: Float64
):
    var fpc = mat_def.p0
    var epsc0 = mat_def.p1
    var fpcu = mat_def.p2
    var epscu = mat_def.p3
    var d_strain = eps - sec_def.runtime_eps_c[slot]
    sec_def.runtime_eps_t[slot] = eps
    if _abs(d_strain) < 2.220446049250313e-16:
        sec_def.runtime_eps_t[slot] = sec_def.runtime_eps_c[slot]
        sec_def.runtime_sig_t[slot] = sec_def.runtime_sig_c[slot]
        sec_def.runtime_tangent_t[slot] = sec_def.runtime_tangent_c[slot]
        sec_def.runtime_min_strain_t[slot] = sec_def.runtime_min_strain_c[slot]
        sec_def.runtime_end_strain_t[slot] = sec_def.runtime_end_strain_c[slot]
        sec_def.runtime_unload_slope_t[slot] = sec_def.runtime_unload_slope_c[slot]
        return
    var min_strain = sec_def.runtime_min_strain_c[slot]
    var end_strain = sec_def.runtime_end_strain_c[slot]
    var unload_slope = sec_def.runtime_unload_slope_c[slot]
    sec_def.runtime_min_strain_t[slot] = min_strain
    sec_def.runtime_end_strain_t[slot] = end_strain
    sec_def.runtime_unload_slope_t[slot] = unload_slope
    if eps > 0.0:
        sec_def.runtime_sig_t[slot] = 0.0
        sec_def.runtime_tangent_t[slot] = 0.0
        return
    var temp_stress = (
        sec_def.runtime_sig_c[slot]
        + sec_def.runtime_unload_slope_t[slot] * eps
        - sec_def.runtime_unload_slope_t[slot] * sec_def.runtime_eps_c[slot]
    )
    if eps <= sec_def.runtime_eps_c[slot]:
        var reload = _concrete01_reload(
            fpc,
            epsc0,
            fpcu,
            epscu,
            eps,
            sec_def.runtime_min_strain_t[slot],
            sec_def.runtime_end_strain_t[slot],
            sec_def.runtime_unload_slope_t[slot],
        )
        sec_def.runtime_sig_t[slot] = reload.stress
        sec_def.runtime_tangent_t[slot] = reload.tangent
        if temp_stress > sec_def.runtime_sig_t[slot]:
            sec_def.runtime_sig_t[slot] = temp_stress
            sec_def.runtime_tangent_t[slot] = sec_def.runtime_unload_slope_t[slot]
    elif temp_stress <= 0.0:
        sec_def.runtime_sig_t[slot] = temp_stress
        sec_def.runtime_tangent_t[slot] = sec_def.runtime_unload_slope_t[slot]
    else:
        sec_def.runtime_sig_t[slot] = 0.0
        sec_def.runtime_tangent_t[slot] = 0.0


@always_inline
def _fiber_section2d_runtime_apply_steel02(
    mat_def: UniMaterialDef, mut sec_def: FiberSection2dDef, slot: Int, trial_eps: Float64
):
    var trial = steel02_trial_response[True](
        mat_def,
        trial_eps,
        mat_def.p0,
        None,
        True,
        sec_def.runtime_s2_eps_c[slot],
        sec_def.runtime_s2_sig_c[slot],
        sec_def.runtime_s2_sig_t[slot],
        Steel02History(
            sec_def.runtime_s2_epsmin_c[slot],
            sec_def.runtime_s2_epsmax_c[slot],
            sec_def.runtime_s2_epspl_c[slot],
            sec_def.runtime_s2_epss0_c[slot],
            sec_def.runtime_s2_sigs0_c[slot],
            sec_def.runtime_s2_epsr_c[slot],
            sec_def.runtime_s2_sigr_c[slot],
            sec_def.runtime_s2_kon_c[slot],
        ),
    )
    sec_def.runtime_s2_eps_t[slot] = trial.strain
    sec_def.runtime_s2_sig_t[slot] = trial.stress
    sec_def.runtime_s2_tangent_t[slot] = trial.tangent
    sec_def.runtime_s2_epsmin_t[slot] = trial.history.epsmin
    sec_def.runtime_s2_epsmax_t[slot] = trial.history.epsmax
    sec_def.runtime_s2_epspl_t[slot] = trial.history.epspl
    sec_def.runtime_s2_epss0_t[slot] = trial.history.epss0
    sec_def.runtime_s2_sigs0_t[slot] = trial.history.sigs0
    sec_def.runtime_s2_epsr_t[slot] = trial.history.epsr
    sec_def.runtime_s2_sigr_t[slot] = trial.history.sigr
    sec_def.runtime_s2_kon_t[slot] = trial.history.kon


@always_inline
def _fiber_section2d_runtime_apply_concrete02(
    mat_def: UniMaterialDef, mut sec_def: FiberSection2dDef, slot: Int, strain: Float64
):
    var fc = mat_def.p0
    var epsc0 = mat_def.p1
    var fcu = mat_def.p2
    var epscu = mat_def.p3
    var rat = mat_def.p4
    var ft = mat_def.p5
    var Ets = mat_def.p6
    var Ec0 = (2.0 * fc) / epsc0

    sec_def.runtime_c2_ecmin_t[slot] = sec_def.runtime_c2_ecmin_c[slot]
    sec_def.runtime_c2_dept_t[slot] = sec_def.runtime_c2_dept_c[slot]
    sec_def.runtime_c2_eps_t[slot] = strain
    var deps = strain - sec_def.runtime_c2_eps_c[slot]
    if _abs(deps) < 2.220446049250313e-16:
        return
    if strain < sec_def.runtime_c2_ecmin_t[slot]:
        var env = _concrete02_compr_envlp(fc, epsc0, fcu, epscu, strain)
        sec_def.runtime_c2_sig_t[slot] = env.stress
        sec_def.runtime_c2_tangent_t[slot] = env.tangent
        sec_def.runtime_c2_ecmin_t[slot] = strain
        return
    var epsr = (fcu - rat * Ec0 * epscu) / (Ec0 * (1.0 - rat))
    var sigmr = Ec0 * epsr
    var sigmm_env = _concrete02_compr_envlp(fc, epsc0, fcu, epscu, sec_def.runtime_c2_ecmin_t[slot])
    var sigmm = sigmm_env.stress
    var er = (sigmm - sigmr) / (sec_def.runtime_c2_ecmin_t[slot] - epsr)
    var ept = sec_def.runtime_c2_ecmin_t[slot] - sigmm / er
    if strain <= ept:
        var sigmin = sigmm + er * (strain - sec_def.runtime_c2_ecmin_t[slot])
        var sigmax = 0.5 * er * (strain - ept)
        sec_def.runtime_c2_sig_t[slot] = sec_def.runtime_c2_sig_c[slot] + Ec0 * deps
        sec_def.runtime_c2_tangent_t[slot] = Ec0
        if sec_def.runtime_c2_sig_t[slot] <= sigmin:
            sec_def.runtime_c2_sig_t[slot] = sigmin
            sec_def.runtime_c2_tangent_t[slot] = er
        if sec_def.runtime_c2_sig_t[slot] >= sigmax:
            sec_def.runtime_c2_sig_t[slot] = sigmax
            sec_def.runtime_c2_tangent_t[slot] = 0.5 * er
        return
    var epn = ept + sec_def.runtime_c2_dept_t[slot]
    if strain <= epn:
        var sicn_env = _concrete02_tens_envlp(fc, epsc0, ft, Ets, sec_def.runtime_c2_dept_t[slot])
        var e = Ec0
        if sec_def.runtime_c2_dept_t[slot] != 0.0:
            e = sicn_env.stress / sec_def.runtime_c2_dept_t[slot]
        sec_def.runtime_c2_tangent_t[slot] = e
        sec_def.runtime_c2_sig_t[slot] = e * (strain - ept)
    else:
        var env = _concrete02_tens_envlp(fc, epsc0, ft, Ets, strain - ept)
        sec_def.runtime_c2_sig_t[slot] = env.stress
        sec_def.runtime_c2_tangent_t[slot] = env.tangent
        sec_def.runtime_c2_dept_t[slot] = strain - ept


@always_inline
def _fiber_section2d_runtime_steel02_slot(
    sec_def: FiberSection2dDef, local_offset: Int, nonlinear_index: Int
) -> Int:
    var steel02_pos = sec_def.steel02_family_position_by_nonlinear_index[nonlinear_index]
    if steel02_pos < 0:
        abort("FiberSection2d Steel02 family slot missing")
    return (local_offset // sec_def.fiber_count) * sec_def.steel02_instance_stride + steel02_pos


@always_inline
def _fiber_section2d_runtime_concrete02_slot(
    sec_def: FiberSection2dDef, local_offset: Int, nonlinear_index: Int
) -> Int:
    var concrete02_pos = sec_def.concrete02_family_position_by_nonlinear_index[nonlinear_index]
    if concrete02_pos < 0:
        abort("FiberSection2d Concrete02 family slot missing")
    return (
        local_offset // sec_def.fiber_count
    ) * sec_def.concrete02_instance_stride + concrete02_pos


@always_inline
def _fiber_section2d_batch_accumulate_nonlinear_response(
    y_rel: Float64,
    area: Float64,
    sig_t: Float64,
    tangent_t: Float64,
    mut resp: FiberSection2dResponse,
):
    var fs = sig_t * area
    var ks = tangent_t * area
    resp.axial_force += fs
    resp.moment_z += -fs * y_rel
    resp.k11 += ks
    resp.k12 += -ks * y_rel
    resp.k22 += ks * y_rel * y_rel


@always_inline
def _fiber_section2d_apply_steel01_family_from_offset[
    accumulate: Bool = True
](
    mut sec_def: FiberSection2dDef,
    local_offset: Int,
    eps0: Float64,
    kappa: Float64,
    mut axial_force: Float64,
    mut moment_z: Float64,
    mut k11: Float64,
    mut k12: Float64,
    mut k22: Float64,
):
    if len(sec_def.steel01_nonlinear_indices) <= 0:
        return
    var nonlinear_state_offset = local_offset + sec_def.elastic_count
    for j in range(len(sec_def.steel01_nonlinear_indices)):
        var i = sec_def.steel01_nonlinear_indices[j]
        var y_rel = sec_def.nonlinear_y_rel[i]
        var state_index = nonlinear_state_offset + i
        var mat_def = sec_def.nonlinear_mat_defs[i]
        _fiber_section2d_runtime_apply_steel01(mat_def, sec_def, state_index, eps0 - y_rel * kappa)
        comptime if accumulate:
            var area = sec_def.nonlinear_area[i]
            var fs = sec_def.runtime_sig_t[state_index] * area
            var ks = sec_def.runtime_tangent_t[state_index] * area
            axial_force += fs
            moment_z += -fs * y_rel
            k11 += ks
            k12 += -ks * y_rel
            k22 += ks * y_rel * y_rel


@always_inline
def _fiber_section2d_apply_concrete01_family_from_offset[
    accumulate: Bool = True
](
    mut sec_def: FiberSection2dDef,
    local_offset: Int,
    eps0: Float64,
    kappa: Float64,
    mut axial_force: Float64,
    mut moment_z: Float64,
    mut k11: Float64,
    mut k12: Float64,
    mut k22: Float64,
):
    if len(sec_def.concrete01_nonlinear_indices) <= 0:
        return
    var nonlinear_state_offset = local_offset + sec_def.elastic_count
    for j in range(len(sec_def.concrete01_nonlinear_indices)):
        var i = sec_def.concrete01_nonlinear_indices[j]
        var y_rel = sec_def.nonlinear_y_rel[i]
        var state_index = nonlinear_state_offset + i
        var mat_def = sec_def.nonlinear_mat_defs[i]
        _fiber_section2d_runtime_apply_concrete01(
            mat_def, sec_def, state_index, eps0 - y_rel * kappa
        )
        comptime if accumulate:
            var area = sec_def.nonlinear_area[i]
            var fs = sec_def.runtime_sig_t[state_index] * area
            var ks = sec_def.runtime_tangent_t[state_index] * area
            axial_force += fs
            moment_z += -fs * y_rel
            k11 += ks
            k12 += -ks * y_rel
            k22 += ks * y_rel * y_rel


@always_inline
def fiber_uniaxial_thermal_trial(
    mat: UniMaterialDef,
    mut state: UniMaterialState,
    strain: Float64,
    y: Float64,
    thermal: ThermalProfile2d,
    cooling_predictor: Bool = False,
):
    var temperature = thermal.temperature_at(y)
    if mat.mat_type == UniMaterialTypeTag.ElasticThermal and thermal.count > 0:
        elastic_thermal_set_trial(mat, state, strain, temperature)
    elif mat.mat_type == UniMaterialTypeTag.ConcreteECThermal:
        concrete_ec_thermal_set_trial(mat, state, strain, temperature)
    elif mat.mat_type == UniMaterialTypeTag.Concrete02Thermal:
        concrete02_thermal_set_trial(
            mat,
            state,
            strain,
            temperature,
            cooling_predictor=cooling_predictor,
        )
    elif len(state.thermal_steel):
        thermal_steel_set_trial(mat, state, strain, temperature)
    elif mat.mat_type == UniMaterialTypeTag.Steel01Thermal:
        steel01_thermal_set_trial(
            mat,
            state,
            strain,
            temperature,
            cooling_predictor=cooling_predictor and thermal.count > 0,
        )
    else:
        uniaxial_set_trial_strain[combined_response=True](mat, state, strain)


def _fiber_section2d_apply_other_nonlinear_fallback_from_offset(
    mut sec_def: FiberSection2dDef,
    local_offset: Int,
    eps0: Float64,
    kappa: Float64,
    mut axial_force: Float64,
    mut moment_z: Float64,
    mut k11: Float64,
    mut k12: Float64,
    mut k22: Float64,
    thermal: ThermalProfile2d = ThermalProfile2d(),
    cooling_predictor: Bool = False,
):
    if len(sec_def.fallback_nonlinear_indices) == 0:
        return
    var inst = local_offset // sec_def.fiber_count
    var flat: List[FlatFiberResponse] = []
    if len(sec_def.flat_history) > 0:
        flat = sec_def.flat_history.evaluate[False](
            inst, SIMD[DType.float64, 4](eps0, 0.0, kappa, 0.0)
        )
    var kind = sec_def.runtime_other_states.uniform_kind()
    if kind == CompactKind.Generic or kind == CompactKind.Empty:
        var other_slot = inst * len(sec_def.other_nonlinear_indices)
        var af = axial_force
        var mz = moment_z
        var s11 = k11
        var s12 = k12
        var s22 = k22
        for i in sec_def.fallback_nonlinear_indices:
            var y_rel = sec_def.nonlinear_y_rel[i]
            var area = sec_def.nonlinear_area[i]
            var flat_index = sec_def.flat_index_by_nonlinear_index[i]
            var stress: Float64
            var tangent: Float64
            if flat_index >= 0:
                var response = flat[flat_index]
                stress = response[0]
                tangent = response[1]
            else:
                ref state = sec_def.runtime_other_states.generic[other_slot]
                ref mat = sec_def.nonlinear_mat_defs[i]
                var strain = eps0 - y_rel * kappa
                fiber_uniaxial_thermal_trial(
                    mat, state, strain, y_rel + sec_def.y_bar, thermal, cooling_predictor
                )
                stress = state.sig_t
                tangent = state.tangent_t
                other_slot += 1
            var fs = stress * area
            var ks = tangent * area
            af += fs
            mz += -fs * y_rel
            s11 += ks
            s12 += -ks * y_rel
            s22 += ks * y_rel * y_rel
        axial_force = af
        moment_z = mz
        k11 = s11
        k12 = s12
        k22 = s22
        return
    _fiber_section2d_apply_compact_fallback(
        sec_def,
        inst,
        kind,
        flat,
        eps0,
        kappa,
        axial_force,
        moment_z,
        k11,
        k12,
        k22,
        thermal,
        cooling_predictor,
    )


@always_inline
def _fiber_section2d_eval_uniform_compact[
    kind: Int
](
    mut sec_def: FiberSection2dDef,
    inst: Int,
    eps0: Float64,
    kappa: Float64,
    mut axial_force: Float64,
    mut moment_z: Float64,
    mut k11: Float64,
    mut k12: Float64,
    mut k22: Float64,
):
    var count = len(sec_def.fallback_nonlinear_indices)
    var base = inst * count
    var af = axial_force
    var mz = moment_z
    var s11 = k11
    var s12 = k12
    var s22 = k22
    for lane in range(count):
        var i = sec_def.fallback_nonlinear_indices[lane]
        var y_rel = sec_def.nonlinear_y_rel[i]
        var area = sec_def.nonlinear_area[i]
        var strain = eps0 - y_rel * kappa
        var response = sec_def.runtime_other_states.set_compact_trial[kind](
            base + lane, lane, strain
        )
        var fs = response[0] * area
        var ks = response[1] * area
        af += fs
        mz += -fs * y_rel
        s11 += ks
        s12 += -ks * y_rel
        s22 += ks * y_rel * y_rel
    axial_force = af
    moment_z = mz
    k11 = s11
    k12 = s12
    k22 = s22


def _fiber_section2d_apply_compact_fallback(
    mut sec_def: FiberSection2dDef,
    inst: Int,
    kind: Int,
    flat: List[FlatFiberResponse],
    eps0: Float64,
    kappa: Float64,
    mut axial_force: Float64,
    mut moment_z: Float64,
    mut k11: Float64,
    mut k12: Float64,
    mut k22: Float64,
    thermal: ThermalProfile2d,
    cooling_predictor: Bool,
):
    if len(flat) == 0:
        if kind == CompactKind.ElasticPP:
            _fiber_section2d_eval_uniform_compact[CompactKind.ElasticPP](
                sec_def, inst, eps0, kappa, axial_force, moment_z, k11, k12, k22
            )
            return
        if kind == CompactKind.ElasticMultiLinear:
            _fiber_section2d_eval_uniform_compact[CompactKind.ElasticMultiLinear](
                sec_def, inst, eps0, kappa, axial_force, moment_z, k11, k12, k22
            )
            return
        if kind == CompactKind.ElasticPPGap:
            _fiber_section2d_eval_uniform_compact[CompactKind.ElasticPPGap](
                sec_def, inst, eps0, kappa, axial_force, moment_z, k11, k12, k22
            )
            return
        if kind == CompactKind.Hardening:
            _fiber_section2d_eval_uniform_compact[CompactKind.Hardening](
                sec_def, inst, eps0, kappa, axial_force, moment_z, k11, k12, k22
            )
            return
        if kind == CompactKind.LimitedConcrete02:
            _fiber_section2d_eval_uniform_compact[CompactKind.LimitedConcrete02](
                sec_def, inst, eps0, kappa, axial_force, moment_z, k11, k12, k22
            )
            return
        if kind == CompactKind.Concrete04:
            _fiber_section2d_eval_uniform_compact[CompactKind.Concrete04](
                sec_def, inst, eps0, kappa, axial_force, moment_z, k11, k12, k22
            )
            return
        if kind == CompactKind.Hysteretic:
            _fiber_section2d_eval_uniform_compact[CompactKind.Hysteretic](
                sec_def, inst, eps0, kappa, axial_force, moment_z, k11, k12, k22
            )
            return
    var other_slot = 0
    for i in sec_def.fallback_nonlinear_indices:
        var y_rel = sec_def.nonlinear_y_rel[i]
        var area = sec_def.nonlinear_area[i]
        var flat_index = sec_def.flat_index_by_nonlinear_index[i]
        var stress: Float64
        var tangent: Float64
        if flat_index >= 0:
            var response = flat[flat_index]
            stress = response[0]
            tangent = response[1]
        else:
            var strain = eps0 - y_rel * kappa
            var response = sec_def.runtime_other_states.set_trial_mixed(
                inst, other_slot, strain, y_rel + sec_def.y_bar, thermal, cooling_predictor
            )
            stress = response[0]
            tangent = response[1]
            other_slot += 1
        var fs = stress * area
        var ks = tangent * area
        axial_force += fs
        moment_z += -fs * y_rel
        k11 += ks
        k12 += -ks * y_rel
        k22 += ks * y_rel * y_rel


@always_inline
def _fiber_section2d_copy_float64_range_simd[
    width: Int
](mut dst: List[Float64], dst_start: Int, src: List[Float64], src_start: Int, count: Int):
    _fiber_copy_float64_range_simd[width](dst, dst_start, src, src_start, count)


@always_inline
def _fiber_section2d_copy_int_range(
    mut dst: List[Int], dst_start: Int, src: List[Int], src_start: Int, count: Int
):
    _fiber_copy_int_range(dst, dst_start, src, src_start, count)


@always_inline
def _fiber_section2d_store_concrete02_trial_state_simd[
    width: Int
](
    mut sec_def: FiberSection2dDef,
    slot: Int,
    eps_t: SIMD[DType.float64, width],
    sig_t: SIMD[DType.float64, width],
    tangent_t: SIMD[DType.float64, width],
    ecmin_t: SIMD[DType.float64, width],
    dept_t: SIMD[DType.float64, width],
):
    store_float64_contiguous_simd[width](sec_def.runtime_c2_eps_t, slot, eps_t)
    store_float64_contiguous_simd[width](sec_def.runtime_c2_sig_t, slot, sig_t)
    store_float64_contiguous_simd[width](sec_def.runtime_c2_tangent_t, slot, tangent_t)
    store_float64_contiguous_simd[width](sec_def.runtime_c2_ecmin_t, slot, ecmin_t)
    store_float64_contiguous_simd[width](sec_def.runtime_c2_dept_t, slot, dept_t)


@always_inline
def _fiber_section2d_accumulate_concrete02_response_simd[
    width: Int
](
    y_vec: SIMD[DType.float64, width],
    area_vec: SIMD[DType.float64, width],
    sig_t: SIMD[DType.float64, width],
    tangent_t: SIMD[DType.float64, width],
    mut axial_force: Float64,
    mut moment_z: Float64,
    mut k11: Float64,
    mut k12: Float64,
    mut k22: Float64,
):
    var fs_vec = sig_t * area_vec
    var ks_vec = tangent_t * area_vec
    axial_force += fs_vec.reduce_add()
    moment_z += (-fs_vec * y_vec).reduce_add()
    k11 += ks_vec.reduce_add()
    k12 += (-ks_vec * y_vec).reduce_add()
    k22 += (ks_vec * y_vec * y_vec).reduce_add()


@always_inline
def _fiber_section2d_runtime_apply_concrete02_range_simd_mixed[
    width: Int, accumulate: Bool = True
](
    mut sec_def: FiberSection2dDef,
    slot_start: Int,
    count: Int,
    eps0: Float64,
    kappa: Float64,
    mut axial_force: Float64,
    mut moment_z: Float64,
    mut k11: Float64,
    mut k12: Float64,
    mut k22: Float64,
):
    if count <= 0:
        return

    var i = 0
    while i < count:
        var y_vec = load_float64_contiguous_simd[width](sec_def.concrete02_y_rel, i)
        var strain = SIMD[DType.float64, width](eps0) - y_vec * SIMD[DType.float64, width](kappa)
        var slot = slot_start + i

        var eps_c = load_float64_contiguous_simd[width](sec_def.runtime_c2_eps_c, slot)
        var sig_c = load_float64_contiguous_simd[width](sec_def.runtime_c2_sig_c, slot)
        var previous_stress = load_float64_contiguous_simd[width](sec_def.runtime_c2_sig_t, slot)
        var previous_tangent = load_float64_contiguous_simd[width](
            sec_def.runtime_c2_tangent_t, slot
        )
        var ecmin_c = load_float64_contiguous_simd[width](sec_def.runtime_c2_ecmin_c, slot)
        var dept_c = load_float64_contiguous_simd[width](sec_def.runtime_c2_dept_c, slot)

        var fc = load_float64_contiguous_simd[width](sec_def.concrete02_fc, i)
        var epsc0 = load_float64_contiguous_simd[width](sec_def.concrete02_epsc0, i)
        var fcu = load_float64_contiguous_simd[width](sec_def.concrete02_fcu, i)
        var epscu = load_float64_contiguous_simd[width](sec_def.concrete02_epscu, i)
        var ft = load_float64_contiguous_simd[width](sec_def.concrete02_ft, i)
        var ets = load_float64_contiguous_simd[width](sec_def.concrete02_ets, i)
        var ec0 = load_float64_contiguous_simd[width](sec_def.concrete02_ec0, i)
        var eps0_tension = load_float64_contiguous_simd[width](sec_def.concrete02_eps0, i)
        var epsu_tension = load_float64_contiguous_simd[width](sec_def.concrete02_epsu, i)
        var epsr = load_float64_contiguous_simd[width](sec_def.concrete02_epsr, i)
        var sigmr = load_float64_contiguous_simd[width](sec_def.concrete02_sigmr, i)

        var step = _concrete02_eval_simd_step[width](
            strain,
            eps_c,
            sig_c,
            previous_stress,
            previous_tangent,
            ecmin_c,
            dept_c,
            fc,
            epsc0,
            fcu,
            epscu,
            ft,
            ets,
            ec0,
            eps0_tension,
            epsu_tension,
            epsr,
            sigmr,
        )
        _fiber_section2d_store_concrete02_trial_state_simd[width](
            sec_def, slot, strain, step[0], step[1], step[2], step[3]
        )
        comptime if accumulate:
            var area_vec = load_float64_contiguous_simd[width](sec_def.concrete02_area, i)
            _fiber_section2d_accumulate_concrete02_response_simd[width](
                y_vec, area_vec, step[0], step[1], axial_force, moment_z, k11, k12, k22
            )
        i += width


@always_inline
def _fiber_section2d_runtime_apply_concrete02_range_simd_homogeneous[
    width: Int, accumulate: Bool = True
](
    mut sec_def: FiberSection2dDef,
    family_offset: Int,
    slot_start: Int,
    count: Int,
    mat_def: UniMaterialDef,
    eps0: Float64,
    kappa: Float64,
    mut axial_force: Float64,
    mut moment_z: Float64,
    mut k11: Float64,
    mut k12: Float64,
    mut k22: Float64,
):
    if count <= 0:
        return

    var fc = SIMD[DType.float64, width](mat_def.p0)
    var epsc0 = SIMD[DType.float64, width](mat_def.p1)
    var fcu = SIMD[DType.float64, width](mat_def.p2)
    var epscu = SIMD[DType.float64, width](mat_def.p3)
    var rat = SIMD[DType.float64, width](mat_def.p4)
    var ft = SIMD[DType.float64, width](mat_def.p5)
    var ets = SIMD[DType.float64, width](mat_def.p6)
    var ec0 = (SIMD[DType.float64, width](2.0) * fc) / epsc0
    var eps0_tension = ft / ec0
    var epsu_tension = ft * (
        SIMD[DType.float64, width](1.0) / ets + SIMD[DType.float64, width](1.0) / ec0
    )
    var one = SIMD[DType.float64, width](1.0)
    var epsr = (fcu - rat * ec0 * epscu) / (ec0 * (one - rat))
    var sigmr = ec0 * epsr

    var i = 0
    while i < count:
        var family_index = family_offset + i
        var y_vec = load_float64_contiguous_simd[width](sec_def.concrete02_y_rel, family_index)
        var strain = SIMD[DType.float64, width](eps0) - y_vec * SIMD[DType.float64, width](kappa)
        var slot = slot_start + i

        var eps_c = load_float64_contiguous_simd[width](sec_def.runtime_c2_eps_c, slot)
        var sig_c = load_float64_contiguous_simd[width](sec_def.runtime_c2_sig_c, slot)
        var previous_stress = load_float64_contiguous_simd[width](sec_def.runtime_c2_sig_t, slot)
        var previous_tangent = load_float64_contiguous_simd[width](
            sec_def.runtime_c2_tangent_t, slot
        )
        var ecmin_c = load_float64_contiguous_simd[width](sec_def.runtime_c2_ecmin_c, slot)
        var dept_c = load_float64_contiguous_simd[width](sec_def.runtime_c2_dept_c, slot)

        var step = _concrete02_eval_simd_step[width](
            strain,
            eps_c,
            sig_c,
            previous_stress,
            previous_tangent,
            ecmin_c,
            dept_c,
            fc,
            epsc0,
            fcu,
            epscu,
            ft,
            ets,
            ec0,
            eps0_tension,
            epsu_tension,
            epsr,
            sigmr,
        )
        _fiber_section2d_store_concrete02_trial_state_simd[width](
            sec_def, slot, strain, step[0], step[1], step[2], step[3]
        )
        comptime if accumulate:
            var area_vec = load_float64_contiguous_simd[width](
                sec_def.concrete02_area, family_index
            )
            _fiber_section2d_accumulate_concrete02_response_simd[width](
                y_vec, area_vec, step[0], step[1], axial_force, moment_z, k11, k12, k22
            )
        i += width


@always_inline
def _fiber_section2d_runtime_apply_concrete02_range_simd[
    width: Int, accumulate: Bool = True
](
    mut sec_def: FiberSection2dDef,
    slot_start: Int,
    count: Int,
    eps0: Float64,
    kappa: Float64,
    mut axial_force: Float64,
    mut moment_z: Float64,
    mut k11: Float64,
    mut k12: Float64,
    mut k22: Float64,
):
    if sec_def.concrete02_single_definition:
        var mat_def = sec_def.concrete02_single_mat_def
        _fiber_section2d_runtime_apply_concrete02_range_simd_homogeneous[width, accumulate](
            sec_def,
            0,
            slot_start,
            count,
            mat_def,
            eps0,
            kappa,
            axial_force,
            moment_z,
            k11,
            k12,
            k22,
        )
        return
    if len(sec_def.concrete02_group_offsets) > 0:
        for i in range(len(sec_def.concrete02_group_offsets)):
            var mat_def = sec_def.concrete02_group_mat_defs[i]
            _fiber_section2d_runtime_apply_concrete02_range_simd_homogeneous[width, accumulate](
                sec_def,
                sec_def.concrete02_group_offsets[i],
                slot_start + sec_def.concrete02_group_offsets[i],
                sec_def.concrete02_group_padded_counts[i],
                mat_def,
                eps0,
                kappa,
                axial_force,
                moment_z,
                k11,
                k12,
                k22,
            )
        return
    _fiber_section2d_runtime_apply_concrete02_range_simd_mixed[width, accumulate](
        sec_def, slot_start, count, eps0, kappa, axial_force, moment_z, k11, k12, k22
    )


@always_inline
def _fiber_section2d_store_steel02_trial_state_simd[
    width: Int
](
    mut sec_def: FiberSection2dDef,
    slot: Int,
    eps_t: SIMD[DType.float64, width],
    sig_t: SIMD[DType.float64, width],
    tangent_t: SIMD[DType.float64, width],
    epsmin_t: SIMD[DType.float64, width],
    epsmax_t: SIMD[DType.float64, width],
    epspl_t: SIMD[DType.float64, width],
    epss0_t: SIMD[DType.float64, width],
    sigs0_t: SIMD[DType.float64, width],
    epsr_t: SIMD[DType.float64, width],
    sigr_t: SIMD[DType.float64, width],
    kon_t: SIMD[DType.int32, width],
):
    store_float64_contiguous_simd[width](sec_def.runtime_s2_eps_t, slot, eps_t)
    store_float64_contiguous_simd[width](sec_def.runtime_s2_sig_t, slot, sig_t)
    store_float64_contiguous_simd[width](sec_def.runtime_s2_tangent_t, slot, tangent_t)
    store_float64_contiguous_simd[width](sec_def.runtime_s2_epsmin_t, slot, epsmin_t)
    store_float64_contiguous_simd[width](sec_def.runtime_s2_epsmax_t, slot, epsmax_t)
    store_float64_contiguous_simd[width](sec_def.runtime_s2_epspl_t, slot, epspl_t)
    store_float64_contiguous_simd[width](sec_def.runtime_s2_epss0_t, slot, epss0_t)
    store_float64_contiguous_simd[width](sec_def.runtime_s2_sigs0_t, slot, sigs0_t)
    store_float64_contiguous_simd[width](sec_def.runtime_s2_epsr_t, slot, epsr_t)
    store_float64_contiguous_simd[width](sec_def.runtime_s2_sigr_t, slot, sigr_t)
    for lane in range(width):
        sec_def.runtime_s2_kon_t[slot + lane] = Int(kon_t[lane])


@always_inline
def _fiber_section2d_accumulate_steel02_response_simd[
    width: Int
](
    y_vec: SIMD[DType.float64, width],
    area_vec: SIMD[DType.float64, width],
    sig_t: SIMD[DType.float64, width],
    tangent_t: SIMD[DType.float64, width],
    mut axial_force: Float64,
    mut moment_z: Float64,
    mut k11: Float64,
    mut k12: Float64,
    mut k22: Float64,
):
    var fs_vec = sig_t * area_vec
    var ks_vec = tangent_t * area_vec
    axial_force += fs_vec.reduce_add()
    moment_z += (-fs_vec * y_vec).reduce_add()
    k11 += ks_vec.reduce_add()
    k12 += (-ks_vec * y_vec).reduce_add()
    k22 += (ks_vec * y_vec * y_vec).reduce_add()


@always_inline
def _fiber_section2d_runtime_apply_steel02_range_simd_mixed[
    width: Int
](
    mut sec_def: FiberSection2dDef,
    slot_start: Int,
    count: Int,
    eps0: Float64,
    kappa: Float64,
    mut axial_force: Float64,
    mut moment_z: Float64,
    mut k11: Float64,
    mut k12: Float64,
    mut k22: Float64,
):
    if count <= 0:
        return

    var i = 0
    while i < count:
        var y_vec = load_float64_contiguous_simd[width](sec_def.steel02_y_rel, i)
        var area_vec = load_float64_contiguous_simd[width](sec_def.steel02_area, i)
        var trial_eps = SIMD[DType.float64, width](eps0) - y_vec * SIMD[DType.float64, width](kappa)
        var slot = slot_start + i

        var eps_c = load_float64_contiguous_simd[width](sec_def.runtime_s2_eps_c, slot)
        var sig_c = load_float64_contiguous_simd[width](sec_def.runtime_s2_sig_c, slot)
        var tangent_c = load_float64_contiguous_simd[width](sec_def.runtime_s2_tangent_c, slot)
        var epsmin_c = load_float64_contiguous_simd[width](sec_def.runtime_s2_epsmin_c, slot)
        var epsmax_c = load_float64_contiguous_simd[width](sec_def.runtime_s2_epsmax_c, slot)
        var epspl_c = load_float64_contiguous_simd[width](sec_def.runtime_s2_epspl_c, slot)
        var epss0_c = load_float64_contiguous_simd[width](sec_def.runtime_s2_epss0_c, slot)
        var sigs0_c = load_float64_contiguous_simd[width](sec_def.runtime_s2_sigs0_c, slot)
        var epsr_c = load_float64_contiguous_simd[width](sec_def.runtime_s2_epsr_c, slot)
        var sigr_c = load_float64_contiguous_simd[width](sec_def.runtime_s2_sigr_c, slot)

        var fy = load_float64_contiguous_simd[width](sec_def.steel02_fy, i)
        var e0 = load_float64_contiguous_simd[width](sec_def.steel02_e0, i)
        var b = load_float64_contiguous_simd[width](sec_def.steel02_b, i)
        var r0 = load_float64_contiguous_simd[width](sec_def.steel02_r0, i)
        var cr1 = load_float64_contiguous_simd[width](sec_def.steel02_cr1, i)
        var cr2 = load_float64_contiguous_simd[width](sec_def.steel02_cr2, i)
        var a1 = load_float64_contiguous_simd[width](sec_def.steel02_a1, i)
        var a3 = load_float64_contiguous_simd[width](sec_def.steel02_a3, i)
        var sigini = load_float64_contiguous_simd[width](sec_def.steel02_sigini, i)
        var esh = load_float64_contiguous_simd[width](sec_def.steel02_esh, i)
        var epsy = load_float64_contiguous_simd[width](sec_def.steel02_epsy, i)
        var sigini_over_e0 = load_float64_contiguous_simd[width](sec_def.steel02_sigini_over_e0, i)
        var pos_inv_denom = load_float64_contiguous_simd[width](sec_def.steel02_pos_inv_denom, i)
        var neg_inv_denom = load_float64_contiguous_simd[width](sec_def.steel02_neg_inv_denom, i)
        var kon_c = SIMD[DType.int32, width](0)
        for lane in range(width):
            kon_c[lane] = Int32(sec_def.runtime_s2_kon_c[slot + lane])

        var step = _steel02_eval_simd_step[width](
            trial_eps,
            eps_c,
            sig_c,
            tangent_c,
            epsmin_c,
            epsmax_c,
            epspl_c,
            epss0_c,
            sigs0_c,
            epsr_c,
            sigr_c,
            kon_c,
            fy,
            e0,
            b,
            r0,
            cr1,
            cr2,
            a1,
            a3,
            sigini,
            esh,
            epsy,
            sigini_over_e0,
            pos_inv_denom,
            neg_inv_denom,
        )
        _fiber_section2d_store_steel02_trial_state_simd[width](
            sec_def,
            slot,
            step[0],
            step[1],
            step[2],
            step[3],
            step[4],
            step[5],
            step[6],
            step[7],
            step[8],
            step[9],
            step[10],
        )
        _fiber_section2d_accumulate_steel02_response_simd[width](
            y_vec, area_vec, step[1], step[2], axial_force, moment_z, k11, k12, k22
        )
        i += width


@always_inline
def _fiber_section2d_runtime_apply_steel02_range_simd_homogeneous[
    width: Int
](
    mut sec_def: FiberSection2dDef,
    family_offset: Int,
    slot_start: Int,
    count: Int,
    mat_def: UniMaterialDef,
    eps0: Float64,
    kappa: Float64,
    mut axial_force: Float64,
    mut moment_z: Float64,
    mut k11: Float64,
    mut k12: Float64,
    mut k22: Float64,
):
    if count <= 0:
        return

    var fy = SIMD[DType.float64, width](mat_def.p0)
    var e0 = SIMD[DType.float64, width](mat_def.p1)
    var b = SIMD[DType.float64, width](mat_def.p2)
    var r0 = SIMD[DType.float64, width](mat_def.p3)
    var cr1 = SIMD[DType.float64, width](mat_def.p4)
    var cr2 = SIMD[DType.float64, width](mat_def.p5)
    var a1 = SIMD[DType.float64, width](mat_def.p6)
    var a2 = SIMD[DType.float64, width](mat_def.p7)
    var a3 = SIMD[DType.float64, width](mat_def.p8)
    var a4 = SIMD[DType.float64, width](mat_def.p9)
    var sigini = SIMD[DType.float64, width](mat_def.p10)
    var esh = b * e0
    var epsy = fy / e0
    var sigini_over_e0 = sigini / e0
    var pos_inv_denom = SIMD[DType.float64, width](1.0) / (
        SIMD[DType.float64, width](2.0) * (a4 * epsy)
    )
    var neg_inv_denom = SIMD[DType.float64, width](1.0) / (
        SIMD[DType.float64, width](2.0) * (a2 * epsy)
    )

    var i = 0
    while i < count:
        var family_index = family_offset + i
        var y_vec = load_float64_contiguous_simd[width](sec_def.steel02_y_rel, family_index)
        var area_vec = load_float64_contiguous_simd[width](sec_def.steel02_area, family_index)
        var trial_eps = SIMD[DType.float64, width](eps0) - y_vec * SIMD[DType.float64, width](kappa)
        var slot = slot_start + i

        var eps_c = load_float64_contiguous_simd[width](sec_def.runtime_s2_eps_c, slot)
        var sig_c = load_float64_contiguous_simd[width](sec_def.runtime_s2_sig_c, slot)
        var tangent_c = load_float64_contiguous_simd[width](sec_def.runtime_s2_tangent_c, slot)
        var epsmin_c = load_float64_contiguous_simd[width](sec_def.runtime_s2_epsmin_c, slot)
        var epsmax_c = load_float64_contiguous_simd[width](sec_def.runtime_s2_epsmax_c, slot)
        var epspl_c = load_float64_contiguous_simd[width](sec_def.runtime_s2_epspl_c, slot)
        var epss0_c = load_float64_contiguous_simd[width](sec_def.runtime_s2_epss0_c, slot)
        var sigs0_c = load_float64_contiguous_simd[width](sec_def.runtime_s2_sigs0_c, slot)
        var epsr_c = load_float64_contiguous_simd[width](sec_def.runtime_s2_epsr_c, slot)
        var sigr_c = load_float64_contiguous_simd[width](sec_def.runtime_s2_sigr_c, slot)
        var kon_c = SIMD[DType.int32, width](0)
        for lane in range(width):
            kon_c[lane] = Int32(sec_def.runtime_s2_kon_c[slot + lane])

        var step = _steel02_eval_simd_step[width](
            trial_eps,
            eps_c,
            sig_c,
            tangent_c,
            epsmin_c,
            epsmax_c,
            epspl_c,
            epss0_c,
            sigs0_c,
            epsr_c,
            sigr_c,
            kon_c,
            fy,
            e0,
            b,
            r0,
            cr1,
            cr2,
            a1,
            a3,
            sigini,
            esh,
            epsy,
            sigini_over_e0,
            pos_inv_denom,
            neg_inv_denom,
        )
        _fiber_section2d_store_steel02_trial_state_simd[width](
            sec_def,
            slot,
            step[0],
            step[1],
            step[2],
            step[3],
            step[4],
            step[5],
            step[6],
            step[7],
            step[8],
            step[9],
            step[10],
        )
        _fiber_section2d_accumulate_steel02_response_simd[width](
            y_vec, area_vec, step[1], step[2], axial_force, moment_z, k11, k12, k22
        )
        i += width


@always_inline
def _fiber_section2d_runtime_apply_steel02_range_simd[
    width: Int
](
    mut sec_def: FiberSection2dDef,
    slot_start: Int,
    count: Int,
    eps0: Float64,
    kappa: Float64,
    mut axial_force: Float64,
    mut moment_z: Float64,
    mut k11: Float64,
    mut k12: Float64,
    mut k22: Float64,
):
    if sec_def.steel02_single_definition:
        var mat_def = sec_def.steel02_single_mat_def
        _fiber_section2d_runtime_apply_steel02_range_simd_homogeneous[width](
            sec_def,
            0,
            slot_start,
            count,
            mat_def,
            eps0,
            kappa,
            axial_force,
            moment_z,
            k11,
            k12,
            k22,
        )
        return
    if len(sec_def.steel02_group_offsets) > 0:
        for i in range(len(sec_def.steel02_group_offsets)):
            var mat_def = sec_def.steel02_group_mat_defs[i]
            _fiber_section2d_runtime_apply_steel02_range_simd_homogeneous[width](
                sec_def,
                sec_def.steel02_group_offsets[i],
                slot_start + sec_def.steel02_group_offsets[i],
                sec_def.steel02_group_padded_counts[i],
                mat_def,
                eps0,
                kappa,
                axial_force,
                moment_z,
                k11,
                k12,
                k22,
            )
        return
    _fiber_section2d_runtime_apply_steel02_range_simd_mixed[width](
        sec_def, slot_start, count, eps0, kappa, axial_force, moment_z, k11, k12, k22
    )


@always_inline
def _fiber_section2d_apply_steel02_range[
    width: Int
](
    mut sec_def: FiberSection2dDef,
    local_offset: Int,
    eps0: Float64,
    kappa: Float64,
    mut axial_force: Float64,
    mut moment_z: Float64,
    mut k11: Float64,
    mut k12: Float64,
    mut k22: Float64,
):
    var slot_start = (local_offset // sec_def.fiber_count) * sec_def.steel02_instance_stride
    _fiber_section2d_runtime_apply_steel02_range_simd[width](
        sec_def,
        slot_start,
        sec_def.steel02_padded_count,
        eps0,
        kappa,
        axial_force,
        moment_z,
        k11,
        k12,
        k22,
    )


@always_inline
def _fiber_section2d_apply_concrete02_range[
    width: Int, accumulate: Bool = True
](
    mut sec_def: FiberSection2dDef,
    local_offset: Int,
    eps0: Float64,
    kappa: Float64,
    mut axial_force: Float64,
    mut moment_z: Float64,
    mut k11: Float64,
    mut k12: Float64,
    mut k22: Float64,
):
    var slot_start = (local_offset // sec_def.fiber_count) * sec_def.concrete02_instance_stride
    _fiber_section2d_runtime_apply_concrete02_range_simd[width, accumulate](
        sec_def,
        slot_start,
        sec_def.concrete02_padded_count,
        eps0,
        kappa,
        axial_force,
        moment_z,
        k11,
        k12,
        k22,
    )


def _fiber_section2d_batch_apply_steel01_family(
    mut sec_def: FiberSection2dDef,
    subgroup_indices: List[Int],
    points: List[FiberSection2dBatchPoint],
    mut uniaxial_states: List[UniMaterialState],
    mut results: List[FiberSection2dBatchResult],
):
    for j in range(len(subgroup_indices)):
        var nonlinear_index = subgroup_indices[j]
        var y_rel = sec_def.nonlinear_y_rel[nonlinear_index]
        var area = sec_def.nonlinear_area[nonlinear_index]
        var mat_def = sec_def.nonlinear_mat_defs[nonlinear_index]
        for i in range(len(points)):
            var point = points[i]
            var state_index = (
                _fiber_section2d_runtime_local_offset(
                    sec_def, point.section_state_offset, point.section_state_count
                )
                + sec_def.elastic_count
                + nonlinear_index
            )
            var eps = point.eps0 - y_rel * point.kappa
            _fiber_section2d_runtime_apply_steel01(mat_def, sec_def, state_index, eps)
            _fiber_section2d_batch_accumulate_nonlinear_response(
                y_rel,
                area,
                sec_def.runtime_sig_t[state_index],
                sec_def.runtime_tangent_t[state_index],
                results[i].response,
            )


def _fiber_section2d_batch_apply_concrete01_family(
    mut sec_def: FiberSection2dDef,
    subgroup_indices: List[Int],
    points: List[FiberSection2dBatchPoint],
    mut uniaxial_states: List[UniMaterialState],
    mut results: List[FiberSection2dBatchResult],
):
    for j in range(len(subgroup_indices)):
        var nonlinear_index = subgroup_indices[j]
        var y_rel = sec_def.nonlinear_y_rel[nonlinear_index]
        var area = sec_def.nonlinear_area[nonlinear_index]
        var mat_def = sec_def.nonlinear_mat_defs[nonlinear_index]
        for i in range(len(points)):
            var point = points[i]
            var state_index = (
                _fiber_section2d_runtime_local_offset(
                    sec_def, point.section_state_offset, point.section_state_count
                )
                + sec_def.elastic_count
                + nonlinear_index
            )
            var eps = point.eps0 - y_rel * point.kappa
            _fiber_section2d_runtime_apply_concrete01(mat_def, sec_def, state_index, eps)
            _fiber_section2d_batch_accumulate_nonlinear_response(
                y_rel,
                area,
                sec_def.runtime_sig_t[state_index],
                sec_def.runtime_tangent_t[state_index],
                results[i].response,
            )


def _fiber_section2d_batch_apply_steel02_family(
    mut sec_def: FiberSection2dDef,
    subgroup_indices: List[Int],
    points: List[FiberSection2dBatchPoint],
    mut uniaxial_states: List[UniMaterialState],
    mut results: List[FiberSection2dBatchResult],
):
    for j in range(len(subgroup_indices)):
        var nonlinear_index = subgroup_indices[j]
        var y_rel = sec_def.nonlinear_y_rel[nonlinear_index]
        var area = sec_def.nonlinear_area[nonlinear_index]
        var mat_def = sec_def.nonlinear_mat_defs[nonlinear_index]
        for i in range(len(points)):
            var point = points[i]
            var local_offset = _fiber_section2d_runtime_local_offset(
                sec_def, point.section_state_offset, point.section_state_count
            )
            var state_index = _fiber_section2d_runtime_steel02_slot(
                sec_def, local_offset, nonlinear_index
            )
            var eps = point.eps0 - y_rel * point.kappa
            var family_mat_def = mat_def
            _fiber_section2d_runtime_apply_steel02(family_mat_def, sec_def, state_index, eps)
            _fiber_section2d_batch_accumulate_nonlinear_response(
                y_rel,
                area,
                sec_def.runtime_s2_sig_t[state_index],
                sec_def.runtime_s2_tangent_t[state_index],
                results[i].response,
            )


def _fiber_section2d_batch_apply_concrete02_family(
    mut sec_def: FiberSection2dDef,
    subgroup_indices: List[Int],
    points: List[FiberSection2dBatchPoint],
    mut uniaxial_states: List[UniMaterialState],
    mut results: List[FiberSection2dBatchResult],
):
    for j in range(len(subgroup_indices)):
        var nonlinear_index = subgroup_indices[j]
        var y_rel = sec_def.nonlinear_y_rel[nonlinear_index]
        var area = sec_def.nonlinear_area[nonlinear_index]
        var mat_def = sec_def.nonlinear_mat_defs[nonlinear_index]
        for i in range(len(points)):
            var point = points[i]
            var local_offset = _fiber_section2d_runtime_local_offset(
                sec_def, point.section_state_offset, point.section_state_count
            )
            var state_index = _fiber_section2d_runtime_concrete02_slot(
                sec_def, local_offset, nonlinear_index
            )
            var eps = point.eps0 - y_rel * point.kappa
            var family_mat_def = mat_def
            _fiber_section2d_runtime_apply_concrete02(family_mat_def, sec_def, state_index, eps)
            _fiber_section2d_batch_accumulate_nonlinear_response(
                y_rel,
                area,
                sec_def.runtime_c2_sig_t[state_index],
                sec_def.runtime_c2_tangent_t[state_index],
                results[i].response,
            )


@always_inline
def _fiber_section2d_commit_response_slot[
    allow_energy: Bool = True
](mut sec_def: FiberSection2dDef, slot: Int):
    comptime if allow_energy:
        if sec_def.track_fiber_energy:
            sec_def.runtime_energy[slot] += (
                0.5
                * (sec_def.runtime_sig_t[slot] + sec_def.runtime_sig_c[slot])
                * (sec_def.runtime_eps_t[slot] - sec_def.runtime_eps_c[slot])
            )
    sec_def.runtime_eps_c[slot] = sec_def.runtime_eps_t[slot]
    sec_def.runtime_sig_c[slot] = sec_def.runtime_sig_t[slot]
    sec_def.runtime_tangent_c[slot] = sec_def.runtime_tangent_t[slot]


@always_inline
def _fiber_section2d_revert_response_slot(mut sec_def: FiberSection2dDef, slot: Int):
    sec_def.runtime_eps_t[slot] = sec_def.runtime_eps_c[slot]
    sec_def.runtime_sig_t[slot] = sec_def.runtime_sig_c[slot]
    sec_def.runtime_tangent_t[slot] = sec_def.runtime_tangent_c[slot]


@always_inline
def _fiber_section2d_commit_steel01_slot[
    allow_energy: Bool = True
](mut sec_def: FiberSection2dDef, slot: Int):
    _fiber_section2d_commit_response_slot[allow_energy](sec_def, slot)
    sec_def.runtime_eps_p_c[slot] = sec_def.runtime_eps_p_t[slot]
    sec_def.runtime_alpha_c[slot] = sec_def.runtime_alpha_t[slot]


@always_inline
def _fiber_section2d_revert_steel01_slot(mut sec_def: FiberSection2dDef, slot: Int):
    _fiber_section2d_revert_response_slot(sec_def, slot)
    sec_def.runtime_eps_p_t[slot] = sec_def.runtime_eps_p_c[slot]
    sec_def.runtime_alpha_t[slot] = sec_def.runtime_alpha_c[slot]


@always_inline
def _fiber_section2d_commit_concrete01_slot[
    allow_energy: Bool = True
](mut sec_def: FiberSection2dDef, slot: Int):
    _fiber_section2d_commit_response_slot[allow_energy](sec_def, slot)
    sec_def.runtime_min_strain_c[slot] = sec_def.runtime_min_strain_t[slot]
    sec_def.runtime_end_strain_c[slot] = sec_def.runtime_end_strain_t[slot]
    sec_def.runtime_unload_slope_c[slot] = sec_def.runtime_unload_slope_t[slot]


@always_inline
def _fiber_section2d_revert_concrete01_slot(mut sec_def: FiberSection2dDef, slot: Int):
    _fiber_section2d_revert_response_slot(sec_def, slot)
    sec_def.runtime_min_strain_t[slot] = sec_def.runtime_min_strain_c[slot]
    sec_def.runtime_end_strain_t[slot] = sec_def.runtime_end_strain_c[slot]
    sec_def.runtime_unload_slope_t[slot] = sec_def.runtime_unload_slope_c[slot]


@always_inline
def _fiber_section2d_commit_steel02_slot(mut sec_def: FiberSection2dDef, slot: Int):
    if sec_def.track_fiber_energy:
        sec_def.runtime_s2_energy[slot] += (
            0.5
            * (sec_def.runtime_s2_sig_t[slot] + sec_def.runtime_s2_sig_c[slot])
            * (sec_def.runtime_s2_eps_t[slot] - sec_def.runtime_s2_eps_c[slot])
        )
    sec_def.runtime_s2_eps_c[slot] = sec_def.runtime_s2_eps_t[slot]
    sec_def.runtime_s2_sig_c[slot] = sec_def.runtime_s2_sig_t[slot]
    sec_def.runtime_s2_tangent_c[slot] = sec_def.runtime_s2_tangent_t[slot]
    sec_def.runtime_s2_epsmin_c[slot] = sec_def.runtime_s2_epsmin_t[slot]
    sec_def.runtime_s2_epsmax_c[slot] = sec_def.runtime_s2_epsmax_t[slot]
    sec_def.runtime_s2_epspl_c[slot] = sec_def.runtime_s2_epspl_t[slot]
    sec_def.runtime_s2_epss0_c[slot] = sec_def.runtime_s2_epss0_t[slot]
    sec_def.runtime_s2_sigs0_c[slot] = sec_def.runtime_s2_sigs0_t[slot]
    sec_def.runtime_s2_epsr_c[slot] = sec_def.runtime_s2_epsr_t[slot]
    sec_def.runtime_s2_sigr_c[slot] = sec_def.runtime_s2_sigr_t[slot]
    sec_def.runtime_s2_kon_c[slot] = sec_def.runtime_s2_kon_t[slot]


@always_inline
def _fiber_section2d_revert_steel02_slot(mut sec_def: FiberSection2dDef, slot: Int):
    sec_def.runtime_s2_eps_t[slot] = sec_def.runtime_s2_eps_c[slot]
    sec_def.runtime_s2_sig_t[slot] = sec_def.runtime_s2_sig_c[slot]
    sec_def.runtime_s2_tangent_t[slot] = sec_def.runtime_s2_tangent_c[slot]
    sec_def.runtime_s2_epsmin_t[slot] = sec_def.runtime_s2_epsmin_c[slot]
    sec_def.runtime_s2_epsmax_t[slot] = sec_def.runtime_s2_epsmax_c[slot]
    sec_def.runtime_s2_epspl_t[slot] = sec_def.runtime_s2_epspl_c[slot]
    sec_def.runtime_s2_epss0_t[slot] = sec_def.runtime_s2_epss0_c[slot]
    sec_def.runtime_s2_sigs0_t[slot] = sec_def.runtime_s2_sigs0_c[slot]
    sec_def.runtime_s2_epsr_t[slot] = sec_def.runtime_s2_epsr_c[slot]
    sec_def.runtime_s2_sigr_t[slot] = sec_def.runtime_s2_sigr_c[slot]
    sec_def.runtime_s2_kon_t[slot] = sec_def.runtime_s2_kon_c[slot]


@always_inline
def _fiber_section2d_commit_concrete02_slot(mut sec_def: FiberSection2dDef, slot: Int):
    if sec_def.track_fiber_energy:
        sec_def.runtime_c2_energy[slot] += (
            0.5
            * (sec_def.runtime_c2_sig_t[slot] + sec_def.runtime_c2_sig_c[slot])
            * (sec_def.runtime_c2_eps_t[slot] - sec_def.runtime_c2_eps_c[slot])
        )
    sec_def.runtime_c2_eps_c[slot] = sec_def.runtime_c2_eps_t[slot]
    sec_def.runtime_c2_sig_c[slot] = sec_def.runtime_c2_sig_t[slot]
    sec_def.runtime_c2_tangent_c[slot] = sec_def.runtime_c2_tangent_t[slot]
    sec_def.runtime_c2_ecmin_c[slot] = sec_def.runtime_c2_ecmin_t[slot]
    sec_def.runtime_c2_dept_c[slot] = sec_def.runtime_c2_dept_t[slot]


@always_inline
def _fiber_section2d_revert_concrete02_slot(mut sec_def: FiberSection2dDef, slot: Int):
    sec_def.runtime_c2_eps_t[slot] = sec_def.runtime_c2_eps_c[slot]
    sec_def.runtime_c2_sig_t[slot] = sec_def.runtime_c2_sig_c[slot]
    sec_def.runtime_c2_tangent_t[slot] = sec_def.runtime_c2_tangent_c[slot]
    sec_def.runtime_c2_ecmin_t[slot] = sec_def.runtime_c2_ecmin_c[slot]
    sec_def.runtime_c2_dept_t[slot] = sec_def.runtime_c2_dept_c[slot]


# These family ranges include SIMD padding, so every load is a full vector.
@always_inline
def _commit_fiber_response_with_energy[
    track_beam: Bool, track_fiber: Bool
](
    mut beam_work: Float64,
    area: List[Float64],
    mut energy: List[Float64],
    mut eps_c: List[Float64],
    mut sig_c: List[Float64],
    eps_t: List[Float64],
    sig_t: List[Float64],
    start: Int,
    count: Int,
):
    comptime width = FLOAT64_REDUCTION_WIDTH
    var areas = area.unsafe_ptr()
    var work = energy.unsafe_ptr()
    var committed_eps = eps_c.unsafe_ptr()
    var committed_sig = sig_c.unsafe_ptr()
    var trial_eps = eps_t.unsafe_ptr()
    var trial_sig = sig_t.unsafe_ptr()
    for slot in range(start, start + count, width):
        var old_eps = committed_eps.unsafe_load[width=width, alignment=1](slot)
        var old_sig = committed_sig.unsafe_load[width=width, alignment=1](slot)
        var new_eps = trial_eps.unsafe_load[width=width, alignment=1](slot)
        var new_sig = trial_sig.unsafe_load[width=width, alignment=1](slot)
        var stress_sum = new_sig + old_sig
        var strain_change = new_eps - old_eps
        comptime if track_fiber:
            var previous = work.unsafe_load[width=width, alignment=1](slot)
            work.unsafe_store[width=width, alignment=1](
                slot, previous + 0.5 * stress_sum * strain_change
            )
        comptime if track_beam:
            var a = areas.unsafe_load[width=width, alignment=1](slot - start)
            var increments = 0.5 * a * stress_sum * strain_change
            # The beam response adds increments in fiber order on every step.
            comptime for lane in range(width):
                beam_work += increments[lane]
        committed_eps.unsafe_store[width=width, alignment=1](slot, new_eps)
        committed_sig.unsafe_store[width=width, alignment=1](slot, new_sig)


@always_inline
def _fiber_section2d_commit_steel02_family_simd[
    width: Int, allow_energy: Bool = True
](
    mut sec_def: FiberSection2dDef,
    slot_start: Int,
    count: Int,
    track_beam_energy: Bool,
    mut beam_work: Float64,
):
    if count <= 0:
        return

    var copy_response = True
    comptime if allow_energy:

        @always_inline
        def commit_energy[
            beam: Bool, fiber: Bool
        ](mut section: FiberSection2dDef, mut work: Float64, start: Int, size: Int):
            _commit_fiber_response_with_energy[beam, fiber](
                work,
                section.steel02_area,
                section.runtime_s2_energy,
                section.runtime_s2_eps_c,
                section.runtime_s2_sig_c,
                section.runtime_s2_eps_t,
                section.runtime_s2_sig_t,
                start,
                size,
            )

        if track_beam_energy:
            if sec_def.track_fiber_energy:
                commit_energy[True, True](sec_def, beam_work, slot_start, count)
            else:
                commit_energy[True, False](sec_def, beam_work, slot_start, count)
        elif sec_def.track_fiber_energy:
            commit_energy[False, True](sec_def, beam_work, slot_start, count)
        copy_response = not (track_beam_energy or sec_def.track_fiber_energy)
    if copy_response:
        _fiber_section2d_copy_float64_range_simd[width](
            sec_def.runtime_s2_eps_c, slot_start, sec_def.runtime_s2_eps_t, slot_start, count
        )
        _fiber_section2d_copy_float64_range_simd[width](
            sec_def.runtime_s2_sig_c, slot_start, sec_def.runtime_s2_sig_t, slot_start, count
        )
    _fiber_section2d_copy_float64_range_simd[width](
        sec_def.runtime_s2_tangent_c,
        slot_start,
        sec_def.runtime_s2_tangent_t,
        slot_start,
        count,
    )
    _fiber_section2d_copy_float64_range_simd[width](
        sec_def.runtime_s2_epsmin_c,
        slot_start,
        sec_def.runtime_s2_epsmin_t,
        slot_start,
        count,
    )
    _fiber_section2d_copy_float64_range_simd[width](
        sec_def.runtime_s2_epsmax_c,
        slot_start,
        sec_def.runtime_s2_epsmax_t,
        slot_start,
        count,
    )
    _fiber_section2d_copy_float64_range_simd[width](
        sec_def.runtime_s2_epspl_c, slot_start, sec_def.runtime_s2_epspl_t, slot_start, count
    )
    _fiber_section2d_copy_float64_range_simd[width](
        sec_def.runtime_s2_epss0_c, slot_start, sec_def.runtime_s2_epss0_t, slot_start, count
    )
    _fiber_section2d_copy_float64_range_simd[width](
        sec_def.runtime_s2_sigs0_c,
        slot_start,
        sec_def.runtime_s2_sigs0_t,
        slot_start,
        count,
    )
    _fiber_section2d_copy_float64_range_simd[width](
        sec_def.runtime_s2_epsr_c, slot_start, sec_def.runtime_s2_epsr_t, slot_start, count
    )
    _fiber_section2d_copy_float64_range_simd[width](
        sec_def.runtime_s2_sigr_c, slot_start, sec_def.runtime_s2_sigr_t, slot_start, count
    )
    _fiber_section2d_copy_int_range(
        sec_def.runtime_s2_kon_c, slot_start, sec_def.runtime_s2_kon_t, slot_start, count
    )


@always_inline
def _fiber_section2d_revert_steel02_family_simd[
    width: Int
](mut sec_def: FiberSection2dDef, slot_start: Int, count: Int):
    if count <= 0:
        return
    _fiber_section2d_copy_float64_range_simd[width](
        sec_def.runtime_s2_eps_t, slot_start, sec_def.runtime_s2_eps_c, slot_start, count
    )
    _fiber_section2d_copy_float64_range_simd[width](
        sec_def.runtime_s2_sig_t, slot_start, sec_def.runtime_s2_sig_c, slot_start, count
    )
    _fiber_section2d_copy_float64_range_simd[width](
        sec_def.runtime_s2_tangent_t,
        slot_start,
        sec_def.runtime_s2_tangent_c,
        slot_start,
        count,
    )
    _fiber_section2d_copy_float64_range_simd[width](
        sec_def.runtime_s2_epsmin_t,
        slot_start,
        sec_def.runtime_s2_epsmin_c,
        slot_start,
        count,
    )
    _fiber_section2d_copy_float64_range_simd[width](
        sec_def.runtime_s2_epsmax_t,
        slot_start,
        sec_def.runtime_s2_epsmax_c,
        slot_start,
        count,
    )
    _fiber_section2d_copy_float64_range_simd[width](
        sec_def.runtime_s2_epspl_t, slot_start, sec_def.runtime_s2_epspl_c, slot_start, count
    )
    _fiber_section2d_copy_float64_range_simd[width](
        sec_def.runtime_s2_epss0_t, slot_start, sec_def.runtime_s2_epss0_c, slot_start, count
    )
    _fiber_section2d_copy_float64_range_simd[width](
        sec_def.runtime_s2_sigs0_t,
        slot_start,
        sec_def.runtime_s2_sigs0_c,
        slot_start,
        count,
    )
    _fiber_section2d_copy_float64_range_simd[width](
        sec_def.runtime_s2_epsr_t, slot_start, sec_def.runtime_s2_epsr_c, slot_start, count
    )
    _fiber_section2d_copy_float64_range_simd[width](
        sec_def.runtime_s2_sigr_t, slot_start, sec_def.runtime_s2_sigr_c, slot_start, count
    )
    _fiber_section2d_copy_int_range(
        sec_def.runtime_s2_kon_t, slot_start, sec_def.runtime_s2_kon_c, slot_start, count
    )


@always_inline
def _fiber_section2d_commit_concrete02_family_simd[
    width: Int, allow_energy: Bool = True
](
    mut sec_def: FiberSection2dDef,
    slot_start: Int,
    count: Int,
    track_beam_energy: Bool,
    mut beam_work: Float64,
):
    if count <= 0:
        return

    var copy_response = True
    comptime if allow_energy:

        @always_inline
        def commit_energy[
            beam: Bool, fiber: Bool
        ](mut section: FiberSection2dDef, mut work: Float64, start: Int, size: Int):
            _commit_fiber_response_with_energy[beam, fiber](
                work,
                section.concrete02_area,
                section.runtime_c2_energy,
                section.runtime_c2_eps_c,
                section.runtime_c2_sig_c,
                section.runtime_c2_eps_t,
                section.runtime_c2_sig_t,
                start,
                size,
            )

        if track_beam_energy:
            if sec_def.track_fiber_energy:
                commit_energy[True, True](sec_def, beam_work, slot_start, count)
            else:
                commit_energy[True, False](sec_def, beam_work, slot_start, count)
        elif sec_def.track_fiber_energy:
            commit_energy[False, True](sec_def, beam_work, slot_start, count)
        copy_response = not (track_beam_energy or sec_def.track_fiber_energy)
    if copy_response:
        _fiber_section2d_copy_float64_range_simd[width](
            sec_def.runtime_c2_eps_c, slot_start, sec_def.runtime_c2_eps_t, slot_start, count
        )
        _fiber_section2d_copy_float64_range_simd[width](
            sec_def.runtime_c2_sig_c, slot_start, sec_def.runtime_c2_sig_t, slot_start, count
        )
    _fiber_section2d_copy_float64_range_simd[width](
        sec_def.runtime_c2_tangent_c,
        slot_start,
        sec_def.runtime_c2_tangent_t,
        slot_start,
        count,
    )
    _fiber_section2d_copy_float64_range_simd[width](
        sec_def.runtime_c2_ecmin_c, slot_start, sec_def.runtime_c2_ecmin_t, slot_start, count
    )
    _fiber_section2d_copy_float64_range_simd[width](
        sec_def.runtime_c2_dept_c, slot_start, sec_def.runtime_c2_dept_t, slot_start, count
    )


@always_inline
def _fiber_section2d_revert_concrete02_family_simd[
    width: Int
](mut sec_def: FiberSection2dDef, slot_start: Int, count: Int):
    if count <= 0:
        return
    _fiber_section2d_copy_float64_range_simd[width](
        sec_def.runtime_c2_eps_t, slot_start, sec_def.runtime_c2_eps_c, slot_start, count
    )
    _fiber_section2d_copy_float64_range_simd[width](
        sec_def.runtime_c2_sig_t, slot_start, sec_def.runtime_c2_sig_c, slot_start, count
    )
    _fiber_section2d_copy_float64_range_simd[width](
        sec_def.runtime_c2_tangent_t,
        slot_start,
        sec_def.runtime_c2_tangent_c,
        slot_start,
        count,
    )
    _fiber_section2d_copy_float64_range_simd[width](
        sec_def.runtime_c2_ecmin_t, slot_start, sec_def.runtime_c2_ecmin_c, slot_start, count
    )
    _fiber_section2d_copy_float64_range_simd[width](
        sec_def.runtime_c2_dept_t, slot_start, sec_def.runtime_c2_dept_c, slot_start, count
    )


def fiber_section2d_batch_eval_same_def(
    mut sec_def: FiberSection2dDef,
    mut uniaxial_states: List[UniMaterialState],
    points: List[FiberSection2dBatchPoint],
    mut results: List[FiberSection2dBatchResult],
    mut profile: FiberSection2dBatchProfile,
    thermal: ThermalProfile2d = ThermalProfile2d(),
    allow_zero_tangent: Bool = False,
) -> Bool:
    var batch_size = len(points)
    if batch_size <= 0:
        results.clear()
        return True

    _fiber_section2d_batch_profile_note_batch_size(batch_size, profile)
    profile.homogeneous_batches += 1
    # Batch sizes in forceBeamColumn2d are typically small, so point-major
    # traversal preserves contiguous per-section state access and avoids
    # repeated local-offset resolution inside family-major inner loops.
    if batch_size <= 1:
        profile.scalar_fallback_batches += 1
    results.resize(batch_size, FiberSection2dBatchResult())
    for i in range(batch_size):
        var point = points[i]
        _fiber_section2d_batch_profile_note_flags(point.flags, profile)
        profile.section_point_evals += 1
        var resp = fiber_section2d_set_trial_from_offset(
            sec_def,
            uniaxial_states,
            point.section_state_offset,
            point.section_state_count,
            point.eps0,
            point.kappa,
            thermal,
        )
        if sec_def.elastic_rigidity:
            results[i] = FiberSection2dBatchResult(
                resp, True, sec_def.initial_f00, 0.0, sec_def.initial_f11
            )
            continue
        var det = resp.k11 * resp.k22 - resp.k12 * resp.k12
        if sec_def.reference_order and thermal.count == 0 and det != 0.0:
            var inverse = _ordered_section_flexibility(resp.k11, resp.k12, resp.k22)
            results[i] = FiberSection2dBatchResult(
                resp, inverse[0], inverse[1], inverse[2], inverse[4]
            )
            results[i].f10 = inverse[3]
            if not inverse[0]:
                return False
            continue
        if abs(det) <= 1.0e-40:
            # Inverting an entirely plastic section leaves its zero matrix.
            var zero_tangent = (
                allow_zero_tangent and resp.k11 == 0.0 and resp.k12 == 0.0 and resp.k22 == 0.0
            )
            results[i] = FiberSection2dBatchResult(resp, zero_tangent, 0.0, 0.0, 0.0)
            if not zero_tangent:
                return False
            continue
        var inv_det = 1.0 / det
        results[i] = FiberSection2dBatchResult(
            resp,
            True,
            resp.k22 * inv_det,
            -resp.k12 * inv_det,
            resp.k11 * inv_det,
        )
    return True


def fiber_section2d_batch_eval(
    mut defs: List[FiberSection2dDef],
    mut uniaxial_states: List[UniMaterialState],
    points: List[FiberSection2dBatchPoint],
    mut results: List[FiberSection2dBatchResult],
    mut profile: FiberSection2dBatchProfile,
) -> Bool:
    var batch_size = len(points)
    if batch_size <= 0:
        results.clear()
        return True

    var def_index0 = points[0].section_def_index
    var homogeneous = True
    for i in range(batch_size):
        if points[i].section_def_index != def_index0:
            homogeneous = False
            break

    if homogeneous:
        if def_index0 < 0 or def_index0 >= len(defs):
            abort("FiberSection2d batch section definition out of range")
        ref sec_def = defs[def_index0]
        return fiber_section2d_batch_eval_same_def(
            sec_def,
            uniaxial_states,
            points,
            results,
            profile,
        )

    _fiber_section2d_batch_profile_note_batch_size(batch_size, profile)
    profile.irregular_batches += 1
    if batch_size <= 1:
        profile.scalar_fallback_batches += 1

    results.resize(batch_size, FiberSection2dBatchResult())
    for i in range(batch_size):
        var point = points[i]
        var def_index = point.section_def_index
        if def_index < 0 or def_index >= len(defs):
            abort("FiberSection2d batch section definition out of range")
        _fiber_section2d_batch_profile_note_flags(point.flags, profile)
        profile.section_point_evals += 1
        ref sec_def = defs[def_index]
        var resp = fiber_section2d_set_trial_from_offset(
            sec_def,
            uniaxial_states,
            point.section_state_offset,
            point.section_state_count,
            point.eps0,
            point.kappa,
        )
        var det = resp.k11 * resp.k22 - resp.k12 * resp.k12
        if abs(det) <= 1.0e-40:
            results[i] = FiberSection2dBatchResult(resp, False, 0.0, 0.0, 0.0)
            return False
        var inv_det = 1.0 / det
        results[i] = FiberSection2dBatchResult(
            resp,
            True,
            resp.k22 * inv_det,
            -resp.k12 * inv_det,
            resp.k11 * inv_det,
        )
    return True


def _resolve_uniaxial_def_index(mat_id: Int, uniaxial_def_by_id: List[Int]) -> Int:
    if mat_id < 0:
        abort("FiberSection2d material id must be >= 0")
    if mat_id >= len(uniaxial_def_by_id) or uniaxial_def_by_id[mat_id] < 0:
        abort("FiberSection2d requires uniaxial material for all fibers")
    return uniaxial_def_by_id[mat_id]


def _fiber_section2d_rebuild_grouped_family(
    nonlinear_indices: List[Int],
    nonlinear_def_index: List[Int],
    family_y_rel: List[Float64],
    family_area: List[Float64],
    family_mat_defs: List[UniMaterialDef],
    mut family_position_by_nonlinear_index: List[Int],
    mut grouped_nonlinear_indices: List[Int],
    mut grouped_y_rel: List[Float64],
    mut grouped_area: List[Float64],
    mut grouped_mat_defs: List[UniMaterialDef],
    mut group_offsets: List[Int],
    mut group_counts: List[Int],
    mut group_padded_counts: List[Int],
    mut group_mat_defs: List[UniMaterialDef],
):
    if (
        len(nonlinear_indices) != len(family_y_rel)
        or len(nonlinear_indices) != len(family_area)
        or len(nonlinear_indices) != len(family_mat_defs)
    ):
        abort("FiberSection2d grouped family arrays out of sync")

    var unique_def_indices: List[Int] = []
    for i in range(len(nonlinear_indices)):
        var nonlinear_index = nonlinear_indices[i]
        var def_index = nonlinear_def_index[nonlinear_index]
        var seen = False
        for j in range(len(unique_def_indices)):
            if unique_def_indices[j] == def_index:
                seen = True
                break
        if not seen:
            unique_def_indices.append(def_index)

    for group_index in range(len(unique_def_indices)):
        var def_index = unique_def_indices[group_index]
        var group_offset = len(grouped_y_rel)
        var group_count = 0
        var group_mat_def = UniMaterialDef()
        for i in range(len(nonlinear_indices)):
            var nonlinear_index = nonlinear_indices[i]
            if nonlinear_def_index[nonlinear_index] != def_index:
                continue
            grouped_nonlinear_indices.append(nonlinear_index)
            grouped_y_rel.append(family_y_rel[i])
            grouped_area.append(family_area[i])
            grouped_mat_defs.append(family_mat_defs[i])
            family_position_by_nonlinear_index[nonlinear_index] = len(grouped_y_rel) - 1
            if group_count == 0:
                group_mat_def = family_mat_defs[i]
            group_count += 1
        if group_count <= 0:
            continue
        var group_padded_count = _fiber_section2d_padded_family_count(group_count)
        group_offsets.append(group_offset)
        group_counts.append(group_count)
        group_padded_counts.append(group_padded_count)
        group_mat_defs.append(group_mat_def)
        for _ in range(group_count, group_padded_count):
            grouped_y_rel.append(0.0)
            grouped_area.append(0.0)
            grouped_mat_defs.append(group_mat_def)


def _fiber_section2d_build_steel02_param_arrays(mut sec_def: FiberSection2dDef):
    sec_def.steel02_fy = []
    sec_def.steel02_e0 = []
    sec_def.steel02_b = []
    sec_def.steel02_r0 = []
    sec_def.steel02_cr1 = []
    sec_def.steel02_cr2 = []
    sec_def.steel02_a1 = []
    sec_def.steel02_a2 = []
    sec_def.steel02_a3 = []
    sec_def.steel02_a4 = []
    sec_def.steel02_sigini = []
    sec_def.steel02_esh = []
    sec_def.steel02_epsy = []
    sec_def.steel02_sigini_over_e0 = []
    sec_def.steel02_pos_inv_denom = []
    sec_def.steel02_neg_inv_denom = []
    for i in range(len(sec_def.steel02_mat_defs)):
        var mat_def = sec_def.steel02_mat_defs[i]
        var fy = mat_def.p0
        var e0 = mat_def.p1
        var b = mat_def.p2
        var epsy = fy / e0
        sec_def.steel02_fy.append(fy)
        sec_def.steel02_e0.append(e0)
        sec_def.steel02_b.append(b)
        sec_def.steel02_r0.append(mat_def.p3)
        sec_def.steel02_cr1.append(mat_def.p4)
        sec_def.steel02_cr2.append(mat_def.p5)
        sec_def.steel02_a1.append(mat_def.p6)
        sec_def.steel02_a2.append(mat_def.p7)
        sec_def.steel02_a3.append(mat_def.p8)
        sec_def.steel02_a4.append(mat_def.p9)
        sec_def.steel02_sigini.append(mat_def.p10)
        sec_def.steel02_esh.append(b * e0)
        sec_def.steel02_epsy.append(epsy)
        sec_def.steel02_sigini_over_e0.append(mat_def.p10 / e0)
        sec_def.steel02_pos_inv_denom.append(1.0 / (2.0 * mat_def.p9 * epsy))
        sec_def.steel02_neg_inv_denom.append(1.0 / (2.0 * mat_def.p7 * epsy))


def _fiber_section2d_build_concrete02_param_arrays(mut sec_def: FiberSection2dDef):
    sec_def.concrete02_fc = []
    sec_def.concrete02_epsc0 = []
    sec_def.concrete02_fcu = []
    sec_def.concrete02_epscu = []
    sec_def.concrete02_rat = []
    sec_def.concrete02_ft = []
    sec_def.concrete02_ets = []
    sec_def.concrete02_ec0 = []
    sec_def.concrete02_eps0 = []
    sec_def.concrete02_epsu = []
    sec_def.concrete02_epsr = []
    sec_def.concrete02_sigmr = []
    for i in range(len(sec_def.concrete02_mat_defs)):
        var mat_def = sec_def.concrete02_mat_defs[i]
        var fc = mat_def.p0
        var epsc0 = mat_def.p1
        var fcu = mat_def.p2
        var epscu = mat_def.p3
        var rat = mat_def.p4
        var ft = mat_def.p5
        var ets = mat_def.p6
        var ec0 = (2.0 * fc) / epsc0
        var eps0 = ft / ec0
        var epsu = ft * (1.0 / ets + 1.0 / ec0)
        var epsr = (fcu - rat * ec0 * epscu) / (ec0 * (1.0 - rat))
        sec_def.concrete02_fc.append(fc)
        sec_def.concrete02_epsc0.append(epsc0)
        sec_def.concrete02_fcu.append(fcu)
        sec_def.concrete02_epscu.append(epscu)
        sec_def.concrete02_rat.append(rat)
        sec_def.concrete02_ft.append(ft)
        sec_def.concrete02_ets.append(ets)
        sec_def.concrete02_ec0.append(ec0)
        sec_def.concrete02_eps0.append(eps0)
        sec_def.concrete02_epsu.append(epsu)
        sec_def.concrete02_epsr.append(epsr)
        sec_def.concrete02_sigmr.append(ec0 * epsr)


def _fiber_section2d_is_single_definition_family(
    nonlinear_indices: List[Int], nonlinear_def_index: List[Int]
) -> Bool:
    if len(nonlinear_indices) <= 0:
        return False
    var first_def_index = nonlinear_def_index[nonlinear_indices[0]]
    for i in range(1, len(nonlinear_indices)):
        if nonlinear_def_index[nonlinear_indices[i]] != first_def_index:
            return False
    return True


def _build_fiber_section2d_def(
    fiber_offset: Int,
    fiber_count: Int,
    y_bar: Float64,
    fibers: List[FiberCell],
    uniaxial_defs: List[UniMaterialDef],
) -> FiberSection2dDef:
    var sec_def = FiberSection2dDef(fiber_offset, fiber_count, y_bar)
    var flat_enabled = fiber_flat_history_enabled()
    var initial_k11 = 0.0
    var initial_k12 = 0.0
    var initial_k22 = 0.0
    for i in range(fiber_count):
        var cell = fibers[fiber_offset + i]
        var def_index = cell.def_index
        if def_index < 0 or def_index >= len(uniaxial_defs):
            abort("FiberSection2d fiber material definition out of range")
        var mat_def = uniaxial_defs[def_index]
        var y_rel = cell.y - y_bar
        var initial_ks = uni_mat_initial_tangent(mat_def) * cell.area
        initial_k11 += initial_ks
        initial_k12 += -initial_ks * y_rel
        initial_k22 += initial_ks * y_rel * y_rel
        if uni_mat_is_elastic(mat_def):
            sec_def.elastic_y_rel.append(y_rel)
            sec_def.elastic_area.append(cell.area)
            sec_def.elastic_modulus.append(uni_mat_initial_tangent(mat_def))
            sec_def.elastic_def_index.append(def_index)
        else:
            var nonlinear_index = len(sec_def.nonlinear_y_rel)
            sec_def.nonlinear_y_rel.append(y_rel)
            sec_def.nonlinear_area.append(cell.area)
            sec_def.nonlinear_def_index.append(def_index)
            sec_def.nonlinear_mat_defs.append(mat_def)
            sec_def.steel02_family_position_by_nonlinear_index.append(-1)
            sec_def.concrete02_family_position_by_nonlinear_index.append(-1)
            sec_def.flat_index_by_nonlinear_index.append(-1)
            if mat_def.strain_limits or mat_def.fatigue.enabled:
                sec_def.fallback_nonlinear_indices.append(nonlinear_index)
                sec_def.other_nonlinear_indices.append(nonlinear_index)
            elif mat_def.mat_type == UniMaterialTypeTag.Steel01 and not mat_def.steel01_isotropic():
                sec_def.steel01_nonlinear_indices.append(nonlinear_index)
            elif mat_def.mat_type == UniMaterialTypeTag.Concrete01:
                sec_def.concrete01_nonlinear_indices.append(nonlinear_index)
            elif mat_def.mat_type == UniMaterialTypeTag.Steel02:
                sec_def.steel02_y_rel.append(y_rel)
                sec_def.steel02_area.append(cell.area)
                sec_def.steel02_mat_defs.append(mat_def)
                sec_def.steel02_family_position_by_nonlinear_index[nonlinear_index] = len(
                    sec_def.steel02_nonlinear_indices
                )
                sec_def.steel02_nonlinear_indices.append(nonlinear_index)
            elif mat_def.mat_type == UniMaterialTypeTag.Concrete02:
                sec_def.concrete02_y_rel.append(y_rel)
                sec_def.concrete02_area.append(cell.area)
                sec_def.concrete02_mat_defs.append(mat_def)
                sec_def.concrete02_family_position_by_nonlinear_index[nonlinear_index] = len(
                    sec_def.concrete02_nonlinear_indices
                )
                sec_def.concrete02_nonlinear_indices.append(nonlinear_index)
            else:
                sec_def.fallback_nonlinear_indices.append(nonlinear_index)
                var flat = sec_def.flat_history.add(
                    def_index, mat_def, y_rel, 0.0
                ) if flat_enabled else -1
                sec_def.flat_index_by_nonlinear_index[nonlinear_index] = flat
                if flat < 0:
                    sec_def.other_nonlinear_indices.append(nonlinear_index)
    var compact_enabled = fiber_compact_history_enabled()
    for i in sec_def.other_nonlinear_indices:
        sec_def.runtime_other_states.add_site(
            sec_def.nonlinear_mat_defs[i], compact_enabled, sec_def.nonlinear_def_index[i]
        )
    sec_def.flat_history.finish_definition()
    sec_def.elastic_count = len(sec_def.elastic_y_rel)
    sec_def.nonlinear_count = len(sec_def.nonlinear_y_rel)
    var steel02_nonlinear_indices = sec_def.steel02_nonlinear_indices.copy()
    var steel02_y_rel = sec_def.steel02_y_rel.copy()
    var steel02_area = sec_def.steel02_area.copy()
    var steel02_mat_defs = sec_def.steel02_mat_defs.copy()
    sec_def.steel02_nonlinear_indices = []
    sec_def.steel02_y_rel = []
    sec_def.steel02_area = []
    sec_def.steel02_mat_defs = []
    _fiber_section2d_rebuild_grouped_family(
        steel02_nonlinear_indices,
        sec_def.nonlinear_def_index,
        steel02_y_rel,
        steel02_area,
        steel02_mat_defs,
        sec_def.steel02_family_position_by_nonlinear_index,
        sec_def.steel02_nonlinear_indices,
        sec_def.steel02_y_rel,
        sec_def.steel02_area,
        sec_def.steel02_mat_defs,
        sec_def.steel02_group_offsets,
        sec_def.steel02_group_counts,
        sec_def.steel02_group_padded_counts,
        sec_def.steel02_group_mat_defs,
    )
    var concrete02_nonlinear_indices = sec_def.concrete02_nonlinear_indices.copy()
    var concrete02_y_rel = sec_def.concrete02_y_rel.copy()
    var concrete02_area = sec_def.concrete02_area.copy()
    var concrete02_mat_defs = sec_def.concrete02_mat_defs.copy()
    sec_def.concrete02_nonlinear_indices = []
    sec_def.concrete02_y_rel = []
    sec_def.concrete02_area = []
    sec_def.concrete02_mat_defs = []
    _fiber_section2d_rebuild_grouped_family(
        concrete02_nonlinear_indices,
        sec_def.nonlinear_def_index,
        concrete02_y_rel,
        concrete02_area,
        concrete02_mat_defs,
        sec_def.concrete02_family_position_by_nonlinear_index,
        sec_def.concrete02_nonlinear_indices,
        sec_def.concrete02_y_rel,
        sec_def.concrete02_area,
        sec_def.concrete02_mat_defs,
        sec_def.concrete02_group_offsets,
        sec_def.concrete02_group_counts,
        sec_def.concrete02_group_padded_counts,
        sec_def.concrete02_group_mat_defs,
    )
    _fiber_section2d_build_steel02_param_arrays(sec_def)
    _fiber_section2d_build_concrete02_param_arrays(sec_def)
    sec_def.steel02_count = len(sec_def.steel02_nonlinear_indices)
    sec_def.concrete02_count = len(sec_def.concrete02_nonlinear_indices)
    sec_def.steel02_single_definition = _fiber_section2d_is_single_definition_family(
        sec_def.steel02_nonlinear_indices, sec_def.nonlinear_def_index
    )
    if sec_def.steel02_single_definition:
        sec_def.steel02_single_mat_def = sec_def.steel02_group_mat_defs[0]
    sec_def.concrete02_single_definition = _fiber_section2d_is_single_definition_family(
        sec_def.concrete02_nonlinear_indices, sec_def.nonlinear_def_index
    )
    if sec_def.concrete02_single_definition:
        sec_def.concrete02_single_mat_def = sec_def.concrete02_group_mat_defs[0]
    sec_def.steel02_padded_count = len(sec_def.steel02_y_rel)
    sec_def.steel02_instance_stride = sec_def.steel02_padded_count
    sec_def.concrete02_padded_count = len(sec_def.concrete02_y_rel)
    sec_def.concrete02_instance_stride = sec_def.concrete02_padded_count
    var det = initial_k11 * initial_k22 - initial_k12 * initial_k12
    if abs(det) > 1.0e-40:
        var inv_det = 1.0 / det
        sec_def.initial_flex_valid = True
        sec_def.initial_f00 = initial_k22 * inv_det
        sec_def.initial_f01 = -initial_k12 * inv_det
        sec_def.initial_f10 = sec_def.initial_f01
        sec_def.initial_f11 = initial_k11 * inv_det
    return sec_def


@always_inline
def _fiber_section2d_elastic_response_simd[
    width: Int
](
    y_rel: List[Float64],
    area: List[Float64],
    modulus: List[Float64],
    count: Int,
    eps0: Float64,
    kappa: Float64,
) -> Tuple[Float64, Float64, Float64, Float64, Float64]:
    var axial_force = 0.0
    var moment_z = 0.0
    var k11 = 0.0
    var k12 = 0.0
    var k22 = 0.0

    def accumulate_chunk[
        chunk: Int
    ](i: Int) {imm, mut axial_force, mut moment_z, mut k11, mut k12, mut k22}:
        var y_vec = load_float64_contiguous_simd[chunk](y_rel, i)
        var area_vec = load_float64_contiguous_simd[chunk](area, i)
        var modulus_vec = load_float64_contiguous_simd[chunk](modulus, i)
        var ks_vec = modulus_vec * area_vec
        var fs_vec = ks_vec * (
            SIMD[DType.float64, chunk](eps0) - y_vec * SIMD[DType.float64, chunk](kappa)
        )
        axial_force += fs_vec.reduce_add()
        moment_z += (-fs_vec * y_vec).reduce_add()
        k11 += ks_vec.reduce_add()
        k12 += (-ks_vec * y_vec).reduce_add()
        k22 += (ks_vec * y_vec * y_vec).reduce_add()

    vectorize[width](count, accumulate_chunk)

    if count > 0:
        var modulus0 = modulus[0]
        var uniform_modulus = True
        for j in range(1, count):
            if modulus[j] != modulus0:
                uniform_modulus = False
                break
        if uniform_modulus:
            k12 = 0.0

    return (axial_force, moment_z, k11, k12, k22)


def _append_rect_patch_cells(
    patch: PythonObject,
    uniaxial_def_by_id: List[Int],
    mut fibers: List[FiberCell],
    mut area_sum: Float64,
    mut qz_sum: Float64,
) raises:
    var mat_id = Int(patch["material"])
    var def_index = _resolve_uniaxial_def_index(mat_id, uniaxial_def_by_id)
    var ny = Int(patch["num_subdiv_y"])
    var nz = Int(patch["num_subdiv_z"])
    if ny <= 0 or nz <= 0:
        abort("FiberSection2d patch rect requires num_subdiv_y and num_subdiv_z > 0")

    var y_i = Float64(patch["y_i"])
    var z_i = Float64(patch["z_i"])
    var y_j = Float64(patch["y_j"])
    var z_j = Float64(patch["z_j"])

    var dy = (y_j - y_i) / Float64(ny)
    var dz = (z_j - z_i) / Float64(nz)
    if dy == 0.0 or dz == 0.0:
        abort("FiberSection2d patch rect must have non-zero side lengths")

    # OpenSees creates rect fibers via QuadPatch, with IJ varying fastest.
    # The rect command swaps only the z endpoints when the area is negative.
    var swap_z = (dy < 0.0) != (dz < 0.0)
    var z_start = z_j if swap_z else z_i
    var z_step = -dz if swap_z else dz
    var area = dy * z_step

    for iz in range(nz):
        var z = z_start + (Float64(iz) + 0.5) * z_step
        for iy in range(ny):
            var y = y_i + (Float64(iy) + 0.5) * dy
            fibers.append(FiberCell(y, z, area, def_index))
            area_sum += area
            qz_sum += area * y


def _append_quadr_patch_cells(
    patch: PythonObject,
    uniaxial_def_by_id: List[Int],
    mut fibers: List[FiberCell],
    mut area_sum: Float64,
    mut qz_sum: Float64,
) raises:
    var mat_id = Int(patch["material"])
    var def_index = _resolve_uniaxial_def_index(mat_id, uniaxial_def_by_id)
    var ny = Int(patch["num_subdiv_y"])
    var nz = Int(patch["num_subdiv_z"])
    if ny <= 0 or nz <= 0:
        abort("FiberSection2d patch quadr requires num_subdiv_y and num_subdiv_z > 0")

    var y_i = Float64(patch["y_i"])
    var z_i = Float64(patch["z_i"])
    var y_j = Float64(patch["y_j"])
    var z_j = Float64(patch["z_j"])
    var y_k = Float64(patch["y_k"])
    var z_k = Float64(patch["z_k"])
    var y_l = Float64(patch["y_l"])
    var z_l = Float64(patch["z_l"])

    for iz in range(nz):
        var v0 = Float64(iz) / Float64(nz)
        var v1 = Float64(iz + 1) / Float64(nz)
        for iy in range(ny):
            var u0 = Float64(iy) / Float64(ny)
            var u1 = Float64(iy + 1) / Float64(ny)

            var y00 = (
                (1.0 - u0) * (1.0 - v0) * y_i
                + u0 * (1.0 - v0) * y_j
                + u0 * v0 * y_k
                + (1.0 - u0) * v0 * y_l
            )
            var z00 = (
                (1.0 - u0) * (1.0 - v0) * z_i
                + u0 * (1.0 - v0) * z_j
                + u0 * v0 * z_k
                + (1.0 - u0) * v0 * z_l
            )
            var y10 = (
                (1.0 - u1) * (1.0 - v0) * y_i
                + u1 * (1.0 - v0) * y_j
                + u1 * v0 * y_k
                + (1.0 - u1) * v0 * y_l
            )
            var z10 = (
                (1.0 - u1) * (1.0 - v0) * z_i
                + u1 * (1.0 - v0) * z_j
                + u1 * v0 * z_k
                + (1.0 - u1) * v0 * z_l
            )
            var y11 = (
                (1.0 - u1) * (1.0 - v1) * y_i
                + u1 * (1.0 - v1) * y_j
                + u1 * v1 * y_k
                + (1.0 - u1) * v1 * y_l
            )
            var z11 = (
                (1.0 - u1) * (1.0 - v1) * z_i
                + u1 * (1.0 - v1) * z_j
                + u1 * v1 * z_k
                + (1.0 - u1) * v1 * z_l
            )
            var y01 = (
                (1.0 - u0) * (1.0 - v1) * y_i
                + u0 * (1.0 - v1) * y_j
                + u0 * v1 * y_k
                + (1.0 - u0) * v1 * y_l
            )
            var z01 = (
                (1.0 - u0) * (1.0 - v1) * z_i
                + u0 * (1.0 - v1) * z_j
                + u0 * v1 * z_k
                + (1.0 - u0) * v1 * z_l
            )

            var twice_area = (
                y00 * z10
                + y10 * z11
                + y11 * z01
                + y01 * z00
                - z00 * y10
                - z10 * y11
                - z11 * y01
                - z01 * y00
            )
            var area = abs(twice_area) * 0.5
            if area <= 0.0:
                abort("FiberSection2d patch quadr generated zero-area cell")

            var centroid = quad_cell_centroid(y00, z00, y10, z10, y11, z11, y01, z01)
            var yc = centroid[0]
            var zc = centroid[1]
            fibers.append(FiberCell(yc, zc, area, def_index))
            area_sum += area
            qz_sum += area * yc


def _append_straight_layer_cells(
    layer: PythonObject,
    uniaxial_def_by_id: List[Int],
    mut fibers: List[FiberCell],
    mut area_sum: Float64,
    mut qz_sum: Float64,
) raises:
    var mat_id = Int(layer["material"])
    var def_index = _resolve_uniaxial_def_index(mat_id, uniaxial_def_by_id)
    var num_bars = Int(layer["num_bars"])
    if num_bars <= 0:
        abort("FiberSection2d layer straight requires num_bars > 0")
    var bar_area = Float64(layer["bar_area"])
    if bar_area <= 0.0:
        abort("FiberSection2d layer straight requires bar_area > 0")

    var y_start = Float64(layer["y_start"])
    var z_start = Float64(layer["z_start"])
    var y_end = Float64(layer["y_end"])
    var z_end = Float64(layer["z_end"])

    if num_bars == 1:
        var y = 0.5 * (y_start + y_end)
        var z = 0.5 * (z_start + z_end)
        fibers.append(FiberCell(y, z, bar_area, def_index))
        area_sum += bar_area
        qz_sum += bar_area * y
        return

    for i in range(num_bars):
        var t = Float64(i) / Float64(num_bars - 1)
        var y = y_start + (y_end - y_start) * t
        var z = z_start + (z_end - z_start) * t
        fibers.append(FiberCell(y, z, bar_area, def_index))
        area_sum += bar_area
        qz_sum += bar_area * y


def _fiber_cell_orders_before(a: FiberCell, b: FiberCell) -> Bool:
    if a.def_index != b.def_index:
        return a.def_index < b.def_index
    return a.y < b.y


def _condense_fiber_cells_by_y(
    mut fibers: List[FiberCell],
    fiber_offset: Int,
    retain_recorder_sites: Bool = False,
    reference_order: Bool = False,
    y_bar: Float64 = 0.0,
) -> List[FiberRecorderSite]:
    """Merge the fibers of one 2D section that share a material and a y coordinate.

    In a 2D section the fiber strain is `eps0 - y * kappa`, so same-material fibers
    at the same y see the same strain history and carry the same stress forever.
    They are one fiber with the summed area. A rectangular patch with `ny x nz`
    subdivisions therefore needs `ny` fibers, not `ny * nz`, which is the bulk of
    the work in section state determination.

    The merged fiber sits at the area-weighted mean y, so the section's area and
    first moment are unchanged and the second moment moves by O(tolerance^2).
    """
    var count = len(fibers) - fiber_offset
    var recorder_sites: List[FiberRecorderSite] = []
    if retain_recorder_sites:
        recorder_sites.reserve(count)
        for i in range(count):
            ref cell = fibers[fiber_offset + i]
            recorder_sites.append(FiberRecorderSite(cell.y, i, cell.area))
    if count <= 1:
        return recorder_sites^

    var y_min = fibers[fiber_offset].y
    var y_max = y_min
    for i in range(1, count):
        var y = fibers[fiber_offset + i].y
        if y < y_min:
            y_min = y
        if y > y_max:
            y_max = y
    # Patch generators interpolate corner coordinates, so fibers of one row can
    # differ by a few ulps. The tolerance is far below any modeling resolution.
    var merge_tolerance = 1.0e-10 * (y_max - y_min)

    # Bottom-up merge sort by (material, y), stable so equal keys keep input order.
    var sorted_cells: List[IndexedFiberCell] = []
    sorted_cells.reserve(count)
    for i in range(count):
        sorted_cells.append(IndexedFiberCell(fibers[fiber_offset + i], i))
    var merge_work: List[IndexedFiberCell] = []
    merge_work.resize(count, IndexedFiberCell())
    var width = 1
    while width < count:
        var start = 0
        while start < count:
            var mid = start + width
            if mid > count:
                mid = count
            var stop = start + 2 * width
            if stop > count:
                stop = count
            var left = start
            var right = mid
            var out = start
            while left < mid and right < stop:
                if _fiber_cell_orders_before(sorted_cells[right].cell, sorted_cells[left].cell):
                    merge_work[out] = sorted_cells[right]
                    right += 1
                else:
                    merge_work[out] = sorted_cells[left]
                    left += 1
                out += 1
            while left < mid:
                merge_work[out] = sorted_cells[left]
                left += 1
                out += 1
            while right < stop:
                merge_work[out] = sorted_cells[right]
                right += 1
                out += 1
            start = stop
        for i in range(count):
            sorted_cells[i] = merge_work[i]
        width *= 2

    var merged_count = 0
    var group_start = 0
    while group_start < count:
        var group_def = sorted_cells[group_start].cell.def_index
        var group_y = sorted_cells[group_start].cell.y
        var group_y_rel = group_y - y_bar
        var area = 0.0
        var area_y = 0.0
        var area_z = 0.0
        var group_end = group_start
        while (
            group_end < count
            and sorted_cells[group_end].cell.def_index == group_def
            and (
                fiber_same_bits(
                    sorted_cells[group_end].cell.y - y_bar, group_y_rel
                ) if reference_order else sorted_cells[group_end].cell.y
                - group_y
                <= merge_tolerance
            )
        ):
            ref indexed_cell = sorted_cells[group_end]
            ref cell = indexed_cell.cell
            if retain_recorder_sites:
                recorder_sites[indexed_cell.index].cell_index = merged_count
            area += cell.area
            area_y += cell.area * cell.y
            area_z += cell.area * cell.z
            group_end += 1
        fibers[fiber_offset + merged_count] = FiberCell(
            group_y if reference_order else area_y / area, area_z / area, area, group_def
        )
        merged_count += 1
        group_start = group_end

    fibers.resize(fiber_offset + merged_count, FiberCell())
    return recorder_sites^


def _append_circ_patch_cells(
    patch: PythonObject,
    uniaxial_def_by_id: List[Int],
    mut fibers: List[FiberCell],
    mut area_sum: Float64,
    mut qz_sum: Float64,
) raises:
    var mat_id = Int(py=patch["material"])
    var n_circ = Int(py=patch["num_subdiv_circ"])
    var n_rad = Int(py=patch["num_subdiv_rad"])
    if n_circ <= 0 or n_rad <= 0:
        abort("FiberSection2d patch circ requires num_subdiv_circ and num_subdiv_rad > 0")
    var y_center = Float64(py=patch["y_center"])
    var z_center = Float64(py=patch["z_center"])
    var int_rad = Float64(py=patch["int_rad"])
    var ext_rad = Float64(py=patch["ext_rad"])
    var start_ang = Float64(py=patch.get("start_ang", 0.0))
    var end_ang = Float64(py=patch.get("end_ang", 360.0))
    if int_rad < 0.0 or ext_rad <= int_rad:
        abort("FiberSection2d patch circ requires 0 <= int_rad < ext_rad")
    var def_index = _resolve_uniaxial_def_index(mat_id, uniaxial_def_by_id)
    var pi = acos(-1.0)
    var init_rad = pi * start_ang / 180.0
    var final_rad = pi * end_ang / 180.0
    var delta_rad = (ext_rad - int_rad) / Float64(n_rad)
    var delta_theta = (final_rad - init_rad) / Float64(n_circ)
    if delta_theta == 0.0:
        abort("FiberSection2d patch circ requires non-zero angular span")
    for j in range(n_rad):
        var rad_j = int_rad + delta_rad * Float64(j)
        var rad_j1 = rad_j + delta_rad
        for i in range(n_circ):
            var theta_mid = init_rad + delta_theta * Float64(i) + delta_theta / 2.0
            var cell = circ_cell_area_and_centroid(
                rad_j, rad_j1, delta_theta, theta_mid, y_center, z_center
            )
            var cell_area = cell[0]
            var y = cell[1]
            var z = cell[2]
            if cell_area <= 0.0:
                abort("FiberSection2d patch circ generated non-positive area cell")
            fibers.append(FiberCell(y, z, cell_area, def_index))
            area_sum += cell_area
            qz_sum += cell_area * y


def _append_circ_layer_cells(
    layer: PythonObject,
    uniaxial_def_by_id: List[Int],
    mut fibers: List[FiberCell],
    mut area_sum: Float64,
    mut qz_sum: Float64,
) raises:
    var mat_id = Int(py=layer["material"])
    var num_bars = Int(py=layer["num_bars"])
    if num_bars <= 0:
        abort("FiberSection2d layer circ requires num_bars > 0")
    var bar_area = Float64(py=layer["bar_area"])
    if bar_area <= 0.0:
        abort("FiberSection2d layer circ requires bar_area > 0")
    var y_center = Float64(py=layer["y_center"])
    var z_center = Float64(py=layer["z_center"])
    var radius = Float64(py=layer["radius"])
    var has_angles = ("start_ang" in layer) and ("end_ang" in layer)
    var start_ang = Float64(py=layer.get("start_ang", 0.0))
    var end_ang = Float64(py=layer.get("end_ang", 360.0))
    var def_index = _resolve_uniaxial_def_index(mat_id, uniaxial_def_by_id)
    var ang = circ_layer_effective_angles(num_bars, start_ang, end_ang, has_angles)
    var init_rad = ang[0]
    var dtheta = ang[1]
    for i in range(num_bars):
        var theta = init_rad + dtheta * Float64(i)
        var y = y_center + radius * cos(theta)
        var z = z_center + radius * sin(theta)
        fibers.append(FiberCell(y, z, bar_area, def_index))
        area_sum += bar_area
        qz_sum += bar_area * y


def append_fiber_section2d_from_json(
    sec: PythonObject,
    uniaxial_def_by_id: List[Int],
    uniaxial_defs: List[UniMaterialDef],
    mut defs: List[FiberSection2dDef],
    mut fibers: List[FiberCell],
) raises:
    if String(sec["type"]) != "FiberSection2d":
        abort("append_fiber_section2d_from_json requires FiberSection2d")

    var params = sec["params"]
    var patches = params.get("patches", [])
    var layers = params.get("layers", [])
    if py_len(patches) == 0 and py_len(layers) == 0:
        abort("FiberSection2d requires at least one patch or layer")

    var fiber_offset = len(fibers)
    var area_sum = 0.0
    var qz_sum = 0.0

    for i in range(py_len(patches)):
        var patch = patches[i]
        var patch_type = String(patch["type"])
        if patch_type == "quad":
            patch_type = "quadr"
        if patch_type == "rect":
            _append_rect_patch_cells(patch, uniaxial_def_by_id, fibers, area_sum, qz_sum)
        elif patch_type == "quadr":
            _append_quadr_patch_cells(patch, uniaxial_def_by_id, fibers, area_sum, qz_sum)
        elif patch_type == "circ":
            _append_circ_patch_cells(patch, uniaxial_def_by_id, fibers, area_sum, qz_sum)
        else:
            abort("unsupported FiberSection2d patch type: " + patch_type)

    for i in range(py_len(layers)):
        var layer = layers[i]
        var layer_type = String(layer["type"])
        if layer_type == "straight":
            _append_straight_layer_cells(layer, uniaxial_def_by_id, fibers, area_sum, qz_sum)
        elif layer_type == "circ":
            _append_circ_layer_cells(layer, uniaxial_def_by_id, fibers, area_sum, qz_sum)
        else:
            abort("unsupported FiberSection2d layer type: " + layer_type)

    _ = _condense_fiber_cells_by_y(fibers, fiber_offset)
    var fiber_count = len(fibers) - fiber_offset
    if fiber_count <= 0:
        abort("FiberSection2d produced no fibers")
    if area_sum <= 0.0:
        abort("FiberSection2d total area must be > 0")
    var y_bar = qz_sum / area_sum

    defs.append(_build_fiber_section2d_def(fiber_offset, fiber_count, y_bar, fibers, uniaxial_defs))


def _append_rect_patch_cells_input(
    patch: FiberPatchInput,
    uniaxial_def_by_id: List[Int],
    mut fibers: List[FiberCell],
    mut area_sum: Float64,
    mut qz_sum: Float64,
):
    var mat_id = patch.material
    var def_index = _resolve_uniaxial_def_index(mat_id, uniaxial_def_by_id)
    var ny = patch.num_subdiv_y
    var nz = patch.num_subdiv_z
    if ny <= 0 or nz <= 0:
        abort("FiberSection2d patch rect requires num_subdiv_y and num_subdiv_z > 0")

    var y_i = patch.y_i
    var z_i = patch.z_i
    var y_j = patch.y_j
    var z_j = patch.z_j

    var dy = (y_j - y_i) / Float64(ny)
    var dz = (z_j - z_i) / Float64(nz)
    if dy == 0.0 or dz == 0.0:
        abort("FiberSection2d patch rect must have non-zero side lengths")

    # OpenSees creates rect fibers via QuadPatch, with IJ varying fastest.
    # The rect command swaps only the z endpoints when the area is negative.
    var swap_z = (dy < 0.0) != (dz < 0.0)
    var z_start = z_j if swap_z else z_i
    var z_step = -dz if swap_z else dz
    var area = dy * z_step

    for iz in range(nz):
        var z = z_start + (Float64(iz) + 0.5) * z_step
        for iy in range(ny):
            var y = y_i + (Float64(iy) + 0.5) * dy
            fibers.append(FiberCell(y, z, area, def_index))
            area_sum += area
            qz_sum += area * y


@always_inline
def _quad_fiber_vertex(
    xi: Float64, eta: Float64, y: StaticTuple[Float64, 4], z: StaticTuple[Float64, 4]
) -> Tuple[Float64, Float64]:
    var shape = StaticTuple[Float64, 4](
        (1.0 - xi) * (1.0 - eta) / 4.0,
        (1.0 + xi) * (1.0 - eta) / 4.0,
        (1.0 + xi) * (1.0 + eta) / 4.0,
        (1.0 - xi) * (1.0 + eta) / 4.0,
    )
    var mapped_y = 0.0
    var mapped_z = 0.0
    for i in range(4):
        mapped_y += shape[i] * y[i]
        mapped_z += shape[i] * z[i]
    return (mapped_y, mapped_z)


def _append_quadr_patch_cells_input(
    patch: FiberPatchInput,
    uniaxial_def_by_id: List[Int],
    mut fibers: List[FiberCell],
    mut area_sum: Float64,
    mut qz_sum: Float64,
):
    var def_index = _resolve_uniaxial_def_index(patch.material, uniaxial_def_by_id)
    var ny = patch.num_subdiv_y
    var nz = patch.num_subdiv_z
    if ny <= 0 or nz <= 0:
        abort("FiberSection2d patch quadr requires num_subdiv_y and num_subdiv_z > 0")

    var y = StaticTuple[Float64, 4](patch.y_i, patch.y_j, patch.y_k, patch.y_l)
    var z = StaticTuple[Float64, 4](patch.z_i, patch.z_j, patch.z_k, patch.z_l)
    var dxi = 2.0 / Float64(ny)
    var deta = 2.0 / Float64(nz)
    for iz in range(nz):
        var eta0 = -1.0 + deta * Float64(iz)
        var eta1 = -1.0 + deta * Float64(iz + 1)
        for iy in range(ny):
            var xi0 = -1.0 + dxi * Float64(iy)
            var xi1 = -1.0 + dxi * Float64(iy + 1)
            var v0 = _quad_fiber_vertex(xi0, eta0, y, z)
            var v1 = _quad_fiber_vertex(xi1, eta0, y, z)
            var v2 = _quad_fiber_vertex(xi1, eta1, y, z)
            var v3 = _quad_fiber_vertex(xi0, eta1, y, z)
            var geometry = quad_cell_geometry(
                v0[0], v0[1], v1[0], v1[1], v2[0], v2[1], v3[0], v3[1]
            )
            var area = abs(geometry[0])
            if area <= 0.0:
                abort("FiberSection2d patch quadr generated zero-area cell")
            var yc = geometry[1]
            var zc = geometry[2]
            fibers.append(FiberCell(yc, zc, area, def_index))
            area_sum += area
            qz_sum += yc * area


def _append_straight_layer_cells_input(
    layer: FiberLayerInput,
    uniaxial_def_by_id: List[Int],
    mut fibers: List[FiberCell],
    mut area_sum: Float64,
    mut qz_sum: Float64,
):
    var mat_id = layer.material
    var def_index = _resolve_uniaxial_def_index(mat_id, uniaxial_def_by_id)
    var num_bars = layer.num_bars
    if num_bars <= 0:
        abort("FiberSection2d layer straight requires num_bars > 0")
    var bar_area = layer.bar_area
    if bar_area <= 0.0:
        abort("FiberSection2d layer straight requires bar_area > 0")

    var y_start = layer.y_start
    var z_start = layer.z_start
    var y_end = layer.y_end
    var z_end = layer.z_end

    if num_bars == 1:
        var y = 0.5 * (y_start + y_end)
        var z = 0.5 * (z_start + z_end)
        fibers.append(FiberCell(y, z, bar_area, def_index))
        area_sum += bar_area
        qz_sum += bar_area * y
        return

    var dy = (y_end - y_start) / Float64(num_bars - 1)
    var dz = (z_end - z_start) / Float64(num_bars - 1)
    for i in range(num_bars):
        var y = y_start + dy * Float64(i)
        var z = z_start + dz * Float64(i)
        fibers.append(FiberCell(y, z, bar_area, def_index))
        area_sum += bar_area
        qz_sum += bar_area * y


def _append_direct_fibers_input(
    section_fibers: List[FiberInput],
    fiber_offset: Int,
    fiber_count: Int,
    uniaxial_def_by_id: List[Int],
    mut fibers: List[FiberCell],
    mut area_sum: Float64,
    mut qz_sum: Float64,
):
    for i in range(fiber_count):
        var fiber = section_fibers[fiber_offset + i]
        if fiber.area <= 0.0:
            abort("FiberSection2d fiber area must be > 0")
        var def_index = _resolve_uniaxial_def_index(fiber.material, uniaxial_def_by_id)
        fibers.append(FiberCell(fiber.y, fiber.z, fiber.area, def_index))
        area_sum += fiber.area
        qz_sum += fiber.area * fiber.y


def _append_circ_patch_cells_input(
    patch: FiberPatchInput,
    uniaxial_def_by_id: List[Int],
    mut fibers: List[FiberCell],
    mut area_sum: Float64,
    mut qz_sum: Float64,
):
    var n_circ = patch.num_subdiv_circ
    var n_rad = patch.num_subdiv_rad
    if n_circ <= 0 or n_rad <= 0:
        abort("FiberSection2d patch circ requires num_subdiv_circ and num_subdiv_rad > 0")
    if patch.int_rad < 0.0 or patch.ext_rad <= patch.int_rad:
        abort("FiberSection2d patch circ requires 0 <= int_rad < ext_rad")
    var def_index = _resolve_uniaxial_def_index(patch.material, uniaxial_def_by_id)
    var pi = acos(-1.0)
    var init_rad = pi * patch.start_ang / 180.0
    var final_rad = pi * patch.end_ang / 180.0
    var delta_rad = (patch.ext_rad - patch.int_rad) / Float64(n_rad)
    var delta_theta = (final_rad - init_rad) / Float64(n_circ)
    if delta_theta == 0.0:
        abort("FiberSection2d patch circ requires non-zero angular span")
    for j in range(n_rad):
        var rad_j = patch.int_rad + delta_rad * Float64(j)
        var rad_j1 = rad_j + delta_rad
        for i in range(n_circ):
            var theta_mid = init_rad + delta_theta * Float64(i) + delta_theta / 2.0
            var cell = circ_cell_area_and_centroid(
                rad_j, rad_j1, delta_theta, theta_mid, patch.y_center, patch.z_center
            )
            var cell_area = cell[0]
            var y = cell[1]
            var z = cell[2]
            if cell_area <= 0.0:
                abort("FiberSection2d patch circ generated non-positive area cell")
            fibers.append(FiberCell(y, z, cell_area, def_index))
            area_sum += cell_area
            qz_sum += cell_area * y


def _append_circ_layer_cells_input(
    layer: FiberLayerInput,
    uniaxial_def_by_id: List[Int],
    mut fibers: List[FiberCell],
    mut area_sum: Float64,
    mut qz_sum: Float64,
):
    if layer.num_bars <= 0:
        abort("FiberSection2d layer circ requires num_bars > 0")
    if layer.bar_area <= 0.0:
        abort("FiberSection2d layer circ requires bar_area > 0")
    var def_index = _resolve_uniaxial_def_index(layer.material, uniaxial_def_by_id)
    var ang = circ_layer_effective_angles(
        layer.num_bars, layer.start_ang, layer.end_ang, layer.has_angles
    )
    var init_rad = ang[0]
    var dtheta = ang[1]
    for i in range(layer.num_bars):
        var theta = init_rad + dtheta * Float64(i)
        var y = layer.y_center + layer.radius * cos(theta)
        var z = layer.z_center + layer.radius * sin(theta)
        fibers.append(FiberCell(y, z, layer.bar_area, def_index))
        area_sum += layer.bar_area
        qz_sum += layer.bar_area * y


def _append_section_patches_and_layers(
    sec: SectionInput,
    fiber_patches: List[FiberPatchInput],
    fiber_layers: List[FiberLayerInput],
    uniaxial_def_by_id: List[Int],
    mut fibers: List[FiberCell],
    mut area_sum: Float64,
    mut qz_sum: Float64,
):
    for i in range(sec.fiber_patch_count):
        var patch = fiber_patches[sec.fiber_patch_offset + i]
        if patch.type == "rect":
            _append_rect_patch_cells_input(patch, uniaxial_def_by_id, fibers, area_sum, qz_sum)
        elif patch.type == "quadr":
            _append_quadr_patch_cells_input(patch, uniaxial_def_by_id, fibers, area_sum, qz_sum)
        elif patch.type == "circ":
            _append_circ_patch_cells_input(patch, uniaxial_def_by_id, fibers, area_sum, qz_sum)
        else:
            abort("unsupported FiberSection2d patch type: " + patch.type)

    for i in range(sec.fiber_layer_count):
        var layer = fiber_layers[sec.fiber_layer_offset + i]
        if layer.type == "straight":
            _append_straight_layer_cells_input(layer, uniaxial_def_by_id, fibers, area_sum, qz_sum)
        elif layer.type == "circ":
            _append_circ_layer_cells_input(layer, uniaxial_def_by_id, fibers, area_sum, qz_sum)
        else:
            abort("unsupported FiberSection2d layer type: " + layer.type)


def interaction_section_from_input(
    sec: SectionInput,
    patches: List[FiberPatchInput],
    layers: List[FiberLayerInput],
    direct: List[FiberInput],
    definitions: List[UniMaterialDef],
    def_by_compact: List[Int],
    compact_by_raw: List[Int],
) -> InteractionSection:
    var result = InteractionSection()
    ref geometry = sec.interaction_geometry.value()[]
    var raw_by_def = List[Int](length=len(definitions), fill=-1)
    for raw in range(len(compact_by_raw)):
        var compact = compact_by_raw[raw]
        if compact >= 0 and def_by_compact[compact] >= 0:
            raw_by_def[def_by_compact[compact]] = raw
    var cells = List[FiberCell]()
    var area = 0.0
    var moment = 0.0
    _append_direct_fibers_input(
        direct, sec.fiber_offset, sec.fiber_count, def_by_compact, cells, area, moment
    )
    _append_section_patches_and_layers(sec, patches, layers, def_by_compact, cells, area, moment)
    for cell in cells:
        var count = len(result.strips)
        if count == 0 or abs(result.strips[count - 1].y + cell.y) >= 2.220446049250313e-16:
            if count >= len(geometry.thickness):
                abort("FiberInt number of fiber strips disagrees with -NStrip")
            result.strips.append(InteractionStrip(-cell.y, geometry.thickness[count]))
        ref strip = result.strips[len(result.strips) - 1]
        strip.area += cell.area
        strip.fibers.append(
            InteractionFiber(
                cell.area, raw_by_def[cell.def_index] > 1000, definitions[cell.def_index]
            )
        )
    if len(result.strips) != len(geometry.thickness):
        abort("FiberInt number of fiber strips disagrees with -NStrip")
    result.horizontal_areas = geometry.horizontal_areas.copy()
    var n = len(geometry.horizontal_tags)
    for h in range(n):
        var raw = geometry.horizontal_tags[h]
        if raw < 0 or raw >= len(compact_by_raw) or compact_by_raw[raw] < 0:
            abort("FiberInt missing horizontal material")
        var index = _resolve_uniaxial_def_index(compact_by_raw[raw], def_by_compact)
        for strip in range(len(result.strips)):
            var slot = h * n + strip
            var fiber = InteractionFiber(geometry.horizontal_areas[h], True, definitions[index])
            while len(result.transverse) <= slot:
                result.transverse.append(fiber.copy())
            result.transverse[slot] = fiber^
    result.finish_geometry()
    return result^


def append_fiber_section2d_from_input(
    sec: SectionInput,
    fiber_patches: List[FiberPatchInput],
    fiber_layers: List[FiberLayerInput],
    section_fibers: List[FiberInput],
    uniaxial_def_by_id: List[Int],
    uniaxial_defs: List[UniMaterialDef],
    mut defs: List[FiberSection2dDef],
    mut fibers: List[FiberCell],
    reference_order: Bool = False,
):
    if sec.type != "FiberSection2d":
        abort("append_fiber_section2d_from_input requires FiberSection2d")
    if sec.fiber_patch_count == 0 and sec.fiber_layer_count == 0 and sec.fiber_count == 0:
        abort("FiberSection2d requires at least one patch, layer, or fiber")

    var fiber_offset = len(fibers)
    var area_sum = 0.0
    var qz_sum = 0.0

    _append_section_patches_and_layers(
        sec, fiber_patches, fiber_layers, uniaxial_def_by_id, fibers, area_sum, qz_sum
    )
    _append_direct_fibers_input(
        section_fibers,
        sec.fiber_offset,
        sec.fiber_count,
        uniaxial_def_by_id,
        fibers,
        area_sum,
        qz_sum,
    )

    var y_bar = qz_sum / area_sum if area_sum > 0.0 else 0.0
    var recorder_sites = _condense_fiber_cells_by_y(
        fibers, fiber_offset, True, reference_order, y_bar
    )
    if sec.wide_flange and len(fibers) > fiber_offset:
        var profile = sec.wide_flange.value()
        var material = fibers[fiber_offset].def_index
        if (
            profile.dimensions[0] == 2.0 * profile.dimensions[3]
            and uniaxial_defs[material].mat_type == UniMaterialTypeTag.Hardening
        ):
            # In a zero-depth web the reference's fibers share one strain.
            # Keep their common trial history even though their force is zero.
            fibers.append(FiberCell(0.0, 0.0, 0.0, material))
    var fiber_count = len(fibers) - fiber_offset
    if fiber_count <= 0:
        abort("FiberSection2d produced no fibers")
    if area_sum <= 0.0:
        abort("FiberSection2d total area must be > 0")
    var definition = _build_fiber_section2d_def(
        fiber_offset, fiber_count, y_bar, fibers, uniaxial_defs
    )
    if reference_order:
        definition.reference_order = True
        var cell_to_slot = List[Int](length=fiber_count, fill=0)
        var elastic = 0
        var nonlinear = 0
        for i in range(fiber_count):
            var material = fibers[fiber_offset + i].def_index
            if uni_mat_is_elastic(uniaxial_defs[material]):
                cell_to_slot[i] = -elastic - 1
                elastic += 1
            else:
                cell_to_slot[i] = nonlinear
                nonlinear += 1
        var other_by_nonlinear = List[Int](length=nonlinear, fill=-1)
        for i in range(len(definition.other_nonlinear_indices)):
            other_by_nonlinear[definition.other_nonlinear_indices[i]] = i
        var runs: List[OrderedFiberRun] = []
        var k11 = 0.0
        var k12 = 0.0
        var k22 = 0.0
        for i in range(len(recorder_sites)):
            ref site = recorder_sites[i]
            var slot = cell_to_slot[site.cell_index]
            var family = OrderedFiberFamily.RUNTIME
            if slot < 0:
                family = OrderedFiberFamily.ELASTIC
                slot = -slot - 1
            elif definition.steel02_family_position_by_nonlinear_index[slot] >= 0:
                family = OrderedFiberFamily.STEEL02
                slot = definition.steel02_family_position_by_nonlinear_index[slot]
            elif definition.concrete02_family_position_by_nonlinear_index[slot] >= 0:
                family = OrderedFiberFamily.CONCRETE02
                slot = definition.concrete02_family_position_by_nonlinear_index[slot]
            elif definition.flat_index_by_nonlinear_index[slot] >= 0:
                family = OrderedFiberFamily.FLAT
                slot = definition.flat_index_by_nonlinear_index[slot]
            elif other_by_nonlinear[slot] >= 0:
                family = OrderedFiberFamily.OTHER
                slot = other_by_nonlinear[slot]
            site.material_slot = slot
            site.lever = -(site.y - y_bar)
            if len(runs) == 0 or runs[len(runs) - 1].family != family:
                runs.append(OrderedFiberRun(family, i + 1))
            else:
                runs[len(runs) - 1].stop = i + 1
            var material = fibers[fiber_offset + site.cell_index].def_index
            var axial = uni_mat_initial_tangent(uniaxial_defs[material]) * site.area
            var lever = site.lever
            var coupling = axial * lever
            k11 += axial
            k12 += coupling
            k22 += coupling * lever
        definition.ordered_runs = ArcPointer(runs^)
        var initial = _ordered_section_flexibility(k11, k12, k22)
        definition.initial_flex_valid = initial[0]
        definition.initial_f00 = initial[1]
        definition.initial_f01 = initial[2]
        definition.initial_f10 = initial[3]
        definition.initial_f11 = initial[4]
    definition.recorder_sites = ArcPointer(recorder_sites^)
    defs.append(definition^)


def fiber_section2d_init_states(
    mut defs: List[FiberSection2dDef],
    fibers: List[FiberCell],
    uniaxial_defs: List[UniMaterialDef],
    mut uniaxial_states: List[UniMaterialState],
    mut uniaxial_state_defs: List[Int],
    mut section_uniaxial_offsets: List[Int],
    mut section_uniaxial_counts: List[Int],
) -> Bool:
    section_uniaxial_offsets.resize(len(defs), 0)
    section_uniaxial_counts.resize(len(defs), 0)
    var used_nonelastic = False

    for s in range(len(defs)):
        ref sec_def = defs[s]
        section_uniaxial_offsets[s] = fiber_section2d_runtime_alloc_instances(sec_def, 1)
        section_uniaxial_counts[s] = sec_def.fiber_count
        if sec_def.fiber_offset < 0 or sec_def.fiber_offset + sec_def.fiber_count > len(fibers):
            abort("FiberSection2d fiber data out of range")
        for i in range(sec_def.elastic_count):
            var def_index = sec_def.elastic_def_index[i]
            if def_index < 0 or def_index >= len(uniaxial_defs):
                abort("FiberSection2d fiber material definition out of range")
            uniaxial_state_defs.append(def_index)
        for i in range(sec_def.nonlinear_count):
            var mat_def = sec_def.nonlinear_mat_defs[i]
            var def_index = sec_def.nonlinear_def_index[i]
            uniaxial_state_defs.append(def_index)
            if not uni_mat_is_elastic(mat_def):
                used_nonelastic = True

    return used_nonelastic


def fiber_material_failure(state: UniMaterialState) -> Float64:
    var failed = (
        state.fatigue.failed
        or (state.min_max and state.min_max.value().committed_failed)
        or (len(state.fracture) > 0 and state.fracture[0].committed_failed)
        or (len(state.ductile_fracture) > 0 and state.ductile_fracture[0].failed)
    )
    return 1.0 if failed else 0.0


def _uniaxial_fiber_values(
    response: String, stress: Float64, strain: Float64, tangent: Float64, initial: Float64
) -> List[Float64]:
    if response == "failed":
        return [0.0]
    if response == "stress":
        return [stress]
    if response == "strain":
        return [strain]
    if response == "tangent":
        return [tangent]
    if response == "plasticStrain":
        return [strain - stress / initial]
    if response == "stressStrainTangent":
        return [stress, strain, tangent]
    if response == "TempElong":
        return [0.0, 0.0]
    return [stress, strain]


def fiber_fallback_energy(state: UniMaterialState) -> Float64:
    if state.material_type == UniMaterialTypeTag.Hysteretic and not (
        state.min_max or state.fatigue.params.enabled
    ):
        return state.hysteretic_c.energy
    return 0.0


def planar_fallback_section_energy(
    section: FiberSection2dDef, inst: Int, materials: List[UniMaterialDef]
) -> Float64:
    var energy = 0.0
    var other = 0
    for fiber in section.fallback_nonlinear_indices:
        var flat = section.flat_index_by_nonlinear_index[fiber]
        var work: Float64
        if flat >= 0:
            var material = materials[section.nonlinear_def_index[fiber]].mat_type
            work = section.flat_history.committed_energy(inst, flat, material)
        else:
            work = section.runtime_other_states.energy(inst, other)
            other += 1
        energy += section.nonlinear_area[fiber] * work
    return energy


def fiber_section2d_fiber_stress_strain(
    sec_def: FiberSection2dDef,
    cells: List[FiberCell],
    section_state_offset: Int,
    eps0: Float64,
    kappa: Float64,
    requested_y: Float64,
    material: Int,
    materials: List[UniMaterialDef],
    response: String,
    requested_fiber: Optional[Int] = None,
) -> List[Float64]:
    # FiberSection2d::setResponse uses the original y-coordinate, ignores z,
    # and retains the first matching fiber at an equal distance.
    var selected = -1
    var distance = 0.0
    if not sec_def.recorder_sites:
        return []
    ref sites = sec_def.recorder_sites.value()[]
    if requested_fiber:
        var index = requested_fiber.value()
        if index >= len(sites):
            return []
        return _planar_fiber_cell_values(
            sec_def,
            cells,
            section_state_offset,
            eps0,
            kappa,
            sites[index].cell_index,
            materials,
            response,
        )
    for site in sites:
        if material == -1 or cells[sec_def.fiber_offset + site.cell_index].def_index == material:
            var dy = site.y - requested_y
            var candidate = dy * dy
            if selected < 0 or candidate < distance:
                selected = site.cell_index
                distance = candidate
    if selected < 0:
        return []
    return _planar_fiber_cell_values(
        sec_def, cells, section_state_offset, eps0, kappa, selected, materials, response
    )


def _planar_fiber_cell_values(
    sec_def: FiberSection2dDef,
    cells: List[FiberCell],
    section_state_offset: Int,
    eps0: Float64,
    kappa: Float64,
    selected: Int,
    materials: List[UniMaterialDef],
    response: String,
) -> List[Float64]:
    var material = cells[sec_def.fiber_offset + selected].def_index
    var initial = uni_mat_initial_tangent(materials[material])
    var ordinal = 0
    for i in range(selected):
        if cells[sec_def.fiber_offset + i].def_index == material:
            ordinal += 1
    for i in range(sec_def.elastic_count):
        if sec_def.elastic_def_index[i] == material:
            if ordinal == 0:
                if response == "energy":
                    return [0.0]
                var strain = eps0 - sec_def.elastic_y_rel[i] * kappa
                return _uniaxial_fiber_values(
                    response,
                    sec_def.elastic_modulus[i] * strain,
                    strain,
                    sec_def.elastic_modulus[i],
                    initial,
                )
            ordinal -= 1

    var local_offset = _fiber_section2d_runtime_local_offset(
        sec_def, section_state_offset, sec_def.fiber_count
    )
    for i in range(sec_def.nonlinear_count):
        if sec_def.nonlinear_def_index[i] != material:
            continue
        if ordinal != 0:
            ordinal -= 1
            continue
        if sec_def.steel02_family_position_by_nonlinear_index[i] >= 0:
            var slot = _fiber_section2d_runtime_steel02_slot(sec_def, local_offset, i)
            if response == "energy":
                return [sec_def.runtime_s2_energy[slot]]
            return _uniaxial_fiber_values(
                response,
                sec_def.runtime_s2_sig_t[slot],
                sec_def.runtime_s2_eps_t[slot],
                sec_def.runtime_s2_tangent_t[slot],
                initial,
            )
        if sec_def.concrete02_family_position_by_nonlinear_index[i] >= 0:
            var slot = _fiber_section2d_runtime_concrete02_slot(sec_def, local_offset, i)
            if response == "energy":
                return [sec_def.runtime_c2_energy[slot]]
            return _uniaxial_fiber_values(
                response,
                sec_def.runtime_c2_sig_t[slot],
                sec_def.runtime_c2_eps_t[slot],
                sec_def.runtime_c2_tangent_t[slot],
                initial,
            )
        var flat = sec_def.flat_index_by_nonlinear_index[i]
        if flat >= 0:
            var inst = local_offset // sec_def.fiber_count
            if response == "energy":
                return [
                    sec_def.flat_history.committed_energy(inst, flat, materials[material].mat_type)
                ]
            return _uniaxial_fiber_values(
                response,
                sec_def.flat_history.banked_trial_value(inst, flat, FlatFiberStress),
                sec_def.flat_history.banked_trial_value(inst, flat, FlatFiberStrain),
                sec_def.flat_history.banked_trial_value(inst, flat, FlatFiberTangent),
                initial,
            )
        for j in range(len(sec_def.other_nonlinear_indices)):
            if sec_def.other_nonlinear_indices[j] == i:
                var section = local_offset // sec_def.fiber_count
                ref states = sec_def.runtime_other_states
                if response == "energy":
                    return [states.energy(section, j)]
                if response == "failed":
                    return [states.failure(section, j)]
                var point = states.response(section, j, False, initial)
                return _uniaxial_fiber_values(
                    response, point.stress, point.strain, point.tangent, initial
                )
        var slot = local_offset + sec_def.elastic_count + i
        if response == "energy":
            return [sec_def.runtime_energy[slot]]
        return _uniaxial_fiber_values(
            response,
            sec_def.runtime_sig_t[slot],
            sec_def.runtime_eps_t[slot],
            sec_def.runtime_tangent_t[slot],
            initial,
        )
    abort("fiber stressStrain recorder fiber state is missing")


def planar_fiber_section_tangent(
    sec_def: FiberSection2dDef,
    cells: List[FiberCell],
    offset: Int,
    deformation: List[Float64],
    materials: List[UniMaterialDef],
) -> FiberSection2dResponse:
    if sec_def.reference_order:
        var local = _fiber_section2d_runtime_local_offset(sec_def, offset, sec_def.fiber_count)
        return _fiber_section2d_ordered_response(sec_def, local, deformation[0], deformation[1])
    var response = FiberSection2dResponse()
    for i in range(sec_def.fiber_count):
        ref cell = cells[sec_def.fiber_offset + i]
        var y = cell.y - sec_def.y_bar
        var tangent = (
            _planar_fiber_cell_values(
                sec_def, cells, offset, deformation[0], deformation[1], i, materials, "tangent"
            )[0]
            * cell.area
        )
        response.k11 += tangent
        response.k12 -= tangent * y
        response.k22 += tangent * y * y
    return response


def planar_fiber_section_data(
    sec_def: FiberSection2dDef,
    cells: List[FiberCell],
    offset: Int,
    deformation: List[Float64],
    materials: List[UniMaterialDef],
    material_by_tag: List[Int],
    name: String,
) -> List[Float64]:
    if name == "centroid":
        return [sec_def.y_bar, 0.0]
    if name == "code":
        return [2.0, 1.0]
    if not sec_def.recorder_sites:
        return []
    ref sites = sec_def.recorder_sites.value()[]
    var tags: List[Int] = []
    if name == "fiberData2":
        tags.resize(len(materials), -1)
        for tag in range(len(material_by_tag)):
            var material = material_by_tag[tag]
            if material >= 0:
                tags[material] = tag
    var result: List[Float64] = []
    var total = 0.0
    var detail = name in ["fiberData", "fiberData2"]
    var quantity = String("stressStrain" if detail else "energy" if name == "energy" else "failed")
    for site in sites:
        var values = _planar_fiber_cell_values(
            sec_def,
            cells,
            offset,
            deformation[0],
            deformation[1],
            site.cell_index,
            materials,
            quantity,
        )
        if detail:
            result.append(site.y)
            result.append(0.0)
            result.append(site.area)
            if name == "fiberData2":
                result.append(
                    Float64(tags[cells[sec_def.fiber_offset + site.cell_index].def_index])
                )
            result.append(values[0])
            result.append(values[1])
        else:
            total += values[0] * (site.area if name == "energy" else 1.0)
    if detail:
        return result^
    if name == "hasFailed":
        return [1.0 if total == Float64(len(sites)) else 0.0]
    return [total]


def fiber_section2d_trial_resultants(
    sec_def: FiberSection2dDef,
    section_state_offset: Int,
    eps0: Float64,
    kappa: Float64,
    committed: Bool = False,
) -> List[Float64]:
    if sec_def.elastic_rigidity:
        var ea, ei = sec_def.elastic_rigidity.value()
        return [ea * eps0, ei * kappa]
    if sec_def.yield_section:
        ref point = sec_def.yield_points[section_state_offset]
        var force = point.committed.force if committed else point.trial.force
        return [force[0], force[1]]
    var local_offset = _fiber_section2d_runtime_local_offset(
        sec_def, section_state_offset, sec_def.fiber_count
    )
    if sec_def.reference_order:
        var response = _fiber_section2d_ordered_response(
            sec_def, local_offset, eps0, kappa, committed
        )
        return [response.axial_force, response.moment_z]
    var elastic = _fiber_section2d_elastic_response_simd[FLOAT64_REDUCTION_WIDTH](
        sec_def.elastic_y_rel,
        sec_def.elastic_area,
        sec_def.elastic_modulus,
        sec_def.elastic_count,
        eps0,
        kappa,
    )
    var axial = elastic[0]
    var moment = elastic[1]
    var inst = local_offset // sec_def.fiber_count
    var other_slot = 0
    for i in range(sec_def.nonlinear_count):
        ref mat = sec_def.nonlinear_mat_defs[i]
        var stress: Float64
        if sec_def.steel02_family_position_by_nonlinear_index[i] >= 0:
            var slot = _fiber_section2d_runtime_steel02_slot(sec_def, local_offset, i)
            stress = sec_def.runtime_s2_sig_c[slot] if committed else sec_def.runtime_s2_sig_t[slot]
        elif sec_def.concrete02_family_position_by_nonlinear_index[i] >= 0:
            var slot = _fiber_section2d_runtime_concrete02_slot(sec_def, local_offset, i)
            stress = sec_def.runtime_c2_sig_c[slot] if committed else sec_def.runtime_c2_sig_t[slot]
        elif sec_def.flat_index_by_nonlinear_index[i] >= 0:
            var flat = sec_def.flat_index_by_nonlinear_index[i]
            stress = sec_def.flat_history.committed_value(
                inst, flat, FlatFiberStress
            ) if committed else sec_def.flat_history.banked_trial_value(inst, flat, FlatFiberStress)
        elif not mat.strain_limits and (
            (mat.mat_type == UniMaterialTypeTag.Steel01 and not mat.steel01_isotropic())
            or mat.mat_type == UniMaterialTypeTag.Concrete01
        ):
            var slot = local_offset + sec_def.elastic_count + i
            stress = sec_def.runtime_sig_c[slot] if committed else sec_def.runtime_sig_t[slot]
        else:
            stress = sec_def.runtime_other_states.response(inst, other_slot, committed).stress
            other_slot += 1
        var force = stress * sec_def.nonlinear_area[i]
        axial += force
        moment -= force * sec_def.nonlinear_y_rel[i]
    return [axial, moment]


def fiber_section2d_set_trial_from_offset(
    mut sec_def: FiberSection2dDef,
    mut uniaxial_states: List[UniMaterialState],
    section_state_offset: Int,
    section_state_count: Int,
    eps0: Float64,
    kappa: Float64,
    thermal: ThermalProfile2d = ThermalProfile2d(),
    cooling_predictor: Bool = False,
) -> FiberSection2dResponse:
    if sec_def.elastic_rigidity:
        var ea, ei = sec_def.elastic_rigidity.value()
        return FiberSection2dResponse(ea * eps0, ei * kappa, ea, 0.0, ei)
    if sec_def.yield_section:
        return sec_def.yield_points[section_state_offset].evaluate(eps0, kappa)
    var local_offset = _fiber_section2d_runtime_local_offset(
        sec_def, section_state_offset, section_state_count
    )

    if cooling_predictor and thermal.count > 0:
        if len(sec_def.trial_response) > 0:
            sec_def.trial_response[local_offset // sec_def.fiber_count].valid = False
        return _fiber_section2d_evaluate_trial(sec_def, local_offset, eps0, kappa, thermal, True)
    if len(sec_def.trial_response) == 0:
        return _fiber_section2d_evaluate_trial(sec_def, local_offset, eps0, kappa, thermal)
    var inst = local_offset // sec_def.fiber_count
    var deformation = SIMD[DType.float64, 2](eps0, kappa)
    # The indexed material kernels overwrite trial histories from the
    # committed histories. The previous trial is still live until commit,
    # revert, or another evaluation of this section instance.
    if sec_def.trial_response[inst].matches(deformation):
        var cached = sec_def.trial_response[inst].response
        comptime if CHECK_FIBER_TRIAL_RESPONSE:
            var recomputed = _fiber_section2d_evaluate_trial(
                sec_def, local_offset, eps0, kappa, thermal
            )
            debug_assert[assert_mode="safe"](
                fiber_same_bits(cached.axial_force, recomputed.axial_force)
                and fiber_same_bits(cached.moment_z, recomputed.moment_z)
                and fiber_same_bits(cached.k11, recomputed.k11)
                and fiber_same_bits(cached.k12, recomputed.k12)
                and fiber_same_bits(cached.k22, recomputed.k22),
                "cached 2D fiber trial response differs from recomputation",
            )
        return cached

    var value = _fiber_section2d_evaluate_trial(sec_def, local_offset, eps0, kappa, thermal)
    sec_def.trial_response[inst] = FiberTrialResponse[FiberSection2dResponse, 2](deformation, value)
    return value


def _fiber_section2d_evaluate_trial(
    mut sec_def: FiberSection2dDef,
    local_offset: Int,
    eps0: Float64,
    kappa: Float64,
    thermal: ThermalProfile2d,
    cooling_predictor: Bool = False,
) -> FiberSection2dResponse:
    var ordered = sec_def.reference_order and thermal.count == 0
    var axial_force = 0.0
    var moment_z = 0.0
    var k11 = 0.0
    var k12 = 0.0
    var k22 = 0.0

    if ordered:
        # Use OpenSees's libm pow and traverse each material's contiguous
        # history, skipping the padded lanes used by the SIMD kernel.
        var base = (local_offset // sec_def.fiber_count) * sec_def.steel02_instance_stride
        for group in range(len(sec_def.steel02_group_offsets)):
            var group_start = sec_def.steel02_group_offsets[group]
            var group_end = group_start + sec_def.steel02_group_counts[group]
            var material = sec_def.steel02_group_mat_defs[group]
            for i in range(group_start, group_end):
                var strain = eps0 - sec_def.steel02_y_rel[i] * kappa
                _fiber_section2d_runtime_apply_steel02(material, sec_def, base + i, strain)
        _fiber_section2d_apply_concrete02_range[FLOAT64_REDUCTION_WIDTH, False](
            sec_def, local_offset, eps0, kappa, axial_force, moment_z, k11, k12, k22
        )
        _fiber_section2d_apply_steel01_family_from_offset[False](
            sec_def, local_offset, eps0, kappa, axial_force, moment_z, k11, k12, k22
        )
        _fiber_section2d_apply_concrete01_family_from_offset[False](
            sec_def, local_offset, eps0, kappa, axial_force, moment_z, k11, k12, k22
        )
    else:
        var elastic_resp = _fiber_section2d_elastic_response_simd[FLOAT64_REDUCTION_WIDTH](
            sec_def.elastic_y_rel,
            sec_def.elastic_area,
            sec_def.elastic_modulus,
            sec_def.elastic_count,
            eps0,
            kappa,
        )
        axial_force = elastic_resp[0]
        moment_z = elastic_resp[1]
        k11 = elastic_resp[2]
        k12 = elastic_resp[3]
        k22 = elastic_resp[4]
        _fiber_section2d_apply_steel02_range[FLOAT64_REDUCTION_WIDTH](
            sec_def, local_offset, eps0, kappa, axial_force, moment_z, k11, k12, k22
        )
        _fiber_section2d_apply_concrete02_range[FLOAT64_REDUCTION_WIDTH](
            sec_def, local_offset, eps0, kappa, axial_force, moment_z, k11, k12, k22
        )
        _fiber_section2d_apply_steel01_family_from_offset(
            sec_def, local_offset, eps0, kappa, axial_force, moment_z, k11, k12, k22
        )
        _fiber_section2d_apply_concrete01_family_from_offset(
            sec_def, local_offset, eps0, kappa, axial_force, moment_z, k11, k12, k22
        )
    _fiber_section2d_apply_other_nonlinear_fallback_from_offset(
        sec_def,
        local_offset,
        eps0,
        kappa,
        axial_force,
        moment_z,
        k11,
        k12,
        k22,
        thermal,
        cooling_predictor,
    )

    if ordered:
        return _fiber_section2d_ordered_response(sec_def, local_offset, eps0, kappa)
    return FiberSection2dResponse(axial_force, moment_z, k11, k12, k22)


def _ordered_section_flexibility(
    k00: Float64, k01: Float64, k11: Float64
) -> Tuple[Bool, Float64, Float64, Float64, Float64]:
    # SectionForceDeformation::getSectionFlexibility uses DGETRF then
    # DGETRI. Keep their operation order for the two columns, including
    # the pivot swap, without crossing the FFI for each integration point.
    var pivot = abs(k01) > abs(k00)
    var a = k01 if pivot else k00
    var b = k00 if pivot else k01
    var c = k11 if pivot else k01
    var d = k01 if pivot else k11
    if a == 0.0:
        return (False, 0.0, 0.0, 0.0, 0.0)
    var x = 1.0 / a
    var lower = b * x if abs(a) >= 2.2250738585072014e-308 else b / a
    var diagonal = d - lower * c
    if diagonal == 0.0:
        return (False, 0.0, 0.0, 0.0, 0.0)
    var y = 1.0 / diagonal
    var upper = -(c * x) * y
    var first = x - lower * upper
    var second = -lower * y
    if pivot:
        return (True, upper, first, y, second)
    return (True, first, upper, second, y)


@always_inline
def _fiber_section2d_ordered_add(
    mut response: FiberSection2dResponse, site: FiberRecorderSite, stress: Float64, tangent: Float64
):
    var force = stress * site.area
    var axial = tangent * site.area
    var coupling = axial * site.lever
    response.axial_force += force
    response.moment_z += force * site.lever
    response.k11 += axial
    response.k12 += coupling
    response.k22 += coupling * site.lever


@always_inline
def _fiber_section2d_ordered_runtime_run(
    mut response: FiberSection2dResponse,
    sites: List[FiberRecorderSite],
    start: Int,
    stop: Int,
    base: Int,
    stresses: List[Float64],
    tangents: List[Float64],
):
    for i in range(start, stop):
        ref site = sites[i]
        var index = base + site.material_slot
        _fiber_section2d_ordered_add(response, site, stresses[index], tangents[index])


def _fiber_section2d_ordered_response(
    section: FiberSection2dDef,
    local_offset: Int,
    eps0: Float64,
    kappa: Float64,
    committed: Bool = False,
) -> FiberSection2dResponse:
    # OpenSees sums every original fiber in input order. Consecutive runs
    # select the history bank once without changing any additions.
    var response = FiberSection2dResponse()
    var inst = local_offset // section.fiber_count
    ref sites = section.recorder_sites.value()[]
    ref runs = section.ordered_runs.value()[]
    var start = 0
    for run in runs:
        if run.family == OrderedFiberFamily.ELASTIC:
            for i in range(start, run.stop):
                ref site = sites[i]
                var tangent = section.elastic_modulus[site.material_slot]
                var stress = tangent * (eps0 + site.lever * kappa)
                _fiber_section2d_ordered_add(response, site, stress, tangent)
        elif run.family == OrderedFiberFamily.STEEL02:
            ref stresses = section.runtime_s2_sig_c if committed else section.runtime_s2_sig_t
            ref tangents = (
                section.runtime_s2_tangent_c if committed else section.runtime_s2_tangent_t
            )
            _fiber_section2d_ordered_runtime_run(
                response,
                sites,
                start,
                run.stop,
                inst * section.steel02_instance_stride,
                stresses,
                tangents,
            )
        elif run.family == OrderedFiberFamily.CONCRETE02:
            ref stresses = section.runtime_c2_sig_c if committed else section.runtime_c2_sig_t
            ref tangents = (
                section.runtime_c2_tangent_c if committed else section.runtime_c2_tangent_t
            )
            _fiber_section2d_ordered_runtime_run(
                response,
                sites,
                start,
                run.stop,
                inst * section.concrete02_instance_stride,
                stresses,
                tangents,
            )
        elif run.family == OrderedFiberFamily.RUNTIME:
            ref stresses = section.runtime_sig_c if committed else section.runtime_sig_t
            ref tangents = section.runtime_tangent_c if committed else section.runtime_tangent_t
            _fiber_section2d_ordered_runtime_run(
                response,
                sites,
                start,
                run.stop,
                local_offset + section.elastic_count,
                stresses,
                tangents,
            )
        elif run.family == OrderedFiberFamily.FLAT:
            for i in range(start, run.stop):
                ref site = sites[i]
                var slot = site.material_slot
                var stress: Float64
                var tangent: Float64
                if committed:
                    stress = section.flat_history.committed_value(inst, slot, FlatFiberStress)
                    tangent = section.flat_history.committed_value(inst, slot, FlatFiberTangent)
                else:
                    stress = section.flat_history.banked_trial_value(inst, slot, FlatFiberStress)
                    tangent = section.flat_history.banked_trial_value(inst, slot, FlatFiberTangent)
                _fiber_section2d_ordered_add(response, site, stress, tangent)
        else:
            for i in range(start, run.stop):
                ref site = sites[i]
                var value = section.runtime_other_states.response(
                    inst, site.material_slot, committed
                )
                _fiber_section2d_ordered_add(response, site, value.stress, value.tangent)
        start = run.stop
    return response


def fiber_section2d_set_trial(
    section_index: Int,
    mut defs: List[FiberSection2dDef],
    section_uniaxial_offsets: List[Int],
    section_uniaxial_counts: List[Int],
    mut uniaxial_states: List[UniMaterialState],
    eps0: Float64,
    kappa: Float64,
) -> FiberSection2dResponse:
    if section_index < 0 or section_index >= len(defs):
        abort("FiberSection2d section index out of range")
    if section_index >= len(section_uniaxial_offsets) or section_index >= len(
        section_uniaxial_counts
    ):
        abort("FiberSection2d section state mapping missing")

    ref sec_def = defs[section_index]
    var offset = section_uniaxial_offsets[section_index]
    var count = section_uniaxial_counts[section_index]
    if count != sec_def.fiber_count:
        abort("FiberSection2d section state count mismatch")

    return fiber_section2d_set_trial_from_offset(
        sec_def,
        uniaxial_states,
        offset,
        count,
        eps0,
        kappa,
    )


def fiber_section2d_commit_from_offset(
    mut sec_def: FiberSection2dDef,
    mut uniaxial_states: List[UniMaterialState],
    section_state_offset: Int,
    section_state_count: Int,
):
    var local_offset = _fiber_section2d_runtime_local_offset(
        sec_def, section_state_offset, section_state_count
    )
    if len(sec_def.trial_response) > 0:
        sec_def.trial_response[local_offset // sec_def.fiber_count].valid = False
    var nonlinear_state_offset = local_offset + sec_def.elastic_count
    for j in range(len(sec_def.steel01_nonlinear_indices)):
        _fiber_section2d_commit_steel01_slot(
            sec_def, nonlinear_state_offset + sec_def.steel01_nonlinear_indices[j]
        )
    for j in range(len(sec_def.concrete01_nonlinear_indices)):
        _fiber_section2d_commit_concrete01_slot(
            sec_def, nonlinear_state_offset + sec_def.concrete01_nonlinear_indices[j]
        )
    var unused_beam_work = 0.0
    if sec_def.steel02_padded_count > 0:
        _fiber_section2d_commit_steel02_family_simd[FLOAT64_SIMD_WIDTH](
            sec_def,
            (local_offset // sec_def.fiber_count) * sec_def.steel02_instance_stride,
            sec_def.steel02_padded_count,
            False,
            unused_beam_work,
        )
    if sec_def.concrete02_padded_count > 0:
        _fiber_section2d_commit_concrete02_family_simd[FLOAT64_SIMD_WIDTH](
            sec_def,
            (local_offset // sec_def.fiber_count) * sec_def.concrete02_instance_stride,
            sec_def.concrete02_padded_count,
            False,
            unused_beam_work,
        )
    var inst = local_offset // sec_def.fiber_count
    sec_def.flat_history.finish_trial[True](inst, inst + 1)
    # FiberSection2d retains the last trial resultant through a fatigue failure commit.
    sec_def.runtime_other_states.finish_range[True, True](inst, inst + 1)


def fiber_section2d_revert_trial_from_offset(
    mut sec_def: FiberSection2dDef,
    mut uniaxial_states: List[UniMaterialState],
    section_state_offset: Int,
    section_state_count: Int,
):
    var local_offset = _fiber_section2d_runtime_local_offset(
        sec_def, section_state_offset, section_state_count
    )
    if len(sec_def.trial_response) > 0:
        sec_def.trial_response[local_offset // sec_def.fiber_count].valid = False
    var nonlinear_state_offset = local_offset + sec_def.elastic_count
    for j in range(len(sec_def.steel01_nonlinear_indices)):
        _fiber_section2d_revert_steel01_slot(
            sec_def, nonlinear_state_offset + sec_def.steel01_nonlinear_indices[j]
        )
    for j in range(len(sec_def.concrete01_nonlinear_indices)):
        _fiber_section2d_revert_concrete01_slot(
            sec_def, nonlinear_state_offset + sec_def.concrete01_nonlinear_indices[j]
        )
    if sec_def.steel02_padded_count > 0:
        _fiber_section2d_revert_steel02_family_simd[FLOAT64_SIMD_WIDTH](
            sec_def,
            (local_offset // sec_def.fiber_count) * sec_def.steel02_instance_stride,
            sec_def.steel02_padded_count,
        )
    if sec_def.concrete02_padded_count > 0:
        _fiber_section2d_revert_concrete02_family_simd[FLOAT64_SIMD_WIDTH](
            sec_def,
            (local_offset // sec_def.fiber_count) * sec_def.concrete02_instance_stride,
            sec_def.concrete02_padded_count,
        )
    var inst = local_offset // sec_def.fiber_count
    sec_def.flat_history.finish_trial[False](inst, inst + 1)
    sec_def.runtime_other_states.finish_range[False](inst, inst + 1)


def fiber_section2d_commit(
    section_index: Int,
    mut defs: List[FiberSection2dDef],
    section_uniaxial_offsets: List[Int],
    section_uniaxial_counts: List[Int],
    mut uniaxial_states: List[UniMaterialState],
):
    if section_index < 0 or section_index >= len(section_uniaxial_offsets):
        abort("FiberSection2d section index out of range")
    if section_index >= len(section_uniaxial_counts):
        abort("FiberSection2d section state mapping missing")

    var offset = section_uniaxial_offsets[section_index]
    var count = section_uniaxial_counts[section_index]
    ref sec_def = defs[section_index]
    fiber_section2d_commit_from_offset(sec_def, uniaxial_states, offset, count)


def fiber_section2d_revert_trial(
    section_index: Int,
    mut defs: List[FiberSection2dDef],
    section_uniaxial_offsets: List[Int],
    section_uniaxial_counts: List[Int],
    mut uniaxial_states: List[UniMaterialState],
):
    if section_index < 0 or section_index >= len(section_uniaxial_offsets):
        abort("FiberSection2d section index out of range")
    if section_index >= len(section_uniaxial_counts):
        abort("FiberSection2d section state mapping missing")

    var offset = section_uniaxial_offsets[section_index]
    var count = section_uniaxial_counts[section_index]
    ref sec_def = defs[section_index]
    fiber_section2d_revert_trial_from_offset(sec_def, uniaxial_states, offset, count)


def fiber_section2d_commit_all(
    mut defs: List[FiberSection2dDef],
    section_uniaxial_offsets: List[Int],
    section_uniaxial_counts: List[Int],
    mut uniaxial_states: List[UniMaterialState],
):
    for i in range(len(section_uniaxial_offsets)):
        fiber_section2d_commit(
            i, defs, section_uniaxial_offsets, section_uniaxial_counts, uniaxial_states
        )


def fiber_section2d_revert_trial_all(
    mut defs: List[FiberSection2dDef],
    section_uniaxial_offsets: List[Int],
    section_uniaxial_counts: List[Int],
    mut uniaxial_states: List[UniMaterialState],
):
    for i in range(len(section_uniaxial_offsets)):
        fiber_section2d_revert_trial(
            i, defs, section_uniaxial_offsets, section_uniaxial_counts, uniaxial_states
        )


def fiber_section2d_commit_runtime_all(mut defs: List[FiberSection2dDef]):
    for s in range(len(defs)):
        ref sec_def = defs[s]
        if len(sec_def.yield_points):
            for key in range(len(sec_def.yield_points)):
                sec_def.yield_points[key].commit()
            continue
        if sec_def.nd_section:
            sec_def.nd_section.value().commit()
            continue
        if sec_def.fiber_count <= 0:
            continue
        for point in range(len(sec_def.axial_equilibrium)):
            sec_def.axial_equilibrium[point].commit()
        for inst in range(len(sec_def.trial_response)):
            sec_def.trial_response[inst].valid = False
        if sec_def.track_beam_energy or sec_def.track_fiber_energy:
            _fiber_section2d_commit_instances[True](sec_def)
        else:
            _fiber_section2d_commit_instances[False](sec_def)


def _fiber_section2d_commit_instances[allow_energy: Bool](mut sec_def: FiberSection2dDef):
    var instance_count = sec_def.runtime_state_count // sec_def.fiber_count
    var track_beam_energy = (
        allow_energy
        and sec_def.track_beam_energy
        and (
            len(sec_def.steel01_nonlinear_indices)
            or len(sec_def.concrete01_nonlinear_indices)
            or sec_def.steel02_count
            or sec_def.concrete02_count
        )
    )
    if track_beam_energy:
        sec_def.runtime_work.resize(instance_count, 0.0)
    for inst in range(instance_count):
        var work = sec_def.runtime_work[inst] if track_beam_energy else 0.0
        var base = inst * sec_def.fiber_count + sec_def.elastic_count
        for j in range(len(sec_def.steel01_nonlinear_indices)):
            var fiber = sec_def.steel01_nonlinear_indices[j]
            var slot = base + fiber
            if track_beam_energy:
                work += (
                    0.5
                    * sec_def.nonlinear_area[fiber]
                    * (sec_def.runtime_sig_t[slot] + sec_def.runtime_sig_c[slot])
                    * (sec_def.runtime_eps_t[slot] - sec_def.runtime_eps_c[slot])
                )
            _fiber_section2d_commit_steel01_slot[allow_energy](sec_def, slot)
        for j in range(len(sec_def.concrete01_nonlinear_indices)):
            var fiber = sec_def.concrete01_nonlinear_indices[j]
            var slot = base + fiber
            if track_beam_energy:
                work += (
                    0.5
                    * sec_def.nonlinear_area[fiber]
                    * (sec_def.runtime_sig_t[slot] + sec_def.runtime_sig_c[slot])
                    * (sec_def.runtime_eps_t[slot] - sec_def.runtime_eps_c[slot])
                )
            _fiber_section2d_commit_concrete01_slot[allow_energy](sec_def, slot)
        _fiber_section2d_commit_steel02_family_simd[FLOAT64_SIMD_WIDTH, allow_energy](
            sec_def,
            inst * sec_def.steel02_instance_stride,
            sec_def.steel02_padded_count,
            track_beam_energy,
            work,
        )
        _fiber_section2d_commit_concrete02_family_simd[FLOAT64_SIMD_WIDTH, allow_energy](
            sec_def,
            inst * sec_def.concrete02_instance_stride,
            sec_def.concrete02_padded_count,
            track_beam_energy,
            work,
        )
        if track_beam_energy:
            sec_def.runtime_work[inst] = work
    sec_def.flat_history.finish_trial[True](0, instance_count)
    # FiberSection2d retains the last trial resultant through a fatigue failure commit.
    sec_def.runtime_other_states.finish_range[True, True](0, instance_count)


def fiber_section2d_revert_trial_runtime_all(mut defs: List[FiberSection2dDef]):
    for s in range(len(defs)):
        ref sec_def = defs[s]
        if len(sec_def.yield_points):
            for key in range(len(sec_def.yield_points)):
                sec_def.yield_points[key].trial = sec_def.yield_points[key].committed
            continue
        if sec_def.nd_section:
            sec_def.nd_section.value().revert()
            continue
        if sec_def.fiber_count <= 0:
            continue
        for point in range(len(sec_def.axial_equilibrium)):
            sec_def.axial_equilibrium[point].revert()
        for inst in range(len(sec_def.trial_response)):
            sec_def.trial_response[inst].valid = False
        var instance_count = sec_def.runtime_state_count // sec_def.fiber_count
        for inst in range(instance_count):
            var base = inst * sec_def.fiber_count + sec_def.elastic_count
            for j in range(len(sec_def.steel01_nonlinear_indices)):
                _fiber_section2d_revert_steel01_slot(
                    sec_def, base + sec_def.steel01_nonlinear_indices[j]
                )
            for j in range(len(sec_def.concrete01_nonlinear_indices)):
                _fiber_section2d_revert_concrete01_slot(
                    sec_def, base + sec_def.concrete01_nonlinear_indices[j]
                )
            _fiber_section2d_revert_steel02_family_simd[FLOAT64_SIMD_WIDTH](
                sec_def,
                inst * sec_def.steel02_instance_stride,
                sec_def.steel02_padded_count,
            )
            _fiber_section2d_revert_concrete02_family_simd[FLOAT64_SIMD_WIDTH](
                sec_def,
                inst * sec_def.concrete02_instance_stride,
                sec_def.concrete02_padded_count,
            )
        sec_def.flat_history.finish_trial[False](0, instance_count)
        sec_def.runtime_other_states.finish_range[False](0, instance_count)
