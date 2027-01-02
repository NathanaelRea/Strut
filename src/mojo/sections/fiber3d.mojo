from tuning.assembly import FIBER3D_WORK_PER_WORKER
from tuning.memory import (
    FIBER_HISTORY_CACHE_FRACTION_NUMERATOR,
    FIBER_HISTORY_CACHE_FRACTION_DENOMINATOR,
    DEFAULT_FIBER_HISTORY_CACHE_BYTES,
)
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
from sections.thermal_profile2d import ThermalProfile2d
from sections.nd_fiber import NDFiberSection, SectionMatrix
from elements.beam_integration import BeamPointQuadrature
from elements.mixed_beam_section import MixedPointSection
from solver.threads import element_worker_count, positive_hint, solver_thread_count
from sections.patch_cells import (
    circ_cell_area_and_centroid,
    circ_layer_effective_angles,
    quad_patch_cell_geometry,
)
from solver.huge_pages import reserve_huge, resize_huge
from solver.parallel import strut_parallelize, unsafe_untrack
from std.atomic import Atomic, Ordering
from std.collections import Array, List
from std.math import acos, cos, sin
from std.memory import bitcast
from std.os import abort, getenv
from std.python import PythonObject

from materials import (
    UniMaterialDef,
    UniMaterialParams,
    UniMaterialState,
    uni_mat_initial_tangent,
    uni_mat_is_elastic,
    uniaxial_set_trial_strain,
)
from sections.fiber2d import (
    FiberCell,
    _uniaxial_fiber_values,
    fiber_uniaxial_thermal_trial,
)
from sections.fiber_kernels import (
    CHECK_FIBER_TRIAL_RESPONSE,
    FiberTrialResponse,
    fiber_same_bits,
    _concrete01_eval_simd_step,
    _concrete02_eval_simd_step,
    _fiber_copy_float64_range_simd,
    _accumulate_fiber_family_work,
    _fiber_copy_int32_range_simd,
    _fiber_padded_family_count,
    _steel01_eval_simd_step,
    _steel02_eval_simd_step,
    load_int32_ptr_contiguous_simd,
    store_int32_ptr_contiguous_simd,
)
from sections.steel02_simd import steel02_keeps_branch
from solver.run_case.input_types import (
    FiberInput,
    FiberLayerInput,
    FiberPatchInput,
    SectionInput,
)
from solver.simd_contiguous import (
    FLOAT64_REDUCTION_WIDTH,
    FLOAT64_SIMD_WIDTH,
)
from strut_io import py_len
from tag_types import UniMaterialTypeTag
from materials.uniaxial.hardening import HardeningTrial


struct Fiber3dStateFamily:
    comptime Elastic = 0
    comptime Steel02 = 1
    comptime Concrete02 = 2
    comptime Concrete01 = 3
    comptime Steel01 = 4
    comptime Other = 5
    comptime Flat = 6


struct FiberSection3dDef(Defaultable, ImplicitlyCopyable, Movable):
    var elastic_force_points: Bool
    var spatial_hinge: Bool
    var mixed: Bool
    var mixed_points: List[MixedPointSection]
    var mixed_quadrature: BeamPointQuadrature
    var mixed_geom_nonlinear: Bool
    var fiber_offset: Int
    var fiber_count: Int
    var nd_section: Optional[NDFiberSection]
    var y_bar: Float64
    var z_bar: Float64
    var elastic_count: Int
    var nonlinear_count: Int
    var has_nonelastic: Bool
    var steel02_only_single_def: Bool
    var all_def_indices: List[Int]
    var fiber_state_slots: List[Int]
    var fiber_state_families: List[Int]
    var initial_response: FiberSection3dResponse

    # Precomputed O(1) elastic fiber contributions
    var elastic_k11: Float64
    var elastic_k12: Float64
    var elastic_k13: Float64
    var elastic_k22: Float64
    var elastic_k23: Float64
    var elastic_k33: Float64
    var elastic_f12: Float64
    var elastic_f13: Float64

    # Grouped & SIMD-padded Steel02 family geometry
    var steel02_count: Int
    var steel02_padded_count: Int
    var steel02_instance_stride: Int
    var steel02_single_definition: Bool
    var steel02_single_mat_def: UniMaterialDef
    var steel02_y_rel: List[Float64]
    var steel02_z_rel: List[Float64]
    var steel02_area: List[Float64]
    var steel02_group_offsets: List[Int]
    var steel02_group_counts: List[Int]
    var steel02_group_padded_counts: List[Int]
    var steel02_group_mat_defs: List[UniMaterialDef]

    # Grouped & SIMD-padded Concrete02 family geometry
    var concrete02_count: Int
    var concrete02_padded_count: Int
    var concrete02_instance_stride: Int
    var concrete02_single_definition: Bool
    var concrete02_single_mat_def: UniMaterialDef
    var concrete02_y_rel: List[Float64]
    var concrete02_z_rel: List[Float64]
    var concrete02_area: List[Float64]
    var concrete02_group_offsets: List[Int]
    var concrete02_group_counts: List[Int]
    var concrete02_group_padded_counts: List[Int]
    var concrete02_group_mat_defs: List[UniMaterialDef]

    # Grouped & SIMD-padded Concrete01 family geometry
    var concrete01_count: Int
    var concrete01_padded_count: Int
    var concrete01_instance_stride: Int
    var concrete01_single_definition: Bool
    var concrete01_single_mat_def: UniMaterialDef
    var concrete01_y_rel: List[Float64]
    var concrete01_z_rel: List[Float64]
    var concrete01_area: List[Float64]
    var concrete01_group_offsets: List[Int]
    var concrete01_group_counts: List[Int]
    var concrete01_group_padded_counts: List[Int]
    var concrete01_group_mat_defs: List[UniMaterialDef]

    # Steel01 and Hardening share the same SIMD history layout.
    var steel01_count: Int
    var steel01_padded_count: Int
    var steel01_instance_stride: Int
    var steel01_single_definition: Bool
    var steel01_has_hardening: Bool
    var steel01_single_mat_def: UniMaterialDef
    var steel01_y_rel: List[Float64]
    var steel01_z_rel: List[Float64]
    var steel01_area: List[Float64]
    var steel01_group_offsets: List[Int]
    var steel01_group_counts: List[Int]
    var steel01_group_padded_counts: List[Int]
    var steel01_group_mat_defs: List[UniMaterialDef]

    # Scalar fallback geometry in original fiber order, shared by both storage layouts.
    var flat_history: FlatFiberHistory
    var fallback_flat_indices: List[Int]
    var other_count: Int
    var other_y_rel: List[Float64]
    var other_z_rel: List[Float64]
    var other_area: List[Float64]
    var other_mat_defs: List[UniMaterialDef]

    # Per-definition runtime state bookkeeping
    var trial_response: List[FiberTrialResponse[FiberSection3dResponse, 4]]
    var runtime_state_offset_base: Int
    var runtime_state_count: Int
    var track_beam_energy: Bool
    var track_fiber_energy: Bool
    var runtime_work: List[Float64]
    var runtime_instance_count: Int

    # Steel02 SoA runtime state (allocated only if steel02_padded_count > 0)
    var runtime_s2_state_count: Int
    var runtime_s2_work: List[Float64]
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
    var runtime_s2_kon_c: List[Int32]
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
    var runtime_s2_kon_t: List[Int32]

    # Large Concrete02 pools retain one copy of compression and tension
    # history, updated in place at commit. Stress and tangent always use two
    # banks because near-zero increments can keep the preceding trial values.
    var runtime_c2_defer_history: Bool
    # Steel02 and Concrete01 can reconstruct the entire trial at commit.
    var gpu_fibers: Bool
    var runtime_defer_s2_c1: Bool
    # A pending commit uses the retained deformation of an invalid trial response.
    # 0 is no commit, 1 is history only, and 2 also accumulates fiber energy.
    var runtime_s2_c1_pending: List[UInt8]
    var runtime_c2_committed_in_trial_bank: List[Bool]
    var runtime_c2_has_trial: List[Bool]
    var runtime_c2_state_count: Int
    var runtime_c2_work: List[Float64]
    # Concrete02 needs the previous fiber strain, which can be reconstructed
    # from the section deformation. Lane 3 marks an initialized deformation.
    var runtime_c2_deformation_c: List[SIMD[DType.float64, 4]]
    var runtime_c2_sig_c: List[Float64]
    var runtime_c2_tangent_c: List[Float64]
    var runtime_c2_ecmin_c: List[Float64]
    var runtime_c2_dept_c: List[Float64]
    var runtime_c2_deformation_t: List[SIMD[DType.float64, 4]]
    var runtime_c2_sig_t: List[Float64]
    var runtime_c2_tangent_t: List[Float64]
    var runtime_c2_ecmin_t: List[Float64]
    var runtime_c2_dept_t: List[Float64]

    # Concrete01 SoA runtime state (allocated only if concrete01_padded_count > 0)
    var runtime_c1_state_count: Int
    var runtime_c1_work: List[Float64]
    var runtime_c1_eps_c: List[Float64]
    var runtime_c1_sig_c: List[Float64]
    var runtime_c1_tangent_c: List[Float64]
    var runtime_c1_min_strain_c: List[Float64]
    var runtime_c1_end_strain_c: List[Float64]
    var runtime_c1_unload_slope_c: List[Float64]
    var runtime_c1_eps_t: List[Float64]
    var runtime_c1_sig_t: List[Float64]
    var runtime_c1_tangent_t: List[Float64]
    var runtime_c1_min_strain_t: List[Float64]
    var runtime_c1_end_strain_t: List[Float64]
    var runtime_c1_unload_slope_t: List[Float64]

    # Steel01 SoA runtime state (allocated only if steel01_padded_count > 0)
    var runtime_s1_state_count: Int
    var runtime_s1_work: List[Float64]
    var runtime_s1_eps_c: List[Float64]
    var runtime_s1_sig_c: List[Float64]
    var runtime_s1_tangent_c: List[Float64]
    var runtime_s1_eps_p_c: List[Float64]
    var runtime_s1_alpha_c: List[Float64]
    var runtime_s1_eps_t: List[Float64]
    var runtime_s1_sig_t: List[Float64]
    var runtime_s1_tangent_t: List[Float64]
    var runtime_s1_eps_p_t: List[Float64]
    var runtime_s1_alpha_t: List[Float64]

    # Other nonlinear fallback runtime state (allocated only if other_count > 0)
    var runtime_other_states: FiberFallbackPoints

    var added_shear_flexibility_y: Float64
    var added_shear_flexibility_z: Float64

    def __init__(out self):
        self.elastic_force_points = False
        self.spatial_hinge = False
        self.mixed = False
        self.mixed_points = []
        self.mixed_quadrature = BeamPointQuadrature()
        self.mixed_geom_nonlinear = False
        self.fiber_offset = 0
        self.fiber_count = 0
        self.nd_section = None
        self.y_bar = 0.0
        self.z_bar = 0.0
        self.added_shear_flexibility_y = 0.0
        self.added_shear_flexibility_z = 0.0
        self.elastic_count = 0
        self.nonlinear_count = 0
        self.has_nonelastic = False
        self.steel02_only_single_def = False
        self.all_def_indices = []
        self.fiber_state_slots = []
        self.fiber_state_families = []
        self.initial_response = FiberSection3dResponse()
        self.elastic_k11 = 0.0
        self.elastic_k12 = 0.0
        self.elastic_k13 = 0.0
        self.elastic_k22 = 0.0
        self.elastic_k23 = 0.0
        self.elastic_k33 = 0.0
        self.elastic_f12 = 0.0
        self.elastic_f13 = 0.0
        self.steel02_count = 0
        self.steel02_padded_count = 0
        self.steel02_instance_stride = 0
        self.steel02_single_definition = False
        self.steel02_single_mat_def = UniMaterialDef()
        self.steel02_y_rel = []
        self.steel02_z_rel = []
        self.steel02_area = []
        self.steel02_group_offsets = []
        self.steel02_group_counts = []
        self.steel02_group_padded_counts = []
        self.steel02_group_mat_defs = []
        self.concrete02_count = 0
        self.concrete02_padded_count = 0
        self.concrete02_instance_stride = 0
        self.concrete02_single_definition = False
        self.concrete02_single_mat_def = UniMaterialDef()
        self.concrete02_y_rel = []
        self.concrete02_z_rel = []
        self.concrete02_area = []
        self.concrete02_group_offsets = []
        self.concrete02_group_counts = []
        self.concrete02_group_padded_counts = []
        self.concrete02_group_mat_defs = []
        self.concrete01_count = 0
        self.concrete01_padded_count = 0
        self.concrete01_instance_stride = 0
        self.concrete01_single_definition = False
        self.concrete01_single_mat_def = UniMaterialDef()
        self.concrete01_y_rel = []
        self.concrete01_z_rel = []
        self.concrete01_area = []
        self.concrete01_group_offsets = []
        self.concrete01_group_counts = []
        self.concrete01_group_padded_counts = []
        self.concrete01_group_mat_defs = []
        self.steel01_count = 0
        self.steel01_padded_count = 0
        self.steel01_instance_stride = 0
        self.steel01_single_definition = False
        self.steel01_has_hardening = False
        self.steel01_single_mat_def = UniMaterialDef()
        self.steel01_y_rel = []
        self.steel01_z_rel = []
        self.steel01_area = []
        self.steel01_group_offsets = []
        self.steel01_group_counts = []
        self.steel01_group_padded_counts = []
        self.steel01_group_mat_defs = []
        self.flat_history = FlatFiberHistory()
        self.fallback_flat_indices = []
        self.other_count = 0
        self.other_y_rel = []
        self.other_z_rel = []
        self.other_area = []
        self.other_mat_defs = []
        self.trial_response = []
        self.runtime_state_offset_base = 0
        self.runtime_state_count = 0
        self.track_beam_energy = True
        self.track_fiber_energy = True
        self.runtime_work = []
        self.runtime_instance_count = 0
        self.runtime_s2_state_count = 0
        self.runtime_s2_work = []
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
        self.runtime_c2_committed_in_trial_bank = []
        self.runtime_c2_defer_history = False
        self.gpu_fibers = False
        self.runtime_defer_s2_c1 = False
        self.runtime_s2_c1_pending = []
        self.runtime_c2_has_trial = []
        self.runtime_c2_state_count = 0
        self.runtime_c2_work = []
        self.runtime_c2_deformation_c = []
        self.runtime_c2_sig_c = []
        self.runtime_c2_tangent_c = []
        self.runtime_c2_ecmin_c = []
        self.runtime_c2_dept_c = []
        self.runtime_c2_deformation_t = []
        self.runtime_c2_sig_t = []
        self.runtime_c2_tangent_t = []
        self.runtime_c2_ecmin_t = []
        self.runtime_c2_dept_t = []
        self.runtime_c1_state_count = 0
        self.runtime_c1_work = []
        self.runtime_c1_eps_c = []
        self.runtime_c1_sig_c = []
        self.runtime_c1_tangent_c = []
        self.runtime_c1_min_strain_c = []
        self.runtime_c1_end_strain_c = []
        self.runtime_c1_unload_slope_c = []
        self.runtime_c1_eps_t = []
        self.runtime_c1_sig_t = []
        self.runtime_c1_tangent_t = []
        self.runtime_c1_min_strain_t = []
        self.runtime_c1_end_strain_t = []
        self.runtime_c1_unload_slope_t = []
        self.runtime_s1_state_count = 0
        self.runtime_s1_work = []
        self.runtime_s1_eps_c = []
        self.runtime_s1_sig_c = []
        self.runtime_s1_tangent_c = []
        self.runtime_s1_eps_p_c = []
        self.runtime_s1_alpha_c = []
        self.runtime_s1_eps_t = []
        self.runtime_s1_sig_t = []
        self.runtime_s1_tangent_t = []
        self.runtime_s1_eps_p_t = []
        self.runtime_s1_alpha_t = []
        self.runtime_other_states = FiberFallbackPoints()

    def __init__(out self, fiber_offset: Int, fiber_count: Int, y_bar: Float64, z_bar: Float64):
        self = Self()
        self.elastic_force_points = False
        self.spatial_hinge = False
        self.mixed = False
        self.mixed_points = []
        self.mixed_quadrature = BeamPointQuadrature()
        self.mixed_geom_nonlinear = False
        self.fiber_offset = fiber_offset
        self.fiber_count = fiber_count
        self.y_bar = y_bar
        self.z_bar = z_bar

    def __init__(out self, *, copy: Self):
        self.elastic_force_points = copy.elastic_force_points
        self.spatial_hinge = copy.spatial_hinge
        self.mixed = copy.mixed
        self.mixed_points = copy.mixed_points.copy()
        self.mixed_quadrature = copy.mixed_quadrature
        self.mixed_geom_nonlinear = copy.mixed_geom_nonlinear
        self.fiber_offset = copy.fiber_offset
        self.fiber_count = copy.fiber_count
        self.nd_section = copy.nd_section
        self.y_bar = copy.y_bar
        self.z_bar = copy.z_bar
        self.added_shear_flexibility_y = copy.added_shear_flexibility_y
        self.added_shear_flexibility_z = copy.added_shear_flexibility_z
        self.elastic_count = copy.elastic_count
        self.nonlinear_count = copy.nonlinear_count
        self.has_nonelastic = copy.has_nonelastic
        self.all_def_indices = copy.all_def_indices.copy()
        self.fiber_state_slots = copy.fiber_state_slots.copy()
        self.fiber_state_families = copy.fiber_state_families.copy()
        self.initial_response = copy.initial_response
        self.elastic_k11 = copy.elastic_k11
        self.elastic_k12 = copy.elastic_k12
        self.elastic_k13 = copy.elastic_k13
        self.elastic_k22 = copy.elastic_k22
        self.elastic_k23 = copy.elastic_k23
        self.elastic_k33 = copy.elastic_k33
        self.elastic_f12 = copy.elastic_f12
        self.elastic_f13 = copy.elastic_f13
        self.steel02_count = copy.steel02_count
        self.steel02_padded_count = copy.steel02_padded_count
        self.steel02_instance_stride = copy.steel02_instance_stride
        self.steel02_single_definition = copy.steel02_single_definition
        self.steel02_only_single_def = copy.steel02_only_single_def
        self.steel02_single_mat_def = copy.steel02_single_mat_def
        self.steel02_y_rel = copy.steel02_y_rel.copy()
        self.steel02_z_rel = copy.steel02_z_rel.copy()
        self.steel02_area = copy.steel02_area.copy()
        self.steel02_group_offsets = copy.steel02_group_offsets.copy()
        self.steel02_group_counts = copy.steel02_group_counts.copy()
        self.steel02_group_padded_counts = copy.steel02_group_padded_counts.copy()
        self.steel02_group_mat_defs = copy.steel02_group_mat_defs.copy()
        self.concrete02_count = copy.concrete02_count
        self.concrete02_padded_count = copy.concrete02_padded_count
        self.concrete02_instance_stride = copy.concrete02_instance_stride
        self.concrete02_single_definition = copy.concrete02_single_definition
        self.concrete02_single_mat_def = copy.concrete02_single_mat_def
        self.concrete02_y_rel = copy.concrete02_y_rel.copy()
        self.concrete02_z_rel = copy.concrete02_z_rel.copy()
        self.concrete02_area = copy.concrete02_area.copy()
        self.concrete02_group_offsets = copy.concrete02_group_offsets.copy()
        self.concrete02_group_counts = copy.concrete02_group_counts.copy()
        self.concrete02_group_padded_counts = copy.concrete02_group_padded_counts.copy()
        self.concrete02_group_mat_defs = copy.concrete02_group_mat_defs.copy()
        self.concrete01_count = copy.concrete01_count
        self.concrete01_padded_count = copy.concrete01_padded_count
        self.concrete01_instance_stride = copy.concrete01_instance_stride
        self.concrete01_single_definition = copy.concrete01_single_definition
        self.concrete01_single_mat_def = copy.concrete01_single_mat_def
        self.concrete01_y_rel = copy.concrete01_y_rel.copy()
        self.concrete01_z_rel = copy.concrete01_z_rel.copy()
        self.concrete01_area = copy.concrete01_area.copy()
        self.concrete01_group_offsets = copy.concrete01_group_offsets.copy()
        self.concrete01_group_counts = copy.concrete01_group_counts.copy()
        self.concrete01_group_padded_counts = copy.concrete01_group_padded_counts.copy()
        self.concrete01_group_mat_defs = copy.concrete01_group_mat_defs.copy()
        self.steel01_count = copy.steel01_count
        self.steel01_padded_count = copy.steel01_padded_count
        self.steel01_instance_stride = copy.steel01_instance_stride
        self.steel01_single_definition = copy.steel01_single_definition
        self.steel01_has_hardening = copy.steel01_has_hardening
        self.steel01_single_mat_def = copy.steel01_single_mat_def
        self.steel01_y_rel = copy.steel01_y_rel.copy()
        self.steel01_z_rel = copy.steel01_z_rel.copy()
        self.steel01_area = copy.steel01_area.copy()
        self.steel01_group_offsets = copy.steel01_group_offsets.copy()
        self.steel01_group_counts = copy.steel01_group_counts.copy()
        self.steel01_group_padded_counts = copy.steel01_group_padded_counts.copy()
        self.steel01_group_mat_defs = copy.steel01_group_mat_defs.copy()
        self.flat_history = copy.flat_history
        self.fallback_flat_indices = copy.fallback_flat_indices.copy()
        self.other_count = copy.other_count
        self.other_y_rel = copy.other_y_rel.copy()
        self.other_z_rel = copy.other_z_rel.copy()
        self.other_area = copy.other_area.copy()
        self.other_mat_defs = copy.other_mat_defs.copy()
        self.trial_response = copy.trial_response.copy()
        self.runtime_state_offset_base = copy.runtime_state_offset_base
        self.runtime_state_count = copy.runtime_state_count
        self.track_beam_energy = copy.track_beam_energy
        self.track_fiber_energy = copy.track_fiber_energy
        self.runtime_work = copy.runtime_work.copy()
        self.runtime_instance_count = copy.runtime_instance_count
        self.runtime_s2_state_count = copy.runtime_s2_state_count
        self.runtime_s2_work = copy.runtime_s2_work.copy()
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
        self.runtime_c2_committed_in_trial_bank = copy.runtime_c2_committed_in_trial_bank.copy()
        self.runtime_c2_defer_history = copy.runtime_c2_defer_history
        self.gpu_fibers = copy.gpu_fibers
        self.runtime_defer_s2_c1 = copy.runtime_defer_s2_c1
        self.runtime_s2_c1_pending = copy.runtime_s2_c1_pending.copy()
        self.runtime_c2_has_trial = copy.runtime_c2_has_trial.copy()
        self.runtime_c2_state_count = copy.runtime_c2_state_count
        self.runtime_c2_work = copy.runtime_c2_work.copy()
        self.runtime_c2_deformation_c = copy.runtime_c2_deformation_c.copy()
        self.runtime_c2_sig_c = copy.runtime_c2_sig_c.copy()
        self.runtime_c2_tangent_c = copy.runtime_c2_tangent_c.copy()
        self.runtime_c2_ecmin_c = copy.runtime_c2_ecmin_c.copy()
        self.runtime_c2_dept_c = copy.runtime_c2_dept_c.copy()
        self.runtime_c2_deformation_t = copy.runtime_c2_deformation_t.copy()
        self.runtime_c2_sig_t = copy.runtime_c2_sig_t.copy()
        self.runtime_c2_tangent_t = copy.runtime_c2_tangent_t.copy()
        self.runtime_c2_ecmin_t = copy.runtime_c2_ecmin_t.copy()
        self.runtime_c2_dept_t = copy.runtime_c2_dept_t.copy()
        self.runtime_c1_state_count = copy.runtime_c1_state_count
        self.runtime_c1_work = copy.runtime_c1_work.copy()
        self.runtime_c1_eps_c = copy.runtime_c1_eps_c.copy()
        self.runtime_c1_sig_c = copy.runtime_c1_sig_c.copy()
        self.runtime_c1_tangent_c = copy.runtime_c1_tangent_c.copy()
        self.runtime_c1_min_strain_c = copy.runtime_c1_min_strain_c.copy()
        self.runtime_c1_end_strain_c = copy.runtime_c1_end_strain_c.copy()
        self.runtime_c1_unload_slope_c = copy.runtime_c1_unload_slope_c.copy()
        self.runtime_c1_eps_t = copy.runtime_c1_eps_t.copy()
        self.runtime_c1_sig_t = copy.runtime_c1_sig_t.copy()
        self.runtime_c1_tangent_t = copy.runtime_c1_tangent_t.copy()
        self.runtime_c1_min_strain_t = copy.runtime_c1_min_strain_t.copy()
        self.runtime_c1_end_strain_t = copy.runtime_c1_end_strain_t.copy()
        self.runtime_c1_unload_slope_t = copy.runtime_c1_unload_slope_t.copy()
        self.runtime_s1_state_count = copy.runtime_s1_state_count
        self.runtime_s1_work = copy.runtime_s1_work.copy()
        self.runtime_s1_eps_c = copy.runtime_s1_eps_c.copy()
        self.runtime_s1_sig_c = copy.runtime_s1_sig_c.copy()
        self.runtime_s1_tangent_c = copy.runtime_s1_tangent_c.copy()
        self.runtime_s1_eps_p_c = copy.runtime_s1_eps_p_c.copy()
        self.runtime_s1_alpha_c = copy.runtime_s1_alpha_c.copy()
        self.runtime_s1_eps_t = copy.runtime_s1_eps_t.copy()
        self.runtime_s1_sig_t = copy.runtime_s1_sig_t.copy()
        self.runtime_s1_tangent_t = copy.runtime_s1_tangent_t.copy()
        self.runtime_s1_eps_p_t = copy.runtime_s1_eps_p_t.copy()
        self.runtime_s1_alpha_t = copy.runtime_s1_alpha_t.copy()
        self.runtime_other_states = copy.runtime_other_states


struct FiberSection3dResponse(Defaultable, ImplicitlyCopyable, Movable):
    var axial_force: Float64
    var moment_y: Float64
    var moment_z: Float64
    var k11: Float64
    var k12: Float64
    var k13: Float64
    var k22: Float64
    var k23: Float64
    var k33: Float64

    def __init__(out self):
        self.axial_force = 0.0
        self.moment_y = 0.0
        self.moment_z = 0.0
        self.k11 = 0.0
        self.k12 = 0.0
        self.k13 = 0.0
        self.k22 = 0.0
        self.k23 = 0.0
        self.k33 = 0.0

    def __init__(
        out self,
        axial_force: Float64,
        moment_y: Float64,
        moment_z: Float64,
        k11: Float64,
        k12: Float64,
        k13: Float64,
        k22: Float64,
        k23: Float64,
        k33: Float64,
    ):
        self.axial_force = axial_force
        self.moment_y = moment_y
        self.moment_z = moment_z
        self.k11 = k11
        self.k12 = k12
        self.k13 = k13
        self.k22 = k22
        self.k23 = k23
        self.k33 = k33


def _resolve_uniaxial_def_index(mat_id: Int, uniaxial_def_by_id: List[Int]) -> Int:
    if mat_id < 0:
        abort("FiberSection3d material id must be >= 0")
    if mat_id >= len(uniaxial_def_by_id) or uniaxial_def_by_id[mat_id] < 0:
        abort("FiberSection3d requires uniaxial material for all fibers")
    return uniaxial_def_by_id[mat_id]


def _fiber_section3d_pack_grouped_family(
    raw_def_indices: List[Int],
    raw_fiber_indices: List[Int],
    mut fiber_state_slots: List[Int],
    raw_y_rel: List[Float64],
    raw_z_rel: List[Float64],
    raw_area: List[Float64],
    raw_mat_defs: List[UniMaterialDef],
    mut grouped_y_rel: List[Float64],
    mut grouped_z_rel: List[Float64],
    mut grouped_area: List[Float64],
    mut group_offsets: List[Int],
    mut group_counts: List[Int],
    mut group_padded_counts: List[Int],
    mut group_mat_defs: List[UniMaterialDef],
) -> Tuple[Int, Int, Bool, UniMaterialDef]:
    var raw_count = len(raw_def_indices)
    if raw_count <= 0:
        return (0, 0, False, UniMaterialDef())

    var unique_def_indices: List[Int] = []
    for i in range(raw_count):
        var def_index = raw_def_indices[i]
        var seen = False
        for j in range(len(unique_def_indices)):
            if unique_def_indices[j] == def_index:
                seen = True
                break
        if not seen:
            unique_def_indices.append(def_index)

    for g in range(len(unique_def_indices)):
        var def_index = unique_def_indices[g]
        var group_offset = len(grouped_y_rel)
        var group_count = 0
        var group_mat_def = UniMaterialDef()
        for i in range(raw_count):
            if raw_def_indices[i] != def_index:
                continue
            fiber_state_slots[raw_fiber_indices[i]] = len(grouped_y_rel)
            grouped_y_rel.append(raw_y_rel[i])
            grouped_z_rel.append(raw_z_rel[i])
            grouped_area.append(raw_area[i])
            if group_count == 0:
                group_mat_def = raw_mat_defs[i]
            group_count += 1
        if group_count <= 0:
            continue
        var group_padded = _fiber_padded_family_count(group_count)
        group_offsets.append(group_offset)
        group_counts.append(group_count)
        group_padded_counts.append(group_padded)
        group_mat_defs.append(group_mat_def)
        for _ in range(group_count, group_padded):
            grouped_y_rel.append(0.0)
            grouped_z_rel.append(0.0)
            grouped_area.append(0.0)

    var padded_count = len(grouped_y_rel)
    var is_single = len(group_offsets) == 1
    var single_def = UniMaterialDef()
    if is_single:
        single_def = group_mat_defs[0]
    return (raw_count, padded_count, is_single, single_def)


def _fiber_section3d_add_fallback(
    mut section: FiberSection3dDef,
    fiber: Int,
    def_index: Int,
    definition: UniMaterialDef,
    y: Float64,
    z: Float64,
    area: Float64,
    flat_index: Int,
    compact_enabled: Bool,
):
    section.other_y_rel.append(y)
    section.other_z_rel.append(z)
    section.other_area.append(area)
    section.fallback_flat_indices.append(flat_index)
    if flat_index >= 0:
        section.fiber_state_families[fiber] = Fiber3dStateFamily.Flat
        section.fiber_state_slots[fiber] = flat_index
    else:
        section.fiber_state_families[fiber] = Fiber3dStateFamily.Other
        section.fiber_state_slots[fiber] = len(section.other_mat_defs)
        section.other_mat_defs.append(definition)
        section.runtime_other_states.add_site(definition, compact_enabled, def_index)


def _build_fiber_section3d_def(
    fiber_offset: Int,
    fiber_count: Int,
    y_bar: Float64,
    z_bar: Float64,
    fibers: List[FiberCell],
    uniaxial_defs: List[UniMaterialDef],
) -> FiberSection3dDef:
    var sec_def = FiberSection3dDef(fiber_offset, fiber_count, y_bar, z_bar)
    var flat_enabled = fiber_flat_history_enabled()
    var compact_enabled = fiber_compact_history_enabled()
    sec_def.all_def_indices.reserve(fiber_count)
    sec_def.fiber_state_slots.resize(fiber_count, 0)
    sec_def.fiber_state_families.resize(fiber_count, Fiber3dStateFamily.Elastic)

    var elastic_count = 0
    var elastic_k11 = 0.0
    var elastic_k12 = 0.0
    var elastic_k13 = 0.0
    var elastic_k22 = 0.0
    var elastic_k23 = 0.0
    var elastic_k33 = 0.0
    var elastic_modulus0 = 0.0
    var elastic_uniform_modulus = True

    var s2_def_indices: List[Int] = []
    var s2_fiber_indices: List[Int] = []
    var s2_y: List[Float64] = []
    var s2_z: List[Float64] = []
    var s2_area: List[Float64] = []
    var s2_defs: List[UniMaterialDef] = []

    var c2_def_indices: List[Int] = []
    var c2_fiber_indices: List[Int] = []
    var c2_y: List[Float64] = []
    var c2_z: List[Float64] = []
    var c2_area: List[Float64] = []
    var c2_defs: List[UniMaterialDef] = []

    var c1_def_indices: List[Int] = []
    var c1_fiber_indices: List[Int] = []
    var c1_y: List[Float64] = []
    var c1_z: List[Float64] = []
    var c1_area: List[Float64] = []
    var c1_defs: List[UniMaterialDef] = []

    var s1_def_indices: List[Int] = []
    var s1_fiber_indices: List[Int] = []
    var s1_y: List[Float64] = []
    var s1_z: List[Float64] = []
    var s1_area: List[Float64] = []
    var s1_defs: List[UniMaterialDef] = []

    var nonlinear_count = 0

    for i in range(fiber_count):
        var cell = fibers[fiber_offset + i]
        var def_index = cell.def_index
        if def_index < 0 or def_index >= len(uniaxial_defs):
            abort("FiberSection3d fiber material definition out of range")
        sec_def.all_def_indices.append(def_index)
        var mat_def = uniaxial_defs[def_index]
        var y_rel = cell.y - y_bar
        var z_rel = cell.z - z_bar
        var initial_axial = uni_mat_initial_tangent(mat_def) * cell.area
        var initial_y = z_rel * initial_axial
        var initial_z = -y_rel * initial_axial
        sec_def.initial_response.k11 += initial_axial
        sec_def.initial_response.k12 += initial_y
        sec_def.initial_response.k13 += initial_z
        sec_def.initial_response.k22 += initial_y * z_rel
        sec_def.initial_response.k23 += initial_z * z_rel
        sec_def.initial_response.k33 += initial_z * -y_rel
        if uni_mat_is_elastic(mat_def):
            var modulus = uni_mat_initial_tangent(mat_def)
            if elastic_count == 0:
                elastic_modulus0 = modulus
            elif modulus != elastic_modulus0:
                elastic_uniform_modulus = False
            var ks = modulus * cell.area
            elastic_k11 += ks
            elastic_k12 += ks * z_rel
            elastic_k13 += -ks * y_rel
            elastic_k22 += ks * z_rel * z_rel
            elastic_k23 += -ks * z_rel * y_rel
            elastic_k33 += ks * y_rel * y_rel
            elastic_count += 1
        else:
            nonlinear_count += 1
            sec_def.has_nonelastic = True
            if mat_def.strain_limits:
                _fiber_section3d_add_fallback(
                    sec_def, i, def_index, mat_def, y_rel, z_rel, cell.area, -1, compact_enabled
                )
            elif mat_def.mat_type == UniMaterialTypeTag.Steel02 and not mat_def.fatigue.enabled:
                sec_def.fiber_state_families[i] = Fiber3dStateFamily.Steel02
                s2_fiber_indices.append(i)
                s2_def_indices.append(def_index)
                s2_y.append(y_rel)
                s2_z.append(z_rel)
                s2_area.append(cell.area)
                s2_defs.append(mat_def)
            elif mat_def.mat_type == UniMaterialTypeTag.Concrete02:
                sec_def.fiber_state_families[i] = Fiber3dStateFamily.Concrete02
                c2_fiber_indices.append(i)
                c2_def_indices.append(def_index)
                c2_y.append(y_rel)
                c2_z.append(z_rel)
                c2_area.append(cell.area)
                c2_defs.append(mat_def)
            elif mat_def.mat_type == UniMaterialTypeTag.Concrete01:
                sec_def.fiber_state_families[i] = Fiber3dStateFamily.Concrete01
                c1_fiber_indices.append(i)
                c1_def_indices.append(def_index)
                c1_y.append(y_rel)
                c1_z.append(z_rel)
                c1_area.append(cell.area)
                c1_defs.append(mat_def)
            elif (
                mat_def.mat_type == UniMaterialTypeTag.Steel01 and not mat_def.steel01_isotropic()
            ) or mat_def.mat_type == UniMaterialTypeTag.Hardening:
                sec_def.steel01_has_hardening |= mat_def.mat_type == UniMaterialTypeTag.Hardening
                sec_def.fiber_state_families[i] = Fiber3dStateFamily.Steel01
                s1_fiber_indices.append(i)
                s1_def_indices.append(def_index)
                s1_y.append(y_rel)
                s1_z.append(z_rel)
                s1_area.append(cell.area)
                s1_defs.append(mat_def)
            else:
                var flat = sec_def.flat_history.add(
                    def_index, mat_def, y_rel, z_rel
                ) if flat_enabled else -1
                _fiber_section3d_add_fallback(
                    sec_def, i, def_index, mat_def, y_rel, z_rel, cell.area, flat, compact_enabled
                )

    sec_def.elastic_count = elastic_count
    sec_def.nonlinear_count = nonlinear_count
    sec_def.elastic_k11 = elastic_k11
    sec_def.elastic_f12 = elastic_k12
    sec_def.elastic_f13 = elastic_k13
    sec_def.elastic_k12 = 0.0 if (elastic_count > 0 and elastic_uniform_modulus) else elastic_k12
    sec_def.elastic_k13 = 0.0 if (elastic_count > 0 and elastic_uniform_modulus) else elastic_k13
    sec_def.elastic_k22 = elastic_k22
    sec_def.elastic_k23 = elastic_k23
    sec_def.elastic_k33 = elastic_k33

    var s2_meta = _fiber_section3d_pack_grouped_family(
        s2_def_indices,
        s2_fiber_indices,
        sec_def.fiber_state_slots,
        s2_y,
        s2_z,
        s2_area,
        s2_defs,
        sec_def.steel02_y_rel,
        sec_def.steel02_z_rel,
        sec_def.steel02_area,
        sec_def.steel02_group_offsets,
        sec_def.steel02_group_counts,
        sec_def.steel02_group_padded_counts,
        sec_def.steel02_group_mat_defs,
    )
    sec_def.steel02_count = s2_meta[0]
    sec_def.steel02_padded_count = s2_meta[1]
    sec_def.steel02_instance_stride = s2_meta[1]
    sec_def.steel02_single_definition = s2_meta[2]
    sec_def.steel02_single_mat_def = s2_meta[3]

    var c2_meta = _fiber_section3d_pack_grouped_family(
        c2_def_indices,
        c2_fiber_indices,
        sec_def.fiber_state_slots,
        c2_y,
        c2_z,
        c2_area,
        c2_defs,
        sec_def.concrete02_y_rel,
        sec_def.concrete02_z_rel,
        sec_def.concrete02_area,
        sec_def.concrete02_group_offsets,
        sec_def.concrete02_group_counts,
        sec_def.concrete02_group_padded_counts,
        sec_def.concrete02_group_mat_defs,
    )
    sec_def.concrete02_count = c2_meta[0]
    sec_def.concrete02_padded_count = c2_meta[1]
    sec_def.concrete02_instance_stride = c2_meta[1]
    sec_def.concrete02_single_definition = c2_meta[2]
    sec_def.concrete02_single_mat_def = c2_meta[3]

    var c1_meta = _fiber_section3d_pack_grouped_family(
        c1_def_indices,
        c1_fiber_indices,
        sec_def.fiber_state_slots,
        c1_y,
        c1_z,
        c1_area,
        c1_defs,
        sec_def.concrete01_y_rel,
        sec_def.concrete01_z_rel,
        sec_def.concrete01_area,
        sec_def.concrete01_group_offsets,
        sec_def.concrete01_group_counts,
        sec_def.concrete01_group_padded_counts,
        sec_def.concrete01_group_mat_defs,
    )
    sec_def.concrete01_count = c1_meta[0]
    sec_def.concrete01_padded_count = c1_meta[1]
    sec_def.concrete01_instance_stride = c1_meta[1]
    sec_def.concrete01_single_definition = c1_meta[2]
    sec_def.concrete01_single_mat_def = c1_meta[3]

    var s1_meta = _fiber_section3d_pack_grouped_family(
        s1_def_indices,
        s1_fiber_indices,
        sec_def.fiber_state_slots,
        s1_y,
        s1_z,
        s1_area,
        s1_defs,
        sec_def.steel01_y_rel,
        sec_def.steel01_z_rel,
        sec_def.steel01_area,
        sec_def.steel01_group_offsets,
        sec_def.steel01_group_counts,
        sec_def.steel01_group_padded_counts,
        sec_def.steel01_group_mat_defs,
    )
    sec_def.steel01_count = s1_meta[0]
    sec_def.steel01_padded_count = s1_meta[1]
    sec_def.steel01_instance_stride = s1_meta[1]
    sec_def.steel01_single_definition = s1_meta[2]
    sec_def.steel01_single_mat_def = s1_meta[3]

    sec_def.flat_history.finish_definition()
    sec_def.other_count = len(sec_def.other_mat_defs)
    sec_def.steel02_only_single_def = (
        sec_def.steel02_padded_count > 0
        and sec_def.steel02_single_definition
        and sec_def.elastic_count == 0
        and sec_def.concrete02_padded_count == 0
        and sec_def.concrete01_padded_count == 0
        and sec_def.steel01_padded_count == 0
        and len(sec_def.other_area) == 0
    )
    return sec_def^


comptime CONCRETE02_BANKED_SLOT_BYTES = 64
comptime STEEL02_BANKED_SLOT_BYTES = 2 * (10 * 8 + 4)
comptime CONCRETE01_BANKED_SLOT_BYTES = 2 * 6 * 8
comptime FIBER_HISTORY_ENVIRONMENT_KEY = "STRUT_FIBER_DEFER_HISTORY"


def fiber_history_should_defer(state_bytes: Int, cache_bytes: Int) -> Bool:
    return (
        state_bytes * FIBER_HISTORY_CACHE_FRACTION_DENOMINATOR
        >= cache_bytes * FIBER_HISTORY_CACHE_FRACTION_NUMERATOR
    )


def fiber_history_parse_cache_size(raw: StringSpan) -> Int:
    var value = raw.strip()
    var length = value.byte_length()
    if length < 2:
        return DEFAULT_FIBER_HISTORY_CACHE_BYTES
    var multiplier = 1024
    var suffix = value[byte = length - 1 :]
    if suffix == "M":
        multiplier *= 1024
    elif not (suffix == "K"):
        return DEFAULT_FIBER_HISTORY_CACHE_BYTES
    try:
        var count = atol(value[byte = : length - 1])
        if count > 0:
            return count * multiplier
    except:
        pass
    return DEFAULT_FIBER_HISTORY_CACHE_BYTES


def fiber_history_cache_bytes() -> Int:
    var detected = positive_hint["STRUT_L3_BYTES", 1 << 40](0)
    if detected > 0:
        return detected
    try:
        with open("/sys/devices/system/cpu/cpu0/cache/index3/size", "r") as cache:
            var raw = cache.read()
            return fiber_history_parse_cache_size(StringSpan(raw))
    except:
        return DEFAULT_FIBER_HISTORY_CACHE_BYTES


def fiber_history_defer_for_model(state_bytes: Int) -> Bool:
    var override = getenv(FIBER_HISTORY_ENVIRONMENT_KEY)
    if override == "":
        var measured = positive_hint["STRUT_FIBER_HISTORY_MIN_BYTES", 1 << 30](0)
        if measured > 0:
            return state_bytes >= measured
        return fiber_history_should_defer(state_bytes, fiber_history_cache_bytes())
    if override == "0":
        return False
    if override == "1":
        return True
    abort(FIBER_HISTORY_ENVIRONMENT_KEY + " must be 0 or 1")


def fiber_section3d_runtime_reserve_instances(
    mut sec_def: FiberSection3dDef, total_instances: Int, defer_history: Bool
):
    if total_instances <= 0:
        return
    if sec_def.runtime_instance_count == 0:
        sec_def.runtime_defer_s2_c1 = defer_history and (
            sec_def.steel02_instance_stride > 0 or sec_def.concrete01_instance_stride > 0
        )
    if sec_def.steel02_instance_stride > 0:
        var cap = total_instances * sec_def.steel02_instance_stride
        reserve_huge(sec_def.runtime_s2_eps_c, cap)
        reserve_huge(sec_def.runtime_s2_sig_c, cap)
        reserve_huge(sec_def.runtime_s2_tangent_c, cap)
        reserve_huge(sec_def.runtime_s2_epsmin_c, cap)
        reserve_huge(sec_def.runtime_s2_epsmax_c, cap)
        reserve_huge(sec_def.runtime_s2_epspl_c, cap)
        reserve_huge(sec_def.runtime_s2_epss0_c, cap)
        reserve_huge(sec_def.runtime_s2_sigs0_c, cap)
        reserve_huge(sec_def.runtime_s2_epsr_c, cap)
        reserve_huge(sec_def.runtime_s2_sigr_c, cap)
        reserve_huge(sec_def.runtime_s2_kon_c, cap)
        reserve_huge(sec_def.runtime_s2_work, cap)
        if not sec_def.runtime_defer_s2_c1:
            reserve_huge(sec_def.runtime_s2_eps_t, cap)
            reserve_huge(sec_def.runtime_s2_sig_t, cap)
            reserve_huge(sec_def.runtime_s2_tangent_t, cap)
            reserve_huge(sec_def.runtime_s2_epsmin_t, cap)
            reserve_huge(sec_def.runtime_s2_epsmax_t, cap)
            reserve_huge(sec_def.runtime_s2_epspl_t, cap)
            reserve_huge(sec_def.runtime_s2_epss0_t, cap)
            reserve_huge(sec_def.runtime_s2_sigs0_t, cap)
            reserve_huge(sec_def.runtime_s2_epsr_t, cap)
            reserve_huge(sec_def.runtime_s2_sigr_t, cap)
            reserve_huge(sec_def.runtime_s2_kon_t, cap)
    if sec_def.concrete02_instance_stride > 0:
        var cap = total_instances * sec_def.concrete02_instance_stride
        if sec_def.runtime_instance_count == 0:
            sec_def.runtime_c2_defer_history = defer_history
        if not sec_def.runtime_c2_defer_history:
            reserve_huge(sec_def.runtime_c2_ecmin_t, cap)
            reserve_huge(sec_def.runtime_c2_dept_t, cap)
        sec_def.runtime_c2_committed_in_trial_bank.reserve(total_instances)
        sec_def.runtime_c2_has_trial.reserve(total_instances)
        sec_def.runtime_c2_deformation_c.reserve(total_instances)
        reserve_huge(sec_def.runtime_c2_sig_c, cap)
        reserve_huge(sec_def.runtime_c2_tangent_c, cap)
        reserve_huge(sec_def.runtime_c2_ecmin_c, cap)
        reserve_huge(sec_def.runtime_c2_dept_c, cap)
        sec_def.runtime_c2_deformation_t.reserve(total_instances)
        reserve_huge(sec_def.runtime_c2_sig_t, cap)
        reserve_huge(sec_def.runtime_c2_tangent_t, cap)
        reserve_huge(sec_def.runtime_c2_work, cap)
    if sec_def.concrete01_instance_stride > 0:
        var cap = total_instances * sec_def.concrete01_instance_stride
        reserve_huge(sec_def.runtime_c1_eps_c, cap)
        reserve_huge(sec_def.runtime_c1_sig_c, cap)
        reserve_huge(sec_def.runtime_c1_tangent_c, cap)
        reserve_huge(sec_def.runtime_c1_min_strain_c, cap)
        reserve_huge(sec_def.runtime_c1_end_strain_c, cap)
        reserve_huge(sec_def.runtime_c1_unload_slope_c, cap)
        reserve_huge(sec_def.runtime_c1_work, cap)
        if not sec_def.runtime_defer_s2_c1:
            reserve_huge(sec_def.runtime_c1_eps_t, cap)
            reserve_huge(sec_def.runtime_c1_sig_t, cap)
            reserve_huge(sec_def.runtime_c1_tangent_t, cap)
            reserve_huge(sec_def.runtime_c1_min_strain_t, cap)
            reserve_huge(sec_def.runtime_c1_end_strain_t, cap)
            reserve_huge(sec_def.runtime_c1_unload_slope_t, cap)
    if sec_def.steel01_instance_stride > 0:
        var cap = total_instances * sec_def.steel01_instance_stride
        reserve_huge(sec_def.runtime_s1_eps_c, cap)
        reserve_huge(sec_def.runtime_s1_sig_c, cap)
        reserve_huge(sec_def.runtime_s1_tangent_c, cap)
        reserve_huge(sec_def.runtime_s1_eps_p_c, cap)
        reserve_huge(sec_def.runtime_s1_alpha_c, cap)
        reserve_huge(sec_def.runtime_s1_eps_t, cap)
        reserve_huge(sec_def.runtime_s1_sig_t, cap)
        reserve_huge(sec_def.runtime_s1_tangent_t, cap)
        reserve_huge(sec_def.runtime_s1_eps_p_t, cap)
        reserve_huge(sec_def.runtime_s1_alpha_t, cap)
        reserve_huge(sec_def.runtime_s1_work, cap)
    sec_def.flat_history.reserve(total_instances, defer_history)
    if sec_def.other_count > 0:
        sec_def.runtime_other_states.reserve(total_instances)


def fiber_section3d_runtime_alloc_instances(
    mut sec_def: FiberSection3dDef, instance_count: Int
) -> Int:
    if sec_def.nd_section:
        return sec_def.nd_section.value().allocate(instance_count)
    if instance_count <= 0:
        return sec_def.runtime_state_offset_base + sec_def.runtime_state_count
    if sec_def.runtime_state_count == 0:
        sec_def.runtime_state_offset_base = 0
    var old_count = sec_def.runtime_state_count
    var new_count = old_count + instance_count * sec_def.fiber_count

    if sec_def.steel02_instance_stride > 0:
        var old_s2 = sec_def.runtime_s2_state_count
        var new_s2 = old_s2 + instance_count * sec_def.steel02_instance_stride
        if sec_def.steel02_single_definition:
            var mat_def = sec_def.steel02_single_mat_def.params()
            var fy = mat_def.p0
            var e0 = mat_def.p1
            var epsy = fy / e0
            var sigini = mat_def.p10
            var epsini = sigini / e0 if sigini != 0.0 else 0.0
            var sig0 = sigini if sigini != 0.0 else 0.0
            resize_huge(sec_def.runtime_s2_eps_c, new_s2, epsini)
            resize_huge(sec_def.runtime_s2_sig_c, new_s2, sig0)
            resize_huge(sec_def.runtime_s2_tangent_c, new_s2, e0)
            resize_huge(sec_def.runtime_s2_epsmin_c, new_s2, -epsy)
            resize_huge(sec_def.runtime_s2_epsmax_c, new_s2, epsy)
            resize_huge(sec_def.runtime_s2_epspl_c, new_s2, 0.0)
            resize_huge(sec_def.runtime_s2_epss0_c, new_s2, 0.0)
            resize_huge(sec_def.runtime_s2_sigs0_c, new_s2, 0.0)
            resize_huge(sec_def.runtime_s2_epsr_c, new_s2, 0.0)
            resize_huge(sec_def.runtime_s2_sigr_c, new_s2, 0.0)
            resize_huge(sec_def.runtime_s2_kon_c, new_s2, Int32(0))
            if not sec_def.runtime_defer_s2_c1:
                resize_huge(sec_def.runtime_s2_eps_t, new_s2, epsini)
                resize_huge(sec_def.runtime_s2_sig_t, new_s2, sig0)
                resize_huge(sec_def.runtime_s2_tangent_t, new_s2, e0)
                resize_huge(sec_def.runtime_s2_epsmin_t, new_s2, -epsy)
                resize_huge(sec_def.runtime_s2_epsmax_t, new_s2, epsy)
                resize_huge(sec_def.runtime_s2_epspl_t, new_s2, 0.0)
                resize_huge(sec_def.runtime_s2_epss0_t, new_s2, 0.0)
                resize_huge(sec_def.runtime_s2_sigs0_t, new_s2, 0.0)
                resize_huge(sec_def.runtime_s2_epsr_t, new_s2, 0.0)
                resize_huge(sec_def.runtime_s2_sigr_t, new_s2, 0.0)
                resize_huge(sec_def.runtime_s2_kon_t, new_s2, Int32(0))
        else:
            resize_huge(sec_def.runtime_s2_eps_c, new_s2, 0.0)
            resize_huge(sec_def.runtime_s2_sig_c, new_s2, 0.0)
            resize_huge(sec_def.runtime_s2_tangent_c, new_s2, 0.0)
            resize_huge(sec_def.runtime_s2_epsmin_c, new_s2, 0.0)
            resize_huge(sec_def.runtime_s2_epsmax_c, new_s2, 0.0)
            resize_huge(sec_def.runtime_s2_epspl_c, new_s2, 0.0)
            resize_huge(sec_def.runtime_s2_epss0_c, new_s2, 0.0)
            resize_huge(sec_def.runtime_s2_sigs0_c, new_s2, 0.0)
            resize_huge(sec_def.runtime_s2_epsr_c, new_s2, 0.0)
            resize_huge(sec_def.runtime_s2_sigr_c, new_s2, 0.0)
            resize_huge(sec_def.runtime_s2_kon_c, new_s2, Int32(0))
            if not sec_def.runtime_defer_s2_c1:
                resize_huge(sec_def.runtime_s2_eps_t, new_s2, 0.0)
                resize_huge(sec_def.runtime_s2_sig_t, new_s2, 0.0)
                resize_huge(sec_def.runtime_s2_tangent_t, new_s2, 0.0)
                resize_huge(sec_def.runtime_s2_epsmin_t, new_s2, 0.0)
                resize_huge(sec_def.runtime_s2_epsmax_t, new_s2, 0.0)
                resize_huge(sec_def.runtime_s2_epspl_t, new_s2, 0.0)
                resize_huge(sec_def.runtime_s2_epss0_t, new_s2, 0.0)
                resize_huge(sec_def.runtime_s2_sigs0_t, new_s2, 0.0)
                resize_huge(sec_def.runtime_s2_epsr_t, new_s2, 0.0)
                resize_huge(sec_def.runtime_s2_sigr_t, new_s2, 0.0)
                resize_huge(sec_def.runtime_s2_kon_t, new_s2, Int32(0))
            var eps_c_ptr = sec_def.runtime_s2_eps_c.unsafe_ptr()
            var sig_c_ptr = sec_def.runtime_s2_sig_c.unsafe_ptr()
            var tan_c_ptr = sec_def.runtime_s2_tangent_c.unsafe_ptr()
            var emin_c_ptr = sec_def.runtime_s2_epsmin_c.unsafe_ptr()
            var emax_c_ptr = sec_def.runtime_s2_epsmax_c.unsafe_ptr()
            var eps_t_ptr = sec_def.runtime_s2_eps_t.unsafe_ptr()
            var sig_t_ptr = sec_def.runtime_s2_sig_t.unsafe_ptr()
            var tan_t_ptr = sec_def.runtime_s2_tangent_t.unsafe_ptr()
            var emin_t_ptr = sec_def.runtime_s2_epsmin_t.unsafe_ptr()
            var emax_t_ptr = sec_def.runtime_s2_epsmax_t.unsafe_ptr()
            var stride = sec_def.steel02_instance_stride
            for g in range(len(sec_def.steel02_group_offsets)):
                var g_off = sec_def.steel02_group_offsets[g]
                var g_pad = sec_def.steel02_group_padded_counts[g]
                var mat_def = sec_def.steel02_group_mat_defs[g].params()
                var fy = mat_def.p0
                var e0 = mat_def.p1
                var epsy = fy / e0
                var sigini = mat_def.p10
                var has_sigini = sigini != 0.0
                var epsini = sigini / e0 if has_sigini else 0.0
                for inst in range(instance_count):
                    var base = old_s2 + inst * stride + g_off
                    for k in range(g_pad):
                        var slot = base + k
                        tan_c_ptr[unsafe_offset=slot] = e0
                        if not sec_def.runtime_defer_s2_c1:
                            tan_t_ptr[unsafe_offset=slot] = e0
                        emin_c_ptr[unsafe_offset=slot] = -epsy
                        if not sec_def.runtime_defer_s2_c1:
                            emin_t_ptr[unsafe_offset=slot] = -epsy
                        emax_c_ptr[unsafe_offset=slot] = epsy
                        if not sec_def.runtime_defer_s2_c1:
                            emax_t_ptr[unsafe_offset=slot] = epsy
                        if has_sigini:
                            eps_c_ptr[unsafe_offset=slot] = epsini
                            if not sec_def.runtime_defer_s2_c1:
                                eps_t_ptr[unsafe_offset=slot] = epsini
                            sig_c_ptr[unsafe_offset=slot] = sigini
                            if not sec_def.runtime_defer_s2_c1:
                                sig_t_ptr[unsafe_offset=slot] = sigini
        sec_def.runtime_s2_state_count = new_s2
        resize_huge(sec_def.runtime_s2_work, new_s2, 0.0)

    if sec_def.concrete02_instance_stride > 0:
        var old_c2 = sec_def.runtime_c2_state_count
        var new_c2 = old_c2 + instance_count * sec_def.concrete02_instance_stride
        if not sec_def.runtime_c2_defer_history:
            resize_huge(sec_def.runtime_c2_ecmin_t, new_c2, 0.0)
            resize_huge(sec_def.runtime_c2_dept_t, new_c2, 0.0)
        if sec_def.concrete02_single_definition:
            var mat_def = sec_def.concrete02_single_mat_def.params()
            var ec0 = (2.0 * mat_def.p0) / mat_def.p1
            resize_huge(sec_def.runtime_c2_sig_c, new_c2, 0.0)
            resize_huge(sec_def.runtime_c2_tangent_c, new_c2, ec0)
            resize_huge(sec_def.runtime_c2_ecmin_c, new_c2, 0.0)
            resize_huge(sec_def.runtime_c2_dept_c, new_c2, 0.0)
            resize_huge(sec_def.runtime_c2_sig_t, new_c2, 0.0)
            resize_huge(sec_def.runtime_c2_tangent_t, new_c2, ec0)
        else:
            resize_huge(sec_def.runtime_c2_sig_c, new_c2, 0.0)
            resize_huge(sec_def.runtime_c2_tangent_c, new_c2, 0.0)
            resize_huge(sec_def.runtime_c2_ecmin_c, new_c2, 0.0)
            resize_huge(sec_def.runtime_c2_dept_c, new_c2, 0.0)
            resize_huge(sec_def.runtime_c2_sig_t, new_c2, 0.0)
            resize_huge(sec_def.runtime_c2_tangent_t, new_c2, 0.0)
            var tan_c_ptr = sec_def.runtime_c2_tangent_c.unsafe_ptr()
            var tan_t_ptr = sec_def.runtime_c2_tangent_t.unsafe_ptr()
            var stride = sec_def.concrete02_instance_stride
            for g in range(len(sec_def.concrete02_group_offsets)):
                var g_off = sec_def.concrete02_group_offsets[g]
                var g_pad = sec_def.concrete02_group_padded_counts[g]
                var mat_def = sec_def.concrete02_group_mat_defs[g].params()
                var ec0 = (2.0 * mat_def.p0) / mat_def.p1
                for inst in range(instance_count):
                    var base = old_c2 + inst * stride + g_off
                    for k in range(g_pad):
                        tan_c_ptr[unsafe_offset=base + k] = ec0
                        tan_t_ptr[unsafe_offset=base + k] = ec0
        var instances = sec_def.runtime_instance_count + instance_count
        sec_def.runtime_c2_deformation_c.resize(instances, SIMD[DType.float64, 4](0.0))
        sec_def.runtime_c2_deformation_t.resize(instances, SIMD[DType.float64, 4](0.0))
        sec_def.runtime_c2_committed_in_trial_bank.resize(
            sec_def.runtime_instance_count + instance_count, False
        )
        sec_def.runtime_c2_has_trial.resize(sec_def.runtime_instance_count + instance_count, False)
        sec_def.runtime_c2_state_count = new_c2
        resize_huge(sec_def.runtime_c2_work, new_c2, 0.0)

    if sec_def.concrete01_instance_stride > 0:
        var old_c1 = sec_def.runtime_c1_state_count
        var new_c1 = old_c1 + instance_count * sec_def.concrete01_instance_stride
        if sec_def.concrete01_single_definition:
            var mat_def = sec_def.concrete01_single_mat_def.params()
            var ec0 = (2.0 * mat_def.p0) / mat_def.p1
            resize_huge(sec_def.runtime_c1_eps_c, new_c1, 0.0)
            resize_huge(sec_def.runtime_c1_sig_c, new_c1, 0.0)
            resize_huge(sec_def.runtime_c1_tangent_c, new_c1, ec0)
            resize_huge(sec_def.runtime_c1_min_strain_c, new_c1, 0.0)
            resize_huge(sec_def.runtime_c1_end_strain_c, new_c1, 0.0)
            resize_huge(sec_def.runtime_c1_unload_slope_c, new_c1, ec0)
            if not sec_def.runtime_defer_s2_c1:
                resize_huge(sec_def.runtime_c1_eps_t, new_c1, 0.0)
                resize_huge(sec_def.runtime_c1_sig_t, new_c1, 0.0)
                resize_huge(sec_def.runtime_c1_tangent_t, new_c1, ec0)
                resize_huge(sec_def.runtime_c1_min_strain_t, new_c1, 0.0)
                resize_huge(sec_def.runtime_c1_end_strain_t, new_c1, 0.0)
                resize_huge(sec_def.runtime_c1_unload_slope_t, new_c1, ec0)
        else:
            resize_huge(sec_def.runtime_c1_eps_c, new_c1, 0.0)
            resize_huge(sec_def.runtime_c1_sig_c, new_c1, 0.0)
            resize_huge(sec_def.runtime_c1_tangent_c, new_c1, 0.0)
            resize_huge(sec_def.runtime_c1_min_strain_c, new_c1, 0.0)
            resize_huge(sec_def.runtime_c1_end_strain_c, new_c1, 0.0)
            resize_huge(sec_def.runtime_c1_unload_slope_c, new_c1, 0.0)
            if not sec_def.runtime_defer_s2_c1:
                resize_huge(sec_def.runtime_c1_eps_t, new_c1, 0.0)
                resize_huge(sec_def.runtime_c1_sig_t, new_c1, 0.0)
                resize_huge(sec_def.runtime_c1_tangent_t, new_c1, 0.0)
                resize_huge(sec_def.runtime_c1_min_strain_t, new_c1, 0.0)
                resize_huge(sec_def.runtime_c1_end_strain_t, new_c1, 0.0)
                resize_huge(sec_def.runtime_c1_unload_slope_t, new_c1, 0.0)
            var tan_c_ptr = sec_def.runtime_c1_tangent_c.unsafe_ptr()
            var tan_t_ptr = sec_def.runtime_c1_tangent_t.unsafe_ptr()
            var us_c_ptr = sec_def.runtime_c1_unload_slope_c.unsafe_ptr()
            var us_t_ptr = sec_def.runtime_c1_unload_slope_t.unsafe_ptr()
            var stride = sec_def.concrete01_instance_stride
            for g in range(len(sec_def.concrete01_group_offsets)):
                var g_off = sec_def.concrete01_group_offsets[g]
                var g_pad = sec_def.concrete01_group_padded_counts[g]
                var mat_def = sec_def.concrete01_group_mat_defs[g].params()
                var ec0 = (2.0 * mat_def.p0) / mat_def.p1
                for inst in range(instance_count):
                    var base = old_c1 + inst * stride + g_off
                    for k in range(g_pad):
                        tan_c_ptr[unsafe_offset=base + k] = ec0
                        if not sec_def.runtime_defer_s2_c1:
                            tan_t_ptr[unsafe_offset=base + k] = ec0
                        us_c_ptr[unsafe_offset=base + k] = ec0
                        if not sec_def.runtime_defer_s2_c1:
                            us_t_ptr[unsafe_offset=base + k] = ec0
        sec_def.runtime_c1_state_count = new_c1
        resize_huge(sec_def.runtime_c1_work, new_c1, 0.0)

    if sec_def.steel01_instance_stride > 0:
        var old_s1 = sec_def.runtime_s1_state_count
        var new_s1 = old_s1 + instance_count * sec_def.steel01_instance_stride
        if sec_def.steel01_single_definition:
            var mat_def = sec_def.steel01_single_mat_def.params()
            var e0 = mat_def.p0 if mat_def.mat_type == UniMaterialTypeTag.Hardening else mat_def.p1
            resize_huge(sec_def.runtime_s1_eps_c, new_s1, 0.0)
            resize_huge(sec_def.runtime_s1_sig_c, new_s1, 0.0)
            resize_huge(sec_def.runtime_s1_tangent_c, new_s1, e0)
            resize_huge(sec_def.runtime_s1_eps_p_c, new_s1, 0.0)
            resize_huge(sec_def.runtime_s1_alpha_c, new_s1, 0.0)
            resize_huge(sec_def.runtime_s1_eps_t, new_s1, 0.0)
            resize_huge(sec_def.runtime_s1_sig_t, new_s1, 0.0)
            resize_huge(sec_def.runtime_s1_tangent_t, new_s1, e0)
            resize_huge(sec_def.runtime_s1_eps_p_t, new_s1, 0.0)
            resize_huge(sec_def.runtime_s1_alpha_t, new_s1, 0.0)
        else:
            resize_huge(sec_def.runtime_s1_eps_c, new_s1, 0.0)
            resize_huge(sec_def.runtime_s1_sig_c, new_s1, 0.0)
            resize_huge(sec_def.runtime_s1_tangent_c, new_s1, 0.0)
            resize_huge(sec_def.runtime_s1_eps_p_c, new_s1, 0.0)
            resize_huge(sec_def.runtime_s1_alpha_c, new_s1, 0.0)
            resize_huge(sec_def.runtime_s1_eps_t, new_s1, 0.0)
            resize_huge(sec_def.runtime_s1_sig_t, new_s1, 0.0)
            resize_huge(sec_def.runtime_s1_tangent_t, new_s1, 0.0)
            resize_huge(sec_def.runtime_s1_eps_p_t, new_s1, 0.0)
            resize_huge(sec_def.runtime_s1_alpha_t, new_s1, 0.0)
            var tan_c_ptr = sec_def.runtime_s1_tangent_c.unsafe_ptr()
            var tan_t_ptr = sec_def.runtime_s1_tangent_t.unsafe_ptr()
            var stride = sec_def.steel01_instance_stride
            for g in range(len(sec_def.steel01_group_offsets)):
                var g_off = sec_def.steel01_group_offsets[g]
                var g_pad = sec_def.steel01_group_padded_counts[g]
                var mat_def = sec_def.steel01_group_mat_defs[g].params()
                var e0 = (
                    mat_def.p0 if mat_def.mat_type == UniMaterialTypeTag.Hardening else mat_def.p1
                )
                for inst in range(instance_count):
                    var base = old_s1 + inst * stride + g_off
                    for k in range(g_pad):
                        tan_c_ptr[unsafe_offset=base + k] = e0
                        tan_t_ptr[unsafe_offset=base + k] = e0
        sec_def.runtime_s1_state_count = new_s1
        resize_huge(sec_def.runtime_s1_work, new_s1, 0.0)

    if sec_def.other_count > 0:
        sec_def.runtime_other_states.allocate(instance_count)

    sec_def.flat_history.allocate(sec_def.runtime_instance_count, instance_count)
    if sec_def.nonlinear_count > 0 and (
        (sec_def.runtime_other_states.cacheable_trial() and sec_def.flat_history.rebuildable)
        or sec_def.runtime_defer_s2_c1
        or sec_def.flat_history.deferred
    ):
        sec_def.trial_response.resize(
            sec_def.runtime_instance_count + instance_count,
            FiberTrialResponse[FiberSection3dResponse, 4](),
        )
    # Enable lazy history only for indexed families. A flat history can
    # rebuild from the same deformation during the eager commit.
    if sec_def.runtime_defer_s2_c1 and len(sec_def.flat_history) == 0:
        sec_def.runtime_s2_c1_pending.resize(sec_def.runtime_instance_count + instance_count, 0)
    sec_def.runtime_state_count = new_count
    sec_def.runtime_instance_count += instance_count
    return sec_def.runtime_state_offset_base + old_count


# These arrays can start at any SIMD alignment. Use unaligned accesses
# directly to keep the alignment checks out of the material-point loops.
@always_inline
def _fiber_section3d_runtime_apply_steel02_group_simd[
    width: Int, defer_trial: Bool, commit_deferred: Bool, track_energy: Bool
](
    mut sec_def: FiberSection3dDef,
    family_offset: Int,
    slot_start: Int,
    count: Int,
    mat_def: UniMaterialParams,
    eps0: Float64,
    kappa_y: Float64,
    kappa_z: Float64,
    mut axial_force: Float64,
    mut moment_y: Float64,
    mut moment_z: Float64,
    mut k11: Float64,
    mut k12: Float64,
    mut k13: Float64,
    mut k22: Float64,
    mut k23: Float64,
    mut k33: Float64,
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

    var eps0_vec = SIMD[DType.float64, width](eps0)
    var ky_vec = SIMD[DType.float64, width](kappa_y)
    var kz_vec = SIMD[DType.float64, width](kappa_z)

    var y_ptr = sec_def.steel02_y_rel.unsafe_ptr()
    var z_ptr = sec_def.steel02_z_rel.unsafe_ptr()
    var area_ptr = sec_def.steel02_area.unsafe_ptr()
    var eps_c_ptr = sec_def.runtime_s2_eps_c.unsafe_ptr()
    var sig_c_ptr = sec_def.runtime_s2_sig_c.unsafe_ptr()
    var tan_c_ptr = sec_def.runtime_s2_tangent_c.unsafe_ptr()
    var emin_c_ptr = sec_def.runtime_s2_epsmin_c.unsafe_ptr()
    var emax_c_ptr = sec_def.runtime_s2_epsmax_c.unsafe_ptr()
    var epl_c_ptr = sec_def.runtime_s2_epspl_c.unsafe_ptr()
    var es0_c_ptr = sec_def.runtime_s2_epss0_c.unsafe_ptr()
    var ss0_c_ptr = sec_def.runtime_s2_sigs0_c.unsafe_ptr()
    var er_c_ptr = sec_def.runtime_s2_epsr_c.unsafe_ptr()
    var sr_c_ptr = sec_def.runtime_s2_sigr_c.unsafe_ptr()
    var kon_c_ptr = sec_def.runtime_s2_kon_c.unsafe_ptr()

    var eps_out_ptr = unsafe_untrack(eps_c_ptr)
    var sig_out_ptr = unsafe_untrack(sig_c_ptr)
    var tan_out_ptr = unsafe_untrack(tan_c_ptr)
    var emin_out_ptr = unsafe_untrack(emin_c_ptr)
    var emax_out_ptr = unsafe_untrack(emax_c_ptr)
    var epl_out_ptr = unsafe_untrack(epl_c_ptr)
    var es0_out_ptr = unsafe_untrack(es0_c_ptr)
    var ss0_out_ptr = unsafe_untrack(ss0_c_ptr)
    var er_out_ptr = unsafe_untrack(er_c_ptr)
    var sr_out_ptr = unsafe_untrack(sr_c_ptr)
    var kon_out_ptr = unsafe_untrack(kon_c_ptr)
    comptime if not (defer_trial or commit_deferred):
        eps_out_ptr = unsafe_untrack(sec_def.runtime_s2_eps_t.unsafe_ptr())
        sig_out_ptr = unsafe_untrack(sec_def.runtime_s2_sig_t.unsafe_ptr())
        tan_out_ptr = unsafe_untrack(sec_def.runtime_s2_tangent_t.unsafe_ptr())
        emin_out_ptr = unsafe_untrack(sec_def.runtime_s2_epsmin_t.unsafe_ptr())
        emax_out_ptr = unsafe_untrack(sec_def.runtime_s2_epsmax_t.unsafe_ptr())
        epl_out_ptr = unsafe_untrack(sec_def.runtime_s2_epspl_t.unsafe_ptr())
        es0_out_ptr = unsafe_untrack(sec_def.runtime_s2_epss0_t.unsafe_ptr())
        ss0_out_ptr = unsafe_untrack(sec_def.runtime_s2_sigs0_t.unsafe_ptr())
        er_out_ptr = unsafe_untrack(sec_def.runtime_s2_epsr_t.unsafe_ptr())
        sr_out_ptr = unsafe_untrack(sec_def.runtime_s2_sigr_t.unsafe_ptr())
        kon_out_ptr = unsafe_untrack(sec_def.runtime_s2_kon_t.unsafe_ptr())

    var acc_n = SIMD[DType.float64, width](0.0)
    var acc_my = SIMD[DType.float64, width](0.0)
    var acc_mz_neg = SIMD[DType.float64, width](0.0)
    var acc_k11 = SIMD[DType.float64, width](0.0)
    var acc_k12 = SIMD[DType.float64, width](0.0)
    var acc_k13_neg = SIMD[DType.float64, width](0.0)
    var acc_k22 = SIMD[DType.float64, width](0.0)
    var acc_k23_neg = SIMD[DType.float64, width](0.0)
    var acc_k33 = SIMD[DType.float64, width](0.0)

    var i = 0
    while i < count:
        var fi = family_offset + i
        var slot = slot_start + i
        var y_vec = y_ptr.unsafe_load[width=width, alignment=1](fi)
        var z_vec = z_ptr.unsafe_load[width=width, alignment=1](fi)
        var area_vec = area_ptr.unsafe_load[width=width, alignment=1](fi)
        var trial_eps = eps0_vec + z_vec * ky_vec - y_vec * kz_vec

        var old_eps = eps_c_ptr.unsafe_load[width=width, alignment=1](slot)
        var old_kon = load_int32_ptr_contiguous_simd[width](kon_c_ptr, slot)
        # Deferred history updates the committed arrays in place. A block
        # whose lanes all stay on their branch changes only strain, stress
        # and tangent, so it skips four history loads and eight stores.
        var keeps_branch = False
        comptime if defer_trial or commit_deferred:
            keeps_branch = steel02_keeps_branch[width](
                trial_eps, old_eps, old_kon, sigini, sigini_over_e0
            )
        var old_sig = SIMD[DType.float64, width](0.0)
        var old_tangent = SIMD[DType.float64, width](0.0)
        var old_epsmin = SIMD[DType.float64, width](0.0)
        var old_epsmax = SIMD[DType.float64, width](0.0)
        if not keeps_branch:
            old_sig = sig_c_ptr.unsafe_load[width=width, alignment=1](slot)
            old_tangent = tan_c_ptr.unsafe_load[width=width, alignment=1](slot)
            old_epsmin = emin_c_ptr.unsafe_load[width=width, alignment=1](slot)
            old_epsmax = emax_c_ptr.unsafe_load[width=width, alignment=1](slot)
        comptime if commit_deferred and track_energy:
            # The fiber work below still reads the committed stress.
            if keeps_branch:
                old_sig = sig_c_ptr.unsafe_load[width=width, alignment=1](slot)
        var step = _steel02_eval_simd_step[width](
            trial_eps,
            old_eps,
            old_sig,
            old_tangent,
            old_epsmin,
            old_epsmax,
            epl_c_ptr.unsafe_load[width=width, alignment=1](slot),
            es0_c_ptr.unsafe_load[width=width, alignment=1](slot),
            ss0_c_ptr.unsafe_load[width=width, alignment=1](slot),
            er_c_ptr.unsafe_load[width=width, alignment=1](slot),
            sr_c_ptr.unsafe_load[width=width, alignment=1](slot),
            old_kon,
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
        comptime if commit_deferred:
            comptime if track_energy:
                var work = sec_def.runtime_s2_work.unsafe_ptr()
                var previous = work.unsafe_load[width=width, alignment=1](slot)
                work.unsafe_store[width=width, alignment=1](
                    slot, previous + 0.5 * (step[1] + old_sig) * (step[0] - old_eps)
                )
        comptime if not defer_trial or commit_deferred:
            eps_out_ptr.unsafe_store[width=width, alignment=1](slot, step[0])
            sig_out_ptr.unsafe_store[width=width, alignment=1](slot, step[1])
            tan_out_ptr.unsafe_store[width=width, alignment=1](slot, step[2])
            if not keeps_branch:
                emin_out_ptr.unsafe_store[width=width, alignment=1](slot, step[3])
                emax_out_ptr.unsafe_store[width=width, alignment=1](slot, step[4])
                epl_out_ptr.unsafe_store[width=width, alignment=1](slot, step[5])
                es0_out_ptr.unsafe_store[width=width, alignment=1](slot, step[6])
                ss0_out_ptr.unsafe_store[width=width, alignment=1](slot, step[7])
                er_out_ptr.unsafe_store[width=width, alignment=1](slot, step[8])
                sr_out_ptr.unsafe_store[width=width, alignment=1](slot, step[9])
                store_int32_ptr_contiguous_simd[width](kon_out_ptr, slot, step[10])

        comptime if not commit_deferred:
            var fs = step[1] * area_vec
            var ks = step[2] * area_vec
            var ks_z = ks * z_vec
            var ks_y = ks * y_vec
            acc_n += fs
            acc_my += fs * z_vec
            acc_mz_neg += fs * y_vec
            acc_k11 += ks
            acc_k12 += ks_z
            acc_k13_neg += ks_y
            acc_k22 += ks_z * z_vec
            acc_k23_neg += ks_z * y_vec
            acc_k33 += ks_y * y_vec
        i += width

    comptime if not commit_deferred:
        axial_force += acc_n.reduce_add()
        moment_y += acc_my.reduce_add()
        moment_z -= acc_mz_neg.reduce_add()
        k11 += acc_k11.reduce_add()
        k12 += acc_k12.reduce_add()
        k13 -= acc_k13_neg.reduce_add()
        k22 += acc_k22.reduce_add()
        k23 -= acc_k23_neg.reduce_add()
        k33 += acc_k33.reduce_add()


@always_inline
def _fiber_section3d_runtime_commit_and_eval_steel02_group_simd[
    width: Int, track_energy: Bool
](
    mut sec_def: FiberSection3dDef,
    family_offset: Int,
    slot_start: Int,
    count: Int,
    mat_def: UniMaterialParams,
    comm_eps0: Float64,
    comm_kappa_y: Float64,
    comm_kappa_z: Float64,
    eps0: Float64,
    kappa_y: Float64,
    kappa_z: Float64,
    mut axial_force: Float64,
    mut moment_y: Float64,
    mut moment_z: Float64,
    mut k11: Float64,
    mut k12: Float64,
    mut k13: Float64,
    mut k22: Float64,
    mut k23: Float64,
    mut k33: Float64,
):
    """Fuse deferred Steel02 commit and next trial evaluation into a single pass."""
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

    var c_eps0_vec = SIMD[DType.float64, width](comm_eps0)
    var c_ky_vec = SIMD[DType.float64, width](comm_kappa_y)
    var c_kz_vec = SIMD[DType.float64, width](comm_kappa_z)
    var eps0_vec = SIMD[DType.float64, width](eps0)
    var ky_vec = SIMD[DType.float64, width](kappa_y)
    var kz_vec = SIMD[DType.float64, width](kappa_z)

    var y_ptr = sec_def.steel02_y_rel.unsafe_ptr()
    var z_ptr = sec_def.steel02_z_rel.unsafe_ptr()
    var area_ptr = sec_def.steel02_area.unsafe_ptr()
    var eps_c_ptr = unsafe_untrack(sec_def.runtime_s2_eps_c.unsafe_ptr())
    var sig_c_ptr = unsafe_untrack(sec_def.runtime_s2_sig_c.unsafe_ptr())
    var tan_c_ptr = unsafe_untrack(sec_def.runtime_s2_tangent_c.unsafe_ptr())
    var emin_c_ptr = unsafe_untrack(sec_def.runtime_s2_epsmin_c.unsafe_ptr())
    var emax_c_ptr = unsafe_untrack(sec_def.runtime_s2_epsmax_c.unsafe_ptr())
    var epl_c_ptr = unsafe_untrack(sec_def.runtime_s2_epspl_c.unsafe_ptr())
    var es0_c_ptr = unsafe_untrack(sec_def.runtime_s2_epss0_c.unsafe_ptr())
    var ss0_c_ptr = unsafe_untrack(sec_def.runtime_s2_sigs0_c.unsafe_ptr())
    var er_c_ptr = unsafe_untrack(sec_def.runtime_s2_epsr_c.unsafe_ptr())
    var sr_c_ptr = unsafe_untrack(sec_def.runtime_s2_sigr_c.unsafe_ptr())
    var kon_c_ptr = unsafe_untrack(sec_def.runtime_s2_kon_c.unsafe_ptr())

    var acc_n = SIMD[DType.float64, width](0.0)
    var acc_my = SIMD[DType.float64, width](0.0)
    var acc_mz_neg = SIMD[DType.float64, width](0.0)
    var acc_k11 = SIMD[DType.float64, width](0.0)
    var acc_k12 = SIMD[DType.float64, width](0.0)
    var acc_k13_neg = SIMD[DType.float64, width](0.0)
    var acc_k22 = SIMD[DType.float64, width](0.0)
    var acc_k23_neg = SIMD[DType.float64, width](0.0)
    var acc_k33 = SIMD[DType.float64, width](0.0)

    var i = 0
    while i < count:
        var fi = family_offset + i
        var slot = slot_start + i
        var y_vec = y_ptr.unsafe_load[width=width, alignment=1](fi)
        var z_vec = z_ptr.unsafe_load[width=width, alignment=1](fi)
        var area_vec = area_ptr.unsafe_load[width=width, alignment=1](fi)
        var comm_eps = c_eps0_vec + z_vec * c_ky_vec - y_vec * c_kz_vec
        var trial_eps = eps0_vec + z_vec * ky_vec - y_vec * kz_vec

        var old_eps = eps_c_ptr.unsafe_load[width=width, alignment=1](slot)
        var old_kon = load_int32_ptr_contiguous_simd[width](kon_c_ptr, slot)
        var keeps_1 = steel02_keeps_branch[width](
            comm_eps, old_eps, old_kon, sigini, sigini_over_e0
        )
        var old_sig = SIMD[DType.float64, width](0.0)
        var old_tangent = SIMD[DType.float64, width](0.0)
        var old_epsmin = SIMD[DType.float64, width](0.0)
        var old_epsmax = SIMD[DType.float64, width](0.0)
        if not keeps_1:
            old_sig = sig_c_ptr.unsafe_load[width=width, alignment=1](slot)
            old_tangent = tan_c_ptr.unsafe_load[width=width, alignment=1](slot)
            old_epsmin = emin_c_ptr.unsafe_load[width=width, alignment=1](slot)
            old_epsmax = emax_c_ptr.unsafe_load[width=width, alignment=1](slot)
        comptime if track_energy:
            if keeps_1:
                old_sig = sig_c_ptr.unsafe_load[width=width, alignment=1](slot)
        var old_epl = epl_c_ptr.unsafe_load[width=width, alignment=1](slot)
        var old_es0 = es0_c_ptr.unsafe_load[width=width, alignment=1](slot)
        var old_ss0 = ss0_c_ptr.unsafe_load[width=width, alignment=1](slot)
        var old_er = er_c_ptr.unsafe_load[width=width, alignment=1](slot)
        var old_sr = sr_c_ptr.unsafe_load[width=width, alignment=1](slot)

        var step1 = _steel02_eval_simd_step[width](
            comm_eps,
            old_eps,
            old_sig,
            old_tangent,
            old_epsmin,
            old_epsmax,
            old_epl,
            old_es0,
            old_ss0,
            old_er,
            old_sr,
            old_kon,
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
        comptime if track_energy:
            var work = sec_def.runtime_s2_work.unsafe_ptr()
            var previous = work.unsafe_load[width=width, alignment=1](slot)
            work.unsafe_store[width=width, alignment=1](
                slot, previous + 0.5 * (step1[1] + old_sig) * (step1[0] - old_eps)
            )
        eps_c_ptr.unsafe_store[width=width, alignment=1](slot, step1[0])
        sig_c_ptr.unsafe_store[width=width, alignment=1](slot, step1[1])
        tan_c_ptr.unsafe_store[width=width, alignment=1](slot, step1[2])
        if not keeps_1:
            emin_c_ptr.unsafe_store[width=width, alignment=1](slot, step1[3])
            emax_c_ptr.unsafe_store[width=width, alignment=1](slot, step1[4])
            epl_c_ptr.unsafe_store[width=width, alignment=1](slot, step1[5])
            es0_c_ptr.unsafe_store[width=width, alignment=1](slot, step1[6])
            ss0_c_ptr.unsafe_store[width=width, alignment=1](slot, step1[7])
            er_c_ptr.unsafe_store[width=width, alignment=1](slot, step1[8])
            sr_c_ptr.unsafe_store[width=width, alignment=1](slot, step1[9])
            store_int32_ptr_contiguous_simd[width](kon_c_ptr, slot, step1[10])
            old_epsmin = step1[3]
            old_epsmax = step1[4]
            old_epl = step1[5]
            old_es0 = step1[6]
            old_ss0 = step1[7]
            old_er = step1[8]
            old_sr = step1[9]
            old_kon = step1[10]

        var keeps_2 = steel02_keeps_branch[width](
            trial_eps, step1[0], old_kon, sigini, sigini_over_e0
        )
        var t_sig = SIMD[DType.float64, width](0.0)
        var t_tan = SIMD[DType.float64, width](0.0)
        var t_emin = SIMD[DType.float64, width](0.0)
        var t_emax = SIMD[DType.float64, width](0.0)
        if not keeps_2:
            t_sig = step1[1]
            t_tan = step1[2]
            if keeps_1:
                t_emin = emin_c_ptr.unsafe_load[width=width, alignment=1](slot)
                t_emax = emax_c_ptr.unsafe_load[width=width, alignment=1](slot)
            else:
                t_emin = old_epsmin
                t_emax = old_epsmax

        var step2 = _steel02_eval_simd_step[width](
            trial_eps,
            step1[0],
            t_sig,
            t_tan,
            t_emin,
            t_emax,
            old_epl,
            old_es0,
            old_ss0,
            old_er,
            old_sr,
            old_kon,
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
        var fs = step2[1] * area_vec
        var ks = step2[2] * area_vec
        var ks_z = ks * z_vec
        var ks_y = ks * y_vec
        acc_n += fs
        acc_my += fs * z_vec
        acc_mz_neg += fs * y_vec
        acc_k11 += ks
        acc_k12 += ks_z
        acc_k13_neg += ks_y
        acc_k22 += ks_z * z_vec
        acc_k23_neg += ks_z * y_vec
        acc_k33 += ks_y * y_vec
        i += width

    axial_force += acc_n.reduce_add()
    moment_y += acc_my.reduce_add()
    moment_z -= acc_mz_neg.reduce_add()
    k11 += acc_k11.reduce_add()
    k12 += acc_k12.reduce_add()
    k13 -= acc_k13_neg.reduce_add()
    k22 += acc_k22.reduce_add()
    k23 -= acc_k23_neg.reduce_add()
    k33 += acc_k33.reduce_add()


@always_inline
def _fiber_section3d_runtime_apply_concrete02_group_simd[
    width: Int, commit: Bool, defer_history: Bool, track_energy: Bool
](
    mut sec_def: FiberSection3dDef,
    family_offset: Int,
    slot_start: Int,
    count: Int,
    mat_def: UniMaterialParams,
    committed_in_trial_bank: Bool,
    has_trial: Bool,
    deformation_c: SIMD[DType.float64, 4],
    eps0: Float64,
    kappa_y: Float64,
    kappa_z: Float64,
    mut axial_force: Float64,
    mut moment_y: Float64,
    mut moment_z: Float64,
    mut k11: Float64,
    mut k12: Float64,
    mut k13: Float64,
    mut k22: Float64,
    mut k23: Float64,
    mut k33: Float64,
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

    var eps0_vec = SIMD[DType.float64, width](eps0)
    var ky_vec = SIMD[DType.float64, width](kappa_y)
    var kz_vec = SIMD[DType.float64, width](kappa_z)

    var y_ptr = sec_def.concrete02_y_rel.unsafe_ptr()
    var z_ptr = sec_def.concrete02_z_rel.unsafe_ptr()
    var area_ptr = sec_def.concrete02_area.unsafe_ptr()
    var sig_c_ptr = unsafe_untrack(sec_def.runtime_c2_sig_c.unsafe_ptr())
    var tan_c_ptr = unsafe_untrack(sec_def.runtime_c2_tangent_c.unsafe_ptr())
    var ecmin_c_ptr = unsafe_untrack(sec_def.runtime_c2_ecmin_c.unsafe_ptr())
    var dept_c_ptr = unsafe_untrack(sec_def.runtime_c2_dept_c.unsafe_ptr())

    var sig_t_ptr = unsafe_untrack(sec_def.runtime_c2_sig_t.unsafe_ptr())
    var tan_t_ptr = unsafe_untrack(sec_def.runtime_c2_tangent_t.unsafe_ptr())
    if committed_in_trial_bank:
        swap(sig_c_ptr, sig_t_ptr)
        swap(tan_c_ptr, tan_t_ptr)

    var ecmin_t_ptr = ecmin_c_ptr
    var dept_t_ptr = dept_c_ptr
    comptime if not defer_history:
        ecmin_t_ptr = unsafe_untrack(sec_def.runtime_c2_ecmin_t.unsafe_ptr())
        dept_t_ptr = unsafe_untrack(sec_def.runtime_c2_dept_t.unsafe_ptr())
        if committed_in_trial_bank:
            swap(ecmin_c_ptr, ecmin_t_ptr)
            swap(dept_c_ptr, dept_t_ptr)

    var previous_stress_ptr = sig_t_ptr if has_trial else sig_c_ptr
    var previous_tangent_ptr = tan_t_ptr if has_trial else tan_c_ptr

    var acc_n = SIMD[DType.float64, width](0.0)
    var acc_my = SIMD[DType.float64, width](0.0)
    var acc_mz_neg = SIMD[DType.float64, width](0.0)
    var acc_k11 = SIMD[DType.float64, width](0.0)
    var acc_k12 = SIMD[DType.float64, width](0.0)
    var acc_k13_neg = SIMD[DType.float64, width](0.0)
    var acc_k22 = SIMD[DType.float64, width](0.0)
    var acc_k23_neg = SIMD[DType.float64, width](0.0)
    var acc_k33 = SIMD[DType.float64, width](0.0)

    var eps0_c = SIMD[DType.float64, width](deformation_c[0])
    var ky_c = SIMD[DType.float64, width](deformation_c[1])
    var kz_c = SIMD[DType.float64, width](deformation_c[2])
    var uninitialized = SIMD[DType.bool, width](fill=deformation_c[3] == 0.0)

    var i = 0
    while i < count:
        var fi = family_offset + i
        var slot = slot_start + i
        var y_vec = y_ptr.unsafe_load[width=width, alignment=1](fi)
        var z_vec = z_ptr.unsafe_load[width=width, alignment=1](fi)
        var strain = eps0_vec + z_vec * ky_vec - y_vec * kz_vec

        # The near-zero increment path preserves the previous trial stress
        # and tangent. Neither value participates in the history update.
        var previous_stress = SIMD[DType.float64, width](0.0)
        var previous_tangent = SIMD[DType.float64, width](0.0)
        comptime if not commit:
            previous_stress = previous_stress_ptr.unsafe_load[width=width, alignment=1](slot)
            previous_tangent = previous_tangent_ptr.unsafe_load[width=width, alignment=1](slot)
        var old_strain = eps0_c + z_vec * ky_c - y_vec * kz_c
        var old_stress = sig_c_ptr.unsafe_load[width=width, alignment=1](slot)
        var step = _concrete02_eval_simd_step[width](
            strain,
            uninitialized.select(SIMD[DType.float64, width](0.0), old_strain),
            old_stress,
            previous_stress,
            previous_tangent,
            ecmin_c_ptr.unsafe_load[width=width, alignment=1](slot),
            dept_c_ptr.unsafe_load[width=width, alignment=1](slot),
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
        comptime if commit:
            comptime if track_energy:
                var work = sec_def.runtime_c2_work.unsafe_ptr()
                var new_stress = sig_t_ptr.unsafe_load[width=width, alignment=1](slot)
                var stress_sum = (
                    old_stress + new_stress if committed_in_trial_bank else new_stress + old_stress
                )
                var previous = work.unsafe_load[width=width, alignment=1](slot)
                work.unsafe_store[width=width, alignment=1](
                    slot, previous + 0.5 * stress_sum * (strain - old_strain)
                )
            ecmin_c_ptr.unsafe_store[width=width, alignment=1](slot, step[2])
            dept_c_ptr.unsafe_store[width=width, alignment=1](slot, step[3])
        else:
            sig_t_ptr.unsafe_store[width=width, alignment=1](slot, step[0])
            tan_t_ptr.unsafe_store[width=width, alignment=1](slot, step[1])
            comptime if not defer_history:
                ecmin_t_ptr.unsafe_store[width=width, alignment=1](slot, step[2])
                dept_t_ptr.unsafe_store[width=width, alignment=1](slot, step[3])

            var area_vec = area_ptr.unsafe_load[width=width, alignment=1](fi)
            var fs = step[0] * area_vec
            var ks = step[1] * area_vec
            var ks_z = ks * z_vec
            var ks_y = ks * y_vec
            acc_n += fs
            acc_my += fs * z_vec
            acc_mz_neg += fs * y_vec
            acc_k11 += ks
            acc_k12 += ks_z
            acc_k13_neg += ks_y
            acc_k22 += ks_z * z_vec
            acc_k23_neg += ks_z * y_vec
            acc_k33 += ks_y * y_vec
        i += width

    comptime if not commit:
        axial_force += acc_n.reduce_add()
        moment_y += acc_my.reduce_add()
        moment_z -= acc_mz_neg.reduce_add()
        k11 += acc_k11.reduce_add()
        k12 += acc_k12.reduce_add()
        k13 -= acc_k13_neg.reduce_add()
        k22 += acc_k22.reduce_add()
        k23 -= acc_k23_neg.reduce_add()
        k33 += acc_k33.reduce_add()


@always_inline
def _fiber_section3d_runtime_apply_concrete01_group_simd[
    width: Int, defer_trial: Bool, commit_deferred: Bool, track_energy: Bool
](
    mut sec_def: FiberSection3dDef,
    family_offset: Int,
    slot_start: Int,
    count: Int,
    mat_def: UniMaterialParams,
    eps0: Float64,
    kappa_y: Float64,
    kappa_z: Float64,
    mut axial_force: Float64,
    mut moment_y: Float64,
    mut moment_z: Float64,
    mut k11: Float64,
    mut k12: Float64,
    mut k13: Float64,
    mut k22: Float64,
    mut k23: Float64,
    mut k33: Float64,
):
    if count <= 0:
        return

    var fpc_s = mat_def.p0
    var epsc0_s = mat_def.p1
    var fpcu_s = mat_def.p2
    var epscu_s = mat_def.p3
    var ec0_s = (2.0 * fpc_s) / epsc0_s
    var soft_tan_s = (fpc_s - fpcu_s) / (epsc0_s - epscu_s) if (epsc0_s != epscu_s) else 0.0

    var fpc = SIMD[DType.float64, width](fpc_s)
    var epsc0 = SIMD[DType.float64, width](epsc0_s)
    var fpcu = SIMD[DType.float64, width](fpcu_s)
    var epscu = SIMD[DType.float64, width](epscu_s)
    var ec0 = SIMD[DType.float64, width](ec0_s)
    var softening_tangent = SIMD[DType.float64, width](soft_tan_s)

    var eps0_vec = SIMD[DType.float64, width](eps0)
    var ky_vec = SIMD[DType.float64, width](kappa_y)
    var kz_vec = SIMD[DType.float64, width](kappa_z)

    var y_ptr = sec_def.concrete01_y_rel.unsafe_ptr()
    var z_ptr = sec_def.concrete01_z_rel.unsafe_ptr()
    var area_ptr = sec_def.concrete01_area.unsafe_ptr()
    var eps_c_ptr = sec_def.runtime_c1_eps_c.unsafe_ptr()
    var sig_c_ptr = sec_def.runtime_c1_sig_c.unsafe_ptr()
    var tan_c_ptr = sec_def.runtime_c1_tangent_c.unsafe_ptr()
    var min_c_ptr = sec_def.runtime_c1_min_strain_c.unsafe_ptr()
    var end_c_ptr = sec_def.runtime_c1_end_strain_c.unsafe_ptr()
    var us_c_ptr = sec_def.runtime_c1_unload_slope_c.unsafe_ptr()

    var eps_out_ptr = unsafe_untrack(eps_c_ptr)
    var sig_out_ptr = unsafe_untrack(sig_c_ptr)
    var tan_out_ptr = unsafe_untrack(tan_c_ptr)
    var min_out_ptr = unsafe_untrack(min_c_ptr)
    var end_out_ptr = unsafe_untrack(end_c_ptr)
    var us_out_ptr = unsafe_untrack(us_c_ptr)
    comptime if not (defer_trial or commit_deferred):
        eps_out_ptr = unsafe_untrack(sec_def.runtime_c1_eps_t.unsafe_ptr())
        sig_out_ptr = unsafe_untrack(sec_def.runtime_c1_sig_t.unsafe_ptr())
        tan_out_ptr = unsafe_untrack(sec_def.runtime_c1_tangent_t.unsafe_ptr())
        min_out_ptr = unsafe_untrack(sec_def.runtime_c1_min_strain_t.unsafe_ptr())
        end_out_ptr = unsafe_untrack(sec_def.runtime_c1_end_strain_t.unsafe_ptr())
        us_out_ptr = unsafe_untrack(sec_def.runtime_c1_unload_slope_t.unsafe_ptr())

    var acc_n = SIMD[DType.float64, width](0.0)
    var acc_my = SIMD[DType.float64, width](0.0)
    var acc_mz_neg = SIMD[DType.float64, width](0.0)
    var acc_k11 = SIMD[DType.float64, width](0.0)
    var acc_k12 = SIMD[DType.float64, width](0.0)
    var acc_k13_neg = SIMD[DType.float64, width](0.0)
    var acc_k22 = SIMD[DType.float64, width](0.0)
    var acc_k23_neg = SIMD[DType.float64, width](0.0)
    var acc_k33 = SIMD[DType.float64, width](0.0)

    var i = 0
    while i < count:
        var fi = family_offset + i
        var slot = slot_start + i
        var y_vec = y_ptr.unsafe_load[width=width, alignment=1](fi)
        var z_vec = z_ptr.unsafe_load[width=width, alignment=1](fi)
        var area_vec = area_ptr.unsafe_load[width=width, alignment=1](fi)
        var strain = eps0_vec + z_vec * ky_vec - y_vec * kz_vec

        var committed_strain = eps_c_ptr.unsafe_load[width=width, alignment=1](slot)
        var old_sig = sig_c_ptr.unsafe_load[width=width, alignment=1](slot)
        var step = _concrete01_eval_simd_step[width](
            strain,
            committed_strain,
            old_sig,
            tan_c_ptr.unsafe_load[width=width, alignment=1](slot),
            min_c_ptr.unsafe_load[width=width, alignment=1](slot),
            end_c_ptr.unsafe_load[width=width, alignment=1](slot),
            us_c_ptr.unsafe_load[width=width, alignment=1](slot),
            fpc,
            epsc0,
            fpcu,
            epscu,
            ec0,
            softening_tangent,
        )
        comptime if commit_deferred:
            comptime if track_energy:
                var work = sec_def.runtime_c1_work.unsafe_ptr()
                var previous = work.unsafe_load[width=width, alignment=1](slot)
                work.unsafe_store[width=width, alignment=1](
                    slot, previous + 0.5 * (step[0] + old_sig) * (strain - committed_strain)
                )
        comptime if not defer_trial or commit_deferred:
            var unchanged = abs(strain - committed_strain).lt(2.220446049250313e-16)
            eps_out_ptr.unsafe_store[width=width, alignment=1](
                slot, unchanged.select(committed_strain, strain)
            )
            sig_out_ptr.unsafe_store[width=width, alignment=1](slot, step[0])
            tan_out_ptr.unsafe_store[width=width, alignment=1](slot, step[1])
            min_out_ptr.unsafe_store[width=width, alignment=1](slot, step[2])
            end_out_ptr.unsafe_store[width=width, alignment=1](slot, step[3])
            us_out_ptr.unsafe_store[width=width, alignment=1](slot, step[4])

        comptime if not commit_deferred:
            var fs = step[0] * area_vec
            var ks = step[1] * area_vec
            var ks_z = ks * z_vec
            var ks_y = ks * y_vec
            acc_n += fs
            acc_my += fs * z_vec
            acc_mz_neg += fs * y_vec
            acc_k11 += ks
            acc_k12 += ks_z
            acc_k13_neg += ks_y
            acc_k22 += ks_z * z_vec
            acc_k23_neg += ks_z * y_vec
            acc_k33 += ks_y * y_vec
        i += width

    comptime if not commit_deferred:
        axial_force += acc_n.reduce_add()
        moment_y += acc_my.reduce_add()
        moment_z -= acc_mz_neg.reduce_add()
        k11 += acc_k11.reduce_add()
        k12 += acc_k12.reduce_add()
        k13 -= acc_k13_neg.reduce_add()
        k22 += acc_k22.reduce_add()
        k23 -= acc_k23_neg.reduce_add()
        k33 += acc_k33.reduce_add()


@always_inline
def _fiber_section3d_runtime_commit_and_eval_concrete01_group_simd[
    width: Int, track_energy: Bool
](
    mut sec_def: FiberSection3dDef,
    family_offset: Int,
    slot_start: Int,
    count: Int,
    mat_def: UniMaterialParams,
    comm_eps0: Float64,
    comm_kappa_y: Float64,
    comm_kappa_z: Float64,
    eps0: Float64,
    kappa_y: Float64,
    kappa_z: Float64,
    mut axial_force: Float64,
    mut moment_y: Float64,
    mut moment_z: Float64,
    mut k11: Float64,
    mut k12: Float64,
    mut k13: Float64,
    mut k22: Float64,
    mut k23: Float64,
    mut k33: Float64,
):
    """Fuse deferred Concrete01 commit and next trial evaluation into a single pass."""
    if count <= 0:
        return

    var fpc_s = mat_def.p0
    var epsc0_s = mat_def.p1
    var fpcu_s = mat_def.p2
    var epscu_s = mat_def.p3
    var ec0_s = (2.0 * fpc_s) / epsc0_s
    var soft_tan_s = (fpc_s - fpcu_s) / (epsc0_s - epscu_s) if (epsc0_s != epscu_s) else 0.0

    var fpc = SIMD[DType.float64, width](fpc_s)
    var epsc0 = SIMD[DType.float64, width](epsc0_s)
    var fpcu = SIMD[DType.float64, width](fpcu_s)
    var epscu = SIMD[DType.float64, width](epscu_s)
    var ec0 = SIMD[DType.float64, width](ec0_s)
    var softening_tangent = SIMD[DType.float64, width](soft_tan_s)

    var c_eps0_vec = SIMD[DType.float64, width](comm_eps0)
    var c_ky_vec = SIMD[DType.float64, width](comm_kappa_y)
    var c_kz_vec = SIMD[DType.float64, width](comm_kappa_z)
    var eps0_vec = SIMD[DType.float64, width](eps0)
    var ky_vec = SIMD[DType.float64, width](kappa_y)
    var kz_vec = SIMD[DType.float64, width](kappa_z)

    var y_ptr = sec_def.concrete01_y_rel.unsafe_ptr()
    var z_ptr = sec_def.concrete01_z_rel.unsafe_ptr()
    var area_ptr = sec_def.concrete01_area.unsafe_ptr()
    var eps_c_ptr = unsafe_untrack(sec_def.runtime_c1_eps_c.unsafe_ptr())
    var sig_c_ptr = unsafe_untrack(sec_def.runtime_c1_sig_c.unsafe_ptr())
    var tan_c_ptr = unsafe_untrack(sec_def.runtime_c1_tangent_c.unsafe_ptr())
    var min_c_ptr = unsafe_untrack(sec_def.runtime_c1_min_strain_c.unsafe_ptr())
    var end_c_ptr = unsafe_untrack(sec_def.runtime_c1_end_strain_c.unsafe_ptr())
    var us_c_ptr = unsafe_untrack(sec_def.runtime_c1_unload_slope_c.unsafe_ptr())

    var acc_n = SIMD[DType.float64, width](0.0)
    var acc_my = SIMD[DType.float64, width](0.0)
    var acc_mz_neg = SIMD[DType.float64, width](0.0)
    var acc_k11 = SIMD[DType.float64, width](0.0)
    var acc_k12 = SIMD[DType.float64, width](0.0)
    var acc_k13_neg = SIMD[DType.float64, width](0.0)
    var acc_k22 = SIMD[DType.float64, width](0.0)
    var acc_k23_neg = SIMD[DType.float64, width](0.0)
    var acc_k33 = SIMD[DType.float64, width](0.0)

    var i = 0
    while i < count:
        var fi = family_offset + i
        var slot = slot_start + i
        var y_vec = y_ptr.unsafe_load[width=width, alignment=1](fi)
        var z_vec = z_ptr.unsafe_load[width=width, alignment=1](fi)
        var area_vec = area_ptr.unsafe_load[width=width, alignment=1](fi)
        var comm_strain = c_eps0_vec + z_vec * c_ky_vec - y_vec * c_kz_vec
        var trial_strain = eps0_vec + z_vec * ky_vec - y_vec * kz_vec

        var committed_strain = eps_c_ptr.unsafe_load[width=width, alignment=1](slot)
        var old_sig = sig_c_ptr.unsafe_load[width=width, alignment=1](slot)
        var step1 = _concrete01_eval_simd_step[width](
            comm_strain,
            committed_strain,
            old_sig,
            tan_c_ptr.unsafe_load[width=width, alignment=1](slot),
            min_c_ptr.unsafe_load[width=width, alignment=1](slot),
            end_c_ptr.unsafe_load[width=width, alignment=1](slot),
            us_c_ptr.unsafe_load[width=width, alignment=1](slot),
            fpc,
            epsc0,
            fpcu,
            epscu,
            ec0,
            softening_tangent,
        )
        comptime if track_energy:
            var work = sec_def.runtime_c1_work.unsafe_ptr()
            var previous = work.unsafe_load[width=width, alignment=1](slot)
            work.unsafe_store[width=width, alignment=1](
                slot, previous + 0.5 * (step1[0] + old_sig) * (comm_strain - committed_strain)
            )
        var unchanged = abs(comm_strain - committed_strain).lt(2.220446049250313e-16)
        var new_eps = unchanged.select(committed_strain, comm_strain)
        eps_c_ptr.unsafe_store[width=width, alignment=1](slot, new_eps)
        sig_c_ptr.unsafe_store[width=width, alignment=1](slot, step1[0])
        tan_c_ptr.unsafe_store[width=width, alignment=1](slot, step1[1])
        min_c_ptr.unsafe_store[width=width, alignment=1](slot, step1[2])
        end_c_ptr.unsafe_store[width=width, alignment=1](slot, step1[3])
        us_c_ptr.unsafe_store[width=width, alignment=1](slot, step1[4])

        var step2 = _concrete01_eval_simd_step[width](
            trial_strain,
            new_eps,
            step1[0],
            step1[1],
            step1[2],
            step1[3],
            step1[4],
            fpc,
            epsc0,
            fpcu,
            epscu,
            ec0,
            softening_tangent,
        )
        var fs = step2[0] * area_vec
        var ks = step2[1] * area_vec
        var ks_z = ks * z_vec
        var ks_y = ks * y_vec
        acc_n += fs
        acc_my += fs * z_vec
        acc_mz_neg += fs * y_vec
        acc_k11 += ks
        acc_k12 += ks_z
        acc_k13_neg += ks_y
        acc_k22 += ks_z * z_vec
        acc_k23_neg += ks_z * y_vec
        acc_k33 += ks_y * y_vec
        i += width

    axial_force += acc_n.reduce_add()
    moment_y += acc_my.reduce_add()
    moment_z -= acc_mz_neg.reduce_add()
    k11 += acc_k11.reduce_add()
    k12 += acc_k12.reduce_add()
    k13 -= acc_k13_neg.reduce_add()
    k22 += acc_k22.reduce_add()
    k23 -= acc_k23_neg.reduce_add()
    k33 += acc_k33.reduce_add()


@always_inline
def _fiber_section3d_runtime_apply_steel01_group_simd[
    width: Int
](
    mut sec_def: FiberSection3dDef,
    family_offset: Int,
    slot_start: Int,
    count: Int,
    mat_def: UniMaterialParams,
    eps0: Float64,
    kappa_y: Float64,
    kappa_z: Float64,
    mut axial_force: Float64,
    mut moment_y: Float64,
    mut moment_z: Float64,
    mut k11: Float64,
    mut k12: Float64,
    mut k13: Float64,
    mut k22: Float64,
    mut k23: Float64,
    mut k33: Float64,
):
    if count <= 0:
        return

    var hardening = mat_def.mat_type == UniMaterialTypeTag.Hardening
    var fy_s = mat_def.p1 if hardening else mat_def.p0
    var e0_s = mat_def.p0 if hardening else mat_def.p1
    var b_s = 0.0 if hardening else mat_def.p2
    if b_s >= 1.0:
        abort("Steel01 b must be < 1")
    var h_s = (b_s * e0_s) / (1.0 - b_s)
    var inv_e0_plus_h_s = 1.0 / (e0_s + h_s)
    var e_ep_s = (e0_s * h_s) * inv_e0_plus_h_s

    var fy = SIMD[DType.float64, width](fy_s)
    var e0 = SIMD[DType.float64, width](e0_s)
    var h = SIMD[DType.float64, width](h_s)
    var inv_e0_plus_h = SIMD[DType.float64, width](inv_e0_plus_h_s)
    var e_ep = SIMD[DType.float64, width](e_ep_s)

    var eps0_vec = SIMD[DType.float64, width](eps0)
    var ky_vec = SIMD[DType.float64, width](kappa_y)
    var kz_vec = SIMD[DType.float64, width](kappa_z)

    var y_ptr = sec_def.steel01_y_rel.unsafe_ptr()
    var z_ptr = sec_def.steel01_z_rel.unsafe_ptr()
    var area_ptr = sec_def.steel01_area.unsafe_ptr()
    var eps_c_ptr = sec_def.runtime_s1_eps_c.unsafe_ptr()
    var sig_c_ptr = sec_def.runtime_s1_sig_c.unsafe_ptr()
    var tan_c_ptr = sec_def.runtime_s1_tangent_c.unsafe_ptr()
    var eps_p_c_ptr = sec_def.runtime_s1_eps_p_c.unsafe_ptr()
    var alpha_c_ptr = sec_def.runtime_s1_alpha_c.unsafe_ptr()

    var eps_t_ptr = sec_def.runtime_s1_eps_t.unsafe_ptr()
    var sig_t_ptr = sec_def.runtime_s1_sig_t.unsafe_ptr()
    var tan_t_ptr = sec_def.runtime_s1_tangent_t.unsafe_ptr()
    var eps_p_t_ptr = sec_def.runtime_s1_eps_p_t.unsafe_ptr()
    var alpha_t_ptr = sec_def.runtime_s1_alpha_t.unsafe_ptr()

    var acc_n = SIMD[DType.float64, width](0.0)
    var acc_my = SIMD[DType.float64, width](0.0)
    var acc_mz_neg = SIMD[DType.float64, width](0.0)
    var acc_k11 = SIMD[DType.float64, width](0.0)
    var acc_k12 = SIMD[DType.float64, width](0.0)
    var acc_k13_neg = SIMD[DType.float64, width](0.0)
    var acc_k22 = SIMD[DType.float64, width](0.0)
    var acc_k23_neg = SIMD[DType.float64, width](0.0)
    var acc_k33 = SIMD[DType.float64, width](0.0)

    var i = 0
    while i < count:
        var fi = family_offset + i
        var slot = slot_start + i
        var y_vec = y_ptr.unsafe_load[width=width, alignment=1](fi)
        var z_vec = z_ptr.unsafe_load[width=width, alignment=1](fi)
        var area_vec = area_ptr.unsafe_load[width=width, alignment=1](fi)
        var strain = eps0_vec + z_vec * ky_vec - y_vec * kz_vec

        var committed_plastic_strain = eps_p_c_ptr.unsafe_load[width=width, alignment=1](slot)
        var committed_alpha = alpha_c_ptr.unsafe_load[width=width, alignment=1](slot)
        var step: Tuple[
            SIMD[DType.float64, width],
            SIMD[DType.float64, width],
            SIMD[DType.float64, width],
            SIMD[DType.float64, width],
        ]
        if hardening:
            var trial = HardeningTrial[width](
                eps_t_ptr.unsafe_load[width=width, alignment=1](slot),
                sig_t_ptr.unsafe_load[width=width, alignment=1](slot),
                tan_t_ptr.unsafe_load[width=width, alignment=1](slot),
                eps_p_t_ptr.unsafe_load[width=width, alignment=1](slot),
                alpha_t_ptr.unsafe_load[width=width, alignment=1](slot),
            ).evaluate(
                strain,
                committed_plastic_strain,
                committed_alpha,
                e0_s,
                fy_s,
                mat_def.p2,
                mat_def.p3,
            )
            strain = trial.strain
            step = (
                trial.stress,
                trial.tangent,
                trial.plastic_strain,
                trial.accumulated_plastic_strain,
            )
        else:
            var committed_strain = eps_c_ptr.unsafe_load[width=width, alignment=1](slot)
            var unchanged = abs(strain - committed_strain).le(2.220446049250313e-16)
            var response = _steel01_eval_simd_step[width](
                strain, committed_plastic_strain, committed_alpha, fy, e0, h, inv_e0_plus_h, e_ep
            )
            strain = unchanged.select(committed_strain, strain)
            step = (
                unchanged.select(
                    sig_c_ptr.unsafe_load[width=width, alignment=1](slot), response[0]
                ),
                unchanged.select(
                    tan_c_ptr.unsafe_load[width=width, alignment=1](slot), response[1]
                ),
                unchanged.select(committed_plastic_strain, response[2]),
                unchanged.select(committed_alpha, response[3]),
            )
        eps_t_ptr.unsafe_store[width=width, alignment=1](slot, strain)
        sig_t_ptr.unsafe_store[width=width, alignment=1](slot, step[0])
        tan_t_ptr.unsafe_store[width=width, alignment=1](slot, step[1])
        eps_p_t_ptr.unsafe_store[width=width, alignment=1](slot, step[2])
        alpha_t_ptr.unsafe_store[width=width, alignment=1](slot, step[3])

        var fs = step[0] * area_vec
        var ks = step[1] * area_vec
        var ks_z = ks * z_vec
        var ks_y = ks * y_vec
        acc_n += fs
        acc_my += fs * z_vec
        acc_mz_neg += fs * y_vec
        acc_k11 += ks
        acc_k12 += ks_z
        acc_k13_neg += ks_y
        acc_k22 += ks_z * z_vec
        acc_k23_neg += ks_z * y_vec
        acc_k33 += ks_y * y_vec
        i += width

    axial_force += acc_n.reduce_add()
    moment_y += acc_my.reduce_add()
    moment_z -= acc_mz_neg.reduce_add()
    k11 += acc_k11.reduce_add()
    k12 += acc_k12.reduce_add()
    k13 -= acc_k13_neg.reduce_add()
    k22 += acc_k22.reduce_add()
    k23 -= acc_k23_neg.reduce_add()
    k33 += acc_k33.reduce_add()


@always_inline
def _fiber_section3d_commit_steel02_range_simd[
    width: Int
](mut sec_def: FiberSection3dDef, slot_start: Int, count: Int):
    if sec_def.runtime_defer_s2_c1:
        return
    if count <= 0:
        return
    if sec_def.track_fiber_energy:
        _accumulate_spatial_work[width](
            sec_def.runtime_s2_work,
            slot_start,
            count,
            sec_def.runtime_s2_eps_c,
            sec_def.runtime_s2_sig_c,
            sec_def.runtime_s2_eps_t,
            sec_def.runtime_s2_sig_t,
        )
    _fiber_copy_float64_range_simd[width](
        sec_def.runtime_s2_eps_c, slot_start, sec_def.runtime_s2_eps_t, slot_start, count
    )
    _fiber_copy_float64_range_simd[width](
        sec_def.runtime_s2_sig_c, slot_start, sec_def.runtime_s2_sig_t, slot_start, count
    )
    _fiber_copy_float64_range_simd[width](
        sec_def.runtime_s2_tangent_c,
        slot_start,
        sec_def.runtime_s2_tangent_t,
        slot_start,
        count,
    )
    _fiber_copy_float64_range_simd[width](
        sec_def.runtime_s2_epsmin_c,
        slot_start,
        sec_def.runtime_s2_epsmin_t,
        slot_start,
        count,
    )
    _fiber_copy_float64_range_simd[width](
        sec_def.runtime_s2_epsmax_c,
        slot_start,
        sec_def.runtime_s2_epsmax_t,
        slot_start,
        count,
    )
    _fiber_copy_float64_range_simd[width](
        sec_def.runtime_s2_epspl_c,
        slot_start,
        sec_def.runtime_s2_epspl_t,
        slot_start,
        count,
    )
    _fiber_copy_float64_range_simd[width](
        sec_def.runtime_s2_epss0_c,
        slot_start,
        sec_def.runtime_s2_epss0_t,
        slot_start,
        count,
    )
    _fiber_copy_float64_range_simd[width](
        sec_def.runtime_s2_sigs0_c,
        slot_start,
        sec_def.runtime_s2_sigs0_t,
        slot_start,
        count,
    )
    _fiber_copy_float64_range_simd[width](
        sec_def.runtime_s2_epsr_c, slot_start, sec_def.runtime_s2_epsr_t, slot_start, count
    )
    _fiber_copy_float64_range_simd[width](
        sec_def.runtime_s2_sigr_c, slot_start, sec_def.runtime_s2_sigr_t, slot_start, count
    )
    _fiber_copy_int32_range_simd[width](
        sec_def.runtime_s2_kon_c, slot_start, sec_def.runtime_s2_kon_t, slot_start, count
    )


@always_inline
def _fiber_section3d_revert_steel02_range_simd[
    width: Int
](mut sec_def: FiberSection3dDef, slot_start: Int, count: Int):
    if sec_def.runtime_defer_s2_c1:
        return
    if count <= 0:
        return
    _fiber_copy_float64_range_simd[width](
        sec_def.runtime_s2_eps_t, slot_start, sec_def.runtime_s2_eps_c, slot_start, count
    )
    _fiber_copy_float64_range_simd[width](
        sec_def.runtime_s2_sig_t, slot_start, sec_def.runtime_s2_sig_c, slot_start, count
    )
    _fiber_copy_float64_range_simd[width](
        sec_def.runtime_s2_tangent_t,
        slot_start,
        sec_def.runtime_s2_tangent_c,
        slot_start,
        count,
    )
    _fiber_copy_float64_range_simd[width](
        sec_def.runtime_s2_epsmin_t,
        slot_start,
        sec_def.runtime_s2_epsmin_c,
        slot_start,
        count,
    )
    _fiber_copy_float64_range_simd[width](
        sec_def.runtime_s2_epsmax_t,
        slot_start,
        sec_def.runtime_s2_epsmax_c,
        slot_start,
        count,
    )
    _fiber_copy_float64_range_simd[width](
        sec_def.runtime_s2_epspl_t,
        slot_start,
        sec_def.runtime_s2_epspl_c,
        slot_start,
        count,
    )
    _fiber_copy_float64_range_simd[width](
        sec_def.runtime_s2_epss0_t,
        slot_start,
        sec_def.runtime_s2_epss0_c,
        slot_start,
        count,
    )
    _fiber_copy_float64_range_simd[width](
        sec_def.runtime_s2_sigs0_t,
        slot_start,
        sec_def.runtime_s2_sigs0_c,
        slot_start,
        count,
    )
    _fiber_copy_float64_range_simd[width](
        sec_def.runtime_s2_epsr_t, slot_start, sec_def.runtime_s2_epsr_c, slot_start, count
    )
    _fiber_copy_float64_range_simd[width](
        sec_def.runtime_s2_sigr_t, slot_start, sec_def.runtime_s2_sigr_c, slot_start, count
    )
    _fiber_copy_int32_range_simd[width](
        sec_def.runtime_s2_kon_t, slot_start, sec_def.runtime_s2_kon_c, slot_start, count
    )


def _fiber_section3d_apply_concrete02[
    commit: Bool, defer_history: Bool, track_energy: Bool = False
](
    mut sec_def: FiberSection3dDef,
    inst: Int,
    eps0: Float64,
    kappa_y: Float64,
    kappa_z: Float64,
    mut axial_force: Float64,
    mut moment_y: Float64,
    mut moment_z: Float64,
    mut k11: Float64,
    mut k12: Float64,
    mut k13: Float64,
    mut k22: Float64,
    mut k23: Float64,
    mut k33: Float64,
):
    var committed_in_trial_bank = sec_def.runtime_c2_committed_in_trial_bank[inst]
    var has_trial = sec_def.runtime_c2_has_trial[inst]
    var deformation_c = sec_def.runtime_c2_deformation_c[inst]
    comptime if not commit:
        sec_def.runtime_c2_deformation_t[inst] = SIMD[DType.float64, 4](eps0, kappa_y, kappa_z, 1.0)
        sec_def.runtime_c2_has_trial[inst] = True
    var slot_start = inst * sec_def.concrete02_instance_stride
    if sec_def.concrete02_single_definition:
        var mat_def = sec_def.concrete02_single_mat_def.params()
        _fiber_section3d_runtime_apply_concrete02_group_simd[
            FLOAT64_REDUCTION_WIDTH, commit, defer_history, track_energy
        ](
            sec_def,
            0,
            slot_start,
            sec_def.concrete02_padded_count,
            mat_def,
            committed_in_trial_bank,
            has_trial,
            deformation_c,
            eps0,
            kappa_y,
            kappa_z,
            axial_force,
            moment_y,
            moment_z,
            k11,
            k12,
            k13,
            k22,
            k23,
            k33,
        )
    else:
        for g in range(len(sec_def.concrete02_group_offsets)):
            var g_off = sec_def.concrete02_group_offsets[g]
            var mat_def = sec_def.concrete02_group_mat_defs[g].params()
            _fiber_section3d_runtime_apply_concrete02_group_simd[
                FLOAT64_REDUCTION_WIDTH, commit, defer_history, track_energy
            ](
                sec_def,
                g_off,
                slot_start + g_off,
                sec_def.concrete02_group_padded_counts[g],
                mat_def,
                committed_in_trial_bank,
                has_trial,
                deformation_c,
                eps0,
                kappa_y,
                kappa_z,
                axial_force,
                moment_y,
                moment_z,
                k11,
                k12,
                k13,
                k22,
                k23,
                k33,
            )


@always_inline
def _fiber_section3d_finish_concrete02_trial[
    commit: Bool
](mut sec_def: FiberSection3dDef, first: Int, end: Int):
    var committed = sec_def.runtime_c2_committed_in_trial_bank.unsafe_ptr()
    var has_trial = sec_def.runtime_c2_has_trial.unsafe_ptr()
    for inst in range(first, end):
        comptime if commit:
            if has_trial[unsafe_offset=inst]:
                if sec_def.runtime_c2_defer_history:
                    var deformation = sec_def.runtime_c2_deformation_t[inst]
                    var unused = FiberSection3dResponse()
                    if sec_def.track_fiber_energy:
                        _fiber_section3d_apply_concrete02[True, True, True](
                            sec_def,
                            inst,
                            deformation[0],
                            deformation[1],
                            deformation[2],
                            unused.axial_force,
                            unused.moment_y,
                            unused.moment_z,
                            unused.k11,
                            unused.k12,
                            unused.k13,
                            unused.k22,
                            unused.k23,
                            unused.k33,
                        )
                    else:
                        _fiber_section3d_apply_concrete02[True, True](
                            sec_def,
                            inst,
                            deformation[0],
                            deformation[1],
                            deformation[2],
                            unused.axial_force,
                            unused.moment_y,
                            unused.moment_z,
                            unused.k11,
                            unused.k12,
                            unused.k13,
                            unused.k22,
                            unused.k23,
                            unused.k33,
                        )
                var old = sec_def.runtime_c2_deformation_c[inst]
                var new = sec_def.runtime_c2_deformation_t[inst]
                var bank = committed[unsafe_offset=inst]
                if sec_def.track_fiber_energy and not sec_def.runtime_c2_defer_history:
                    # Both geometry and state banks are padded to a full vector.
                    comptime width = FLOAT64_REDUCTION_WIDTH
                    var stride = sec_def.concrete02_instance_stride
                    var geometry_y = sec_def.concrete02_y_rel.unsafe_ptr()
                    var geometry_z = sec_def.concrete02_z_rel.unsafe_ptr()
                    var stress_t = sec_def.runtime_c2_sig_t.unsafe_ptr()
                    var stress_c = sec_def.runtime_c2_sig_c.unsafe_ptr()
                    var work = sec_def.runtime_c2_work.unsafe_ptr()
                    for local in range(0, stride, width):
                        var slot = inst * stride + local
                        var dy = geometry_y.unsafe_load[width=width, alignment=1](local)
                        var dz = geometry_z.unsafe_load[width=width, alignment=1](local)
                        var old_eps = old[0] + dz * old[1] - dy * old[2]
                        var new_eps = new[0] + dz * new[1] - dy * new[2]
                        var sig_t = stress_t.unsafe_load[width=width, alignment=1](slot)
                        var sig_c = stress_c.unsafe_load[width=width, alignment=1](slot)
                        var previous = work.unsafe_load[width=width, alignment=1](slot)
                        work.unsafe_store[width=width, alignment=1](
                            slot, previous + 0.5 * (sig_t + sig_c) * (new_eps - old_eps)
                        )
                committed[unsafe_offset=inst] = not bank
                sec_def.runtime_c2_deformation_c[inst] = new
        has_trial[unsafe_offset=inst] = False


@always_inline
def _fiber_section3d_commit_concrete01_range_simd[
    width: Int
](mut sec_def: FiberSection3dDef, slot_start: Int, count: Int):
    if sec_def.runtime_defer_s2_c1:
        return
    if count <= 0:
        return
    if sec_def.track_fiber_energy:
        _accumulate_spatial_work[width](
            sec_def.runtime_c1_work,
            slot_start,
            count,
            sec_def.runtime_c1_eps_c,
            sec_def.runtime_c1_sig_c,
            sec_def.runtime_c1_eps_t,
            sec_def.runtime_c1_sig_t,
        )
    _fiber_copy_float64_range_simd[width](
        sec_def.runtime_c1_eps_c, slot_start, sec_def.runtime_c1_eps_t, slot_start, count
    )
    _fiber_copy_float64_range_simd[width](
        sec_def.runtime_c1_sig_c, slot_start, sec_def.runtime_c1_sig_t, slot_start, count
    )
    _fiber_copy_float64_range_simd[width](
        sec_def.runtime_c1_tangent_c,
        slot_start,
        sec_def.runtime_c1_tangent_t,
        slot_start,
        count,
    )
    _fiber_copy_float64_range_simd[width](
        sec_def.runtime_c1_min_strain_c,
        slot_start,
        sec_def.runtime_c1_min_strain_t,
        slot_start,
        count,
    )
    _fiber_copy_float64_range_simd[width](
        sec_def.runtime_c1_end_strain_c,
        slot_start,
        sec_def.runtime_c1_end_strain_t,
        slot_start,
        count,
    )
    _fiber_copy_float64_range_simd[width](
        sec_def.runtime_c1_unload_slope_c,
        slot_start,
        sec_def.runtime_c1_unload_slope_t,
        slot_start,
        count,
    )


@always_inline
def _fiber_section3d_revert_concrete01_range_simd[
    width: Int
](mut sec_def: FiberSection3dDef, slot_start: Int, count: Int):
    if sec_def.runtime_defer_s2_c1:
        return
    if count <= 0:
        return
    _fiber_copy_float64_range_simd[width](
        sec_def.runtime_c1_eps_t, slot_start, sec_def.runtime_c1_eps_c, slot_start, count
    )
    _fiber_copy_float64_range_simd[width](
        sec_def.runtime_c1_sig_t, slot_start, sec_def.runtime_c1_sig_c, slot_start, count
    )
    _fiber_copy_float64_range_simd[width](
        sec_def.runtime_c1_tangent_t,
        slot_start,
        sec_def.runtime_c1_tangent_c,
        slot_start,
        count,
    )
    _fiber_copy_float64_range_simd[width](
        sec_def.runtime_c1_min_strain_t,
        slot_start,
        sec_def.runtime_c1_min_strain_c,
        slot_start,
        count,
    )
    _fiber_copy_float64_range_simd[width](
        sec_def.runtime_c1_end_strain_t,
        slot_start,
        sec_def.runtime_c1_end_strain_c,
        slot_start,
        count,
    )
    _fiber_copy_float64_range_simd[width](
        sec_def.runtime_c1_unload_slope_t,
        slot_start,
        sec_def.runtime_c1_unload_slope_c,
        slot_start,
        count,
    )


@always_inline
def _fiber_section3d_commit_steel01_range_simd[
    width: Int
](mut sec_def: FiberSection3dDef, slot_start: Int, count: Int):
    if count <= 0:
        return
    if sec_def.track_fiber_energy:
        _accumulate_spatial_work[width](
            sec_def.runtime_s1_work,
            slot_start,
            count,
            sec_def.runtime_s1_eps_c,
            sec_def.runtime_s1_sig_c,
            sec_def.runtime_s1_eps_t,
            sec_def.runtime_s1_sig_t,
        )
    _fiber_copy_float64_range_simd[width](
        sec_def.runtime_s1_eps_c, slot_start, sec_def.runtime_s1_eps_t, slot_start, count
    )
    _fiber_copy_float64_range_simd[width](
        sec_def.runtime_s1_sig_c, slot_start, sec_def.runtime_s1_sig_t, slot_start, count
    )
    _fiber_copy_float64_range_simd[width](
        sec_def.runtime_s1_tangent_c,
        slot_start,
        sec_def.runtime_s1_tangent_t,
        slot_start,
        count,
    )
    _fiber_copy_float64_range_simd[width](
        sec_def.runtime_s1_eps_p_c,
        slot_start,
        sec_def.runtime_s1_eps_p_t,
        slot_start,
        count,
    )
    _fiber_copy_float64_range_simd[width](
        sec_def.runtime_s1_alpha_c,
        slot_start,
        sec_def.runtime_s1_alpha_t,
        slot_start,
        count,
    )


@always_inline
def _fiber_section3d_revert_steel01_range_simd[
    width: Int
](mut sec_def: FiberSection3dDef, slot_start: Int, count: Int):
    if count <= 0:
        return
    _fiber_copy_float64_range_simd[width](
        sec_def.runtime_s1_eps_t, slot_start, sec_def.runtime_s1_eps_c, slot_start, count
    )
    _fiber_copy_float64_range_simd[width](
        sec_def.runtime_s1_sig_t, slot_start, sec_def.runtime_s1_sig_c, slot_start, count
    )
    _fiber_copy_float64_range_simd[width](
        sec_def.runtime_s1_tangent_t,
        slot_start,
        sec_def.runtime_s1_tangent_c,
        slot_start,
        count,
    )
    _fiber_copy_float64_range_simd[width](
        sec_def.runtime_s1_eps_p_t,
        slot_start,
        sec_def.runtime_s1_eps_p_c,
        slot_start,
        count,
    )
    _fiber_copy_float64_range_simd[width](
        sec_def.runtime_s1_alpha_t,
        slot_start,
        sec_def.runtime_s1_alpha_c,
        slot_start,
        count,
    )


def _fiber_section3d_revert_steel01_instances(
    mut sec_def: FiberSection3dDef, first: Int, count: Int
):
    var stride = sec_def.steel01_instance_stride
    if not sec_def.steel01_has_hardening:
        _fiber_section3d_revert_steel01_range_simd[FLOAT64_SIMD_WIDTH](
            sec_def, first * stride, count * stride
        )
        return
    # HardeningMaterial::revertToLastCommit leaves its trial state untouched.
    for g in range(len(sec_def.steel01_group_mat_defs)):
        if sec_def.steel01_group_mat_defs[g].mat_type == UniMaterialTypeTag.Steel01:
            var offset = sec_def.steel01_group_offsets[g]
            var size = sec_def.steel01_group_padded_counts[g]
            for inst in range(first, first + count):
                _fiber_section3d_revert_steel01_range_simd[FLOAT64_SIMD_WIDTH](
                    sec_def, inst * stride + offset, size
                )


def _append_rect_patch_cells(
    patch: PythonObject,
    uniaxial_def_by_id: List[Int],
    mut fibers: List[FiberCell],
    mut area_sum: Float64,
    mut qy_sum: Float64,
    mut qz_sum: Float64,
) raises:
    var mat_id = Int(patch["material"])
    var def_index = _resolve_uniaxial_def_index(mat_id, uniaxial_def_by_id)
    var ny = Int(patch["num_subdiv_y"])
    var nz = Int(patch["num_subdiv_z"])
    if ny <= 0 or nz <= 0:
        abort("FiberSection3d patch rect requires num_subdiv_y and num_subdiv_z > 0")

    var y_i = Float64(patch["y_i"])
    var z_i = Float64(patch["z_i"])
    var y_j = Float64(patch["y_j"])
    var z_j = Float64(patch["z_j"])

    var dy = (y_j - y_i) / Float64(ny)
    var dz = (z_j - z_i) / Float64(nz)
    if dy == 0.0 or dz == 0.0:
        abort("FiberSection3d patch rect must have non-zero side lengths")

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
            qy_sum += area * z
            qz_sum += area * y


def _append_mapped_quadr_patch_cells(
    def_index: Int,
    ny: Int,
    nz: Int,
    y: Array[Float64, 4],
    z: Array[Float64, 4],
    mut fibers: List[FiberCell],
    mut area_sum: Float64,
    mut qy_sum: Float64,
    mut qz_sum: Float64,
):
    if ny <= 0 or nz <= 0:
        abort("FiberSection3d patch quadr requires num_subdiv_y and num_subdiv_z > 0")
    var delta_xi = 2.0 / Float64(ny)
    var delta_eta = 2.0 / Float64(nz)
    for iz in range(nz):
        var eta0 = -1.0 + delta_eta * Float64(iz)
        var eta1 = -1.0 + delta_eta * Float64(iz + 1)
        for iy in range(ny):
            var xi0 = -1.0 + delta_xi * Float64(iy)
            var xi1 = -1.0 + delta_xi * Float64(iy + 1)
            var (signed_area, yc, zc) = quad_patch_cell_geometry(y, z, xi0, xi1, eta0, eta1)
            var area = abs(signed_area)
            if area == 0.0:
                abort("FiberSection3d patch quadr generated zero-area cell")
            fibers.append(FiberCell(yc, zc, area, def_index))
            area_sum += area
            qy_sum += area * zc
            qz_sum += area * yc


def _append_quadr_patch_cells(
    patch: PythonObject,
    uniaxial_def_by_id: List[Int],
    mut fibers: List[FiberCell],
    mut area_sum: Float64,
    mut qy_sum: Float64,
    mut qz_sum: Float64,
) raises:
    var mat_id = Int(patch["material"])
    var def_index = _resolve_uniaxial_def_index(mat_id, uniaxial_def_by_id)
    var ny = Int(patch["num_subdiv_y"])
    var nz = Int(patch["num_subdiv_z"])
    var y: Array[Float64, 4] = [
        Float64(patch["y_i"]),
        Float64(patch["y_j"]),
        Float64(patch["y_k"]),
        Float64(patch["y_l"]),
    ]
    var z: Array[Float64, 4] = [
        Float64(patch["z_i"]),
        Float64(patch["z_j"]),
        Float64(patch["z_k"]),
        Float64(patch["z_l"]),
    ]
    _append_mapped_quadr_patch_cells(def_index, ny, nz, y, z, fibers, area_sum, qy_sum, qz_sum)


def _append_straight_layer_cells(
    layer: PythonObject,
    uniaxial_def_by_id: List[Int],
    mut fibers: List[FiberCell],
    mut area_sum: Float64,
    mut qy_sum: Float64,
    mut qz_sum: Float64,
) raises:
    var mat_id = Int(layer["material"])
    var def_index = _resolve_uniaxial_def_index(mat_id, uniaxial_def_by_id)
    var num_bars = Int(layer["num_bars"])
    if num_bars <= 0:
        abort("FiberSection3d layer straight requires num_bars > 0")
    var bar_area = Float64(layer["bar_area"])
    if bar_area <= 0.0:
        abort("FiberSection3d layer straight requires bar_area > 0")

    var y_start = Float64(layer["y_start"])
    var z_start = Float64(layer["z_start"])
    var y_end = Float64(layer["y_end"])
    var z_end = Float64(layer["z_end"])

    if num_bars == 1:
        var y = 0.5 * (y_start + y_end)
        var z = 0.5 * (z_start + z_end)
        fibers.append(FiberCell(y, z, bar_area, def_index))
        area_sum += bar_area
        qy_sum += bar_area * z
        qz_sum += bar_area * y
        return

    for i in range(num_bars):
        var t = Float64(i) / Float64(num_bars - 1)
        var y = y_start + (y_end - y_start) * t
        var z = z_start + (z_end - z_start) * t
        fibers.append(FiberCell(y, z, bar_area, def_index))
        area_sum += bar_area
        qy_sum += bar_area * z
        qz_sum += bar_area * y


def _append_circ_patch_cells(
    patch: PythonObject,
    uniaxial_def_by_id: List[Int],
    mut fibers: List[FiberCell],
    mut area_sum: Float64,
    mut qy_sum: Float64,
    mut qz_sum: Float64,
) raises:
    var mat_id = Int(py=patch["material"])
    var n_circ = Int(py=patch["num_subdiv_circ"])
    var n_rad = Int(py=patch["num_subdiv_rad"])
    if n_circ <= 0 or n_rad <= 0:
        abort("FiberSection3d patch circ requires num_subdiv_circ and num_subdiv_rad > 0")
    var y_center = Float64(py=patch["y_center"])
    var z_center = Float64(py=patch["z_center"])
    var int_rad = Float64(py=patch["int_rad"])
    var ext_rad = Float64(py=patch["ext_rad"])
    var start_ang = Float64(py=patch.get("start_ang", 0.0))
    var end_ang = Float64(py=patch.get("end_ang", 360.0))
    if int_rad < 0.0 or ext_rad <= int_rad:
        abort("FiberSection3d patch circ requires 0 <= int_rad < ext_rad")
    var def_index = _resolve_uniaxial_def_index(mat_id, uniaxial_def_by_id)
    var pi = acos(-1.0)
    var init_rad = pi * start_ang / 180.0
    var final_rad = pi * end_ang / 180.0
    var delta_rad = (ext_rad - int_rad) / Float64(n_rad)
    var delta_theta = (final_rad - init_rad) / Float64(n_circ)
    if delta_theta == 0.0:
        abort("FiberSection3d patch circ requires non-zero angular span")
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
                abort("FiberSection3d patch circ generated non-positive area cell")
            fibers.append(FiberCell(y, z, cell_area, def_index))
            area_sum += cell_area
            qy_sum += cell_area * z
            qz_sum += cell_area * y


def _append_circ_layer_cells(
    layer: PythonObject,
    uniaxial_def_by_id: List[Int],
    mut fibers: List[FiberCell],
    mut area_sum: Float64,
    mut qy_sum: Float64,
    mut qz_sum: Float64,
) raises:
    var mat_id = Int(py=layer["material"])
    var num_bars = Int(py=layer["num_bars"])
    if num_bars <= 0:
        abort("FiberSection3d layer circ requires num_bars > 0")
    var bar_area = Float64(py=layer["bar_area"])
    if bar_area <= 0.0:
        abort("FiberSection3d layer circ requires bar_area > 0")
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
        qy_sum += bar_area * z
        qz_sum += bar_area * y


def append_fiber_section3d_from_json(
    sec: PythonObject,
    uniaxial_def_by_id: List[Int],
    uniaxial_defs: List[UniMaterialDef],
    mut defs: List[FiberSection3dDef],
    mut fibers: List[FiberCell],
) raises:
    if String(sec["type"]) != "FiberSection3d":
        abort("append_fiber_section3d_from_json requires FiberSection3d")

    var params = sec["params"]
    var patches = params.get("patches", [])
    var layers = params.get("layers", [])
    if py_len(patches) == 0 and py_len(layers) == 0:
        abort("FiberSection3d requires at least one patch or layer")

    var fiber_offset = len(fibers)
    var area_sum = 0.0
    var qy_sum = 0.0
    var qz_sum = 0.0

    for i in range(py_len(patches)):
        var patch = patches[i]
        var patch_type = String(patch["type"])
        if patch_type == "quad":
            patch_type = "quadr"
        if patch_type == "rect":
            _append_rect_patch_cells(patch, uniaxial_def_by_id, fibers, area_sum, qy_sum, qz_sum)
        elif patch_type == "quadr":
            _append_quadr_patch_cells(patch, uniaxial_def_by_id, fibers, area_sum, qy_sum, qz_sum)
        elif patch_type == "circ":
            _append_circ_patch_cells(patch, uniaxial_def_by_id, fibers, area_sum, qy_sum, qz_sum)
        else:
            abort("unsupported FiberSection3d patch type: " + patch_type)

    for i in range(py_len(layers)):
        var layer = layers[i]
        var layer_type = String(layer["type"])
        if layer_type == "straight":
            _append_straight_layer_cells(
                layer, uniaxial_def_by_id, fibers, area_sum, qy_sum, qz_sum
            )
        elif layer_type == "circ":
            _append_circ_layer_cells(layer, uniaxial_def_by_id, fibers, area_sum, qy_sum, qz_sum)
        else:
            abort("unsupported FiberSection3d layer type: " + layer_type)

    var fiber_count = len(fibers) - fiber_offset
    if fiber_count <= 0:
        abort("FiberSection3d produced no fibers")
    if area_sum <= 0.0:
        abort("FiberSection3d total area must be > 0")
    var y_bar = qz_sum / area_sum
    var z_bar = qy_sum / area_sum

    defs.append(
        _build_fiber_section3d_def(fiber_offset, fiber_count, y_bar, z_bar, fibers, uniaxial_defs)
    )


def _append_rect_patch_cells_input(
    patch: FiberPatchInput,
    uniaxial_def_by_id: List[Int],
    mut fibers: List[FiberCell],
    mut area_sum: Float64,
    mut qy_sum: Float64,
    mut qz_sum: Float64,
):
    var mat_id = patch.material
    var def_index = _resolve_uniaxial_def_index(mat_id, uniaxial_def_by_id)
    var ny = patch.num_subdiv_y
    var nz = patch.num_subdiv_z
    if ny <= 0 or nz <= 0:
        abort("FiberSection3d patch rect requires num_subdiv_y and num_subdiv_z > 0")

    var y_i = patch.y_i
    var z_i = patch.z_i
    var y_j = patch.y_j
    var z_j = patch.z_j

    var dy = (y_j - y_i) / Float64(ny)
    var dz = (z_j - z_i) / Float64(nz)
    if dy == 0.0 or dz == 0.0:
        abort("FiberSection3d patch rect must have non-zero side lengths")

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
            qy_sum += area * z
            qz_sum += area * y


def _append_quadr_patch_cells_input(
    patch: FiberPatchInput,
    uniaxial_def_by_id: List[Int],
    mut fibers: List[FiberCell],
    mut area_sum: Float64,
    mut qy_sum: Float64,
    mut qz_sum: Float64,
):
    var mat_id = patch.material
    var def_index = _resolve_uniaxial_def_index(mat_id, uniaxial_def_by_id)
    var ny = patch.num_subdiv_y
    var nz = patch.num_subdiv_z
    var y: Array[Float64, 4] = [patch.y_i, patch.y_j, patch.y_k, patch.y_l]
    var z: Array[Float64, 4] = [patch.z_i, patch.z_j, patch.z_k, patch.z_l]
    _append_mapped_quadr_patch_cells(def_index, ny, nz, y, z, fibers, area_sum, qy_sum, qz_sum)


def _append_straight_layer_cells_input(
    layer: FiberLayerInput,
    uniaxial_def_by_id: List[Int],
    mut fibers: List[FiberCell],
    mut area_sum: Float64,
    mut qy_sum: Float64,
    mut qz_sum: Float64,
):
    var mat_id = layer.material
    var def_index = _resolve_uniaxial_def_index(mat_id, uniaxial_def_by_id)
    var num_bars = layer.num_bars
    if num_bars <= 0:
        abort("FiberSection3d layer straight requires num_bars > 0")
    var bar_area = layer.bar_area
    if bar_area <= 0.0:
        abort("FiberSection3d layer straight requires bar_area > 0")

    var y_start = layer.y_start
    var z_start = layer.z_start
    var y_end = layer.y_end
    var z_end = layer.z_end

    if num_bars == 1:
        var y = 0.5 * (y_start + y_end)
        var z = 0.5 * (z_start + z_end)
        fibers.append(FiberCell(y, z, bar_area, def_index))
        area_sum += bar_area
        qy_sum += bar_area * z
        qz_sum += bar_area * y
        return

    for i in range(num_bars):
        var t = Float64(i) / Float64(num_bars - 1)
        var y = y_start + (y_end - y_start) * t
        var z = z_start + (z_end - z_start) * t
        fibers.append(FiberCell(y, z, bar_area, def_index))
        area_sum += bar_area
        qy_sum += bar_area * z
        qz_sum += bar_area * y


def _append_direct_fibers_input(
    section_fibers: List[FiberInput],
    fiber_offset: Int,
    fiber_count: Int,
    uniaxial_def_by_id: List[Int],
    mut fibers: List[FiberCell],
    mut area_sum: Float64,
    mut qy_sum: Float64,
    mut qz_sum: Float64,
):
    for i in range(fiber_count):
        var fiber = section_fibers[fiber_offset + i]
        if fiber.area <= 0.0:
            abort("FiberSection3d fiber area must be > 0")
        var def_index = _resolve_uniaxial_def_index(fiber.material, uniaxial_def_by_id)
        fibers.append(FiberCell(fiber.y, fiber.z, fiber.area, def_index))
        area_sum += fiber.area
        qy_sum += fiber.area * fiber.z
        qz_sum += fiber.area * fiber.y


def _append_circ_patch_cells_input(
    patch: FiberPatchInput,
    uniaxial_def_by_id: List[Int],
    mut fibers: List[FiberCell],
    mut area_sum: Float64,
    mut qy_sum: Float64,
    mut qz_sum: Float64,
):
    var n_circ = patch.num_subdiv_circ
    var n_rad = patch.num_subdiv_rad
    if n_circ <= 0 or n_rad <= 0:
        abort("FiberSection3d patch circ requires num_subdiv_circ and num_subdiv_rad > 0")
    if patch.int_rad < 0.0 or patch.ext_rad <= patch.int_rad:
        abort("FiberSection3d patch circ requires 0 <= int_rad < ext_rad")
    var def_index = _resolve_uniaxial_def_index(patch.material, uniaxial_def_by_id)
    var pi = acos(-1.0)
    var init_rad = pi * patch.start_ang / 180.0
    var final_rad = pi * patch.end_ang / 180.0
    var delta_rad = (patch.ext_rad - patch.int_rad) / Float64(n_rad)
    var delta_theta = (final_rad - init_rad) / Float64(n_circ)
    if delta_theta == 0.0:
        abort("FiberSection3d patch circ requires non-zero angular span")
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
                abort("FiberSection3d patch circ generated non-positive area cell")
            fibers.append(FiberCell(y, z, cell_area, def_index))
            area_sum += cell_area
            qy_sum += cell_area * z
            qz_sum += cell_area * y


def _append_circ_layer_cells_input(
    layer: FiberLayerInput,
    uniaxial_def_by_id: List[Int],
    mut fibers: List[FiberCell],
    mut area_sum: Float64,
    mut qy_sum: Float64,
    mut qz_sum: Float64,
):
    if layer.num_bars <= 0:
        abort("FiberSection3d layer circ requires num_bars > 0")
    if layer.bar_area <= 0.0:
        abort("FiberSection3d layer circ requires bar_area > 0")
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
        qy_sum += layer.bar_area * z
        qz_sum += layer.bar_area * y


def _append_fiber_patch_and_layer_cells(
    sec: SectionInput,
    fiber_patches: List[FiberPatchInput],
    fiber_layers: List[FiberLayerInput],
    uniaxial_def_by_id: List[Int],
    mut fibers: List[FiberCell],
    mut area_sum: Float64,
    mut qy_sum: Float64,
    mut qz_sum: Float64,
):
    for i in range(sec.fiber_patch_count):
        var patch = fiber_patches[sec.fiber_patch_offset + i]
        if patch.type == "rect":
            _append_rect_patch_cells_input(
                patch, uniaxial_def_by_id, fibers, area_sum, qy_sum, qz_sum
            )
        elif patch.type == "quadr":
            _append_quadr_patch_cells_input(
                patch, uniaxial_def_by_id, fibers, area_sum, qy_sum, qz_sum
            )
        elif patch.type == "circ":
            _append_circ_patch_cells_input(
                patch, uniaxial_def_by_id, fibers, area_sum, qy_sum, qz_sum
            )
        else:
            abort("unsupported FiberSection3d patch type: " + patch.type)

    for i in range(sec.fiber_layer_count):
        var layer = fiber_layers[sec.fiber_layer_offset + i]
        if layer.type == "straight":
            _append_straight_layer_cells_input(
                layer, uniaxial_def_by_id, fibers, area_sum, qy_sum, qz_sum
            )
        elif layer.type == "circ":
            _append_circ_layer_cells_input(
                layer, uniaxial_def_by_id, fibers, area_sum, qy_sum, qz_sum
            )
        else:
            abort("unsupported FiberSection3d layer type: " + layer.type)


def _append_fiber_geometry(
    sec: SectionInput,
    fiber_patches: List[FiberPatchInput],
    fiber_layers: List[FiberLayerInput],
    section_fibers: List[FiberInput],
    uniaxial_def_by_id: List[Int],
    mut fibers: List[FiberCell],
    mut area_sum: Float64,
    mut qy_sum: Float64,
    mut qz_sum: Float64,
):
    # TclModelBuilderSectionCommand copies explicit fibers before expanding
    # patches and layers. Indexed recorder data and metadata share this order.
    _append_direct_fibers_input(
        section_fibers,
        sec.fiber_offset,
        sec.fiber_count,
        uniaxial_def_by_id,
        fibers,
        area_sum,
        qy_sum,
        qz_sum,
    )
    _append_fiber_patch_and_layer_cells(
        sec,
        fiber_patches,
        fiber_layers,
        uniaxial_def_by_id,
        fibers,
        area_sum,
        qy_sum,
        qz_sum,
    )


def collect_nd_fiber_geometry(
    sec: SectionInput,
    fiber_patches: List[FiberPatchInput],
    fiber_layers: List[FiberLayerInput],
    section_fibers: List[FiberInput],
    material_count: Int,
) -> Tuple[List[FiberCell], Float64, Float64]:
    var fibers: List[FiberCell] = []
    var uniaxial_def_by_id: List[Int] = []
    for i in range(material_count):
        uniaxial_def_by_id.append(i)
    var area_sum = 0.0
    var qy_sum = 0.0
    var qz_sum = 0.0
    _append_fiber_geometry(
        sec,
        fiber_patches,
        fiber_layers,
        section_fibers,
        uniaxial_def_by_id,
        fibers,
        area_sum,
        qy_sum,
        qz_sum,
    )
    if len(fibers) == 0 or area_sum <= 0.0:
        abort("NDFiber requires positive total fiber area")
    return (fibers^, qz_sum / area_sum, qy_sum / area_sum)


def append_fiber_section3d_from_input(
    sec: SectionInput,
    fiber_patches: List[FiberPatchInput],
    fiber_layers: List[FiberLayerInput],
    section_fibers: List[FiberInput],
    uniaxial_def_by_id: List[Int],
    uniaxial_defs: List[UniMaterialDef],
    mut defs: List[FiberSection3dDef],
    mut fibers: List[FiberCell],
):
    if sec.type != "FiberSection3d":
        abort("append_fiber_section3d_from_input requires FiberSection3d")
    if sec.fiber_patch_count == 0 and sec.fiber_layer_count == 0 and sec.fiber_count == 0:
        abort("FiberSection3d requires at least one patch, layer, or fiber")

    var fiber_offset = len(fibers)
    var area_sum = 0.0
    var qy_sum = 0.0
    var qz_sum = 0.0

    _append_fiber_geometry(
        sec,
        fiber_patches,
        fiber_layers,
        section_fibers,
        uniaxial_def_by_id,
        fibers,
        area_sum,
        qy_sum,
        qz_sum,
    )

    var fiber_count = len(fibers) - fiber_offset
    if fiber_count <= 0:
        abort("FiberSection3d produced no fibers")
    if area_sum <= 0.0:
        abort("FiberSection3d total area must be > 0")
    var y_bar = qz_sum / area_sum
    var z_bar = qy_sum / area_sum

    defs.append(
        _build_fiber_section3d_def(fiber_offset, fiber_count, y_bar, z_bar, fibers, uniaxial_defs)
    )


def fiber_section3d_stress_strain(
    mut section: FiberSection3dDef,
    cells: List[FiberCell],
    materials: List[UniMaterialDef],
    instance: Int,
    fiber_material: Int,
    fiber_y: Float64,
    fiber_z: Float64,
    eps0: Float64,
    kappa_y: Float64,
    kappa_z: Float64,
    response: String = "stressStrain",
    requested_fiber: Optional[Int] = None,
) -> List[Float64]:
    if requested_fiber:
        var index = requested_fiber.value()
        if index >= section.fiber_count:
            return []
        _fiber_section3d_apply_pending_history(section, instance)
        return _spatial_fiber_cell_values(
            section, cells, materials, instance, index, eps0, kappa_y, kappa_z, response
        )
    var fiber = -1
    var minimum = 0.0
    for i in range(section.fiber_count):
        ref cell = cells[section.fiber_offset + i]
        if fiber_material != -1 and cell.def_index != fiber_material:
            continue
        var dy = cell.y - fiber_y
        var dz = cell.z - fiber_z
        var distance = dy * dy + dz * dz
        if fiber < 0 or distance < minimum:
            minimum = distance
            fiber = i
    if fiber < 0 or fiber >= section.fiber_count:
        return []

    _fiber_section3d_apply_pending_history(section, instance)
    return _spatial_fiber_cell_values(
        section, cells, materials, instance, fiber, eps0, kappa_y, kappa_z, response
    )


def _spatial_fiber_cell_values(
    section: FiberSection3dDef,
    cells: List[FiberCell],
    materials: List[UniMaterialDef],
    instance: Int,
    fiber: Int,
    eps0: Float64,
    kappa_y: Float64,
    kappa_z: Float64,
    response: String,
) -> List[Float64]:
    var family = section.fiber_state_families[fiber]
    var offset = section.fiber_state_slots[fiber]
    ref cell = cells[section.fiber_offset + fiber]
    var initial = uni_mat_initial_tangent(materials[cell.def_index])
    var y = cell.y - section.y_bar
    var z = cell.z - section.z_bar
    if family == Fiber3dStateFamily.Steel02:
        var slot = instance * section.steel02_instance_stride + offset
        if response == "energy":
            return [section.runtime_s2_work[slot]]
        return _uniaxial_fiber_values(
            response,
            section.runtime_s2_sig_c[slot],
            section.runtime_s2_eps_c[slot],
            section.runtime_s2_tangent_c[slot],
            initial,
        )
    if family == Fiber3dStateFamily.Concrete01:
        var slot = instance * section.concrete01_instance_stride + offset
        if response == "energy":
            return [section.runtime_c1_work[slot]]
        return _uniaxial_fiber_values(
            response,
            section.runtime_c1_sig_c[slot],
            section.runtime_c1_eps_c[slot],
            section.runtime_c1_tangent_c[slot],
            initial,
        )
    if family == Fiber3dStateFamily.Steel01:
        var slot = instance * section.steel01_instance_stride + offset
        if response == "energy":
            return [section.runtime_s1_work[slot]]
        return _uniaxial_fiber_values(
            response,
            section.runtime_s1_sig_c[slot],
            section.runtime_s1_eps_c[slot],
            section.runtime_s1_tangent_c[slot],
            initial,
        )
    if family == Fiber3dStateFamily.Concrete02:
        var slot = instance * section.concrete02_instance_stride + offset
        var deformation = section.runtime_c2_deformation_c[instance]
        var strain = deformation[0] + z * deformation[1] - y * deformation[2]
        if response == "energy":
            return [section.runtime_c2_work[slot]]
        if section.runtime_c2_committed_in_trial_bank[instance]:
            return _uniaxial_fiber_values(
                response,
                section.runtime_c2_sig_t[slot],
                strain,
                section.runtime_c2_tangent_t[slot],
                initial,
            )
        return _uniaxial_fiber_values(
            response,
            section.runtime_c2_sig_c[slot],
            strain,
            section.runtime_c2_tangent_c[slot],
            initial,
        )
    if family == Fiber3dStateFamily.Flat:
        if response == "energy":
            return [
                section.flat_history.committed_energy(
                    instance, offset, materials[cell.def_index].mat_type
                )
            ]
        return _uniaxial_fiber_values(
            response,
            section.flat_history.committed_value(instance, offset, FlatFiberStress),
            section.flat_history.committed_value(instance, offset, FlatFiberStrain),
            section.flat_history.committed_value(instance, offset, FlatFiberTangent),
            initial,
        )
    if family == Fiber3dStateFamily.Other:
        ref states = section.runtime_other_states
        if response == "energy":
            return [states.energy(instance, offset)]
        if response == "failed":
            return [states.failure(instance, offset)]
        var point = states.response(instance, offset, True, initial, mask_failure=True)
        return _uniaxial_fiber_values(response, point.stress, point.strain, point.tangent, initial)
    if response == "energy":
        return [0.0]
    var strain = eps0 + z * kappa_y - y * kappa_z
    return _uniaxial_fiber_values(response, strain * initial, strain, initial, initial)


def spatial_fallback_section_energy(
    section: FiberSection3dDef, cells: List[FiberCell], inst: Int, materials: List[UniMaterialDef]
) -> Float64:
    var energy = 0.0
    for fiber in range(section.fiber_count):
        var family = section.fiber_state_families[fiber]
        var slot = section.fiber_state_slots[fiber]
        ref cell = cells[section.fiber_offset + fiber]
        if family == Fiber3dStateFamily.Flat:
            energy += cell.area * section.flat_history.committed_energy(
                inst, slot, materials[cell.def_index].mat_type
            )
        elif family == Fiber3dStateFamily.Other:
            energy += cell.area * section.runtime_other_states.energy(inst, slot)
    return energy


def spatial_fiber_section_tangent(
    mut section: FiberSection3dDef,
    cells: List[FiberCell],
    materials: List[UniMaterialDef],
    instance: Int,
    deformation: List[Float64],
    torsion: Float64,
) -> SectionMatrix:
    _fiber_section3d_apply_pending_history(section, instance)
    var tangent = SectionMatrix(fill=0.0)
    for i in range(section.fiber_count):
        ref cell = cells[section.fiber_offset + i]
        var ea = (
            _spatial_fiber_cell_values(
                section,
                cells,
                materials,
                instance,
                i,
                deformation[0],
                deformation[2],
                deformation[1],
                "tangent",
            )[0]
            * cell.area
        )
        var y = section.y_bar - cell.y
        var z = cell.z - section.z_bar
        tangent[0] += ea
        tangent[1] += ea * y
        tangent[2] += ea * z
        tangent[7] += ea * y * y
        tangent[8] += ea * y * z
        tangent[14] += ea * z * z
    tangent[6] = tangent[1]
    tangent[12] = tangent[2]
    tangent[13] = tangent[8]
    tangent[21] = torsion
    return tangent^


def spatial_fiber_section_data(
    mut section: FiberSection3dDef,
    cells: List[FiberCell],
    materials: List[UniMaterialDef],
    instance: Int,
    deformation: List[Float64],
    material_by_tag: List[Int],
    name: String,
) -> List[Float64]:
    if name == "centroid":
        return [section.y_bar, section.z_bar]
    if name == "code":
        return [2.0, 1.0, 4.0, 6.0]
    _fiber_section3d_apply_pending_history(section, instance)
    var tags: List[Int] = []
    if name == "fiberData2":
        tags.resize(len(materials), -1)
        for tag in range(len(material_by_tag)):
            var material = material_by_tag[tag]
            if material >= 0:
                tags[material] = tag
    var values: List[Float64] = []
    var total = 0.0
    var detail = name in ["fiberData", "fiberData2"]
    var quantity = String("stressStrain" if detail else "energy" if name == "energy" else "failed")
    for i in range(section.fiber_count):
        ref cell = cells[section.fiber_offset + i]
        var state = _spatial_fiber_cell_values(
            section,
            cells,
            materials,
            instance,
            i,
            deformation[0],
            deformation[2],
            deformation[1],
            quantity,
        )
        if detail:
            values.append(cell.y)
            values.append(cell.z)
            values.append(cell.area)
            if name == "fiberData2":
                values.append(Float64(tags[cell.def_index]))
            values.append(state[0])
            values.append(state[1])
        else:
            total += state[0] * (cell.area if name == "energy" else 1.0)
    if detail:
        return values^
    if name == "hasFailed":
        return [1.0 if total == Float64(section.fiber_count) else 0.0]
    return [total]


def fiber_section3d_init_states(
    mut defs: List[FiberSection3dDef],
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
        if sec_def.fiber_offset < 0 or sec_def.fiber_offset + sec_def.fiber_count > len(fibers):
            abort("FiberSection3d fiber data out of range")
        section_uniaxial_offsets[s] = fiber_section3d_runtime_alloc_instances(sec_def, 1)
        section_uniaxial_counts[s] = sec_def.fiber_count
        for i in range(len(sec_def.all_def_indices)):
            var def_index = sec_def.all_def_indices[i]
            if def_index < 0 or def_index >= len(uniaxial_defs):
                abort("FiberSection3d fiber material definition out of range")
            uniaxial_state_defs.append(def_index)
        if sec_def.has_nonelastic:
            used_nonelastic = True

    return used_nonelastic


@always_inline
def _fiber_section3d_runtime_instance_index(
    sec_def: FiberSection3dDef, section_state_offset: Int, section_state_count: Int
) -> Int:
    if section_state_count != sec_def.fiber_count:
        abort("FiberSection3d section state count mismatch")
    var local_offset = section_state_offset - sec_def.runtime_state_offset_base
    if local_offset < 0 or local_offset + section_state_count > sec_def.runtime_state_count:
        abort("FiberSection3d section states out of range")
    return local_offset // sec_def.fiber_count


def fiber_section3d_set_trial_from_offset(
    mut sec_def: FiberSection3dDef,
    mut uniaxial_states: List[UniMaterialState],
    section_state_offset: Int,
    section_state_count: Int,
    eps0: Float64,
    kappa_y: Float64,
    kappa_z: Float64,
) -> FiberSection3dResponse:
    var inst = _fiber_section3d_runtime_instance_index(
        sec_def, section_state_offset, section_state_count
    )
    return fiber_section3d_set_trial_instance(sec_def, inst, eps0, kappa_y, kappa_z)


def fiber_section3d_set_trial_instance(
    mut sec_def: FiberSection3dDef,
    inst: Int,
    eps0: Float64,
    kappa_y: Float64,
    kappa_z: Float64,
    thermal: ThermalProfile2d = ThermalProfile2d(),
) -> FiberSection3dResponse:
    if sec_def.gpu_fibers:
        if (
            not sec_def.trial_response[inst].matches(
                SIMD[DType.float64, 4](eps0, kappa_y, kappa_z, 0.0)
            )
            or thermal.count
        ):
            abort("GPU fiber trial does not match the frame deformation")
        return sec_def.trial_response[inst].response
    var deformation = SIMD[DType.float64, 4](eps0, kappa_y, kappa_z, 0.0)
    if (
        len(sec_def.runtime_s2_c1_pending) > 0
        and sec_def.runtime_s2_c1_pending[inst] != 0
        and sec_def.runtime_defer_s2_c1
        and len(sec_def.trial_response) > 0
        and thermal.count == 0
        and not sec_def.trial_response[inst].matches(deformation)
    ):
        var pending = sec_def.runtime_s2_c1_pending[inst]
        var comm_def = bitcast[DType.float64, 4](sec_def.trial_response[inst].deformation)
        sec_def.runtime_s2_c1_pending[inst] = 0
        var value: FiberSection3dResponse
        if pending == 2:
            value = _fiber_section3d_evaluate_indexed_trial[True, False, True, True](
                sec_def,
                inst,
                eps0,
                kappa_y,
                kappa_z,
                thermal,
                comm_def[0],
                comm_def[1],
                comm_def[2],
            )
        else:
            value = _fiber_section3d_evaluate_indexed_trial[True, False, False, True](
                sec_def,
                inst,
                eps0,
                kappa_y,
                kappa_z,
                thermal,
                comm_def[0],
                comm_def[1],
                comm_def[2],
            )
        sec_def.trial_response[inst] = FiberTrialResponse[FiberSection3dResponse, 4](
            deformation, value
        )
        return value
    # Rebuild the accepted state immediately before the trial so both
    # evaluations can reuse the same cache lines.
    _fiber_section3d_apply_pending_history(sec_def, inst)
    if len(sec_def.trial_response) == 0 or (
        thermal.count > 0 and not (sec_def.runtime_defer_s2_c1 or sec_def.flat_history.deferred)
    ):
        if len(sec_def.trial_response) > 0:
            sec_def.trial_response[inst].valid = False
        return _fiber_section3d_evaluate_trial(sec_def, inst, eps0, kappa_y, kappa_z, thermal)
    # The indexed material kernels overwrite trial histories from the
    # committed histories. The previous trial is still live until commit,
    # revert, or another evaluation of this section instance.
    # Thermal trials must also save the deformation for deferred commit.
    # Temperature only affects the scalar fibers, which already bypass cache hits.
    if (
        thermal.count == 0
        and sec_def.runtime_other_states.cacheable_trial()
        and sec_def.flat_history.rebuildable
        and sec_def.trial_response[inst].matches(deformation)
    ):
        var cached = sec_def.trial_response[inst].response
        comptime if CHECK_FIBER_TRIAL_RESPONSE:
            var recomputed = _fiber_section3d_evaluate_trial(sec_def, inst, eps0, kappa_y, kappa_z)
            debug_assert[assert_mode="safe"](
                fiber_same_bits(cached.axial_force, recomputed.axial_force)
                and fiber_same_bits(cached.moment_y, recomputed.moment_y)
                and fiber_same_bits(cached.moment_z, recomputed.moment_z)
                and fiber_same_bits(cached.k11, recomputed.k11)
                and fiber_same_bits(cached.k12, recomputed.k12)
                and fiber_same_bits(cached.k13, recomputed.k13)
                and fiber_same_bits(cached.k22, recomputed.k22)
                and fiber_same_bits(cached.k23, recomputed.k23)
                and fiber_same_bits(cached.k33, recomputed.k33),
                "cached 3D fiber trial response differs from recomputation",
            )
        return cached

    var value = _fiber_section3d_evaluate_trial(sec_def, inst, eps0, kappa_y, kappa_z, thermal)
    sec_def.trial_response[inst] = FiberTrialResponse[FiberSection3dResponse, 4](deformation, value)
    return value


def _fiber_section3d_evaluate_trial(
    mut sec_def: FiberSection3dDef,
    inst: Int,
    eps0: Float64,
    kappa_y: Float64,
    kappa_z: Float64,
    thermal: ThermalProfile2d = ThermalProfile2d(),
) -> FiberSection3dResponse:
    if sec_def.runtime_defer_s2_c1:
        return _fiber_section3d_evaluate_indexed_trial[True, False](
            sec_def, inst, eps0, kappa_y, kappa_z, thermal
        )
    return _fiber_section3d_evaluate_indexed_trial[False, False](
        sec_def, inst, eps0, kappa_y, kappa_z, thermal
    )


def _fiber_section3d_evaluate_indexed_trial[
    defer_trial: Bool,
    commit_deferred: Bool,
    track_energy: Bool = False,
    fuse_commit: Bool = False,
](
    mut sec_def: FiberSection3dDef,
    inst: Int,
    eps0: Float64,
    kappa_y: Float64,
    kappa_z: Float64,
    thermal: ThermalProfile2d = ThermalProfile2d(),
    comm_eps0: Float64 = 0.0,
    comm_kappa_y: Float64 = 0.0,
    comm_kappa_z: Float64 = 0.0,
) -> FiberSection3dResponse:
    var axial_force = 0.0
    var moment_y = 0.0
    var moment_z = 0.0
    var k11 = 0.0
    var k12 = 0.0
    var k13 = 0.0
    var k22 = 0.0
    var k23 = 0.0
    var k33 = 0.0

    if sec_def.steel02_only_single_def:
        var slot_start = inst * sec_def.steel02_instance_stride
        var mat_def = sec_def.steel02_single_mat_def.params()
        comptime if fuse_commit:
            _fiber_section3d_runtime_commit_and_eval_steel02_group_simd[
                FLOAT64_REDUCTION_WIDTH, track_energy
            ](
                sec_def,
                0,
                slot_start,
                sec_def.steel02_padded_count,
                mat_def,
                comm_eps0,
                comm_kappa_y,
                comm_kappa_z,
                eps0,
                kappa_y,
                kappa_z,
                axial_force,
                moment_y,
                moment_z,
                k11,
                k12,
                k13,
                k22,
                k23,
                k33,
            )
        else:
            _fiber_section3d_runtime_apply_steel02_group_simd[
                FLOAT64_REDUCTION_WIDTH, defer_trial, commit_deferred, track_energy
            ](
                sec_def,
                0,
                slot_start,
                sec_def.steel02_padded_count,
                mat_def,
                eps0,
                kappa_y,
                kappa_z,
                axial_force,
                moment_y,
                moment_z,
                k11,
                k12,
                k13,
                k22,
                k23,
                k33,
            )
        return FiberSection3dResponse(
            axial_force,
            moment_y,
            moment_z,
            k11,
            k12,
            k13,
            k22,
            k23,
            k33,
        )

    if not commit_deferred and sec_def.elastic_count > 0:
        axial_force = (
            sec_def.elastic_k11 * eps0
            + sec_def.elastic_f12 * kappa_y
            + sec_def.elastic_f13 * kappa_z
        )
        moment_y = (
            sec_def.elastic_f12 * eps0
            + sec_def.elastic_k22 * kappa_y
            + sec_def.elastic_k23 * kappa_z
        )
        moment_z = (
            sec_def.elastic_f13 * eps0
            + sec_def.elastic_k23 * kappa_y
            + sec_def.elastic_k33 * kappa_z
        )
        k11 = sec_def.elastic_k11
        k12 = sec_def.elastic_k12
        k13 = sec_def.elastic_k13
        k22 = sec_def.elastic_k22
        k23 = sec_def.elastic_k23
        k33 = sec_def.elastic_k33

    if sec_def.steel02_padded_count > 0:
        var slot_start = inst * sec_def.steel02_instance_stride
        if sec_def.steel02_single_definition:
            var mat_def = sec_def.steel02_single_mat_def.params()
            comptime if fuse_commit:
                _fiber_section3d_runtime_commit_and_eval_steel02_group_simd[
                    FLOAT64_REDUCTION_WIDTH, track_energy
                ](
                    sec_def,
                    0,
                    slot_start,
                    sec_def.steel02_padded_count,
                    mat_def,
                    comm_eps0,
                    comm_kappa_y,
                    comm_kappa_z,
                    eps0,
                    kappa_y,
                    kappa_z,
                    axial_force,
                    moment_y,
                    moment_z,
                    k11,
                    k12,
                    k13,
                    k22,
                    k23,
                    k33,
                )
            else:
                _fiber_section3d_runtime_apply_steel02_group_simd[
                    FLOAT64_REDUCTION_WIDTH, defer_trial, commit_deferred, track_energy
                ](
                    sec_def,
                    0,
                    slot_start,
                    sec_def.steel02_padded_count,
                    mat_def,
                    eps0,
                    kappa_y,
                    kappa_z,
                    axial_force,
                    moment_y,
                    moment_z,
                    k11,
                    k12,
                    k13,
                    k22,
                    k23,
                    k33,
                )
        else:
            for g in range(len(sec_def.steel02_group_offsets)):
                var g_off = sec_def.steel02_group_offsets[g]
                var mat_def = sec_def.steel02_group_mat_defs[g].params()
                comptime if fuse_commit:
                    _fiber_section3d_runtime_commit_and_eval_steel02_group_simd[
                        FLOAT64_REDUCTION_WIDTH, track_energy
                    ](
                        sec_def,
                        g_off,
                        slot_start + g_off,
                        sec_def.steel02_group_padded_counts[g],
                        mat_def,
                        comm_eps0,
                        comm_kappa_y,
                        comm_kappa_z,
                        eps0,
                        kappa_y,
                        kappa_z,
                        axial_force,
                        moment_y,
                        moment_z,
                        k11,
                        k12,
                        k13,
                        k22,
                        k23,
                        k33,
                    )
                else:
                    _fiber_section3d_runtime_apply_steel02_group_simd[
                        FLOAT64_REDUCTION_WIDTH, defer_trial, commit_deferred, track_energy
                    ](
                        sec_def,
                        g_off,
                        slot_start + g_off,
                        sec_def.steel02_group_padded_counts[g],
                        mat_def,
                        eps0,
                        kappa_y,
                        kappa_z,
                        axial_force,
                        moment_y,
                        moment_z,
                        k11,
                        k12,
                        k13,
                        k22,
                        k23,
                        k33,
                    )

    if not commit_deferred and sec_def.concrete02_padded_count > 0:
        if sec_def.runtime_c2_defer_history:
            _fiber_section3d_apply_concrete02[False, True](
                sec_def,
                inst,
                eps0,
                kappa_y,
                kappa_z,
                axial_force,
                moment_y,
                moment_z,
                k11,
                k12,
                k13,
                k22,
                k23,
                k33,
            )
        else:
            _fiber_section3d_apply_concrete02[False, False](
                sec_def,
                inst,
                eps0,
                kappa_y,
                kappa_z,
                axial_force,
                moment_y,
                moment_z,
                k11,
                k12,
                k13,
                k22,
                k23,
                k33,
            )

    if sec_def.concrete01_padded_count > 0:
        var slot_start = inst * sec_def.concrete01_instance_stride
        if sec_def.concrete01_single_definition:
            var mat_def = sec_def.concrete01_single_mat_def.params()
            comptime if fuse_commit:
                _fiber_section3d_runtime_commit_and_eval_concrete01_group_simd[
                    FLOAT64_REDUCTION_WIDTH, track_energy
                ](
                    sec_def,
                    0,
                    slot_start,
                    sec_def.concrete01_padded_count,
                    mat_def,
                    comm_eps0,
                    comm_kappa_y,
                    comm_kappa_z,
                    eps0,
                    kappa_y,
                    kappa_z,
                    axial_force,
                    moment_y,
                    moment_z,
                    k11,
                    k12,
                    k13,
                    k22,
                    k23,
                    k33,
                )
            else:
                _fiber_section3d_runtime_apply_concrete01_group_simd[
                    FLOAT64_REDUCTION_WIDTH, defer_trial, commit_deferred, track_energy
                ](
                    sec_def,
                    0,
                    slot_start,
                    sec_def.concrete01_padded_count,
                    mat_def,
                    eps0,
                    kappa_y,
                    kappa_z,
                    axial_force,
                    moment_y,
                    moment_z,
                    k11,
                    k12,
                    k13,
                    k22,
                    k23,
                    k33,
                )
        else:
            for g in range(len(sec_def.concrete01_group_offsets)):
                var g_off = sec_def.concrete01_group_offsets[g]
                var mat_def = sec_def.concrete01_group_mat_defs[g].params()
                comptime if fuse_commit:
                    _fiber_section3d_runtime_commit_and_eval_concrete01_group_simd[
                        FLOAT64_REDUCTION_WIDTH, track_energy
                    ](
                        sec_def,
                        g_off,
                        slot_start + g_off,
                        sec_def.concrete01_group_padded_counts[g],
                        mat_def,
                        comm_eps0,
                        comm_kappa_y,
                        comm_kappa_z,
                        eps0,
                        kappa_y,
                        kappa_z,
                        axial_force,
                        moment_y,
                        moment_z,
                        k11,
                        k12,
                        k13,
                        k22,
                        k23,
                        k33,
                    )
                else:
                    _fiber_section3d_runtime_apply_concrete01_group_simd[
                        FLOAT64_REDUCTION_WIDTH, defer_trial, commit_deferred, track_energy
                    ](
                        sec_def,
                        g_off,
                        slot_start + g_off,
                        sec_def.concrete01_group_padded_counts[g],
                        mat_def,
                        eps0,
                        kappa_y,
                        kappa_z,
                        axial_force,
                        moment_y,
                        moment_z,
                        k11,
                        k12,
                        k13,
                        k22,
                        k23,
                        k33,
                    )

    if not commit_deferred and sec_def.steel01_padded_count > 0:
        var slot_start = inst * sec_def.steel01_instance_stride
        if sec_def.steel01_single_definition:
            var mat_def = sec_def.steel01_single_mat_def.params()
            _fiber_section3d_runtime_apply_steel01_group_simd[FLOAT64_REDUCTION_WIDTH](
                sec_def,
                0,
                slot_start,
                sec_def.steel01_padded_count,
                mat_def,
                eps0,
                kappa_y,
                kappa_z,
                axial_force,
                moment_y,
                moment_z,
                k11,
                k12,
                k13,
                k22,
                k23,
                k33,
            )
        else:
            for g in range(len(sec_def.steel01_group_offsets)):
                var g_off = sec_def.steel01_group_offsets[g]
                var mat_def = sec_def.steel01_group_mat_defs[g].params()
                _fiber_section3d_runtime_apply_steel01_group_simd[FLOAT64_REDUCTION_WIDTH](
                    sec_def,
                    g_off,
                    slot_start + g_off,
                    sec_def.steel01_group_padded_counts[g],
                    mat_def,
                    eps0,
                    kappa_y,
                    kappa_z,
                    axial_force,
                    moment_y,
                    moment_z,
                    k11,
                    k12,
                    k13,
                    k22,
                    k23,
                    k33,
                )

    if not commit_deferred and len(sec_def.other_area) > 0:
        # Evaluate by material definition, then add both kinds of scalar fibers
        # in the original order so the section resultants retain their exact bits.
        var flat: List[FlatFiberResponse] = []
        if len(sec_def.flat_history) > 0:
            flat = sec_def.flat_history.evaluate[True](
                inst, SIMD[DType.float64, 4](eps0, kappa_y, kappa_z, 0.0)
            )
        var kind = sec_def.runtime_other_states.uniform_kind()
        if kind == CompactKind.Generic or kind == CompactKind.Empty:
            var other_slot = inst * sec_def.other_count
            var material_slot = 0
            for i in range(len(sec_def.other_area)):
                var y_rel = sec_def.other_y_rel[i]
                var z_rel = sec_def.other_z_rel[i]
                var area = sec_def.other_area[i]
                var flat_index = sec_def.fallback_flat_indices[i]
                var stress: Float64
                var tangent: Float64
                if flat_index >= 0:
                    var response = flat[flat_index]
                    stress = response[0]
                    tangent = response[1]
                else:
                    ref mat_def = sec_def.other_mat_defs[material_slot]
                    ref state = sec_def.runtime_other_states.generic[other_slot]
                    var strain = eps0 - y_rel * kappa_z + z_rel * kappa_y
                    fiber_uniaxial_thermal_trial(
                        mat_def, state, strain, y_rel + sec_def.y_bar, thermal
                    )
                    stress = state.sig_t
                    tangent = state.tangent_t
                    other_slot += 1
                    material_slot += 1
                var fs = stress * area
                var ks = tangent * area
                axial_force += fs
                moment_y += fs * z_rel
                moment_z += -fs * y_rel
                k11 += ks
                k12 += ks * z_rel
                k13 += -ks * y_rel
                k22 += ks * z_rel * z_rel
                k23 += (-y_rel * ks) * z_rel
                k33 += ks * y_rel * y_rel
        else:
            _fiber_section3d_apply_compact_fallback(
                sec_def,
                inst,
                kind,
                flat,
                eps0,
                kappa_y,
                kappa_z,
                axial_force,
                moment_y,
                moment_z,
                k11,
                k12,
                k13,
                k22,
                k23,
                k33,
                thermal,
            )

    return FiberSection3dResponse(
        axial_force,
        moment_y,
        moment_z,
        k11,
        k12,
        k13,
        k22,
        k23,
        k33,
    )


@always_inline
def _fiber_section3d_eval_uniform_compact[
    kind: Int
](
    mut sec_def: FiberSection3dDef,
    inst: Int,
    eps0: Float64,
    kappa_y: Float64,
    kappa_z: Float64,
    mut axial_force: Float64,
    mut moment_y: Float64,
    mut moment_z: Float64,
    mut k11: Float64,
    mut k12: Float64,
    mut k13: Float64,
    mut k22: Float64,
    mut k23: Float64,
    mut k33: Float64,
):
    var count = len(sec_def.other_area)
    var base = inst * count
    var af = axial_force
    var my = moment_y
    var mz = moment_z
    var s11 = k11
    var s12 = k12
    var s13 = k13
    var s22 = k22
    var s23 = k23
    var s33 = k33
    for i in range(count):
        var y_rel = sec_def.other_y_rel[i]
        var z_rel = sec_def.other_z_rel[i]
        var area = sec_def.other_area[i]
        var strain = eps0 - y_rel * kappa_z + z_rel * kappa_y
        var response = sec_def.runtime_other_states.set_compact_trial[kind](base + i, i, strain)
        var fs = response[0] * area
        var ks = response[1] * area
        af += fs
        my += fs * z_rel
        mz += -fs * y_rel
        s11 += ks
        s12 += ks * z_rel
        s13 += -ks * y_rel
        s22 += ks * z_rel * z_rel
        s23 += (-y_rel * ks) * z_rel
        s33 += ks * y_rel * y_rel
    axial_force = af
    moment_y = my
    moment_z = mz
    k11 = s11
    k12 = s12
    k13 = s13
    k22 = s22
    k23 = s23
    k33 = s33


def _fiber_section3d_apply_compact_fallback(
    mut sec_def: FiberSection3dDef,
    inst: Int,
    kind: Int,
    flat: List[FlatFiberResponse],
    eps0: Float64,
    kappa_y: Float64,
    kappa_z: Float64,
    mut axial_force: Float64,
    mut moment_y: Float64,
    mut moment_z: Float64,
    mut k11: Float64,
    mut k12: Float64,
    mut k13: Float64,
    mut k22: Float64,
    mut k23: Float64,
    mut k33: Float64,
    thermal: ThermalProfile2d,
):
    if len(flat) == 0:
        if kind == CompactKind.ElasticPP:
            _fiber_section3d_eval_uniform_compact[CompactKind.ElasticPP](
                sec_def,
                inst,
                eps0,
                kappa_y,
                kappa_z,
                axial_force,
                moment_y,
                moment_z,
                k11,
                k12,
                k13,
                k22,
                k23,
                k33,
            )
            return
        if kind == CompactKind.ElasticMultiLinear:
            _fiber_section3d_eval_uniform_compact[CompactKind.ElasticMultiLinear](
                sec_def,
                inst,
                eps0,
                kappa_y,
                kappa_z,
                axial_force,
                moment_y,
                moment_z,
                k11,
                k12,
                k13,
                k22,
                k23,
                k33,
            )
            return
        if kind == CompactKind.ElasticPPGap:
            _fiber_section3d_eval_uniform_compact[CompactKind.ElasticPPGap](
                sec_def,
                inst,
                eps0,
                kappa_y,
                kappa_z,
                axial_force,
                moment_y,
                moment_z,
                k11,
                k12,
                k13,
                k22,
                k23,
                k33,
            )
            return
        if kind == CompactKind.Hardening:
            _fiber_section3d_eval_uniform_compact[CompactKind.Hardening](
                sec_def,
                inst,
                eps0,
                kappa_y,
                kappa_z,
                axial_force,
                moment_y,
                moment_z,
                k11,
                k12,
                k13,
                k22,
                k23,
                k33,
            )
            return
        if kind == CompactKind.LimitedConcrete02:
            _fiber_section3d_eval_uniform_compact[CompactKind.LimitedConcrete02](
                sec_def,
                inst,
                eps0,
                kappa_y,
                kappa_z,
                axial_force,
                moment_y,
                moment_z,
                k11,
                k12,
                k13,
                k22,
                k23,
                k33,
            )
            return
        if kind == CompactKind.Concrete04:
            _fiber_section3d_eval_uniform_compact[CompactKind.Concrete04](
                sec_def,
                inst,
                eps0,
                kappa_y,
                kappa_z,
                axial_force,
                moment_y,
                moment_z,
                k11,
                k12,
                k13,
                k22,
                k23,
                k33,
            )
            return
        if kind == CompactKind.Hysteretic:
            _fiber_section3d_eval_uniform_compact[CompactKind.Hysteretic](
                sec_def,
                inst,
                eps0,
                kappa_y,
                kappa_z,
                axial_force,
                moment_y,
                moment_z,
                k11,
                k12,
                k13,
                k22,
                k23,
                k33,
            )
            return
    var material_slot = 0
    for i in range(len(sec_def.other_area)):
        var y_rel = sec_def.other_y_rel[i]
        var z_rel = sec_def.other_z_rel[i]
        var area = sec_def.other_area[i]
        var flat_index = sec_def.fallback_flat_indices[i]
        var stress: Float64
        var tangent: Float64
        if flat_index >= 0:
            var response = flat[flat_index]
            stress = response[0]
            tangent = response[1]
        else:
            var strain = eps0 - y_rel * kappa_z + z_rel * kappa_y
            var response = sec_def.runtime_other_states.set_trial_mixed(
                inst, material_slot, strain, y_rel + sec_def.y_bar, thermal
            )
            stress = response[0]
            tangent = response[1]
            material_slot += 1
        var fs = stress * area
        var ks = tangent * area
        axial_force += fs
        moment_y += fs * z_rel
        moment_z += -fs * y_rel
        k11 += ks
        k12 += ks * z_rel
        k13 += -ks * y_rel
        k22 += ks * z_rel * z_rel
        k23 += (-y_rel * ks) * z_rel
        k33 += ks * y_rel * y_rel


def fiber_section3d_set_trial(
    section_index: Int,
    mut defs: List[FiberSection3dDef],
    section_uniaxial_offsets: List[Int],
    section_uniaxial_counts: List[Int],
    mut uniaxial_states: List[UniMaterialState],
    eps0: Float64,
    kappa_y: Float64,
    kappa_z: Float64,
) -> FiberSection3dResponse:
    if section_index < 0 or section_index >= len(defs):
        abort("FiberSection3d section index out of range")
    if section_index >= len(section_uniaxial_offsets) or section_index >= len(
        section_uniaxial_counts
    ):
        abort("FiberSection3d section state mapping missing")

    ref sec_def = defs[section_index]
    var offset = section_uniaxial_offsets[section_index]
    var count = section_uniaxial_counts[section_index]
    if count != sec_def.fiber_count:
        abort("FiberSection3d section state count mismatch")

    return fiber_section3d_set_trial_from_offset(
        sec_def,
        uniaxial_states,
        offset,
        count,
        eps0,
        kappa_y,
        kappa_z,
    )


@always_inline
def _fiber_section3d_apply_pending_history(mut sec_def: FiberSection3dDef, inst: Int):
    if len(sec_def.runtime_s2_c1_pending) == 0:
        return
    var pending = sec_def.runtime_s2_c1_pending[inst]
    if pending == 0:
        return
    var deformation = bitcast[DType.float64, 4](sec_def.trial_response[inst].deformation)
    if pending == 2:
        _ = _fiber_section3d_evaluate_indexed_trial[True, True, True](
            sec_def, inst, deformation[0], deformation[1], deformation[2]
        )
    else:
        _ = _fiber_section3d_evaluate_indexed_trial[True, True](
            sec_def, inst, deformation[0], deformation[1], deformation[2]
        )
    sec_def.runtime_s2_c1_pending[inst] = 0


def _fiber_section3d_commit_deferred_history(mut sec_def: FiberSection3dDef, start: Int, end: Int):
    if sec_def.track_fiber_energy:
        _fiber_section3d_commit_deferred_instances[True](sec_def, start, end)
    else:
        _fiber_section3d_commit_deferred_instances[False](sec_def, start, end)


def _fiber_section3d_commit_deferred_instances[
    track_energy: Bool
](mut sec_def: FiberSection3dDef, start: Int, end: Int):
    for inst in range(start, end):
        if sec_def.trial_response[inst].valid:
            var deformation = bitcast[DType.float64, 4](sec_def.trial_response[inst].deformation)
            if sec_def.runtime_defer_s2_c1:
                _ = _fiber_section3d_evaluate_indexed_trial[True, True, track_energy](
                    sec_def, inst, deformation[0], deformation[1], deformation[2]
                )
            if sec_def.flat_history.deferred:
                sec_def.flat_history.rebuild_at_commit(inst, deformation)
            sec_def.trial_response[inst].valid = False


@always_inline
def _accumulate_spatial_work[
    width: Int
](
    mut work: List[Float64],
    first: Int,
    count: Int,
    old_eps: List[Float64],
    old_sig: List[Float64],
    new_eps: List[Float64],
    new_sig: List[Float64],
):
    var energy = work.unsafe_ptr()
    for slot in range(first, first + count, width):
        var previous = energy.unsafe_load[width=width, alignment=1](slot)
        var eps_a = old_eps.unsafe_ptr().unsafe_load[width=width, alignment=1](slot)
        var eps_b = new_eps.unsafe_ptr().unsafe_load[width=width, alignment=1](slot)
        var sig_a = old_sig.unsafe_ptr().unsafe_load[width=width, alignment=1](slot)
        var sig_b = new_sig.unsafe_ptr().unsafe_load[width=width, alignment=1](slot)
        energy.unsafe_store[width=width, alignment=1](
            slot, previous + 0.5 * (sig_a + sig_b) * (eps_b - eps_a)
        )


def fiber_section3d_commit_from_offset(
    mut sec_def: FiberSection3dDef,
    mut uniaxial_states: List[UniMaterialState],
    section_state_offset: Int,
    section_state_count: Int,
):
    var inst = _fiber_section3d_runtime_instance_index(
        sec_def, section_state_offset, section_state_count
    )
    _fiber_section3d_apply_pending_history(sec_def, inst)
    if sec_def.runtime_defer_s2_c1 or sec_def.flat_history.deferred:
        _fiber_section3d_commit_deferred_history(sec_def, inst, inst + 1)
    elif len(sec_def.trial_response) > 0:
        sec_def.trial_response[inst].valid = False
    if sec_def.steel02_padded_count > 0:
        _fiber_section3d_commit_steel02_range_simd[FLOAT64_SIMD_WIDTH](
            sec_def,
            inst * sec_def.steel02_instance_stride,
            sec_def.steel02_padded_count,
        )
    if sec_def.concrete02_padded_count > 0:
        _fiber_section3d_finish_concrete02_trial[True](sec_def, inst, inst + 1)
    if sec_def.concrete01_padded_count > 0:
        _fiber_section3d_commit_concrete01_range_simd[FLOAT64_SIMD_WIDTH](
            sec_def,
            inst * sec_def.concrete01_instance_stride,
            sec_def.concrete01_padded_count,
        )
    if sec_def.steel01_padded_count > 0:
        _fiber_section3d_commit_steel01_range_simd[FLOAT64_SIMD_WIDTH](
            sec_def,
            inst * sec_def.steel01_instance_stride,
            sec_def.steel01_padded_count,
        )
    sec_def.flat_history.finish_trial[True](inst, inst + 1)
    sec_def.runtime_other_states.finish_range[True](inst, inst + 1)


def fiber_section3d_revert_trial_from_offset(
    mut sec_def: FiberSection3dDef,
    mut uniaxial_states: List[UniMaterialState],
    section_state_offset: Int,
    section_state_count: Int,
):
    var inst = _fiber_section3d_runtime_instance_index(
        sec_def, section_state_offset, section_state_count
    )
    _fiber_section3d_apply_pending_history(sec_def, inst)
    if len(sec_def.trial_response) > 0:
        sec_def.trial_response[inst].valid = False
    if sec_def.steel02_padded_count > 0:
        _fiber_section3d_revert_steel02_range_simd[FLOAT64_SIMD_WIDTH](
            sec_def,
            inst * sec_def.steel02_instance_stride,
            sec_def.steel02_padded_count,
        )
    if sec_def.concrete02_padded_count > 0:
        _fiber_section3d_finish_concrete02_trial[False](sec_def, inst, inst + 1)
    if sec_def.concrete01_padded_count > 0:
        _fiber_section3d_revert_concrete01_range_simd[FLOAT64_SIMD_WIDTH](
            sec_def,
            inst * sec_def.concrete01_instance_stride,
            sec_def.concrete01_padded_count,
        )
    if sec_def.steel01_padded_count > 0:
        _fiber_section3d_revert_steel01_instances(sec_def, inst, 1)
    sec_def.flat_history.finish_trial[False](inst, inst + 1)
    sec_def.runtime_other_states.finish_range[False](inst, inst + 1)


def fiber_section3d_commit(
    section_index: Int,
    mut defs: List[FiberSection3dDef],
    section_uniaxial_offsets: List[Int],
    section_uniaxial_counts: List[Int],
    mut uniaxial_states: List[UniMaterialState],
):
    if section_index < 0 or section_index >= len(section_uniaxial_offsets):
        abort("FiberSection3d section index out of range")
    if section_index >= len(section_uniaxial_counts):
        abort("FiberSection3d section state mapping missing")

    var offset = section_uniaxial_offsets[section_index]
    var count = section_uniaxial_counts[section_index]
    ref sec_def = defs[section_index]
    fiber_section3d_commit_from_offset(sec_def, uniaxial_states, offset, count)


def fiber_section3d_revert_trial(
    section_index: Int,
    mut defs: List[FiberSection3dDef],
    section_uniaxial_offsets: List[Int],
    section_uniaxial_counts: List[Int],
    mut uniaxial_states: List[UniMaterialState],
):
    if section_index < 0 or section_index >= len(section_uniaxial_offsets):
        abort("FiberSection3d section index out of range")
    if section_index >= len(section_uniaxial_counts):
        abort("FiberSection3d section state mapping missing")

    var offset = section_uniaxial_offsets[section_index]
    var count = section_uniaxial_counts[section_index]
    ref sec_def = defs[section_index]
    fiber_section3d_revert_trial_from_offset(sec_def, uniaxial_states, offset, count)


def fiber_section3d_commit_all(
    mut defs: List[FiberSection3dDef],
    section_uniaxial_offsets: List[Int],
    section_uniaxial_counts: List[Int],
    mut uniaxial_states: List[UniMaterialState],
):
    for i in range(len(section_uniaxial_offsets)):
        fiber_section3d_commit(
            i, defs, section_uniaxial_offsets, section_uniaxial_counts, uniaxial_states
        )


def fiber_section3d_revert_trial_all(
    mut defs: List[FiberSection3dDef],
    section_uniaxial_offsets: List[Int],
    section_uniaxial_counts: List[Int],
    mut uniaxial_states: List[UniMaterialState],
):
    for i in range(len(section_uniaxial_offsets)):
        fiber_section3d_revert_trial(
            i, defs, section_uniaxial_offsets, section_uniaxial_counts, uniaxial_states
        )


def _fiber_section3d_finish_runtime_range[
    commit: Bool
](mut data: FiberSection3dDef, start: Int, count: Int):
    comptime if commit:
        if data.runtime_defer_s2_c1 or data.flat_history.deferred:
            _fiber_section3d_commit_deferred_history(data, start, start + count)
        if data.runtime_c2_defer_history:
            _fiber_section3d_finish_concrete02_trial[True](data, start, start + count)
    else:
        if len(data.runtime_s2_c1_pending):
            for inst in range(start, start + count):
                _fiber_section3d_apply_pending_history(data, inst)
    var s2_stride = data.steel02_instance_stride

    comptime if commit:
        _fiber_section3d_commit_steel02_range_simd[FLOAT64_SIMD_WIDTH](
            data, start * s2_stride, count * s2_stride
        )
    else:
        _fiber_section3d_revert_steel02_range_simd[FLOAT64_SIMD_WIDTH](
            data, start * s2_stride, count * s2_stride
        )
    var c1_stride = data.concrete01_instance_stride

    comptime if commit:
        _fiber_section3d_commit_concrete01_range_simd[FLOAT64_SIMD_WIDTH](
            data, start * c1_stride, count * c1_stride
        )
    else:
        _fiber_section3d_revert_concrete01_range_simd[FLOAT64_SIMD_WIDTH](
            data, start * c1_stride, count * c1_stride
        )
    var s1_stride = data.steel01_instance_stride

    comptime if commit:
        _fiber_section3d_commit_steel01_range_simd[FLOAT64_SIMD_WIDTH](
            data, start * s1_stride, count * s1_stride
        )
    else:
        _fiber_section3d_revert_steel01_instances(data, start, count)
    data.flat_history.finish_trial[commit](start, start + count)
    data.runtime_other_states.finish_range[commit](start, start + count)


@fieldwise_init
struct _FiberCommitRange(ImplicitlyCopyable):
    var section: Int
    var start: Int
    var count: Int


def _fiber_section3d_store_runtime[commit: Bool](mut defs: List[FiberSection3dDef]):
    var threads = solver_thread_count() if commit else 0
    var ranges = List[_FiberCommitRange]()
    var batch_work = 0
    for s in range(len(defs)):
        ref sec_def = defs[s]
        if sec_def.nd_section:
            comptime if commit:
                sec_def.nd_section.value().commit()
            else:
                sec_def.nd_section.value().revert()
            continue
        var instances = sec_def.runtime_instance_count
        if instances <= 0:
            continue
        if sec_def.gpu_fibers:
            # The device owns the committed history. Both commit and
            # revert invalidate this sweep's published section responses.
            for inst in range(instances):
                sec_def.trial_response[inst].valid = False
            continue
        var deferred = sec_def.runtime_defer_s2_c1 or sec_def.flat_history.deferred
        var work = (
            sec_def.runtime_s2_state_count
            + sec_def.runtime_c1_state_count
            + sec_def.runtime_s1_state_count
            + instances * sec_def.other_count
            + instances * len(sec_def.flat_history)
        )
        comptime if commit:
            if len(sec_def.runtime_s2_c1_pending):
                var pending = UInt8(2) if sec_def.track_fiber_energy else UInt8(1)
                for inst in range(instances):
                    if sec_def.trial_response[inst].valid:
                        sec_def.runtime_s2_c1_pending[inst] = pending
                        sec_def.trial_response[inst].valid = False
                work -= sec_def.runtime_s2_state_count + sec_def.runtime_c1_state_count
            elif not deferred:
                for inst in range(len(sec_def.trial_response)):
                    sec_def.trial_response[inst].valid = False
        else:
            var pending = 0
            for inst in range(len(sec_def.trial_response)):
                sec_def.trial_response[inst].valid = False
                if len(sec_def.runtime_s2_c1_pending) and sec_def.runtime_s2_c1_pending[inst]:
                    pending += 1
            if sec_def.runtime_defer_s2_c1:
                work -= (instances - pending) * (
                    sec_def.steel02_instance_stride + sec_def.concrete01_instance_stride
                )
        comptime if commit:
            if sec_def.track_beam_energy and sec_def.steel01_count:
                sec_def.runtime_work.resize(instances, 0.0)
                for inst in range(instances):
                    sec_def.runtime_work[inst] = _accumulate_fiber_family_work(
                        sec_def.runtime_work[inst],
                        sec_def.steel01_area,
                        inst * sec_def.steel01_instance_stride,
                        sec_def.steel01_padded_count,
                        sec_def.runtime_s1_eps_c,
                        sec_def.runtime_s1_eps_t,
                        sec_def.runtime_s1_sig_c,
                        sec_def.runtime_s1_sig_t,
                    )
        if sec_def.concrete02_padded_count > 0:
            comptime if commit:
                if sec_def.runtime_c2_defer_history:
                    work += sec_def.runtime_c2_state_count
                else:
                    _fiber_section3d_finish_concrete02_trial[True](sec_def, 0, instances)
            else:
                _fiber_section3d_finish_concrete02_trial[False](sec_def, 0, instances)
        if work == 0:
            continue
        comptime if commit:
            if threads == 1:
                _fiber_section3d_finish_runtime_range[True](sec_def, 0, instances)
                continue
            # Split each definition by fiber count, preserving whole instances
            # so adjacent workers never write the same SIMD padding.
            var chunk = max(1, FIBER3D_WORK_PER_WORKER * instances // work)
            for start in range(0, instances, chunk):
                ranges.append(_FiberCommitRange(s, start, min(chunk, instances - start)))
            batch_work += work
            continue
        var workers = element_worker_count(instances, work, FIBER3D_WORK_PER_WORKER, threads)
        var section = unsafe_untrack(Pointer(to=sec_def))

        def run(worker: Int) {imm}:
            # Start and end at instance boundaries to keep SIMD padding private.
            var start = worker * instances // workers
            var count = (worker + 1) * instances // workers - start
            _fiber_section3d_finish_runtime_range[commit](section[], start, count)

        if workers == 1:
            run(0)
        else:
            strut_parallelize(run, workers)

    comptime if commit:
        var range_count = len(ranges)
        if range_count == 0:
            return
        var workers = element_worker_count(
            range_count, batch_work, FIBER3D_WORK_PER_WORKER, threads
        )
        var sections = unsafe_untrack(defs.unsafe_ptr())
        var next = Int64(0)
        var cursor = Pointer(to=next)

        def run_commit_ranges(worker: Int) {imm}:
            while True:
                var index = Int(
                    Atomic[Int64].fetch_add[ordering=Ordering.RELAXED](cursor, Int64(1))
                )
                if index >= range_count:
                    break
                # Borrow the list through the closure so its storage lives through the join.
                var item = ranges[index]
                _fiber_section3d_finish_runtime_range[True](
                    sections[unsafe_offset=item.section], item.start, item.count
                )

        strut_parallelize(run_commit_ranges, workers)


def fiber_section3d_commit_runtime_all(mut defs: List[FiberSection3dDef]):
    _fiber_section3d_store_runtime[True](defs)


def fiber_section3d_revert_trial_runtime_all(mut defs: List[FiberSection3dDef]):
    _fiber_section3d_store_runtime[False](defs)
