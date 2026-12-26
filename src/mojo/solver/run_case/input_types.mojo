from solver.huge_pages import reserve_huge
from solver.run_case.recorder_sink import RecorderSink
from solver.run_case.analysis.variable_time_step import VariableTimeStep
from solver.frequency_damping import DampingFilter
from elements.embedded_beam_interface import InterfaceMaterialPoint
from elements.iga_shell import IGAShellInput
from elements.pipe_kernel import PipeElementData
from elements.rocking_bc import RockingBCParameters
from elements.beam_gt import BeamGTParameters
from elements.wheel_rail import WheelRailParameters
from elements.actuator_channel import AdapterProperties
from elements.pfem2d import PFEMTriangleProperties
from elements.tfp_state import TFPParameters, TFPEnds
from elements.fp_ptv_state import FPPTVParameters
from sections.soil_footing import SoilFootingDefinition
from elements.inelastic_ys_beam2d import InelasticYSBeamProperties
from sections.orbison_yield_section import OrbisonSection
from materials.uniaxial.snap_cyclic import (
    snap_cyclic_mode,
    snap_cyclic_numeric_count,
    snap_cyclic_linked_damage,
)
from materials.asd_plastic_von_mises import (
    ASDVonMisesDefinition,
    ASDPlasticVoigt,
    asd_backstress_name,
    asd_backstress_policy,
    asd_backstress_supported,
)
from materials.multiaxial_cyclic_plasticity import MCPDefinition
from elements.kikuchi_bearing import KikuchiOptions
from elements.beam_end_contact import EndContactProperties
from elements.zero_length_rocking import RockingProperties
from sections.interaction import InteractionGeometry
from materials.uniaxial.catalogue import (
    BAR_SLIP_ARITY,
    BAR_SLIP_DEFAULT_DAMAGE,
    BAR_SLIP_DEFAULT_UNIT,
    BILIN02_ARITY,
    BILIN02_WITH_STIFFNESS_ARITY,
    BOUCWEN_DEFAULT_ITERATIONS,
    BOUCWEN_DEFAULT_TOLERANCE,
    CONCRETE04_DEFAULT_BETA,
    CONCRETE04_DEFAULT_ETU,
    CONCRETE_CM_DEFAULT_GAP_CLOSE,
    CONCRETE_CM_DEFAULT_MONOTONIC,
    COULOMB_DEFAULT_METHOD,
    COULOMB_DEFAULT_NUM_FLIPPED,
    COULOMB_DEFAULT_OUT_TANGENT,
    COULOMB_DEFAULT_TOL,
    DAMPER_DEFAULT_ABS_TOL,
    DAMPER_DEFAULT_GAP,
    DAMPER_DEFAULT_MAX_HALF,
    DAMPER_DEFAULT_METHOD,
    DAMPER_DEFAULT_REL_TOL,
    ELASTIC_DEFAULT_VISCOSITY,
    ELASTIC_MULTILINEAR_DEFAULT_ETA,
    ELASTIC_PP_DEFAULT_OFFSET,
    ENT_DEFAULT_A,
    ENT_DEFAULT_B,
    GAP_DEFAULT_ETA,
    HARDENING_DEFAULT_ETA,
    HERTZDAMP_DEFAULT_EXPONENT,
    HYSTERETIC_SM_ARITY,
    IMK_BILIN_ARITY,
    IMK_PINCHING_ARITY,
    IMK_PEAK_ORIENTED_ARITY,
    LIQUEFACTION_MISSING_TAG,
    MOD_IMK_PINCHING_ARITY,
    MOD_IMK_PINCHING_WITH_STIFFNESS_ARITY,
    OIL_DAMPER_DEFAULT_FR,
    OIL_DAMPER_DEFAULT_P,
    PINCHING4_ASYMMETRIC_ARITY,
    PINCHING4_SYMMETRIC_ARITY,
    PY_SIMPLE_3_DEFAULT_DASHPOT,
    REINFORCING_STEEL_PACKED_ARITY,
    REINFORCING_STEEL_REQUIRED_ARITY,
    SELFCENTERING_DEFAULT_BEAR,
    SELFCENTERING_DEFAULT_RBEAR,
    SELFCENTERING_DEFAULT_SLIP,
    SMOOTH_HYSTERETIC_DEFAULT_BETA,
    SMOOTH_HYSTERETIC_DEFAULT_GAMMA,
    SOIL_DEFAULT_DASHPOT,
    SOIL_DEFAULT_DRAG,
    STEEL4_PACKED_ARITY,
    STEELBRB_DEFAULT_TOLERANCE,
    STEELMPF_DEFAULT_A1,
    STEELMPF_DEFAULT_A2,
    STEELMPF_DEFAULT_A3,
    STEELMPF_DEFAULT_A4,
    STEEL_MP_DEFAULT_A1,
    STEEL_MP_DEFAULT_A2,
    STEEL_MP_DEFAULT_CR1,
    STEEL_MP_DEFAULT_CR2,
    STEEL_MP_DEFAULT_R0,
    VISCOUS_DEFAULT_EXPONENT,
    append_reinforcing_steel_defaults,
    bar_slip_unit_code,
    is_small_direct_uniaxial_kind,
    lower_bar_slip,
    lower_bilin02,
    lower_boucwen,
    lower_concrete04,
    lower_concrete06,
    lower_concrete07,
    lower_concrete_cm,
    lower_coulomb_damper,
    lower_elastic_bilin,
    lower_elastic_pp,
    lower_elastic_pp_gap,
    lower_hardening,
    lower_hertz,
    lower_liquefaction,
    lower_maxwell,
    lower_multilinear,
    lower_oil_damper,
    lower_parameterized_material,
    lower_py_simple_3,
    lower_ratchet,
    lower_reinforcing_steel,
    lower_sand_cpt,
    lower_selfcentering,
    lower_steel02_fatigue,
    lower_steel_mp,
    lower_steelbrb,
    lower_steelmpf,
    lower_viscoelastic_gap,
    lower_viscous_damper,
    normalize_viscous_exponent,
    pack_hysteretic_values,
    steel02_fatigue_arity,
)
from elements.joint2d_damage import Joint2DDamageDef
from elements.beam_integration import BeamPointQuadrature
from std.utils import StaticTuple
from std.bit import count_trailing_zeros, pop_count
from elements.tubular_joint import TubularJointProperties
from elements.continuum import ContinuumVector
from solver.run_case.nonlinear_acceleration import (
    AccelerationOptions,
    HallMethod,
    is_accelerated_newton,
    is_weighted_newton,
    NewtonTangent,
)
from solver.run_case.nonlinear_line_search import LineSearchKind, LineSearchOptions
from solver.run_case.nonlinear_convergence import ConvergenceTestOptions
from solver.run_case.analysis.arc_length import ArcLength
from solver.run_case.analysis.eq_path import EQPath
from solver.run_case.analysis.hs_constraint import HSConstraint
from solver.run_case.analysis.min_unbal_disp_norm import MinUnbalDispNorm
from materials.sand_tensors import ManzariParameters, manzari_parameters, manzari_ro_parameters
from materials.sanisand_ms import sanisand_parameters
from materials.pm4sand import (
    PM4SandDefinition,
    pm4sand_definition,
    pm4silt_definition,
    stress_density_definition,
)
from materials.stress_density import stress_density_parameters
from materials.pressure_depend_multi_yield import PressureDependMultiYieldDef
from materials.pressure_depend_multi_yield_03 import PressureDependMultiYield03Parameters
from materials.pressure_depend_multi_yield_02 import PressureDependMultiYield02Parameters
from materials.pressure_independ_multi_yield import PressureIndependMultiYieldDef
from elements.continuum import continuum_nodes
from materials.elastic_orthotropic import OrthotropicProperties
from materials.uvc_nd import UVCDefinition
from materials.linear_cap import LinearCapDefinition
from materials.cap_plasticity import CapPlasticityDefinition, default_cap_plasticity
from materials.rc_plane_stress import RCPlaneStressInput, RCReinforcementInput
from materials.von_papa_damage import VonPapaDamageDefinition, von_papa_definition
from materials.concrete_mcft import ConcreteMcftDefinition
from materials.linear_elastic_ggmax import GGMaxDefinition
from materials.j2_fiber import J2FiberDefinition
from materials.composite_3d_input import Composite3DInput, OrthotropicNDParameters
from materials.initial_nd_state import InitialNDMaterialInput
from materials.rotating_membrane import RotatingConcreteInput, SmearedSteelInput
from materials.j2_plasticity import J2Definition
from materials.plastic_damage_concrete import PlasticDamageConcrete
from materials.asd_concrete_3d import ASDConcrete3D, asd_crack_normals
from materials.uniaxial.asd_concrete_1d import (
    ASDConcrete1DOptions,
    asd_concrete_1d_curves,
    asd_concrete_1d_tables,
    asd_concrete_1d_check_table,
)
from materials.asd_concrete_hardening import ASDHardeningLaw, asd_strength_laws
from materials.bounding_cam_clay import BoundingCamClayDef
from materials.cyc_liq_cp import CycLiqCPDef
from materials.cyc_liq_cpsp import CycLiqCPSPDef
from materials.pressure_dependent_elastic import PressureDependentElasticDef
from materials.j2_cyclic_bounding_surface import J2CyclicBoundingSurfaceDef
from elements.asd_absorbing_boundary import ASDAbsorbingParameters
from elements.pml import PMLProperties
from elements.pml_3d import PML3DProperties, PMLHistoryProperties
from elements.lysmer_triangle import LysmerTriangleParameters
from materials.drucker_prager import DruckerPragerDefinition
from elements.wave_boundary3d import ViscousBoundary3DProperties
from elements.fluid_structure2d import AcousticProperties, AcousticMatrices
from std.collections import Array, Dict, List
from std.memory import ArcPointer
from std.pathlib import Path
from std.os import abort
from std.utils import StaticTuple
from elements.hinge_radau2d import HingeRadau2d
from elements.force_beam_column_cbdi import CbdiSettings
from sections.asd_coupled_hinge import HingeDefinition
from sections.elliptical import EllipticalDefinition
from sections.iso2spring import Iso2springDefinition
from sections.section_integration_2d import (
    IntegratedFiber,
    reinforced_concrete_fibers,
    wide_flange_fibers,
    WideFlangeDefinition,
)
from sections.thermal_profile2d import ThermalProfile2d, ThermalShellHistory

from materials.fsam import FSAMInput
from elements.catenary_cable import CatenaryCable
from elements.bearing_state import BearingLaw, ModifiedBoucWenParameters, TriplePendulumParameters
from elements.elastomeric_bearing_bouc_wen import modified_bouc_wen_stiffness
from elements.friction_model import FrictionModel, FrictionModelTag
from elements.triple_pendulum_thermal import SlidingSurfaceParameters
from elements.multi_fp_2d import MultiFP2dParameters, MultiFPGeometry
from elements.rubber_bearing import RubberBearingParameters
from elements.py_macro2d import PyMacroParameters
from elements.masonry_panel import MasonryPanel
from elements.lehigh_joint import LehighJointGeometry
from elements.n4_biaxial_truss import N4BiaxialGeometry
from elements.yamamoto_biaxial_hdr import YamamotoBiaxialHDR
from elements.mvlem_3d import MVLEM3DGeometry
from elements.mvlem import MVLEMFiber, MVLEMGeometry
from json_native import JsonDocument, JsonValueTag
from solver.run_case.confined_concrete_input import read_confined_concrete
from materials.uniaxial.hysteretic_poly import hysteretic_poly_definition
from materials.uniaxial.backbone import BackboneKind, backbone_response
from materials.uniaxial.oo_hysteretic_rules import OORuleDef, oo_rule_kind, oo_rule_count
from materials.uniaxial.ductile_fracture import (
    ductile_fracture_option_names,
    ductile_fracture_option_defaults,
)
from materials.uniaxial.core import (
    ductile_fracture_properties,
    UniMaterialDef,
    elastic_power_definition,
    origin_centered_definition,
    concrete02_is_definition,
    kikuchi_aiken_definition,
    ecc01_definition,
    cast_definition,
    spsw02_definition,
    frcc_definition,
    shear_panel_definition,
    frp_confined_concrete02_definition,
    dodd_restr_definition,
    steel_drc_definition,
    asd_concrete_1d_definition,
    limit_state_definition,
    pinching_limit_state_definition,
    calibrated_pinching_limit_state_definition,
    asd_steel_1d_definition,
    gmg_cyclic_reinforced_concrete_definition,
    oo_hysteretic_branch,
    oo_hysteretic_definition,
    sl_model_definition,
    masonry_definition,
    dowel_type_definition,
    dodd_restrepo_definition,
    snap_bilinear_definition,
    snap_cyclic_definition,
    smooth_ps_concrete_definition,
    saws_definition,
    bond_sp01_definition,
    concrete02_thermal_definition,
    gng_definition,
    elastic_thermal_definition,
    bwbn_definition,
    trilinwp_definition,
    axial_spring_definition,
    concrete_d_definition,
    concrete_beta_definition,
    uvc_uniaxial_definition,
    asd_sma_definition,
    resilience_hr_definition,
    resilience_low_definition,
    steel2_definition,
    steel03_definition,
    steel_z01_definition,
    tendon_l01_definition,
    concrete_z01_definition,
    td_concrete_definition,
    concrete_zbh_definition,
    thermal_steel_definition,
    td_concrete_parameter_count,
    bouc_wen_infill_definition,
    sma_definition,
    steel_fracture_di_definition,
    degrading_pinched_bw_definition,
    hyperbolic_gap_definition,
)
from materials.thermal_j2 import thermal_j2_elastic_definition
from materials.thermal_isotropic import ThermalIsotropicDefinition, thermoelastic_softening
from materials.uniaxial.multilinear import StressStrainPoint
from strut_io import CaseSourceInfo, read_text_native
from ground_motion import MOTION_SIZE
from solver.time_series import (
    TimeSeriesInput,
    find_time_series_input,
    path_times_increasing,
    waveform_tag,
)
from materials.uniaxial.sand_cpt import qb_sand_cpt_points, tz_sand_cpt_points
from tag_types import (
    AnalysisAlgorithmTag,
    AnalysisTypeTag,
    AnalysisSystemTag,
    BeamIntegrationTag,
    ConstraintHandlerTag,
    ElementLoadTypeTag,
    ElementTypeTag,
    ForceBeamModeTag,
    GeomTransfTag,
    IntegratorTypeTag,
    NonlinearTestTypeTag,
    NumbererTag,
    PatternTypeTag,
    RecorderTypeTag,
    TimeSeriesTypeTag,
    UniMaterialTypeTag,
)


struct ModelInput(ImplicitlyCopyable, Movable):
    var ndm: Int
    var ndf: Int
    var embedded_1d: Bool

    def __init__(out self, ndm: Int, ndf: Int, embedded_1d: Bool = False):
        self.ndm = ndm
        self.ndf = ndf
        self.embedded_1d = embedded_1d


struct NodeInput(ImplicitlyCopyable, Movable):
    var id: Int
    var x: Float64
    var y: Float64
    var z: Float64
    var temperature: Float64
    var has_z: Bool
    var coordinate_count: Int
    var ndf: Int
    var constraint_count: Int
    var constraint_1: Int
    var constraint_2: Int
    var constraint_3: Int
    var constraint_4: Int
    var constraint_5: Int
    var constraint_6: Int
    var extra_constraints: UInt64

    def __init__(out self):
        self.id = 0
        self.x = 0.0
        self.y = 0.0
        self.z = 0.0
        self.temperature = 0.0
        self.has_z = False
        self.coordinate_count = 2
        self.ndf = 0
        self.constraint_count = 0
        self.constraint_1 = 0
        self.constraint_2 = 0
        self.constraint_3 = 0
        self.constraint_4 = 0
        self.constraint_5 = 0
        self.constraint_6 = 0
        self.extra_constraints = 0

    def __init__(out self, id: Int, x: Float64, y: Float64, z: Float64, has_z: Bool):
        self.id = id
        self.x = x
        self.y = y
        self.z = z
        self.temperature = 0.0
        self.has_z = has_z
        self.coordinate_count = 3 if has_z else 2
        self.ndf = 0
        self.constraint_count = 0
        self.constraint_1 = 0
        self.constraint_2 = 0
        self.constraint_3 = 0
        self.constraint_4 = 0
        self.constraint_5 = 0
        self.constraint_6 = 0
        self.extra_constraints = 0

    def constraint_dof(self, index: Int) -> Int:
        if index < 6:
            var fixed = [
                self.constraint_1,
                self.constraint_2,
                self.constraint_3,
                self.constraint_4,
                self.constraint_5,
                self.constraint_6,
            ]
            return fixed[index]
        var bits = self.extra_constraints
        for _ in range(6, index):
            bits &= bits - 1
        return 1 + Int(count_trailing_zeros(bits))

    def set_constraint_dofs(mut self, var dofs: List[Int]):
        self.constraint_count = len(dofs)
        self.extra_constraints = 0
        for i in range(6, self.constraint_count):
            self.extra_constraints |= UInt64(1) << UInt64(dofs[i] - 1)
        if len(dofs) < 6:
            dofs.resize(6, 0)
        self.constraint_1 = dofs[0]
        self.constraint_2 = dofs[1]
        self.constraint_3 = dofs[2]
        self.constraint_4 = dofs[3]
        self.constraint_5 = dofs[4]
        self.constraint_6 = dofs[5]


struct SectionInput(ImplicitlyCopyable, Movable):
    var wide_flange: Optional[WideFlangeDefinition]
    var id: Int
    var type: String
    var E: Float64
    var A: Float64
    var I: Float64
    var beam_temperature_alpha: Float64
    var beam_temperature_depth: Float64
    var bending_y: Optional[Tuple[Float64, Float64, Float64]]
    var bending_z: Optional[Tuple[Float64, Float64, Float64]]
    var Iz: Float64
    var Iy: Float64
    var G: Float64
    var J: Float64
    var mixed_geom_nonlinear: Bool
    var mixed_fiber: Bool
    var mixed_point_count: Int
    var mixed_sections: StaticTuple[Int, 20]
    var mixed_quadrature: BeamPointQuadrature
    var mixed_elastic: Bool
    var elastic_force: Bool
    var spatial_hinge: Bool
    var integrated_shear: Bool
    var integrated_nonlinear: Bool
    var timoshenko: Bool
    var timoshenko_geom_nonlinear: Bool
    var shear_rigidity_y: Float64
    var shear_rigidity_z: Float64
    var base_torsional_rigidity: Float64
    var added_torsional_rigidity: Float64
    var parallel_sections: Optional[ArcPointer[List[Int]]]
    var elastic_frame_form: String
    var warping_b: Float64
    var warping_c: Float64
    var nu: Float64
    var h: Float64
    var rho: Float64
    var axial_material: Int
    var flexural_material: Int
    var moment_y_material: Int
    var torsion_material: Int
    var shear_y_material: Int
    var shear_z_material: Int
    var aggregator_order: StaticTuple[Int, 6]
    var aggregator_materials: StaticTuple[Int, 6]
    var base_section: Int
    var fiber_patch_offset: Int
    var fiber_patch_count: Int
    var fiber_layer_offset: Int
    var fiber_layer_count: Int
    var fiber_offset: Int
    var fiber_count: Int
    var plate_mod: Float64
    var plate_fiber_material: Int
    var plate_fiber_gap: Optional[Float64]
    var plate_fiber_gauss: Bool
    var thermal_shell: Bool
    var interaction_geometry: Optional[ArcPointer[InteractionGeometry]]
    var nd_fiber: Bool
    var shear_center: Optional[SIMD[DType.float64, 2]]
    var nd_fiber_warping: Bool
    var nd_fiber_alpha: Float64
    var nd_fiber_bar_count: Int
    var hinge: Optional[HingeDefinition]
    var elliptical: Optional[EllipticalDefinition]
    var orbison: Optional[OrbisonSection]
    var soil_footing: Optional[SoilFootingDefinition]
    var iso2spring: Optional[Iso2springDefinition]
    var shell_layer_offset: Int
    var shell_layer_count: Int
    var hinge_radau: HingeRadau2d
    var cbdi: CbdiSettings

    @inline(.never)
    def __deinit__(deinit self):
        # Share field cleanup across the parser's error paths.
        pass

    def modified_beam_temperature(self) -> Optional[Tuple[Float64, Float64, Float64, Float64]]:
        if self.bending_z and not self.bending_y:
            return (
                self.E * self.A,
                self.E * self.I,
                self.beam_temperature_alpha,
                self.beam_temperature_depth,
            )
        return None

    def __init__(out self):
        self.wide_flange = None
        self.id = -1
        self.type = ""
        self.E = 0.0
        self.A = 0.0
        self.I = 0.0
        self.beam_temperature_alpha = 0.0
        self.beam_temperature_depth = 0.0
        self.bending_y = None
        self.bending_z = None
        self.Iz = 0.0
        self.Iy = 0.0
        self.G = 0.0
        self.J = 0.0
        self.mixed_geom_nonlinear = False
        self.mixed_fiber = False
        self.mixed_point_count = 0
        self.mixed_sections = StaticTuple[Int, 20](fill=-1)
        self.mixed_quadrature = BeamPointQuadrature()
        self.mixed_elastic = False
        self.elastic_force = False
        self.spatial_hinge = False
        self.integrated_shear = False
        self.integrated_nonlinear = False
        self.timoshenko = False
        self.timoshenko_geom_nonlinear = False
        self.shear_rigidity_y = 0.0
        self.shear_rigidity_z = 0.0
        self.base_torsional_rigidity = 0.0
        self.added_torsional_rigidity = 0.0
        self.parallel_sections = None
        self.elastic_frame_form = ""
        self.warping_b = 0.0
        self.warping_c = 0.0
        self.nu = 0.0
        self.h = 0.0
        self.rho = 0.0
        self.axial_material = -1
        self.flexural_material = -1
        self.moment_y_material = -1
        self.torsion_material = -1
        self.shear_y_material = -1
        self.shear_z_material = -1
        self.aggregator_order = StaticTuple[Int, 6](fill=0)
        self.aggregator_materials = StaticTuple[Int, 6](fill=-1)
        self.base_section = -1
        self.fiber_patch_offset = 0
        self.fiber_patch_count = 0
        self.fiber_layer_offset = 0
        self.fiber_layer_count = 0
        self.fiber_offset = 0
        self.fiber_count = 0
        self.plate_mod = 1.0
        self.plate_fiber_material = -1
        self.plate_fiber_gap = None
        self.plate_fiber_gauss = False
        self.thermal_shell = False
        self.interaction_geometry = None
        self.nd_fiber = False
        self.shear_center = None
        self.nd_fiber_warping = False
        self.nd_fiber_alpha = 1.0
        self.nd_fiber_bar_count = -1
        self.hinge = None
        self.elliptical = None
        self.orbison = None
        self.soil_footing = None
        self.iso2spring = None
        self.shell_layer_offset = 0
        self.shell_layer_count = 0
        self.hinge_radau = HingeRadau2d()
        self.cbdi = CbdiSettings(0, 0.0)

    def __init__(out self, id: Int, type: String):
        self.wide_flange = None
        self.id = id
        self.type = type
        self.beam_temperature_alpha = 0.0
        self.beam_temperature_depth = 0.0
        self.bending_y = None
        self.bending_z = None
        self.E = 0.0
        self.A = 0.0
        self.I = 0.0
        self.Iz = 0.0
        self.Iy = 0.0
        self.G = 0.0
        self.J = 0.0
        self.mixed_geom_nonlinear = False
        self.mixed_fiber = False
        self.mixed_point_count = 0
        self.mixed_sections = StaticTuple[Int, 20](fill=-1)
        self.mixed_quadrature = BeamPointQuadrature()
        self.mixed_elastic = False
        self.elastic_force = False
        self.spatial_hinge = False
        self.integrated_shear = False
        self.integrated_nonlinear = False
        self.timoshenko = False
        self.timoshenko_geom_nonlinear = False
        self.shear_rigidity_y = 0.0
        self.shear_rigidity_z = 0.0
        self.base_torsional_rigidity = 0.0
        self.added_torsional_rigidity = 0.0
        self.parallel_sections = None
        self.elastic_frame_form = ""
        self.warping_b = 0.0
        self.warping_c = 0.0
        self.nu = 0.0
        self.h = 0.0
        self.rho = 0.0
        self.axial_material = -1
        self.flexural_material = -1
        self.moment_y_material = -1
        self.torsion_material = -1
        self.shear_y_material = -1
        self.shear_z_material = -1
        self.aggregator_order = StaticTuple[Int, 6](fill=0)
        self.aggregator_materials = StaticTuple[Int, 6](fill=-1)
        self.base_section = -1
        self.fiber_patch_offset = 0
        self.fiber_patch_count = 0
        self.fiber_layer_offset = 0
        self.fiber_layer_count = 0
        self.fiber_offset = 0
        self.fiber_count = 0
        self.plate_mod = 1.0
        self.plate_fiber_material = -1
        self.plate_fiber_gap = None
        self.plate_fiber_gauss = False
        self.thermal_shell = False
        self.interaction_geometry = None
        self.nd_fiber = False
        self.shear_center = None
        self.nd_fiber_warping = False
        self.nd_fiber_alpha = 1.0
        self.nd_fiber_bar_count = -1
        self.hinge = None
        self.elliptical = None
        self.orbison = None
        self.soil_footing = None
        self.iso2spring = None
        self.shell_layer_offset = 0
        self.shell_layer_count = 0
        self.hinge_radau = HingeRadau2d()
        self.cbdi = CbdiSettings(0, 0.0)

    def beam_shear_modulus(self, element_type: Int) -> Float64:
        if element_type == ElementTypeTag.ForceBeamColumn3d and self.added_torsional_rigidity > 0.0:
            var base = self.base_torsional_rigidity
            var added = self.added_torsional_rigidity
            return base * added / (base + added) / self.J
        return self.G


struct FiberPatchInput(ImplicitlyCopyable, Movable):
    var type: String
    var material: Int
    var num_subdiv_y: Int
    var num_subdiv_z: Int
    var y_i: Float64
    var z_i: Float64
    var y_j: Float64
    var z_j: Float64
    var y_k: Float64
    var z_k: Float64
    var y_l: Float64
    var z_l: Float64
    var num_subdiv_circ: Int
    var num_subdiv_rad: Int
    var y_center: Float64
    var z_center: Float64
    var int_rad: Float64
    var ext_rad: Float64
    var start_ang: Float64
    var end_ang: Float64

    def __init__(out self):
        self.type = ""
        self.material = -1
        self.num_subdiv_y = 0
        self.num_subdiv_z = 0
        self.y_i = 0.0
        self.z_i = 0.0
        self.y_j = 0.0
        self.z_j = 0.0
        self.y_k = 0.0
        self.z_k = 0.0
        self.y_l = 0.0
        self.z_l = 0.0
        self.num_subdiv_circ = 0
        self.num_subdiv_rad = 0
        self.y_center = 0.0
        self.z_center = 0.0
        self.int_rad = 0.0
        self.ext_rad = 0.0
        self.start_ang = 0.0
        self.end_ang = 360.0


struct FiberLayerInput(ImplicitlyCopyable, Movable):
    var type: String
    var material: Int
    var num_bars: Int
    var bar_area: Float64
    var y_start: Float64
    var z_start: Float64
    var y_end: Float64
    var z_end: Float64
    var y_center: Float64
    var z_center: Float64
    var radius: Float64
    var start_ang: Float64
    var end_ang: Float64
    var has_angles: Bool

    def __init__(out self):
        self.type = ""
        self.material = -1
        self.num_bars = 0
        self.bar_area = 0.0
        self.y_start = 0.0
        self.z_start = 0.0
        self.y_end = 0.0
        self.z_end = 0.0
        self.y_center = 0.0
        self.z_center = 0.0
        self.radius = 0.0
        self.start_ang = 0.0
        self.end_ang = 360.0
        self.has_angles = False


struct FiberInput(ImplicitlyCopyable, Movable):
    var y: Float64
    var z: Float64
    var area: Float64
    var material: Int
    var sectorial: Float64

    def __init__(out self):
        self.y = 0.0
        self.z = 0.0
        self.area = 0.0
        self.material = -1
        self.sectorial = 0.0


struct ShellLayerInput(ImplicitlyCopyable, Movable):
    var material: Int
    var thickness: Float64
    var reinforcement: Bool

    def __init__(out self):
        self.material = -1
        self.thickness = 0.0
        self.reinforcement = False


@fieldwise_init
struct ParallelComponentInput(ImplicitlyCopyable, Movable):
    var material: Int
    var factor: Float64


struct MaterialInput(ImplicitlyCopyable, Movable):
    var nd_material: Bool
    var id: Int
    var type: String

    var E: Float64
    var Fy: Float64
    var E0: Float64
    var b: Float64
    var fpc: Float64
    var epsc0: Float64
    var fpcu: Float64
    var epscu: Float64
    var R0: Float64
    var cR1: Float64
    var cR2: Float64
    var a1: Float64
    var a2: Float64
    var a3: Float64
    var a4: Float64
    var sigInit: Float64
    var rat: Float64
    var ft: Float64
    var Ets: Float64
    var fc: Float64
    var Es: Float64
    var nu: Float64
    var rho: Float64
    var thermal_isotropic: Optional[ThermalIsotropicDefinition]
    var asd_concrete: Optional[ASDConcrete3D]
    var concrete_damage: Optional[PlasticDamageConcrete]
    var j2: Optional[J2Definition]
    var j2_fiber: Optional[J2FiberDefinition]
    var ggmax: Optional[GGMaxDefinition]
    var linear_cap: Optional[LinearCapDefinition]
    var cap_plasticity: Optional[CapPlasticityDefinition]
    var asd_plastic: Optional[ASDVonMisesDefinition]
    var mcp: Optional[MCPDefinition]
    var rc_plane_stress: Optional[RCPlaneStressInput]
    var von_papa: Optional[VonPapaDamageDefinition]
    var concrete_mcft: Optional[ConcreteMcftDefinition]
    var uvc: Optional[UVCDefinition]
    var initial_nd: Optional[InitialNDMaterialInput]
    var composite_3d: Optional[Composite3DInput]
    var isotropic_3d: Bool
    var rotating_concrete: Optional[RotatingConcreteInput]
    var smeared_steel: Optional[SmearedSteelInput]
    var plane_stress_layers: List[ShellLayerInput]
    var bounding_cam_clay: Optional[BoundingCamClayDef]
    var cyc_liq_cp: Optional[CycLiqCPDef]
    var cyc_liq_cpsp: Optional[CycLiqCPSPDef]
    var pressure_dependent_elastic: Optional[PressureDependentElasticDef]
    var j2_cyclic_bounding_surface: Optional[J2CyclicBoundingSurfaceDef]
    var drucker_prager: Optional[DruckerPragerDefinition]
    var orthotropic: OrthotropicProperties
    var pm4sand: Optional[PM4SandDefinition]
    var manzari: Optional[ManzariParameters]
    var viscous_coefficient: Float64
    var elastic_negative_modulus: Optional[Float64]
    var viscous_exponent: Float64
    var pimy_index: Int
    var pdmy_index: Int
    var soil_dimensions: Int
    var base_material: Int
    var porous_bulk: Float64
    var porous_atmospheric: Float64
    var angle: Float64
    var gmod: Float64
    var contact_parameters: Array[Float64, 4]
    var uniaxial_values: Array[Float64, 24]
    var soil_type: Int
    var soil_ultimate: Float64
    var soil_disp50: Float64
    var soil_drag_or_suction: Float64
    var soil_dashpot: Float64
    var K: Float64
    var C: Float64
    var alpha: Float64
    var LGap: Float64
    var NM: Float64
    var RelTol: Float64
    var AbsTol: Float64
    var MaxHalf: Float64
    var fatigue_dmax: Float64
    var fatigue_slope: Float64
    var strain_min: Float64
    var strain_max: Float64
    var ka: Float64
    var kb: Float64
    var fbar: Float64
    var beta1: Float64
    var beta2: Float64
    var gamma: Float64

    var ent_a: Float64
    var ent_b: Float64
    var parallel_components: Optional[List[ParallelComponentInput]]
    var series_iterations: Int
    var series_tolerance: Float64
    var initial_offset: Float64
    var direct_uniaxial_def: UniMaterialDef
    var fsam: Optional[FSAMInput]

    var has_r0: Bool
    var has_cr1: Bool
    var has_cr2: Bool
    var has_a1: Bool
    var has_a2: Bool
    var has_a3: Bool
    var has_a4: Bool
    var has_siginit: Bool
    var has_rat: Bool
    var has_ft: Bool
    var has_ets: Bool

    @inline(.never)
    def __deinit__(deinit self):
        # Share field cleanup across the parser's error paths.
        pass

    def __init__(out self):
        self.nd_material = False
        self.id = -1
        self.type = ""
        self.E = 0.0
        self.Fy = 0.0
        self.E0 = 0.0
        self.b = 0.0
        self.fpc = 0.0
        self.epsc0 = 0.0
        self.fpcu = 0.0
        self.epscu = 0.0
        self.R0 = 0.0
        self.cR1 = 0.0
        self.cR2 = 0.0
        self.a1 = 0.0
        self.a2 = 0.0
        self.a3 = 0.0
        self.a4 = 0.0
        self.sigInit = 0.0
        self.rat = 0.0
        self.ft = 0.0
        self.Ets = 0.0
        self.fc = 0.0
        self.Es = 0.0
        self.nu = 0.0
        self.rho = 0.0
        self.thermal_isotropic = None
        self.asd_concrete = None
        self.concrete_damage = None
        self.j2 = None
        self.j2_fiber = None
        self.ggmax = None
        self.linear_cap = None
        self.cap_plasticity = None
        self.asd_plastic = None
        self.mcp = None
        self.rc_plane_stress = None
        self.von_papa = None
        self.concrete_mcft = None
        self.uvc = None
        self.initial_nd = None
        self.composite_3d = None
        self.isotropic_3d = False
        self.rotating_concrete = None
        self.smeared_steel = None
        self.plane_stress_layers = []
        self.bounding_cam_clay = None
        self.cyc_liq_cp = None
        self.cyc_liq_cpsp = None
        self.pressure_dependent_elastic = None
        self.j2_cyclic_bounding_surface = None
        self.drucker_prager = None
        self.orthotropic = OrthotropicProperties(fill=0.0)
        self.pm4sand = None
        self.manzari = None
        self.viscous_coefficient = 0.0
        self.elastic_negative_modulus = None
        self.viscous_exponent = VISCOUS_DEFAULT_EXPONENT
        self.pimy_index = -1
        self.pdmy_index = -1
        self.soil_dimensions = 0
        self.base_material = -1
        self.porous_bulk = 0.0
        self.porous_atmospheric = 101.0
        self.angle = 0.0
        self.gmod = 0.0
        self.contact_parameters = Array[Float64, 4](fill=0.0)
        self.uniaxial_values = Array[Float64, 24](fill=0.0)
        self.soil_type = 0
        self.soil_ultimate = 0.0
        self.soil_disp50 = 0.0
        self.soil_drag_or_suction = SOIL_DEFAULT_DRAG
        self.soil_dashpot = SOIL_DEFAULT_DASHPOT
        self.K = 0.0
        self.C = 0.0
        self.alpha = 1.0
        self.LGap = DAMPER_DEFAULT_GAP
        self.NM = DAMPER_DEFAULT_METHOD
        self.RelTol = DAMPER_DEFAULT_REL_TOL
        self.AbsTol = DAMPER_DEFAULT_ABS_TOL
        self.MaxHalf = DAMPER_DEFAULT_MAX_HALF
        self.fatigue_dmax = 1.0
        self.fatigue_slope = -0.458
        self.strain_min = -1.0e16
        self.strain_max = 1.0e16
        self.ka = 0.0
        self.kb = 0.0
        self.fbar = 0.0
        self.beta1 = 0.0
        self.beta2 = 0.0
        self.gamma = 0.0
        self.ent_a = ENT_DEFAULT_A
        self.ent_b = ENT_DEFAULT_B
        self.parallel_components = None
        self.series_iterations = 1
        self.series_tolerance = 1.0e-10
        self.initial_offset = 0.0
        self.direct_uniaxial_def = UniMaterialDef()
        self.fsam = None
        self.has_r0 = False
        self.has_cr1 = False
        self.has_cr2 = False
        self.has_a1 = False
        self.has_a2 = False
        self.has_a3 = False
        self.has_a4 = False
        self.has_siginit = False
        self.has_rat = False
        self.has_ft = False
        self.has_ets = False

    def __init__(out self, *, copy: Self):
        self.nd_material = copy.nd_material
        self.id = copy.id
        self.type = copy.type
        self.E = copy.E
        self.Fy = copy.Fy
        self.E0 = copy.E0
        self.b = copy.b
        self.fpc = copy.fpc
        self.epsc0 = copy.epsc0
        self.fpcu = copy.fpcu
        self.epscu = copy.epscu
        self.R0 = copy.R0
        self.cR1 = copy.cR1
        self.cR2 = copy.cR2
        self.a1 = copy.a1
        self.a2 = copy.a2
        self.a3 = copy.a3
        self.a4 = copy.a4
        self.sigInit = copy.sigInit
        self.rat = copy.rat
        self.ft = copy.ft
        self.Ets = copy.Ets
        self.fc = copy.fc
        self.Es = copy.Es
        self.nu = copy.nu
        self.rho = copy.rho
        self.thermal_isotropic = copy.thermal_isotropic
        self.asd_concrete = copy.asd_concrete
        self.concrete_damage = copy.concrete_damage
        self.j2 = copy.j2
        self.j2_fiber = copy.j2_fiber
        self.ggmax = copy.ggmax
        self.linear_cap = copy.linear_cap
        self.cap_plasticity = copy.cap_plasticity
        self.asd_plastic = copy.asd_plastic
        self.mcp = copy.mcp
        self.rc_plane_stress = copy.rc_plane_stress
        self.von_papa = copy.von_papa
        self.concrete_mcft = copy.concrete_mcft
        self.uvc = copy.uvc
        self.initial_nd = copy.initial_nd
        self.composite_3d = copy.composite_3d.copy()
        self.isotropic_3d = copy.isotropic_3d
        self.rotating_concrete = copy.rotating_concrete
        self.smeared_steel = copy.smeared_steel
        self.plane_stress_layers = copy.plane_stress_layers.copy()
        self.bounding_cam_clay = copy.bounding_cam_clay
        self.cyc_liq_cp = copy.cyc_liq_cp
        self.cyc_liq_cpsp = copy.cyc_liq_cpsp
        self.pressure_dependent_elastic = copy.pressure_dependent_elastic
        self.j2_cyclic_bounding_surface = copy.j2_cyclic_bounding_surface
        self.drucker_prager = copy.drucker_prager
        self.orthotropic = copy.orthotropic.copy()
        self.pm4sand = copy.pm4sand
        self.manzari = copy.manzari
        self.viscous_coefficient = copy.viscous_coefficient
        self.elastic_negative_modulus = copy.elastic_negative_modulus
        self.viscous_exponent = copy.viscous_exponent
        self.pimy_index = copy.pimy_index
        self.pdmy_index = copy.pdmy_index
        self.soil_dimensions = copy.soil_dimensions
        self.base_material = copy.base_material
        self.porous_bulk = copy.porous_bulk
        self.porous_atmospheric = copy.porous_atmospheric
        self.angle = copy.angle
        self.gmod = copy.gmod
        self.contact_parameters = copy.contact_parameters.copy()
        self.uniaxial_values = copy.uniaxial_values.copy()
        self.soil_type = copy.soil_type
        self.soil_ultimate = copy.soil_ultimate
        self.soil_disp50 = copy.soil_disp50
        self.soil_drag_or_suction = copy.soil_drag_or_suction
        self.soil_dashpot = copy.soil_dashpot
        self.K = copy.K
        self.C = copy.C
        self.alpha = copy.alpha
        self.LGap = copy.LGap
        self.NM = copy.NM
        self.RelTol = copy.RelTol
        self.AbsTol = copy.AbsTol
        self.MaxHalf = copy.MaxHalf
        self.fatigue_dmax = copy.fatigue_dmax
        self.fatigue_slope = copy.fatigue_slope
        self.strain_min = copy.strain_min
        self.strain_max = copy.strain_max
        self.ka = copy.ka
        self.kb = copy.kb
        self.fbar = copy.fbar
        self.beta1 = copy.beta1
        self.beta2 = copy.beta2
        self.gamma = copy.gamma
        self.ent_a = copy.ent_a
        self.ent_b = copy.ent_b
        self.parallel_components = copy.parallel_components.copy()
        self.series_iterations = copy.series_iterations
        self.series_tolerance = copy.series_tolerance
        self.initial_offset = copy.initial_offset
        self.direct_uniaxial_def = copy.direct_uniaxial_def
        self.fsam = copy.fsam
        self.has_r0 = copy.has_r0
        self.has_cr1 = copy.has_cr1
        self.has_cr2 = copy.has_cr2
        self.has_a1 = copy.has_a1
        self.has_a2 = copy.has_a2
        self.has_a3 = copy.has_a3
        self.has_a4 = copy.has_a4
        self.has_siginit = copy.has_siginit
        self.has_rat = copy.has_rat
        self.has_ft = copy.has_ft
        self.has_ets = copy.has_ets


struct ElementInput(Copyable, Movable):
    var id: Int
    var type: String
    var type_tag: Int
    var geom_tag: Int
    var node_count: Int
    var node_1: Int
    var node_2: Int
    var node_3: Int
    var node_4: Int
    var solid_extra_nodes: Optional[List[Int]]
    var node_index_1: Int
    var node_index_2: Int
    var node_index_3: Int
    var node_index_4: Int
    var extra_nodes: Array[Int, 5]
    var extra_node_indices: Array[Int, 5]
    var section: Int
    var warping_constant: Float64
    var material: Int
    var material_count: Int
    var material_1: Int
    var material_2: Int
    var material_3: Int
    var material_4: Int
    var material_5: Int
    var material_6: Int
    var inelastic_ys_beam: Optional[InelasticYSBeamProperties]
    var beam_section_tags: List[Int]
    var gradient_sections: List[Int]
    var gradient_beam: Optional[Tuple[Float64, Bool, Int, Float64, Float64]]
    var pfem: Optional[PFEMTriangleProperties]
    var wave_properties: Optional[ViscousBoundary3DProperties]
    var acoustic: Optional[AcousticProperties]
    var acoustic_matrices: Optional[AcousticMatrices]
    var adapter: Optional[AdapterProperties]
    var pipe: Optional[PipeElementData]
    var actuator: Optional[Tuple[Int, Bool, Float64]]
    var truss_aux: Optional[Tuple[Int, Int]]
    # Runtime offsets established by Truss::setDomain when refreshing a live domain.
    var truss_material_override: Optional[UniMaterialDef]
    var truss_use_initial_displacement: Bool
    var truss_initial_displacement: SIMD[DType.float64, 4]
    var truss_reference_shift: SIMD[DType.float64, 4]
    var truss_geometry_refreshed: Bool
    var n4_biaxial: List[N4BiaxialGeometry]
    var link_reduced_1d: Bool
    var link_matrix: List[Float64]
    var link_damping: List[Float64]
    var tpb_properties: List[Float64]
    var spring_materials: List[Int]
    var component_offsets: SIMD[DType.float64, 4]
    var component_hinges: Optional[Tuple[Float64, Float64]]
    var axial_equilibrium: Optional[Tuple[Float64, Int]]
    var vertical_gate: Optional[Tuple[Int, Float64]]
    var gnl_beam: Optional[Tuple[Float64, Float64, Bool]]
    var component_stiffness: Optional[Tuple[Float64, Float64]]
    var spring_count: Int
    var py_macro: Optional[PyMacroParameters]
    var spring_limit: Float64
    var spring_diameter: Float64
    var spring_lambda: Float64
    var has_viscous_material: Bool
    var damp_material_count: Int
    var damp_material_1: Int
    var damp_material_2: Int
    var damp_material_3: Int
    var damp_material_4: Int
    var damp_material_5: Int
    var damp_material_6: Int
    var damping_tag: Int
    var dir_count: Int
    var dir_1: Int
    var dir_2: Int
    var dir_3: Int
    var dir_4: Int
    var dir_5: Int
    var dir_6: Int
    var joint_center: Int
    var joint_center_fix: Int
    var joint_large_displacement: Int
    var masonry_panel: Optional[MasonryPanel]
    var masonry_width_ratio: Float64
    var masonry_central_fraction: Float64
    var lehigh_joint: Optional[LehighJointGeometry]
    var joint_materials: List[Int]
    var joint_damage: List[Optional[Joint2DDamageDef]]
    var joint_height_factor: Float64
    var joint_width_factor: Float64
    var mefi_widths: List[Float64]
    var interaction_sections: List[Int]
    var interaction_rotation_center: Float64
    var interaction_offset: SIMD[DType.float64, 2]
    var mefi_sections: List[Int]
    var end_contact: Optional[EndContactProperties]
    var kikuchi: Optional[KikuchiOptions]
    var rocking: Optional[RockingProperties]
    var tubular_joint: Optional[TubularJointProperties]
    var overlay_betas: Array[Float64, 4]
    var feap_modulus: Float64
    var area: Float64
    var thickness: Float64
    var formulation: String
    var geom_transf: String
    var geom_transf_id: Int
    var has_geom_vecxz: Bool
    var geom_vecxz_1: Float64
    var geom_vecxz_2: Float64
    var geom_vecxz_3: Float64
    var integration: String
    var num_int_pts: Int
    var cbdi: CbdiSettings
    var force_beam_iterations: Tuple[Int, Float64]
    var sensitivity_beam_section: Int
    var thermal_beam: Bool
    var disp_asym_center: Optional[SIMD[DType.float64, 2]]
    var rho: Float64
    var use_cmass: Bool
    var shell_reduced: Bool
    var shell_nonlinear_drilling: Bool
    var shell_local_x: Array[Float64, 3]
    var shell_eas: Bool
    var shell_drilling_stab: Float64
    var quad_pressure: Float64
    var quad_density: Float64
    var quad_body_x: Float64
    var quad_body_y: Float64
    var up_side_pressure: StaticTuple[Float64, 4]
    var pml_3d_properties: Optional[PML3DProperties]
    var pml_history: PMLHistoryProperties
    var pml_dofs: Optional[List[Int]]
    var pml_properties: Optional[PMLProperties]
    var asd_boundary_flags: String
    var asd_boundary: Optional[ASDAbsorbingParameters]
    var lysmer_triangle: Optional[LysmerTriangleParameters]
    var up_bulk: Float64
    var up_lumped_mass: Bool
    var up_perm_x: Float64
    var up_perm_y: Float64
    var up_perm_z: Float64
    var up_void_ratio: Float64
    var up_stabilization: Float64
    var up_body_z: Float64
    var continuum_body_z: Float64
    var contact_gap_tol: Float64
    var contact_force_tol: Float64
    var contact_initial: Bool
    var generic_copy_source: Int
    var rocking_bc: Optional[RockingBCParameters]
    var beam_gt: Optional[BeamGTParameters]
    var wheel_rail: Optional[WheelRailParameters]
    var quad_beam_embed: Optional[Tuple[Float64, Float64, Float64, Float64]]
    var contact_normal_stiffness: Float64
    var contact_tangential_stiffness: Float64
    var impact_normal: Optional[Tuple[Float64, Float64, Float64]]
    var contact_friction_ratio: Float64
    var contact_normal_x: Float64
    var contact_normal_y: Float64
    var contact_normal_z: Float64
    var contact_implex: Bool
    var embedded_rotations: Bool
    var embedded_pressure: Bool
    var embedded_penalty: Float64
    var embedded_pressure_penalty: Float64
    var pile_toe_radius: Float64
    var pile_toe_subgrade: Float64
    var contact_secondary_count: Int
    var contact_secondary_dof: Int
    var contact_primary_dof: Int
    var contact_direction: Int
    var contact_cohesion: Float64
    var contact_origin_x: Float64
    var contact_origin_y: Float64
    var element_mass: Float64
    var exclude_frame_rayleigh: Bool
    var ignore_beam_point_load: Bool
    var do_rayleigh: Bool
    var has_orient_x: Bool
    var orient_x_1: Float64
    var orient_x_2: Float64
    var orient_x_3: Float64
    var has_orient_y: Bool
    var orient_y_1: Float64
    var orient_y_2: Float64
    var orient_y_3: Float64
    var has_pdelta: Bool
    var pdelta_1: Float64
    var pdelta_2: Float64
    var pdelta_3: Float64
    var pdelta_4: Float64
    var cable: CatenaryCable
    var bearing: BearingLaw
    var fp_ptv: Optional[FPPTVParameters]
    var tfp: Optional[TFPParameters]
    var bouc_wen_mod: Optional[ModifiedBoucWenParameters]
    var friction: FrictionModel
    var triple_pendulum: TriplePendulumParameters
    var pendulum_friction: List[FrictionModel]
    var rubber_bearing: List[RubberBearingParameters]
    var yamamoto_hdr: Optional[YamamotoBiaxialHDR]
    var multi_fp: List[MultiFP2dParameters]
    var wall: MVLEMGeometry
    var wall3d: List[MVLEM3DGeometry]
    var wall3d_thickness_modifier: Float64
    var wall3d_poisson: Float64
    var wall3d_modulus: Float64
    var wall_internal_node_start: Int
    var has_shear_dist: Bool
    var shear_dist_1: Float64
    var shear_dist_2: Float64
    var uniform_load_wy: Float64
    var uniform_load_wx: Float64
    var dof_count: Int
    var dof_1: Int
    var dof_2: Int
    var dof_3: Int
    var dof_4: Int
    var dof_5: Int
    var dof_6: Int
    var dof_7: Int
    var dof_8: Int
    var dof_9: Int
    var dof_10: Int
    var dof_11: Int
    var dof_12: Int
    var dof_13: Int
    var dof_14: Int
    var dof_15: Int
    var dof_16: Int
    var dof_17: Int
    var dof_18: Int
    var dof_19: Int
    var dof_20: Int
    var dof_21: Int
    var dof_22: Int
    var dof_23: Int
    var dof_24: Int
    var interface_stiffness: Optional[List[Float64]]
    var interface_material_points: List[InterfaceMaterialPoint]
    var iga_shell: Optional[IGAShellInput]
    var variable_dofs: Optional[List[Int]]
    var extra_dofs: Array[Int, 8]

    @inline(.never)
    def __deinit__(deinit self):
        # Share field cleanup across parser and builder error paths.
        pass

    def __init__(out self):
        self.id = 0
        self.type = ""
        self.type_tag = ElementTypeTag.Unknown
        self.geom_tag = GeomTransfTag.Unknown
        self.node_count = 0
        self.node_1 = -1
        self.node_2 = -1
        self.node_3 = -1
        self.node_4 = -1
        self.solid_extra_nodes = None
        self.node_index_1 = -1
        self.node_index_2 = -1
        self.node_index_3 = -1
        self.node_index_4 = -1
        self.extra_nodes = Array[Int, 5](fill=-1)
        self.extra_node_indices = Array[Int, 5](fill=-1)
        self.section = -1
        self.warping_constant = 0.0
        self.material = -1
        self.material_count = 0
        self.material_1 = -1
        self.material_2 = -1
        self.material_3 = -1
        self.material_4 = -1
        self.material_5 = -1
        self.material_6 = -1
        self.inelastic_ys_beam = None
        self.beam_section_tags = []
        self.gradient_sections = []
        self.gradient_beam = None
        self.pfem = None
        self.wave_properties = None
        self.acoustic = None
        self.acoustic_matrices = None
        self.pipe = None
        self.adapter = None
        self.actuator = None
        self.truss_aux = None
        self.truss_material_override = None
        self.truss_use_initial_displacement = True
        self.truss_initial_displacement = 0.0
        self.truss_reference_shift = 0.0
        self.truss_geometry_refreshed = False
        self.n4_biaxial = []
        self.link_reduced_1d = False
        self.link_matrix = []
        self.link_damping = []
        self.tpb_properties = []
        self.spring_materials = []
        self.component_offsets = SIMD[DType.float64, 4](0.0)
        self.component_hinges = None
        self.axial_equilibrium = None
        self.vertical_gate = None
        self.gnl_beam = None
        self.component_stiffness = None
        self.spring_count = 0
        self.py_macro = None
        self.spring_limit = 0.0
        self.spring_diameter = 0.0
        self.spring_lambda = -1.0
        self.has_viscous_material = False
        self.damp_material_count = 0
        self.damp_material_1 = -1
        self.damp_material_2 = -1
        self.damp_material_3 = -1
        self.damp_material_4 = -1
        self.damp_material_5 = -1
        self.damp_material_6 = -1
        self.damping_tag = -1
        self.dir_count = 0
        self.dir_1 = 0
        self.dir_2 = 0
        self.dir_3 = 0
        self.dir_4 = 0
        self.dir_5 = 0
        self.dir_6 = 0
        self.joint_center = -1
        self.joint_center_fix = 0
        self.joint_large_displacement = 0
        self.masonry_panel = None
        self.masonry_width_ratio = 0.0
        self.masonry_central_fraction = 0.0
        self.lehigh_joint = None
        self.joint_materials = []
        self.joint_damage = []
        self.joint_height_factor = 1.0
        self.joint_width_factor = 1.0
        self.mefi_widths = []
        self.interaction_sections = []
        self.interaction_rotation_center = 0.0
        self.interaction_offset = SIMD[DType.float64, 2](0.0)
        self.mefi_sections = []
        self.end_contact = None
        self.kikuchi = None
        self.rocking = None
        self.tubular_joint = None
        self.overlay_betas = Array[Float64, 4](fill=0.0)
        self.feap_modulus = 0.0
        self.area = 0.0
        self.thickness = 0.0
        self.formulation = "PlaneStress"
        self.geom_transf = "Linear"
        self.geom_transf_id = -1
        self.has_geom_vecxz = False
        self.geom_vecxz_1 = 0.0
        self.geom_vecxz_2 = 0.0
        self.geom_vecxz_3 = 0.0
        self.integration = "Lobatto"
        self.cbdi = CbdiSettings(0, 0.0)
        self.force_beam_iterations = (10, 1.0e-12)
        self.sensitivity_beam_section = -1
        self.thermal_beam = False
        self.disp_asym_center = None
        self.num_int_pts = 3
        self.rho = 0.0
        self.use_cmass = False
        self.shell_reduced = False
        self.shell_nonlinear_drilling = False
        self.shell_local_x = Array[Float64, 3](fill=0.0)
        self.shell_eas = True
        self.shell_drilling_stab = 0.01
        self.quad_pressure = 0.0
        self.quad_density = 0.0
        self.quad_body_x = 0.0
        self.quad_body_y = 0.0
        self.up_side_pressure = StaticTuple[Float64, 4](fill=0.0)
        self.pml_3d_properties = None
        self.pml_history = PMLHistoryProperties(fill=0.0)
        self.pml_dofs = None
        self.pml_properties = None
        self.asd_boundary_flags = ""
        self.asd_boundary = None
        self.lysmer_triangle = None
        self.up_bulk = 0.0
        self.up_lumped_mass = False
        self.up_perm_x = 0.0
        self.up_perm_y = 0.0
        self.up_perm_z = 0.0
        self.up_void_ratio = 0.0
        self.up_stabilization = 0.0
        self.up_body_z = 0.0
        self.continuum_body_z = 0.0
        self.contact_gap_tol = 0.0
        self.contact_force_tol = 0.0
        self.contact_initial = True
        self.generic_copy_source = -1
        self.rocking_bc = None
        self.beam_gt = None
        self.wheel_rail = None
        self.quad_beam_embed = None
        self.contact_normal_stiffness = 0.0
        self.contact_tangential_stiffness = 0.0
        self.impact_normal = None
        self.contact_friction_ratio = 0.0
        self.contact_normal_x = 0.0
        self.contact_normal_y = 0.0
        self.contact_normal_z = 0.0
        self.contact_implex = False
        self.embedded_rotations = False
        self.embedded_pressure = False
        self.embedded_penalty = 1.0e18
        self.embedded_pressure_penalty = 1.0e18
        self.pile_toe_radius = 0.0
        self.pile_toe_subgrade = 0.0
        self.contact_secondary_count = 0
        self.contact_secondary_dof = 2
        self.contact_primary_dof = 2
        self.contact_direction = 0
        self.contact_cohesion = 0.0
        self.contact_origin_x = 0.0
        self.contact_origin_y = 0.0
        self.element_mass = 0.0
        self.exclude_frame_rayleigh = False
        self.ignore_beam_point_load = False
        self.do_rayleigh = False
        self.has_orient_x = False
        self.orient_x_1 = 0.0
        self.orient_x_2 = 0.0
        self.orient_x_3 = 0.0
        self.has_orient_y = False
        self.orient_y_1 = 0.0
        self.orient_y_2 = 0.0
        self.orient_y_3 = 0.0
        self.has_pdelta = False
        self.pdelta_1 = 0.0
        self.pdelta_2 = 0.0
        self.pdelta_3 = 0.0
        self.pdelta_4 = 0.0
        self.cable = CatenaryCable()
        self.bearing = BearingLaw()
        self.fp_ptv = None
        self.tfp = None
        self.bouc_wen_mod = None
        self.friction = FrictionModel()
        self.triple_pendulum = TriplePendulumParameters()
        self.pendulum_friction = []
        self.rubber_bearing = []
        self.yamamoto_hdr = None
        self.multi_fp = []
        self.wall = MVLEMGeometry()
        self.wall3d = []
        self.wall3d_thickness_modifier = 0.63
        self.wall3d_poisson = 0.25
        self.wall3d_modulus = 0.0
        self.wall_internal_node_start = -1
        self.has_shear_dist = False
        self.shear_dist_1 = 0.5
        self.shear_dist_2 = 0.5
        self.uniform_load_wy = 0.0
        self.uniform_load_wx = 0.0
        self.dof_count = 0
        self.dof_1 = -1
        self.dof_2 = -1
        self.dof_3 = -1
        self.dof_4 = -1
        self.dof_5 = -1
        self.dof_6 = -1
        self.dof_7 = -1
        self.dof_8 = -1
        self.dof_9 = -1
        self.dof_10 = -1
        self.dof_11 = -1
        self.dof_12 = -1
        self.dof_13 = -1
        self.dof_14 = -1
        self.dof_15 = -1
        self.dof_16 = -1
        self.dof_17 = -1
        self.dof_18 = -1
        self.dof_19 = -1
        self.dof_20 = -1
        self.dof_21 = -1
        self.dof_22 = -1
        self.dof_23 = -1
        self.dof_24 = -1
        self.interface_stiffness = None
        self.interface_material_points = []
        self.iga_shell = None
        self.variable_dofs = None
        self.extra_dofs = Array[Int, 8](fill=-1)

    def uses_elastic_force_compatibility(self, section: SectionInput) -> Bool:
        return (
            self.type_tag == ElementTypeTag.ForceBeamColumn2d
            and section.type == "ElasticSection2d"
            and self.geom_tag == GeomTransfTag.Linear
            and self.integration == "Lobatto"
            and 2 <= self.num_int_pts <= 10
            and not self.cbdi.enabled()
            and not section.elastic_force
            and not section.mixed_elastic
            and not section.mixed_geom_nonlinear
            and section.mixed_point_count == 0
            and not section.hinge_radau.is_defined()
            and not section.bending_z
            and section.shear_rigidity_y == 0.0
            and section.E > 0.0
            and section.A > 0.0
            and section.I > 0.0
        )

    def brick_up_midside_dof(self, index: Int) -> Int:
        var midside = index - 32
        var node = self.solid_extra_nodes.value()[4 + midside // 3]
        return 4 * node + midside % 3


struct ElementLoadInput(ImplicitlyCopyable, Movable):
    var element: Int
    var type: String
    var type_tag: Int
    var wy: Float64
    var wz: Float64
    var wx: Float64
    var py: Float64
    var pz: Float64
    var px: Float64
    var x: Float64
    var thermal: ThermalProfile2d
    var thermal_history: Optional[ThermalShellHistory]

    def __init__(
        out self,
        element: Int,
        type: String,
        type_tag: Int,
        wy: Float64,
        wz: Float64,
        wx: Float64,
        py: Float64,
        pz: Float64,
        px: Float64,
        x: Float64,
    ):
        self.element = element
        self.type = type
        self.type_tag = type_tag
        self.wy = wy
        self.wz = wz
        self.wx = wx
        self.py = py
        self.pz = pz
        self.px = px
        self.x = x
        self.thermal = ThermalProfile2d()
        self.thermal_history = None


struct NodalLoadInput(ImplicitlyCopyable, Movable):
    var node: Int
    var dof: Int
    var value: Float64

    def __init__(out self, node: Int, dof: Int, value: Float64):
        self.node = node
        self.dof = dof
        self.value = value


struct MassInput(ImplicitlyCopyable, Movable):
    var node: Int
    var dof: Int
    var value: Float64

    def __init__(out self, node: Int, dof: Int, value: Float64):
        self.node = node
        self.dof = dof
        self.value = value


@fieldwise_init
struct SupportMotionInput(ImplicitlyCopyable, Movable):
    var node: Int
    var dof: Int
    var time_series: Int
    var velocity_series: Int
    var acceleration_series: Int
    var factor: Float64


@fieldwise_init
struct PatternDisplacementInput(ImplicitlyCopyable, Movable):
    var node: Int
    var dof: Int
    var time_series: Int
    var value: Float64


struct StaticSensitivityParameter(ImplicitlyCopyable, Movable):
    var tag: Int
    var beam_section_properties: List[Tuple[Int, String]]
    var beam_material_properties: List[Tuple[Int, String]]
    var coordinate: Optional[Tuple[Int, Int]]
    var nodal_load: Optional[Tuple[Int, Int]]

    def __init__(out self, tag: Int):
        self.tag = tag
        self.beam_section_properties = []
        self.beam_material_properties = []
        self.coordinate = None
        self.nodal_load = None

    def __init__(out self, *, copy: Self):
        self.tag = copy.tag
        self.beam_section_properties = copy.beam_section_properties.copy()
        self.beam_material_properties = copy.beam_material_properties.copy()
        self.coordinate = copy.coordinate
        self.nodal_load = copy.nodal_load


struct AnalysisConstraintsInput(ImplicitlyCopyable, Movable):
    var modal_damping_matrix: Bool
    var modal_damping: List[Float64]
    var modal_damping_num_modes: Int
    var support_motions: List[SupportMotionInput]
    var impose_support_displacements: Bool
    var support_displacement_count: Int
    var pattern_displacements: List[PatternDisplacementInput]
    var released_fixities: List[Tuple[Int, Int]]
    var static_sensitivity_parameters: List[StaticSensitivityParameter]

    def __init__(out self):
        self.modal_damping_matrix = True
        self.modal_damping = []
        self.modal_damping_num_modes = -1
        self.support_motions = []
        self.impose_support_displacements = False
        self.support_displacement_count = -1
        self.pattern_displacements = []
        self.released_fixities = []
        self.static_sensitivity_parameters = []

    def __init__(out self, *, copy: Self):
        self.modal_damping_matrix = copy.modal_damping_matrix
        self.modal_damping = copy.modal_damping.copy()
        self.modal_damping_num_modes = copy.modal_damping_num_modes
        self.support_motions = copy.support_motions.copy()
        self.impose_support_displacements = copy.impose_support_displacements
        self.support_displacement_count = copy.support_displacement_count
        self.pattern_displacements = copy.pattern_displacements.copy()
        self.released_fixities = copy.released_fixities.copy()
        self.static_sensitivity_parameters = copy.static_sensitivity_parameters.copy()


@fieldwise_init
struct AutoConstraintOptions(ImplicitlyCopyable, Movable):
    var user_penalty: Optional[Float64]
    var orders_of_magnitude: Float64
    var verbose: Bool


struct AnalysisInput(ImplicitlyCopyable, Movable):
    var supplemental: AnalysisConstraintsInput
    var gpu_requested: Bool
    var type: String
    var type_tag: Int
    var constraints: String
    var constraints_tag: Int
    var tcl_static_plain_handler: Bool
    var penalty_sp: Float64
    var penalty_mp: Float64
    var auto_constraints: AutoConstraintOptions
    var lagrange_sp: Float64
    var lagrange_mp: Float64
    var numberer_tag: Int
    var steps: Int
    var num_modes: Int
    var standard_eigen: Bool
    var largest_eigen: Bool
    var rocking_arpack: Bool
    var arpack_selection: Bool
    var full_gen_lapack: Bool
    var force_beam_mode: String
    var force_beam_mode_tag: Int
    var system: String
    var system_tag: Int
    var system_options_serialized: String
    var superlu_prefer_symmetric: Bool
    var superlu_enable_pivot: Bool
    var superlu_np_row: Int
    var superlu_np_col: Int
    var superlu_perm_spec: Int
    var umfpack_factor_once: Bool
    var umfpack_print_time: Bool
    var umfpack_lvalue_fact: Int
    var sparse_sym_ordering: Int
    var band_threshold: Int
    var dt: Float64
    var variable_time_step: Optional[VariableTimeStep]
    var start_time: Float64
    var has_start_time: Bool
    var creep_enabled: Bool
    var algorithm: String
    var algorithm_tag: Int
    var max_iters: Int
    var tol: Float64
    var test_type: String
    var test_type_tag: Int
    var test_options: ConvergenceTestOptions
    var step_retry_enabled: Bool
    var step_retry_restore_primary_after_success: Bool
    var step_retry_continue_after_failure: Bool
    var step_retry_continue_target_disp: Float64
    var step_retry_continue_max_steps: Int
    var has_solver_chain_override: Bool
    var solver_chain_offset: Int
    var solver_chain_count: Int
    var integrator_type: String
    var integrator_tag: Int
    var displacement_limit: Optional[Float64]
    var integrator_gamma: Float64
    var integrator_beta: Float64
    var integrator_form: String
    var integrator_alpha_f: Float64
    var integrator_alpha_m: Float64
    var integrator_theta: Float64
    var integrator_euler_option: Int
    var integrator_update_element_disp: Bool
    var integrator_initial_tangent: Bool
    var integrator_signed_bounds: Bool
    var integrator_num_iter: Int
    var has_integrator_num_iter: Bool
    var integrator_step: Float64
    var has_integrator_step: Bool
    var integrator_min_step: Float64
    var has_integrator_min_step: Bool
    var integrator_max_step: Float64
    var has_integrator_max_step: Bool
    var integrator_node: Int
    var integrator_dof: Int
    var integrator_cutback: Float64
    var integrator_max_cutbacks: Int
    var integrator_min_du: Float64
    var has_integrator_min_du: Bool
    var integrator_max_du: Float64
    var has_integrator_max_du: Bool
    var has_integrator_du: Bool
    var integrator_du: Float64
    var hs_constraint: HSConstraint
    var arc_length: ArcLength
    var min_unbal_disp_norm: MinUnbalDispNorm
    var eq_path: EQPath
    var integrator_targets_offset: Int
    var integrator_targets_count: Int

    def __init__(out self):
        self.gpu_requested = False
        self.type = "static_linear"
        self.type_tag = AnalysisTypeTag.StaticLinear
        self.constraints = "Plain"
        self.constraints_tag = ConstraintHandlerTag.Plain
        self.tcl_static_plain_handler = False
        self.penalty_sp = 0.0
        self.penalty_mp = 0.0
        self.auto_constraints = AutoConstraintOptions(None, 3.0, False)
        self.lagrange_sp = 1.0
        self.lagrange_mp = 1.0
        self.supplemental = AnalysisConstraintsInput()
        self.numberer_tag = NumbererTag.Unknown
        self.steps = 1
        self.num_modes = 0
        self.standard_eigen = False
        self.largest_eigen = False
        self.rocking_arpack = False
        self.arpack_selection = True
        self.full_gen_lapack = False
        self.force_beam_mode = "auto"
        self.force_beam_mode_tag = ForceBeamModeTag.Auto
        self.system = "BandGeneral"
        self.system_tag = AnalysisSystemTag.BandGeneral
        self.system_options_serialized = ""
        self.superlu_prefer_symmetric = False
        self.superlu_enable_pivot = False
        self.superlu_np_row = -1
        self.superlu_np_col = -1
        self.superlu_perm_spec = -1
        self.umfpack_factor_once = False
        self.umfpack_print_time = False
        self.umfpack_lvalue_fact = -1
        self.sparse_sym_ordering = 0
        self.band_threshold = 128
        self.dt = 0.0
        self.variable_time_step = None
        self.start_time = 0.0
        self.has_start_time = False
        self.creep_enabled = False
        self.algorithm = "Newton"
        self.algorithm_tag = AnalysisAlgorithmTag.Newton
        self.max_iters = 20
        self.tol = 1.0e-10
        self.test_type = "NormUnbalance"
        self.test_type_tag = NonlinearTestTypeTag.NormUnbalance
        self.test_options = ConvergenceTestOptions(2, 0)
        self.step_retry_enabled = False
        self.step_retry_restore_primary_after_success = True
        self.step_retry_continue_after_failure = False
        self.step_retry_continue_target_disp = 0.0
        self.step_retry_continue_max_steps = 0
        self.has_solver_chain_override = False
        self.solver_chain_offset = 0
        self.solver_chain_count = 0
        self.integrator_type = ""
        self.integrator_tag = IntegratorTypeTag.Unknown
        self.displacement_limit = None
        self.integrator_gamma = 0.5
        self.integrator_beta = 0.25
        self.integrator_form = "D"
        self.integrator_alpha_f = 1.0
        self.integrator_alpha_m = 1.0
        self.integrator_theta = 1.0
        self.integrator_euler_option = 0
        self.integrator_update_element_disp = False
        self.integrator_initial_tangent = False
        self.integrator_signed_bounds = False
        self.integrator_num_iter = 1
        self.has_integrator_num_iter = False
        self.integrator_step = 1.0
        self.has_integrator_step = False
        self.integrator_min_step = 1.0
        self.has_integrator_min_step = False
        self.integrator_max_step = 1.0
        self.has_integrator_max_step = False
        self.integrator_node = -1
        self.integrator_dof = -1
        self.integrator_cutback = 0.5
        self.integrator_max_cutbacks = 8
        self.integrator_min_du = 1.0e-10
        self.has_integrator_min_du = False
        self.integrator_max_du = 0.0
        self.has_integrator_max_du = False
        self.has_integrator_du = False
        self.integrator_du = 0.0
        self.hs_constraint = HSConstraint()
        self.arc_length = ArcLength()
        self.min_unbal_disp_norm = MinUnbalDispNorm()
        self.eq_path = EQPath()
        self.integrator_targets_offset = 0
        self.integrator_targets_count = 0

    def diagonal_lumped(self) -> Bool:
        return self.system == "Diagonal" and self.system_options_serialized in ["lumped", "-lumped"]


struct SolverAttemptInput(ImplicitlyCopyable, Movable):
    var algorithm: String
    var algorithm_tag: Int
    var broyden_count: Int
    var line_search: LineSearchOptions
    var acceleration: AccelerationOptions
    var krylov_max_dim: Int
    var test_type: String
    var test_type_tag: Int
    var test_options: ConvergenceTestOptions
    var max_iters: Int
    var tol: Float64

    def __init__(out self):
        self.algorithm = ""
        self.algorithm_tag = AnalysisAlgorithmTag.Unknown
        self.broyden_count = 0
        self.line_search = LineSearchOptions(
            LineSearchKind.InitialInterpolated, 0.8, 10, 0.1, 10.0, 1
        )
        self.acceleration = AccelerationOptions()
        self.krylov_max_dim = 0
        self.test_type = "NormUnbalance"
        self.test_type_tag = NonlinearTestTypeTag.NormUnbalance
        self.test_options = ConvergenceTestOptions(2, 0)
        self.max_iters = 20
        self.tol = 1.0e-10


@fieldwise_init
struct EquationConstraintInput(Copyable, Movable):
    var node: Int
    var dof: Int
    var retained: List[Tuple[Int, Int, Float64]]


struct MPConstraintInput(ImplicitlyCopyable, Movable):
    var public_tag: Int
    var retained_dofs: SIMD[DType.int, 8]
    var type: String
    var retained_node: Int
    var constrained_node: Int
    var dof_count: Int
    var dof_1: Int
    var dof_2: Int
    var dof_3: Int
    var dof_4: Int
    var dof_5: Int
    var dof_6: Int
    # Preserve the canonical rigidDiaphragm JSON shape in a fixed-size
    # allocation-light form for later loader/runtime phases.
    var rigid_perp_dirn: Int
    var rigid_constrained_dof_count: Int
    var rigid_constrained_dof_1: Int
    var rigid_constrained_dof_2: Int
    var rigid_constrained_dof_3: Int
    var rigid_retained_dof_count: Int
    var rigid_retained_dof_1: Int
    var rigid_retained_dof_2: Int
    var rigid_retained_dof_3: Int
    var rigid_matrix_row_count: Int
    var rigid_matrix_col_count: Int
    var rigid_matrix_11: Float64
    var rigid_matrix_12: Float64
    var rigid_matrix_13: Float64
    var rigid_matrix_21: Float64
    var rigid_matrix_22: Float64
    var rigid_matrix_23: Float64
    var rigid_matrix_31: Float64
    var rigid_matrix_32: Float64
    var rigid_matrix_33: Float64
    var joint_rotation_node: Int
    var rigid_dx: Float64
    var rigid_dy: Float64
    var rigid_dz: Float64

    def __init__(out self):
        self.public_tag = -1
        self.type = ""
        self.retained_node = -1
        self.constrained_node = -1
        self.dof_count = 0
        self.dof_1 = 0
        self.dof_2 = 0
        self.dof_3 = 0
        self.dof_4 = 0
        self.dof_5 = 0
        self.dof_6 = 0
        self.retained_dofs = SIMD[DType.int, 8](0)
        self.rigid_perp_dirn = 0
        self.rigid_constrained_dof_count = 0
        self.rigid_constrained_dof_1 = 0
        self.rigid_constrained_dof_2 = 0
        self.rigid_constrained_dof_3 = 0
        self.rigid_retained_dof_count = 0
        self.rigid_retained_dof_1 = 0
        self.rigid_retained_dof_2 = 0
        self.rigid_retained_dof_3 = 0
        self.rigid_matrix_row_count = 0
        self.rigid_matrix_col_count = 0
        self.rigid_matrix_11 = 0.0
        self.rigid_matrix_12 = 0.0
        self.rigid_matrix_13 = 0.0
        self.rigid_matrix_21 = 0.0
        self.rigid_matrix_22 = 0.0
        self.rigid_matrix_23 = 0.0
        self.rigid_matrix_31 = 0.0
        self.rigid_matrix_32 = 0.0
        self.rigid_matrix_33 = 0.0
        self.joint_rotation_node = -1
        self.rigid_dx = 0.0
        self.rigid_dy = 0.0
        self.rigid_dz = 0.0

    def __init__(out self, type: String, retained_node: Int, constrained_node: Int):
        self.public_tag = -1
        self.type = type
        self.retained_node = retained_node
        self.constrained_node = constrained_node
        self.dof_count = 0
        self.dof_1 = 0
        self.dof_2 = 0
        self.dof_3 = 0
        self.dof_4 = 0
        self.dof_5 = 0
        self.dof_6 = 0
        self.retained_dofs = SIMD[DType.int, 8](0)
        self.rigid_perp_dirn = 0
        self.rigid_constrained_dof_count = 0
        self.rigid_constrained_dof_1 = 0
        self.rigid_constrained_dof_2 = 0
        self.rigid_constrained_dof_3 = 0
        self.rigid_retained_dof_count = 0
        self.rigid_retained_dof_1 = 0
        self.rigid_retained_dof_2 = 0
        self.rigid_retained_dof_3 = 0
        self.rigid_matrix_row_count = 0
        self.rigid_matrix_col_count = 0
        self.rigid_matrix_11 = 0.0
        self.rigid_matrix_12 = 0.0
        self.rigid_matrix_13 = 0.0
        self.rigid_matrix_21 = 0.0
        self.rigid_matrix_22 = 0.0
        self.rigid_matrix_23 = 0.0
        self.rigid_matrix_31 = 0.0
        self.rigid_matrix_32 = 0.0
        self.rigid_matrix_33 = 0.0
        self.joint_rotation_node = -1
        self.rigid_dx = 0.0
        self.rigid_dy = 0.0
        self.rigid_dz = 0.0


@fieldwise_init
struct UniformExcitationInput(ImplicitlyCopyable, Movable):
    var direction: Int
    var accel: Int
    var initial_velocity: Float64
    var factor: Float64

    def rotation_component(self, dof: Int, ndm: Int, x: Float64, y: Float64, z: Float64) -> Float64:
        if dof == self.direction:
            return 1.0
        var axis = 3 if ndm == 2 else self.direction - 3
        if axis == 1:
            return -z if dof == 2 else (y if dof == 3 else 0.0)
        if axis == 2:
            return z if dof == 1 else (-x if dof == 3 else 0.0)
        return -y if dof == 1 else (x if dof == 2 else 0.0)


struct PatternInput(ImplicitlyCopyable, Movable):
    var has_pattern: Bool
    var type: String
    var type_tag: Int
    var has_time_series: Bool
    var time_series: Int
    var excitations: List[UniformExcitationInput]
    var sp_constraints: List[NodalLoadInput]

    def __init__(out self):
        self.has_pattern = False
        self.type = "Plain"
        self.type_tag = PatternTypeTag.Plain
        self.has_time_series = False
        self.time_series = -1
        self.excitations = []
        self.sp_constraints = []

    def __init__(out self, *, copy: Self):
        self.has_pattern = copy.has_pattern
        self.type = copy.type
        self.type_tag = copy.type_tag
        self.has_time_series = copy.has_time_series
        self.time_series = copy.time_series
        self.excitations = copy.excitations.copy()
        self.sp_constraints = copy.sp_constraints.copy()


@fieldwise_init
struct RayleighCoefficient(ImplicitlyCopyable, Movable):
    var tag: Int
    var coefficient: Float64


@fieldwise_init
struct ElementRayleighCoefficients(ImplicitlyCopyable, Movable):
    var tag: Int
    var factors: SIMD[DType.float64, 4]


struct RayleighInput(ImplicitlyCopyable, Movable):
    var has_rayleigh: Bool
    var alpha_m: Float64
    var beta_k: Float64
    var beta_k_init: Float64
    var beta_k_comm: Float64
    var node_alpha_m: List[RayleighCoefficient]
    var element_beta_k_init: List[RayleighCoefficient]
    var element_factors: List[ElementRayleighCoefficients]

    def __init__(out self):
        self.has_rayleigh = False
        self.alpha_m = 0.0
        self.beta_k = 0.0
        self.beta_k_init = 0.0
        self.beta_k_comm = 0.0
        self.node_alpha_m = []
        self.element_beta_k_init = []
        self.element_factors = []

    def __init__(out self, *, copy: Self):
        self.has_rayleigh = copy.has_rayleigh
        self.alpha_m = copy.alpha_m
        self.beta_k = copy.beta_k
        self.beta_k_init = copy.beta_k_init
        self.beta_k_comm = copy.beta_k_comm
        self.node_alpha_m = copy.node_alpha_m.copy()
        self.element_beta_k_init = copy.element_beta_k_init.copy()
        self.element_factors = copy.element_factors.copy()

    def has_regional_damping(self) -> Bool:
        return (
            len(self.node_alpha_m) > 0
            or len(self.element_beta_k_init) > 0
            or len(self.element_factors) > 0
        )


struct DampingInput(Copyable, Movable):
    var tag: Int
    var type: String
    var beta: Float64
    var activate_time: Float64
    var deactivate_time: Float64
    var factor_ts_tag: Int
    var factor_ts_index: Int
    var filters: List[DampingFilter]

    def __init__(out self):
        self.tag = -1
        self.type = ""
        self.beta = 0.0
        self.activate_time = 0.0
        self.deactivate_time = 1.0e20
        self.factor_ts_tag = -1
        self.factor_ts_index = -1
        self.filters = []


@fieldwise_init
struct SoilParameterUpdate(ImplicitlyCopyable, Movable):
    var element: Int
    var point: Int
    var name: String
    var value: Float64


@fieldwise_init
struct MaterialStageInput(ImplicitlyCopyable, Movable):
    var material: Int
    var stage: Int


@fieldwise_init
struct NDMaterialParameterUpdate(ImplicitlyCopyable, Movable):
    var element: Int
    var material: Int
    var point: Int
    var name: String
    var value: Float64


@fieldwise_init
struct PermeabilityUpdate(ImplicitlyCopyable, Movable):
    var element: Int
    var axis: String
    var value: Float64


@fieldwise_init
struct ElementParameterUpdate(ImplicitlyCopyable, Movable):
    var element: Int
    var parameter: String
    var value: Float64


@fieldwise_init
struct PrescribedPressureInput(ImplicitlyCopyable, Movable):
    var node: Int
    var dof: Int
    var velocity: Float64
    var displacement: Float64
    var acceleration: Float64


@fieldwise_init
struct PlainPatternInput(Copyable, Movable):
    var time_series: Int
    var loads: List[NodalLoadInput]
    var element_loads: List[ElementLoadInput]


struct StageInput(ImplicitlyCopyable, Movable):
    var constant_loads: List[NodalLoadInput]
    var constant_element_loads: List[ElementLoadInput]
    var sample_before: List[Int]
    var resume_load_control: Bool
    var has_resume_static_path: Bool
    var resume_static_path: Bool
    var resume_modified_newton: Bool
    var reset_modified_newton_system: Bool
    var reset_superlu_order: Bool
    var refresh_static_reference: Bool
    var material_stages: List[MaterialStageInput]
    var bounding_cam_clay_stage: Optional[Int]
    var cyc_liq_cp_stage: Optional[Int]
    var cyc_liq_cpsp_stage: Optional[Int]
    var j2_cyclic_bounding_surface_stage: Optional[Int]
    var soil_parameter_updates: List[SoilParameterUpdate]
    var has_initial_state_reset: Bool
    var contact_friction: Optional[Bool]
    var capture_initial_state: Bool
    var preserve_newmark_on_initial_state_reset: Bool
    var removed_nodes: List[Int]
    var removed_elements: List[Int]
    var permeability_updates: List[PermeabilityUpdate]
    var nd_material_parameters: List[NDMaterialParameterUpdate]
    var quad_up_parameter_updates: List[ElementParameterUpdate]
    var asd_boundary_updates: List[ElementParameterUpdate]
    var lysmer_updates: List[ElementParameterUpdate]
    var rocking_updates: List[ElementParameterUpdate]
    var prescribed_pressures: List[PrescribedPressureInput]
    var analysis: AnalysisInput
    var analysis_integrator_targets_pool: List[Float64]
    var analysis_solver_chain_pool: List[SolverAttemptInput]
    var pattern: PatternInput
    var additional_plain_patterns: List[PlainPatternInput]
    var rayleigh: RayleighInput
    var loads: List[NodalLoadInput]
    var element_loads: List[ElementLoadInput]
    var has_load_const: Bool
    var load_const_time: Float64
    var time_series: List[TimeSeriesInput]
    var time_series_values: List[Float64]
    var time_series_times: List[Float64]

    @inline(.never)
    def __deinit__(deinit self):
        # Share stage cleanup across parsing and session execution.
        pass

    def __init__(out self):
        self.constant_loads = []
        self.constant_element_loads = []
        self.sample_before = []
        self.resume_load_control = False
        self.has_resume_static_path = False
        self.resume_static_path = False
        self.resume_modified_newton = False
        self.reset_modified_newton_system = False
        self.reset_superlu_order = False
        self.refresh_static_reference = False
        self.material_stages = []
        self.bounding_cam_clay_stage = None
        self.cyc_liq_cp_stage = None
        self.cyc_liq_cpsp_stage = None
        self.j2_cyclic_bounding_surface_stage = None
        self.soil_parameter_updates = []
        self.has_initial_state_reset = False
        self.contact_friction = None
        self.capture_initial_state = False
        self.preserve_newmark_on_initial_state_reset = False
        self.removed_nodes = []
        self.removed_elements = []
        self.permeability_updates = []
        self.nd_material_parameters = []
        self.quad_up_parameter_updates = []
        self.asd_boundary_updates = []
        self.lysmer_updates = []
        self.rocking_updates = []
        self.prescribed_pressures = []
        self.analysis = AnalysisInput()
        self.analysis_integrator_targets_pool = []
        self.analysis_solver_chain_pool = []
        self.pattern = PatternInput()
        self.additional_plain_patterns = []
        self.rayleigh = RayleighInput()
        self.loads = []
        self.element_loads = []
        self.has_load_const = False
        self.load_const_time = 0.0
        self.time_series = []
        self.time_series_values = []
        self.time_series_times = []

    def __init__(out self, *, copy: Self):
        self.constant_loads = copy.constant_loads.copy()
        self.constant_element_loads = copy.constant_element_loads.copy()
        self.sample_before = copy.sample_before.copy()
        self.resume_load_control = copy.resume_load_control
        self.has_resume_static_path = copy.has_resume_static_path
        self.resume_static_path = copy.resume_static_path
        self.resume_modified_newton = copy.resume_modified_newton
        self.reset_modified_newton_system = copy.reset_modified_newton_system
        self.reset_superlu_order = copy.reset_superlu_order
        self.refresh_static_reference = copy.refresh_static_reference
        self.material_stages = copy.material_stages.copy()
        self.bounding_cam_clay_stage = copy.bounding_cam_clay_stage
        self.cyc_liq_cp_stage = copy.cyc_liq_cp_stage
        self.cyc_liq_cpsp_stage = copy.cyc_liq_cpsp_stage
        self.j2_cyclic_bounding_surface_stage = copy.j2_cyclic_bounding_surface_stage
        self.soil_parameter_updates = copy.soil_parameter_updates.copy()
        self.has_initial_state_reset = copy.has_initial_state_reset
        self.contact_friction = copy.contact_friction
        self.capture_initial_state = copy.capture_initial_state
        self.preserve_newmark_on_initial_state_reset = copy.preserve_newmark_on_initial_state_reset
        self.removed_nodes = copy.removed_nodes.copy()
        self.removed_elements = copy.removed_elements.copy()
        self.permeability_updates = copy.permeability_updates.copy()
        self.nd_material_parameters = copy.nd_material_parameters.copy()
        self.quad_up_parameter_updates = copy.quad_up_parameter_updates.copy()
        self.asd_boundary_updates = copy.asd_boundary_updates.copy()
        self.lysmer_updates = copy.lysmer_updates.copy()
        self.rocking_updates = copy.rocking_updates.copy()
        self.prescribed_pressures = copy.prescribed_pressures.copy()
        self.analysis = copy.analysis
        self.analysis_integrator_targets_pool = copy.analysis_integrator_targets_pool.copy()
        self.analysis_solver_chain_pool = copy.analysis_solver_chain_pool.copy()
        self.pattern = copy.pattern
        self.additional_plain_patterns = copy.additional_plain_patterns.copy()
        self.rayleigh = copy.rayleigh
        self.loads = copy.loads.copy()
        self.element_loads = copy.element_loads.copy()
        self.has_load_const = copy.has_load_const
        self.load_const_time = copy.load_const_time
        self.time_series = copy.time_series.copy()
        self.time_series_values = copy.time_series_values.copy()
        self.time_series_times = copy.time_series_times.copy()


struct RecorderInput(ImplicitlyCopyable, Movable):
    # Interactive frontends own the stream across solver restarts. They access
    # it only while the solver worker is waiting for its next command.
    var sink: Optional[Pointer[RecorderSink, MutUntrackedOrigin]]
    var node_reaction_flag: Int
    var sink_stride: Int
    var algorithm_iteration: Bool
    var query_time: Bool
    var material_stress: Bool
    var integration_point: Int
    var stress_components: Int
    var shell_fiber: Int
    var material_response: String
    var material_response_average: Bool
    var material_response_args: SIMD[DType.float64, 4]
    var asd_response: String
    var wall_response: String
    var continuum_response: String
    var continuum_material_response: String
    var local_element_response: String
    var type_tag: Int
    var output: String
    var start_stage: Int
    var end_stage: Int
    var delta_t: Float64
    var node_offset: Int
    var node_count: Int
    var element_offset: Int
    var element_count: Int
    var dof_offset: Int
    var dof_count: Int
    var mode_offset: Int
    var mode_count: Int
    var section_offset: Int
    var section_count: Int
    var fiber_y: Float64
    var fiber_z: Float64
    var fiber_material: Int
    var i_node: Int
    var j_node: Int
    var drift_dof: Int
    var perp_dirn: Int
    var time_series_tag: Int

    def __init__(out self):
        self.sink = None
        self.node_reaction_flag = 0
        self.sink_stride = 1
        self.algorithm_iteration = False
        self.query_time = False
        self.material_stress = False
        self.integration_point = 0
        self.stress_components = 0
        self.shell_fiber = 0
        self.material_response = ""
        self.material_response_average = False
        self.material_response_args = SIMD[DType.float64, 4](0.0)
        self.asd_response = ""
        self.wall_response = ""
        self.continuum_response = ""
        self.continuum_material_response = ""
        self.local_element_response = ""
        self.type_tag = RecorderTypeTag.Unknown
        self.output = ""
        self.start_stage = 0
        self.end_stage = 2147483647
        self.delta_t = 0.0
        self.node_offset = 0
        self.node_count = 0
        self.element_offset = 0
        self.element_count = 0
        self.dof_offset = 0
        self.dof_count = 0
        self.mode_offset = 0
        self.mode_count = 0
        self.section_offset = 0
        self.section_count = 0
        self.fiber_y = 0.0
        self.fiber_z = 0.0
        self.fiber_material = -1
        self.i_node = -1
        self.j_node = -1
        self.drift_dof = -1
        self.perp_dirn = -1
        self.time_series_tag = -1


struct CaseInput(Movable):
    var model: ModelInput
    var nodes: List[NodeInput]
    var sections: List[SectionInput]
    var fiber_patches: List[FiberPatchInput]
    var fiber_layers: List[FiberLayerInput]
    var fibers: List[FiberInput]
    var shell_layers: List[ShellLayerInput]
    var pimy_definitions: List[PressureIndependMultiYieldDef]
    var pdmy_definitions: List[PressureDependMultiYieldDef]
    var materials: List[MaterialInput]
    var elements: List[ElementInput]
    var element_loads: List[ElementLoadInput]
    var loads: List[NodalLoadInput]
    var masses: List[MassInput]
    var analysis: AnalysisInput
    var mp_constraints: List[MPConstraintInput]
    var equation_constraints: List[EquationConstraintInput]
    var pattern: PatternInput
    var rayleigh: RayleighInput
    var time_series: List[TimeSeriesInput]
    var time_series_values: List[Float64]
    var time_series_times: List[Float64]
    var dampings: List[DampingInput]
    var stages: List[StageInput]
    var analysis_integrator_targets_pool: List[Float64]
    var analysis_solver_chain_pool: List[SolverAttemptInput]
    var recorder_nodes_pool: List[Int]
    var recorder_elements_pool: List[Int]
    var recorder_dofs_pool: List[Int]
    var recorder_modes_pool: List[Int]
    var recorder_sections_pool: List[Int]
    var recorders: List[RecorderInput]

    @inline(.never)
    def __deinit__(deinit self):
        # The compiler still destroys the fields inside this shared function.
        pass

    def __init__(out self):
        self.model = ModelInput(0, 0)
        self.nodes = []
        self.sections = []
        self.fiber_patches = []
        self.fiber_layers = []
        self.fibers = []
        self.shell_layers = []
        self.pimy_definitions = []
        self.pdmy_definitions = []
        self.materials = []
        self.elements = []
        self.element_loads = []
        self.loads = []
        self.masses = []
        self.analysis = AnalysisInput()
        self.mp_constraints = []
        self.equation_constraints = []
        self.pattern = PatternInput()
        self.rayleigh = RayleighInput()
        self.time_series = []
        self.time_series_values = []
        self.time_series_times = []
        self.dampings = []
        self.stages = []
        self.analysis_integrator_targets_pool = []
        self.analysis_solver_chain_pool = []
        self.recorder_nodes_pool = []
        self.recorder_elements_pool = []
        self.recorder_dofs_pool = []
        self.recorder_modes_pool = []
        self.recorder_sections_pool = []
        self.recorders = []


def is_rubber_bearing(type_name: String) -> Bool:
    return type_name == "ElastomericX" or type_name == "LeadRubberX" or type_name == "HDR"


def element_type_tag(type_name: String) -> Int:
    if type_name in ["LagrangeConstraint", "AutoConstraint"]:
        return ElementTypeTag.Continuum
    if type_name in [
        "IGAKLShell",
        "EmbeddedBeamInterfaceL",
        "EmbeddedBeamInterfaceP",
        "EmbeddedEPBeamInterface",
    ]:
        return ElementTypeTag.Continuum
    if type_name in [
        "PFEMElement2D",
        "PFEMElement2DBubble",
        "PFEMElement3DBubble",
        "PFEMElement2Dmini",
        "PFEMElement2DCompressible",
    ]:
        return ElementTypeTag.Continuum
    if type_name == "elasticBeamColumn2d":
        return ElementTypeTag.ElasticBeamColumn2d
    if type_name in [
        "genericClient",
        "adapter",
        "inelastic2dYS01",
        "inelastic2dYS02",
        "inelastic2dYS03",
        "gradientInelasticBeamColumn2d",
        "gradientInelasticBeamColumn3d",
        "elasticForceBeamColumnWarping",
        "elasticBeamColumnWarping",
        "dispBeamColumnWarping",
        "forceBeamColumnWarping",
    ]:
        return ElementTypeTag.Continuum
    if type_name == "forceBeamColumn2d":
        return ElementTypeTag.ForceBeamColumn2d
    if type_name in ["dispBeamColumn2d", "timoshenkoBeamColumn2d", "dispBeamColumnNL2d"]:
        return ElementTypeTag.DispBeamColumn2d
    if type_name == "elasticBeamColumn3d":
        return ElementTypeTag.ElasticBeamColumn3d
    if type_name == "forceBeamColumn3d":
        return ElementTypeTag.ForceBeamColumn3d
    if type_name in [
        "dispBeamColumn3d",
        "timoshenkoBeamColumn3d",
        "dispBeamColumnNL3d",
        "dispBeamColumnAsym3d",
        "mixedBeamColumnAsym3d",
    ]:
        return ElementTypeTag.DispBeamColumn3d
    if type_name in ["truss", "corotTruss", "fTruss"]:
        return ElementTypeTag.Truss
    if type_name in ["zeroLength", "CoupledZeroLength", "TPB1D", "ZeroLengthVG_HG"]:
        return ElementTypeTag.ZeroLength
    if type_name == "MVLEM_3D":
        return ElementTypeTag.MVLEM3D
    if type_name == "MVLEM":
        return ElementTypeTag.MVLEM
    if type_name == "CatenaryCable":
        return ElementTypeTag.CatenaryCable
    if type_name in ["SFI_MVLEM_3D", "E_SFI_MVLEM_3D"]:
        return ElementTypeTag.SFIMVLEM3D
    if type_name in ["SFI_MVLEM", "E_SFI"]:
        return ElementTypeTag.SFIMVLEM
    if (
        type_name == "elastomericBearingPlasticity"
        or type_name in ["elastomericBearingBoucWen", "elastomericBearingBoucWenMod"]
        or type_name == "FPBearingPTV"
        or type_name == "TFPbearing"
        or type_name == "flatSliderBearing"
        or type_name == "singleFPBearing"
        or type_name == "RJWatsonEqsBearing"
        or type_name in ["TripleFrictionPendulum", "TripleFrictionPendulumX"]
        or type_name == "YamamotoBiaxialHDR"
        or is_rubber_bearing(type_name)
        or type_name == "MultiFP2d"
    ):
        return ElementTypeTag.Bearing
    if type_name in [
        "twoNodeLink",
        "linearElasticSpring",
        "inerter",
        "multipleShearSpring",
        "multipleNormalSpring",
        "N4BiaxialTruss",
        "MasonPan12",
        "MasonPan3D",
        "LehighJoint2D",
        "componentElement2d",
        "elastic2dGNL",
        "pyMacro2D",
        "PY_Macro2D",
    ]:
        return ElementTypeTag.TwoNodeLink
    if type_name in ["zeroLengthSection", "twoNodeLinkSection"]:
        return ElementTypeTag.ZeroLengthSection
    if (
        type_name == "SSPbrickUP"
        or type_name == "brickUP"
        or type_name == "bbarBrickUP"
        or type_name == "20_8_BrickUP"
    ):
        return ElementTypeTag.SSPBrickUP
    if (
        type_name == "quadUP"
        or type_name == "9_4_QuadUP"
        or type_name == "SSPquadUP"
        or type_name == "bbarQuadUP"
    ):
        return ElementTypeTag.QuadUP
    if (
        type_name == "PML2D"
        or type_name == "PML2D_12"
        or type_name == "PML2D_3"
        or type_name == "PML2D_5"
        or type_name == "PML2DVISCOUS"
        or type_name == "PML3D"
        or type_name == "PML3DVISCOUS"
    ):
        return ElementTypeTag.PML
    if type_name == "ASDAbsorbingBoundary2D" or type_name == "ASDAbsorbingBoundary3D":
        return ElementTypeTag.ASDAbsorbingBoundary
    if type_name == "LysmerTriangle":
        return ElementTypeTag.LysmerTriangle
    if continuum_nodes(type_name) > 0:
        return ElementTypeTag.Continuum
    if type_name == "zeroLengthContactASDimplex":
        return ElementTypeTag.ZeroLengthContactASDimplex
    if type_name == "ASDEmbeddedNodeElement":
        return ElementTypeTag.ASDEmbeddedNode
    if type_name == "PileToe3D" or type_name == "PileToe3d":
        return ElementTypeTag.PileToe3D
    if type_name == "zeroLengthInterface2D":
        return ElementTypeTag.ZeroLengthInterface2D
    if type_name == "zeroLengthContactNTS2D":
        return ElementTypeTag.ZeroLengthContactNTS2D
    if type_name in ["zeroLengthContact3D", "zeroLengthImpact3D"]:
        return ElementTypeTag.ZeroLengthContact3D
    if type_name == "zeroLengthContact2D":
        return ElementTypeTag.ZeroLengthContact2D
    if type_name in [
        "FSIFluidElement2D",
        "FSIFluidBoundaryElement2D",
        "FSIInterfaceElement2D",
        "ASI3D8",
        "AV3D4",
        "VS3D4",
        "AC3D8",
    ]:
        return ElementTypeTag.Acoustic
    if type_name == "SimpleContact3D":
        return ElementTypeTag.SimpleContact3D
    if type_name == "SimpleContact2D":
        return ElementTypeTag.SimpleContact2D
    if type_name in ["BeamContact3D", "BeamContact3d", "BeamContact3Dp", "BeamContact3dp"]:
        return ElementTypeTag.BeamContact3D
    if type_name == "genericCopy":
        return ElementTypeTag.GenericCopy
    if type_name == "Joint3D":
        return ElementTypeTag.Continuum
    if type_name == "Inno3DPnPJoint":
        return ElementTypeTag.Continuum
    if type_name == "RockingBC":
        return ElementTypeTag.Continuum
    if type_name == "BeamGT":
        return ElementTypeTag.Continuum
    if type_name == "WheelRail":
        return ElementTypeTag.Continuum
    if type_name == "QuadBeamEmbedContact":
        return ElementTypeTag.QuadBeamEmbedContact
    if type_name in ["BeamContact2D", "BeamContact2Dp", "BeamContact2dp"]:
        return ElementTypeTag.BeamContact2D
    if type_name in ["fourNodeQuad", "quadWithSensitivity"]:
        return ElementTypeTag.FourNodeQuad
    if type_name == "tri31":
        return ElementTypeTag.Tri31
    if (
        type_name == "shell"
        or type_name == "ShellMITC4Thermal"
        or type_name == "ShellDKGT"
        or type_name == "ShellDKGQ"
        or type_name in ["ShellNLDKGQ", "ShellNLDKGT", "ShellNLDKGQThermal", "ShellNLDKGTThermal"]
        or type_name == "ShellMITC9"
        or type_name == "ASDShellQ4"
        or type_name == "ASDShellT3"
    ):
        return ElementTypeTag.Shell
    return ElementTypeTag.Unknown


def geom_transf_tag(geom_name: String) -> Int:
    if geom_name == "Linear":
        return GeomTransfTag.Linear
    if geom_name == "PDelta":
        return GeomTransfTag.PDelta
    if geom_name == "Corotational":
        return GeomTransfTag.Corotational
    return GeomTransfTag.Unknown


def beam_integration_tag(integration_name: String) -> Int:
    if integration_name == "HingeRadau":
        return BeamIntegrationTag.HingeRadau
    if integration_name == "Lobatto":
        return BeamIntegrationTag.Lobatto
    if integration_name == "Legendre":
        return BeamIntegrationTag.Legendre
    if integration_name == "Radau":
        return BeamIntegrationTag.Radau
    if integration_name == "Trapezoidal":
        return BeamIntegrationTag.Trapezoidal
    if integration_name == "NewtonCotes":
        return BeamIntegrationTag.NewtonCotes
    if integration_name == "Chebyshev":
        return BeamIntegrationTag.Chebyshev
    if integration_name == "Simpson":
        return BeamIntegrationTag.Simpson
    if integration_name == "CompositeSimpson":
        return BeamIntegrationTag.CompositeSimpson
    if integration_name == "Custom":
        return BeamIntegrationTag.Custom
    return BeamIntegrationTag.Unknown


def numberer_tag(numberer_name: String) -> Int:
    if numberer_name.byte_length() == 0:
        return NumbererTag.Unknown
    if numberer_name == "RCM":
        return NumbererTag.RCM
    if numberer_name == "Plain":
        return NumbererTag.Plain
    if numberer_name == "ParallelPlain":
        return NumbererTag.ParallelPlain
    if numberer_name == "ParallelRCM":
        return NumbererTag.ParallelRCM
    if numberer_name == "AMD":
        return NumbererTag.AMD
    return NumbererTag.Unknown


def analysis_system_tag(system_name: String) -> Int:
    if system_name == "BandGeneral":
        return AnalysisSystemTag.BandGeneral
    if system_name == "BandSPD":
        return AnalysisSystemTag.BandSPD
    if system_name in ["ProfileSPD", "SProfileSPD"]:
        return AnalysisSystemTag.ProfileSPD
    if system_name == "SuperLU":
        return AnalysisSystemTag.SuperLU
    if system_name == "UmfPack":
        return AnalysisSystemTag.UmfPack
    if system_name == "FullGeneral":
        return AnalysisSystemTag.FullGeneral
    if system_name == "SparseSYM":
        return AnalysisSystemTag.SparseSYM
    if system_name in ["Diagonal", "MPIDiagonal"]:
        return AnalysisSystemTag.Diagonal
    return AnalysisSystemTag.Unknown


def canonical_analysis_system_name(system_name: String) -> String:
    var canonical = system_name
    if canonical.byte_length() == 0:
        canonical = "BandGeneral"
    if canonical == "BandGEN" or canonical == "BandGen":
        canonical = "BandGeneral"
    elif canonical == "SparseGeneral" or canonical == "SparseGEN":
        canonical = "SuperLU"
    elif canonical == "SparseSPD":
        canonical = "SparseSYM"
    elif canonical == "Umfpack":
        canonical = "UmfPack"
    elif canonical == "Mumps":
        canonical = "SuperLU"
    if analysis_system_tag(canonical) == AnalysisSystemTag.Unknown:
        abort("unsupported analysis system: " + canonical)
    return canonical


def _validate_analysis_system_options(
    system_name: String, system_tag: Int, system_options: List[String]
) raises:
    var count = len(system_options)
    if count == 0:
        return

    if system_name == "Diagonal" and count == 1 and system_options[0] in ["lumped", "-lumped"]:
        return

    if (
        system_tag == AnalysisSystemTag.BandGeneral
        or system_tag == AnalysisSystemTag.BandSPD
        or system_tag == AnalysisSystemTag.ProfileSPD
        or system_tag == AnalysisSystemTag.FullGeneral
        or system_tag == AnalysisSystemTag.Diagonal
    ):
        abort("analysis system `" + system_name + "` does not accept system_options")

    if system_tag == AnalysisSystemTag.SuperLU:
        var i = 0
        while i < count:
            var option = system_options[i]
            if (
                option == "p"
                or option == "piv"
                or option == "-piv"
                or option == "s"
                or option == "symmetric"
                or option == "-symmetric"
                or option == "-symm"
                or option == "u"
                or option == "unsymmetric"
                or option == "-unsymm"
            ):
                i += 1
                continue
            if (
                option == "np"
                or option == "-np"
                or option == "npRow"
                or option == "-npRow"
                or option == "npCol"
                or option == "-npCol"
                or option == "permSpec"
                or option == "-permSpec"
            ):
                if i + 1 >= count:
                    abort(
                        "analysis system_options for `SuperLU` expects a value after `"
                        + option
                        + "`"
                    )
                _ = Int(system_options[i + 1])
                i += 2
                continue
            abort("unsupported analysis system option `" + option + "` for system `SuperLU`")
        return

    if system_tag == AnalysisSystemTag.UmfPack:
        var i = 0
        while i < count:
            var option = system_options[i]
            if (
                option == "-factorOnce"
                or option == "-FactorOnce"
                or option == "-printTime"
                or option == "-time"
            ):
                i += 1
                continue
            if option == "-lValueFact" or option == "-lvalueFact" or option == "-LVALUE":
                if i + 1 >= count:
                    abort(
                        "analysis system_options for `UmfPack` expects a value after `"
                        + option
                        + "`"
                    )
                _ = Int(system_options[i + 1])
                i += 2
                continue
            abort("unsupported analysis system option `" + option + "` for system `UmfPack`")
        return

    if system_tag == AnalysisSystemTag.SparseSYM:
        if count == 1:
            var ordering = Int(system_options[0])
            if ordering < 1 or ordering > 3:
                abort(
                    "analysis system_options for `SparseSYM` ordering must be 1 (MMD), 2 (ND), or 3"
                    " (RCM)"
                )
            return
        abort(
            "analysis system_options for `SparseSYM` expects at most one ordering value (1, 2,"
            " or 3)"
        )

    abort("unsupported analysis system tag")


def _apply_analysis_system_options(
    mut analysis: AnalysisInput, system_options: List[String]
) raises:
    analysis.superlu_prefer_symmetric = False
    analysis.superlu_enable_pivot = False
    analysis.superlu_np_row = -1
    analysis.superlu_np_col = -1
    analysis.superlu_perm_spec = -1
    analysis.umfpack_factor_once = False
    analysis.umfpack_print_time = False
    analysis.umfpack_lvalue_fact = -1
    analysis.sparse_sym_ordering = 0

    var count = len(system_options)
    if count == 0:
        return

    if analysis.system_tag == AnalysisSystemTag.SuperLU:
        var i = 0
        while i < count:
            var option = system_options[i]
            if option == "p" or option == "piv" or option == "-piv":
                analysis.superlu_enable_pivot = True
                i += 1
                continue
            if (
                option == "s"
                or option == "symmetric"
                or option == "-symmetric"
                or option == "-symm"
            ):
                analysis.superlu_prefer_symmetric = True
                i += 1
                continue
            if option == "u" or option == "unsymmetric" or option == "-unsymm":
                analysis.superlu_prefer_symmetric = False
                i += 1
                continue
            if option == "np" or option == "-np":
                var value = Int(system_options[i + 1])
                analysis.superlu_np_row = value
                analysis.superlu_np_col = value
                i += 2
                continue
            if option == "npRow" or option == "-npRow":
                analysis.superlu_np_row = Int(system_options[i + 1])
                i += 2
                continue
            if option == "npCol" or option == "-npCol":
                analysis.superlu_np_col = Int(system_options[i + 1])
                i += 2
                continue
            if option == "permSpec" or option == "-permSpec":
                analysis.superlu_perm_spec = Int(system_options[i + 1])
                i += 2
                continue
            i += 1
        return

    if analysis.system_tag == AnalysisSystemTag.UmfPack:
        var i = 0
        while i < count:
            var option = system_options[i]
            if option == "-factorOnce" or option == "-FactorOnce":
                analysis.umfpack_factor_once = True
                i += 1
                continue
            if option == "-printTime" or option == "-time":
                analysis.umfpack_print_time = True
                i += 1
                continue
            if option == "-lValueFact" or option == "-lvalueFact" or option == "-LVALUE":
                analysis.umfpack_lvalue_fact = Int(system_options[i + 1])
                i += 2
                continue
            i += 1
        return

    if analysis.system_tag == AnalysisSystemTag.SparseSYM:
        analysis.sparse_sym_ordering = Int(system_options[0])


def analysis_type_tag(type_name: String) -> Int:
    if type_name == "static_linear":
        return AnalysisTypeTag.StaticLinear
    if type_name == "static_nonlinear":
        return AnalysisTypeTag.StaticNonlinear
    if type_name == "transient_linear":
        return AnalysisTypeTag.TransientLinear
    if type_name == "transient_nonlinear":
        return AnalysisTypeTag.TransientNonlinear
    if type_name == "staged":
        return AnalysisTypeTag.Staged
    if type_name == "modal_eigen":
        return AnalysisTypeTag.ModalEigen
    return AnalysisTypeTag.Unknown


def constraint_handler_tag(handler_name: String) -> Int:
    if handler_name == "Plain":
        return ConstraintHandlerTag.Plain
    if handler_name == "Transformation":
        return ConstraintHandlerTag.Transformation
    if handler_name == "Auto":
        return ConstraintHandlerTag.Auto
    if handler_name == "Lagrange":
        return ConstraintHandlerTag.Lagrange
    if handler_name == "Penalty":
        return ConstraintHandlerTag.Penalty
    return ConstraintHandlerTag.Unknown


def force_beam_mode_tag(mode_name: String) -> Int:
    if mode_name == "auto":
        return ForceBeamModeTag.Auto
    if mode_name == "linear_if_elastic":
        return ForceBeamModeTag.LinearIfElastic
    if mode_name == "nonlinear":
        return ForceBeamModeTag.Nonlinear
    return ForceBeamModeTag.Unknown


def analysis_algorithm_tag(algorithm_name: String) -> Int:
    if algorithm_name.byte_length() == 0:
        return AnalysisAlgorithmTag.Unknown
    if algorithm_name == "Newton":
        return AnalysisAlgorithmTag.Newton
    if algorithm_name == "ModifiedNewton":
        return AnalysisAlgorithmTag.ModifiedNewton
    if algorithm_name == "ModifiedNewtonInitial":
        return AnalysisAlgorithmTag.ModifiedNewtonInitial
    if algorithm_name == "Broyden":
        return AnalysisAlgorithmTag.Broyden
    if algorithm_name == "BFGS":
        return AnalysisAlgorithmTag.BFGS
    if algorithm_name == "NewtonLineSearch":
        return AnalysisAlgorithmTag.NewtonLineSearch
    if algorithm_name == "KrylovNewton":
        return AnalysisAlgorithmTag.KrylovNewton
    if algorithm_name == "MillerNewton":
        return AnalysisAlgorithmTag.MillerNewton
    if algorithm_name == "SecantNewton":
        return AnalysisAlgorithmTag.SecantNewton
    if algorithm_name == "RaphsonNewton":
        return AnalysisAlgorithmTag.RaphsonNewton
    if algorithm_name == "PeriodicNewton":
        return AnalysisAlgorithmTag.PeriodicNewton
    if algorithm_name == "ExpressNewton":
        return AnalysisAlgorithmTag.ExpressNewton
    if algorithm_name == "NewtonHallM" or algorithm_name == "NewtonHall":
        return AnalysisAlgorithmTag.NewtonHallM
    return AnalysisAlgorithmTag.Unknown


def nonlinear_test_type_tag(test_type_name: String) -> Int:
    if test_type_name == "NormDispIncr":
        return NonlinearTestTypeTag.NormDispIncr
    if test_type_name == "NormUnbalance":
        return NonlinearTestTypeTag.NormUnbalance
    if test_type_name == "RelativeNormDispIncr":
        return NonlinearTestTypeTag.RelativeNormDispIncr
    if test_type_name == "EnergyIncr":
        return NonlinearTestTypeTag.EnergyIncr
    if test_type_name == "MaxDispIncr":
        return NonlinearTestTypeTag.MaxDispIncr
    if test_type_name == "RelativeNormUnbalance":
        return NonlinearTestTypeTag.RelativeNormUnbalance
    if test_type_name == "RelativeEnergyIncr":
        return NonlinearTestTypeTag.RelativeEnergyIncr
    if test_type_name == "RelativeTotalNormDispIncr":
        return NonlinearTestTypeTag.RelativeTotalNormDispIncr
    if test_type_name == "FixedNumIter":
        return NonlinearTestTypeTag.FixedNumIter
    if test_type_name == "NormDispAndUnbalance":
        return NonlinearTestTypeTag.NormDispAndUnbalance
    if test_type_name == "NormDispOrUnbalance":
        return NonlinearTestTypeTag.NormDispOrUnbalance
    return NonlinearTestTypeTag.Unknown


def integrator_type_tag(integrator_name: String) -> Int:
    if integrator_name.byte_length() == 0:
        return IntegratorTypeTag.Unknown
    if integrator_name == "LoadControl":
        return IntegratorTypeTag.LoadControl
    if integrator_name == "DisplacementControl":
        return IntegratorTypeTag.DisplacementControl
    if integrator_name == "HSConstraint":
        return IntegratorTypeTag.HSConstraint
    if integrator_name == "PFEM":
        return IntegratorTypeTag.PFEM
    if integrator_name in ["GimmeMCK", "ZZTop"]:
        return IntegratorTypeTag.GimmeMCK
    if integrator_name == "Newmark":
        return IntegratorTypeTag.Newmark
    if integrator_name == "HHT":
        return IntegratorTypeTag.HHT
    if integrator_name == "HHTGeneralized":
        return IntegratorTypeTag.HHTGeneralized
    if integrator_name == "HHTGeneralized_TP":
        return IntegratorTypeTag.HHTGeneralized_TP
    if integrator_name == "HHT_TP":
        return IntegratorTypeTag.HHT_TP
    if integrator_name == "GeneralizedAlpha":
        return IntegratorTypeTag.GeneralizedAlpha
    if integrator_name == "TRBDF2" or integrator_name == "Bathe":
        return IntegratorTypeTag.TRBDF2
    if integrator_name == "TRBDF3" or integrator_name == "Bathe3":
        return IntegratorTypeTag.TRBDF3
    if integrator_name == "BackwardEuler":
        return IntegratorTypeTag.BackwardEuler
    if integrator_name == "Houbolt":
        return IntegratorTypeTag.Houbolt
    if integrator_name == "WilsonTheta":
        return IntegratorTypeTag.WilsonTheta
    if integrator_name == "Collocation":
        return IntegratorTypeTag.Collocation
    if integrator_name == "CentralDifferenceAlternative":
        return IntegratorTypeTag.CentralDifferenceAlternative
    if integrator_name == "CentralDifferenceNoDamping":
        return IntegratorTypeTag.CentralDifferenceNoDamping
    if integrator_name == "CentralDifference":
        return IntegratorTypeTag.CentralDifference
    if integrator_name == "ExplicitDifference" or integrator_name == "Explicitdifference":
        return IntegratorTypeTag.ExplicitDifference
    if integrator_name == "NewmarkExplicit":
        return IntegratorTypeTag.NewmarkExplicit
    if integrator_name == "HHTGeneralizedExplicit":
        return IntegratorTypeTag.HHTGeneralizedExplicit
    if integrator_name == "HHTGeneralizedExplicit_TP":
        return IntegratorTypeTag.HHTGeneralizedExplicit_TP
    if integrator_name == "HHTExplicit":
        return IntegratorTypeTag.HHTExplicit
    if integrator_name == "KRAlphaExplicit":
        return IntegratorTypeTag.KRAlphaExplicit
    if integrator_name == "AlphaOS_TP":
        return IntegratorTypeTag.AlphaOS_TP
    if integrator_name == "AlphaOSGeneralized_TP":
        return IntegratorTypeTag.AlphaOSGeneralized_TP
    if integrator_name == "AlphaOS":
        return IntegratorTypeTag.AlphaOS
    if integrator_name == "AlphaOSGeneralized":
        return IntegratorTypeTag.AlphaOSGeneralized
    if integrator_name == "ArcLength":
        return IntegratorTypeTag.ArcLength
    if integrator_name == "ArcLength1":
        return IntegratorTypeTag.ArcLength1
    if integrator_name == "MinUnbalDispNorm":
        return IntegratorTypeTag.MinUnbalDispNorm
    if integrator_name == "EQPath":
        return IntegratorTypeTag.EQPath
    return IntegratorTypeTag.Unknown


def is_arc_length_integrator(tag: Int) -> Bool:
    return tag == IntegratorTypeTag.ArcLength or tag == IntegratorTypeTag.ArcLength1


def hht_generalized_explicit_coefficients(
    rho: Float64, alpha_f: Float64
) -> Tuple[Float64, Float64, Float64]:
    var rho_squared = rho * rho
    var rho_cubed = rho_squared * rho
    var base = 1.0 + rho
    var alpha_i = (2.0 - rho) / base
    var beta = (
        5.0
        - 3.0 * rho
        + 3.0 * alpha_f * (-2.0 - rho + rho_squared)
        + alpha_f * alpha_f * (2.0 + 3.0 * rho - rho_cubed)
    ) / ((alpha_f - 1.0) * (rho - 2.0) * base * base)
    return alpha_i, beta, 0.5 + alpha_i - alpha_f


def is_single_update_integrator(tag: Int) -> Bool:
    return (
        tag == IntegratorTypeTag.CentralDifference
        or tag == IntegratorTypeTag.CentralDifferenceAlternative
        or tag == IntegratorTypeTag.CentralDifferenceNoDamping
        or tag == IntegratorTypeTag.ExplicitDifference
        or tag == IntegratorTypeTag.NewmarkExplicit
        or tag == IntegratorTypeTag.HHTExplicit
        or tag == IntegratorTypeTag.HHTGeneralizedExplicit
        or tag == IntegratorTypeTag.HHTGeneralizedExplicit_TP
        or tag == IntegratorTypeTag.KRAlphaExplicit
        or tag == IntegratorTypeTag.AlphaOS
        or tag == IntegratorTypeTag.AlphaOSGeneralized
        or tag == IntegratorTypeTag.AlphaOS_TP
        or tag == IntegratorTypeTag.AlphaOSGeneralized_TP
    )


def uses_default_newmark(analysis: AnalysisInput) -> Bool:
    return (
        analysis.integrator_tag == IntegratorTypeTag.Unknown
        or analysis.integrator_tag == IntegratorTypeTag.Newmark
    ) and analysis.integrator_form == "D"


def pattern_type_tag(type_name: String) -> Int:
    if type_name == "Plain":
        return PatternTypeTag.Plain
    if type_name == "UniformExcitation":
        return PatternTypeTag.UniformExcitation
    if type_name == "None":
        return PatternTypeTag.`None`
    return PatternTypeTag.Unknown


def recorder_type_tag(type_name: String) -> Int:
    if type_name == "node_velocity":
        return RecorderTypeTag.NodeVelocity
    if type_name == "contact_secondary_force":
        return RecorderTypeTag.ContactSecondaryForce
    if type_name == "contact_friction_force":
        return RecorderTypeTag.ContactFrictionForce
    if type_name == "contact_scalar_force":
        return RecorderTypeTag.ContactScalarForce
    if type_name == "contact_primary_force":
        return RecorderTypeTag.ContactPrimaryForce
    if type_name == "quad_stress":
        return RecorderTypeTag.QuadStress
    if type_name == "quad_strain":
        return RecorderTypeTag.QuadStrain
    if type_name == "quad_state" or type_name == "quad_pressure":
        return RecorderTypeTag.QuadState
    if type_name == "continuum_response":
        return RecorderTypeTag.ContinuumResponse
    if type_name == "sfi_wall_response" or type_name == "mvlem_wall_response":
        return RecorderTypeTag.SfiWallResponse
    if type_name == "asd_response":
        return RecorderTypeTag.ASDResponse
    if type_name == "node_displacement":
        return RecorderTypeTag.NodeDisplacement
    if type_name == "element_force":
        return RecorderTypeTag.ElementForce
    if type_name == "element_local_force":
        return RecorderTypeTag.ElementLocalForce
    if type_name == "element_basic_force":
        return RecorderTypeTag.ElementBasicForce
    if type_name == "element_deformation":
        return RecorderTypeTag.ElementDeformation
    if type_name == "node_reaction":
        return RecorderTypeTag.NodeReaction
    if type_name == "drift":
        return RecorderTypeTag.Drift
    if type_name == "envelope_element_force":
        return RecorderTypeTag.EnvelopeElementForce
    if type_name == "envelope_element_local_force":
        return RecorderTypeTag.EnvelopeElementLocalForce
    if type_name == "envelope_node_displacement":
        return RecorderTypeTag.EnvelopeNodeDisplacement
    if type_name == "envelope_node_acceleration":
        return RecorderTypeTag.EnvelopeNodeAcceleration
    if type_name == "node_acceleration":
        return RecorderTypeTag.NodeAcceleration
    if type_name == "modal_eigen":
        return RecorderTypeTag.ModalEigen
    if type_name == "section_force":
        return RecorderTypeTag.SectionForce
    if type_name == "section_fiber_stress_strain":
        return RecorderTypeTag.SectionFiberStressStrain
    if type_name == "section_deformation":
        return RecorderTypeTag.SectionDeformation
    return RecorderTypeTag.Unknown


def element_load_type_tag(type_name: String) -> Int:
    if type_name == "beamUniform":
        return ElementLoadTypeTag.BeamUniform
    if type_name == "beamPoint":
        return ElementLoadTypeTag.BeamPoint
    if type_name == "beamTemp":
        return ElementLoadTypeTag.BeamTemp
    if type_name == "shellThermal":
        return ElementLoadTypeTag.ShellThermal
    if type_name == "beamThermal":
        return ElementLoadTypeTag.BeamThermal
    if type_name == "selfWeight":
        return ElementLoadTypeTag.SelfWeight
    if type_name == "surfaceLoader":
        return ElementLoadTypeTag.SurfaceLoader
    return ElementLoadTypeTag.Unknown


def _json_has_value(doc: JsonDocument, node_index: Int) -> Bool:
    return node_index >= 0 and doc.node_tag(node_index) != JsonValueTag.Null


def _json_key(doc: JsonDocument, object_index: Int, key: StringSpan) -> Int:
    if object_index < 0:
        return -1
    var tag = doc.node_tag(object_index)
    if tag == JsonValueTag.Null:
        return -1
    if tag != JsonValueTag.Object:
        abort("expected object for key lookup: " + String(key))
    return doc._find_key_in_object(object_index, key)


def _json_require_key(doc: JsonDocument, object_index: Int, key: StringSpan) -> Int:
    var node_index = _json_key(doc, object_index, key)
    if node_index < 0:
        abort("missing required key: " + String(key))
    return node_index


def _json_expect_array_len(doc: JsonDocument, array_index: Int, field: String) -> Int:
    if array_index < 0 or doc.node_tag(array_index) == JsonValueTag.Null:
        return 0
    if doc.node_tag(array_index) != JsonValueTag.Array:
        abort(field + " must be an array")
    return doc.node_len(array_index)


def _json_string_value(doc: JsonDocument, node_index: Int, field: String) -> String:
    if doc.node_tag(node_index) != JsonValueTag.String:
        abort(field + " must be a string")
    return doc.node_text(node_index)


def _json_number_value(doc: JsonDocument, node_index: Int, field: String) -> Float64:
    if doc.node_tag(node_index) != JsonValueTag.Number:
        abort(field + " must be a number")
    return doc.node_number(node_index)


def _required_material_param(doc: JsonDocument, params: Int, key: StringSpan) -> Float64:
    return _json_number_value(doc, _json_require_key(doc, params, key), String(key))


def _read_material_values(
    doc: JsonDocument, params: Int, kind: String, expected: Int, alternate: Int = -1
) raises -> List[Float64]:
    var values_node = _json_key(doc, params, "values")
    var count = _json_expect_array_len(doc, values_node, kind + " values")
    if count != expected and count != alternate:
        if alternate >= 0:
            raise Error(
                kind + " expects " + String(expected) + " or " + String(alternate) + " values"
            )
        raise Error(kind + " expects " + String(expected) + " values")
    var values = List[Float64](capacity=count)
    for i in range(count):
        values.append(_json_number_value(doc, doc.array_item(values_node, i), kind))
    return values^


def _read_snap_damage(
    doc: JsonDocument, params: Int, slots: Int
) raises -> List[Optional[Joint2DDamageDef]]:
    var damage: List[Optional[Joint2DDamageDef]] = []
    var array = _json_key(doc, params, "damage")
    var count = _json_expect_array_len(doc, array, "SNAP damage")
    if count not in [0, slots]:
        raise Error("SNAP damage list does not match the constructor slots")
    for i in range(slots):
        var entry = doc.array_item(array, i) if count != 0 else -1
        if not _json_has_value(doc, entry):
            damage.append(None)
            continue
        var model = _json_get_string(doc, entry, "model", "")
        var measure = _json_get_string(doc, entry, "measure", "")
        var raw = _json_require_key(doc, entry, "parameters")
        var values: List[Float64] = []
        for j in range(_json_expect_array_len(doc, raw, "SNAP damage parameters")):
            values.append(_json_number_value(doc, doc.array_item(raw, j), "SNAP damage parameter"))
        if model == "Mehanny" and len(values) in [5, 7, 9]:
            if len(values) == 5:
                values.extend([0.0, 0.0])
            if len(values) == 7:
                values.extend([1.0, 1.0])
        elif model == "NormalizedPeak" and len(values) == 2:
            if measure not in ["force", "deformation", "plastic", "energy"]:
                raise Error("SNAP NormalizedPeak measure")
        elif model == "Kratzig" and len(values) == 2:
            if values[0] <= 0.0:
                raise Error("SNAP Kratzig positive limit")
            values[1] = abs(values[1]) if values[1] != 0.0 else values[0]
        elif not (
            (model == "ParkAng" and len(values) == 3)
            or (model == "HystereticEnergy" and len(values) == 2)
        ):
            raise Error("invalid SNAP damage model or parameters")
        damage.append(Joint2DDamageDef(model, measure, values^))
    return damage^


def _read_backbone_definition(doc: JsonDocument, params: Int) raises -> UniMaterialDef:
    var kind = "Backbone"
    var names = [
        "",
        "Multilinear",
        "Arctangent",
        "Mander",
        "Raynor",
        "WeakRock",
        "VuggyLimestone",
        "ReeseSoftClay",
        "ReeseSand",
        "ReeseStiffClayAboveWS",
        "ReeseStiffClayBelowWS",
        "CementedSoil",
        "LiquefiedSand",
    ]
    var name = _json_get_string(doc, params, "backbone", "")
    var curve = BackboneKind.Multilinear
    if name not in ["Bilinear", "Trilinear"]:
        if name == "" or name not in names:
            raise Error("unknown Backbone curve " + name)
        for i in range(1, len(names)):
            if names[i] == name:
                curve = i
                break
    var count = _json_expect_array_len(
        doc, _json_require_key(doc, params, "values"), "Backbone values"
    )
    if curve == BackboneKind.Multilinear:
        if count % 2 != 0 or count < (4 if name == "Bilinear" else 6):
            raise Error("Backbone expects strain/stress pairs")
    elif curve in [BackboneKind.Arctangent, BackboneKind.ReeseStiffClayAboveWS]:
        if count not in [2, 3]:
            raise Error(name + " expects 2 or 3 values")
    elif count != (
        7 if curve
        == BackboneKind.Raynor else 2 if curve
        == BackboneKind.VuggyLimestone else 5 if curve
        in [BackboneKind.CementedSoil, BackboneKind.ReeseSand] else 4 if curve
        in [BackboneKind.ReeseStiffClayBelowWS, BackboneKind.LiquefiedSand] else 3
    ):
        raise Error("incorrect parameter count for Backbone " + name)
    var values = _read_material_values(doc, params, kind, count)
    var multiplier = _json_get_float(doc, params, "multiplier", 1.0)
    var definition = UniMaterialDef(
        UniMaterialTypeTag.Backbone,
        multiplier * backbone_response(curve, values, 0.0)[1],
        multiplier,
        Float64(curve),
        0.0,
    )
    definition.parameters = ArcPointer(values^)
    return definition^


def _read_oo_rule(doc: JsonDocument, side: Int, name: String, family: Int) raises -> OORuleDef:
    var entry = _json_require_key(doc, side, name)
    var kind = oo_rule_kind(family, _json_get_string(doc, entry, "type", ""))
    if kind == 0:
        raise Error("unknown OOHysteretic " + name + " rule")
    return OORuleDef(kind, _read_material_values(doc, entry, name, oo_rule_count(kind)))


def _read_oo_branch(doc: JsonDocument, side: Int) raises -> Tuple[List[Float64], Float64]:
    var bb = _read_backbone_definition(doc, _json_require_key(doc, side, "backbone"))
    if bb.p1 != 1.0:
        raise Error("OOHysteretic requires an unscaled backbone")
    var values = oo_hysteretic_branch(
        bb,
        _read_oo_rule(doc, side, "unloading", 0),
        _read_oo_rule(doc, side, "stiffness", 1),
        _read_oo_rule(doc, side, "strength", 2),
    )
    return (values^, bb.p0)


def read_small_material_def(doc: JsonDocument, params: Int, kind: String) raises -> UniMaterialDef:
    if kind == "ElasticMultiLinear" or kind == "MultiLinear":
        var strains = _json_key(doc, params, "strains")
        var stresses = _json_key(doc, params, "stresses")
        var count = _json_expect_array_len(doc, strains, kind + " strains")
        if count < 2 or _json_expect_array_len(doc, stresses, kind + " stresses") != count:
            raise Error(kind + " requires equal strain and stress arrays with at least two points")
        var points = List[StressStrainPoint](capacity=count)
        for i in range(count):
            var strain = _json_number_value(doc, doc.array_item(strains, i), kind + " strain")
            var stress = _json_number_value(doc, doc.array_item(stresses, i), kind + " stress")
            if i > 0 and strain <= points[i - 1].strain:
                raise Error(kind + " requires strictly increasing strain points")
            points.append(StressStrainPoint(strain, stress))
        if kind == "ElasticMultiLinear":
            var eta = _json_get_float(doc, params, "eta", ELASTIC_MULTILINEAR_DEFAULT_ETA)
            return lower_multilinear(kind, points^, eta)
        if points[0].strain <= 0.0:
            raise Error("MultiLinear requires a positive first strain point")
        return lower_multilinear(kind, points^, 0.0)
    if kind == "GNG":
        return gng_definition(
            _required_material_param(doc, params, "E"),
            _required_material_param(doc, params, "sigY"),
            _required_material_param(doc, params, "P"),
            _json_get_float(doc, params, "eta", 0.0),
        )
    if kind == "HystereticPoly":
        return hysteretic_poly_definition(
            _required_material_param(doc, params, "ka"),
            _required_material_param(doc, params, "kb"),
            _required_material_param(doc, params, "a"),
            _required_material_param(doc, params, "b1"),
            _required_material_param(doc, params, "b2"),
            _json_get_float(doc, params, "tol", 1.0e-20),
        )
    if kind == "HookGap":
        return UniMaterialDef(
            UniMaterialTypeTag.HookGap,
            _required_material_param(doc, params, "E"),
            -abs(_required_material_param(doc, params, "gapN")),
            _required_material_param(doc, params, "gapP"),
            0.0,
        )
    if kind == "ImpactMaterial" or kind == "Impact":
        return UniMaterialDef(
            UniMaterialTypeTag.ImpactMaterial,
            _required_material_param(doc, params, "K1"),
            _required_material_param(doc, params, "K2"),
            -abs(_required_material_param(doc, params, "deltaY")),
            -abs(_required_material_param(doc, params, "gap")),
        )
    if kind == "JankowskiImpact":
        var definition = UniMaterialDef(
            UniMaterialTypeTag.JankowskiImpact,
            _required_material_param(doc, params, "Kh"),
            _required_material_param(doc, params, "xi"),
            _required_material_param(doc, params, "mEff"),
            -abs(_required_material_param(doc, params, "gap")),
        )
        definition.p4 = _json_get_float(doc, params, "n", 1.5)
        return definition^
    if kind == "ElasticPowerFunc":
        var coefficients = _json_key(doc, params, "coefficients")
        var exponents = _json_key(doc, params, "exponents")
        var count = _json_expect_array_len(doc, coefficients, "ElasticPowerFunc coefficients")
        if (
            count < 1
            or count > 64
            or count != _json_expect_array_len(doc, exponents, "ElasticPowerFunc exponents")
        ):
            raise Error("ElasticPowerFunc expects 1 to 64 matching coefficients and exponents")
        var values = List[Float64](capacity=2 * count)
        for i in range(count):
            values.append(
                _json_number_value(
                    doc, doc.array_item(coefficients, i), "ElasticPowerFunc coefficient"
                )
            )
        for i in range(count):
            values.append(
                _json_number_value(doc, doc.array_item(exponents, i), "ElasticPowerFunc exponent")
            )
        return elastic_power_definition(values^, _json_get_float(doc, params, "eta", 0.0))
    if kind == "OriginCentered":
        return origin_centered_definition(_read_material_values(doc, params, kind, 6))
    if kind == "Cable":
        return UniMaterialDef(
            UniMaterialTypeTag.Cable,
            _required_material_param(doc, params, "prestress"),
            _required_material_param(doc, params, "E"),
            _required_material_param(doc, params, "effectiveUnitWeight"),
            _required_material_param(doc, params, "elementLength"),
        )
    if kind == "Elastic2":
        return UniMaterialDef(
            UniMaterialTypeTag.Elastic2,
            _required_material_param(doc, params, "E"),
            _json_get_float(doc, params, "eta", 0.0),
            0.0,
            0.0,
        )
    if kind == "FlagShape":
        return UniMaterialDef(
            UniMaterialTypeTag.FlagShape,
            _required_material_param(doc, params, "E"),
            _required_material_param(doc, params, "fy"),
            _required_material_param(doc, params, "Eh"),
            _json_get_float(doc, params, "beta", 0.0),
        )
    if kind == "HyperbolicGapMaterial":
        return hyperbolic_gap_definition(
            _required_material_param(doc, params, "Kmax"),
            _required_material_param(doc, params, "Kur"),
            _required_material_param(doc, params, "Rf"),
            _required_material_param(doc, params, "Fult"),
            _required_material_param(doc, params, "gap"),
        )
    if kind == "UniaxialJ2Plasticity":
        return UniMaterialDef(UniMaterialTypeTag.UniaxialJ2Plasticity, 0.0, 0.0, 0.0, 0.0)
    if kind == "Concrete01WithSITC":
        var definition = UniMaterialDef(
            UniMaterialTypeTag.Concrete01WithSITC,
            -abs(_required_material_param(doc, params, "fpc")),
            -abs(_required_material_param(doc, params, "epsc0")),
            -abs(_required_material_param(doc, params, "fpcu")),
            -abs(_required_material_param(doc, params, "epscu")),
        )
        definition.p4 = _json_get_float(doc, params, "endStrainSITC", 0.03)
        return definition^
    if kind in ["Steel02Thermal", "SteelECThermal", "StainlessECThermal"]:
        var count = _json_expect_array_len(
            doc, _json_require_key(doc, params, "values"), kind + " values"
        )
        if (
            (kind == "Steel02Thermal" and count not in [3, 6, 10, 11])
            or (kind == "SteelECThermal" and count not in [3, 7])
            or (kind == "StainlessECThermal" and count not in [3, 4])
        ):
            raise Error(kind + " has an invalid number of parameters")
        return thermal_steel_definition(
            kind,
            _read_material_values(doc, params, kind, count),
            _json_get_string(doc, params, "grade", ""),
        )
    if kind == "ConcreteECThermal":
        return concrete02_thermal_definition(
            _read_material_values(doc, params, kind, 7), UniMaterialTypeTag.ConcreteECThermal
        )
    if kind == "Concrete02Thermal":
        return concrete02_thermal_definition(_read_material_values(doc, params, kind, 7))
    if kind == "Concrete02IS":
        var values: List[Float64] = [
            _required_material_param(doc, params, "E0"),
            _required_material_param(doc, params, "fpc"),
            _required_material_param(doc, params, "epsc0"),
            _required_material_param(doc, params, "fpcu"),
            _required_material_param(doc, params, "epscu"),
        ]
        if (
            _json_has_key(doc, params, "rat")
            or _json_has_key(doc, params, "ft")
            or _json_has_key(doc, params, "Ets")
        ):
            for name in ["rat", "ft", "Ets"]:
                values.append(_required_material_param(doc, params, name))
        return concrete02_is_definition(values)
    if kind == "ElasticThermal":
        var softening = _json_get_string(doc, params, "softening", "")
        var mode = 0
        if softening == "steel":
            mode = 1
        elif softening == "concrete":
            mode = 2
        return elastic_thermal_definition(
            _required_material_param(doc, params, "E"),
            _required_material_param(doc, params, "alpha"),
            _json_get_float(doc, params, "eta", 0.0),
            _json_get_float(doc, params, "Eneg", 0.0),
            mode,
        )
    if kind == "ElasticPPGap":
        var modulus = _required_material_param(doc, params, "E")
        var yield_stress = _required_material_param(doc, params, "Fy")
        var gap = _required_material_param(doc, params, "gap")
        var hardening = _json_get_float(doc, params, "eta", GAP_DEFAULT_ETA)
        if modulus == 0.0 and yield_stress == 0.0:
            raise Error("ElasticPPGap requires nonzero E or Fy")
        return lower_elastic_pp_gap[True](
            modulus, yield_stress, gap, hardening, _json_get_bool(doc, params, "damage", False)
        )
    if kind == "ShearPanel":
        var count = _json_expect_array_len(
            doc, _json_require_key(doc, params, "values"), kind + " values"
        )
        if count not in [28, 39]:
            raise Error("ShearPanel expects 28 or 39 numeric properties")
        return shear_panel_definition(_read_material_values(doc, params, kind, count))
    if kind == "Pinching4":
        var values = _read_material_values(
            doc, params, kind, PINCHING4_SYMMETRIC_ARITY, PINCHING4_ASYMMETRIC_ARITY
        )
        var mode = _json_get_string(doc, params, "damage", "")
        if mode != "cycle" and mode != "energy":
            raise Error("Pinching4 damage must be cycle or energy")
        return lower_parameterized_material[UniMaterialTypeTag.Pinching4](values^, mode == "cycle")
    if kind == "ReinforcingSteel":
        var values = _read_material_values(
            doc, params, kind, REINFORCING_STEEL_REQUIRED_ARITY, REINFORCING_STEEL_PACKED_ARITY
        )
        if len(values) == REINFORCING_STEEL_REQUIRED_ARITY:
            append_reinforcing_steel_defaults(values)
        if values[6] != 0.0 and values[6] != 1.0 and values[6] != 2.0:
            raise Error("ReinforcingSteel buckling model must be 0, 1 or 2")
        if values[6] == 2.0 and (values[8] < 0.75 or values[8] > 1.0):
            raise Error("ReinforcingSteel -DMBuck alpha must be between 0.75 and 1.0")
        return lower_reinforcing_steel(values^)
    if kind == "Concrete04":
        return lower_concrete04(
            _required_material_param(doc, params, "fpc"),
            _required_material_param(doc, params, "epsc0"),
            _required_material_param(doc, params, "epscu"),
            _required_material_param(doc, params, "Ec"),
            _json_get_float(doc, params, "ft", 0.0),
            _json_get_float(doc, params, "etu", CONCRETE04_DEFAULT_ETU),
            _json_get_float(doc, params, "beta", CONCRETE04_DEFAULT_BETA),
        )
    if kind == "Concrete06":
        return lower_concrete06(
            _required_material_param(doc, params, "fc"),
            _required_material_param(doc, params, "eo"),
            _required_material_param(doc, params, "r"),
            _required_material_param(doc, params, "k"),
            _required_material_param(doc, params, "alphaC"),
            _required_material_param(doc, params, "fcr"),
            _required_material_param(doc, params, "ecr"),
            _required_material_param(doc, params, "b"),
            _required_material_param(doc, params, "alphaT"),
        )
    if kind == "Steel4":
        var values = _read_material_values(doc, params, kind, STEEL4_PACKED_ARITY)
        return lower_parameterized_material[UniMaterialTypeTag.Steel4](values^)
    if kind == "ModIMKPinching":
        var values = _read_material_values(
            doc, params, kind, MOD_IMK_PINCHING_ARITY, MOD_IMK_PINCHING_WITH_STIFFNESS_ARITY
        )
        return lower_parameterized_material[UniMaterialTypeTag.ModIMKPinching](values^)
    if kind == "Bilin02":
        var values = _read_material_values(
            doc, params, kind, BILIN02_ARITY, BILIN02_WITH_STIFFNESS_ARITY
        )
        return lower_bilin02(values)
    if kind == "ViscousDamper":
        var exponent = _required_material_param(doc, params, "alpha")
        return lower_viscous_damper(
            _required_material_param(doc, params, "K"),
            _required_material_param(doc, params, "C"),
            exponent,
            _json_get_float(doc, params, "LGap", DAMPER_DEFAULT_GAP),
            _json_get_float(doc, params, "NM", DAMPER_DEFAULT_METHOD),
            _json_get_float(doc, params, "RelTol", DAMPER_DEFAULT_REL_TOL),
            _json_get_float(doc, params, "AbsTol", DAMPER_DEFAULT_ABS_TOL),
            _json_get_float(doc, params, "MaxHalf", DAMPER_DEFAULT_MAX_HALF),
        )
    if kind == "BilinearOilDamper":
        return lower_oil_damper[True](
            _required_material_param(doc, params, "K"),
            _required_material_param(doc, params, "C"),
            _json_get_float(doc, params, "Fr", OIL_DAMPER_DEFAULT_FR),
            _json_get_float(doc, params, "p", OIL_DAMPER_DEFAULT_P),
            _json_get_float(doc, params, "LGap", DAMPER_DEFAULT_GAP),
            _json_get_float(doc, params, "NM", DAMPER_DEFAULT_METHOD),
            _json_get_float(doc, params, "RelTol", DAMPER_DEFAULT_REL_TOL),
            _json_get_float(doc, params, "AbsTol", DAMPER_DEFAULT_ABS_TOL),
            _json_get_float(doc, params, "MaxHalf", DAMPER_DEFAULT_MAX_HALF),
        )
    if kind == "Maxwell" or kind == "MaxwellMaterial":
        var exponent = _required_material_param(doc, params, "alpha")
        return lower_maxwell(
            _required_material_param(doc, params, "K"),
            _required_material_param(doc, params, "C"),
            exponent,
            _required_material_param(doc, params, "L"),
            _json_get_bool(doc, params, "returnD", False),
        )
    if kind == "TzSandCPT":
        var values: List[Float64] = [
            _required_material_param(doc, params, "qc"),
            _required_material_param(doc, params, "sigma"),
            _required_material_param(doc, params, "D"),
            _required_material_param(doc, params, "t"),
            _required_material_param(doc, params, "h"),
            _required_material_param(doc, params, "dz"),
            _required_material_param(doc, params, "dcpt"),
            _required_material_param(doc, params, "pa"),
        ]
        var delta = _json_key(doc, params, "delta_f")
        if delta >= 0:
            values.append(_json_number_value(doc, delta, "delta_f"))
        return lower_sand_cpt(kind, values)
    if kind == "QbSandCPT":
        var values: List[Float64] = [
            _required_material_param(doc, params, "qp"),
            _required_material_param(doc, params, "D"),
            _required_material_param(doc, params, "t"),
            _required_material_param(doc, params, "dcpt"),
        ]
        return lower_sand_cpt(kind, values)
    if kind in ["PyLiq1", "TzLiq1", "QzLiq1"]:
        var tz = kind == "TzLiq1"
        var is_py = kind == "PyLiq1"
        return lower_liquefaction(
            is_py,
            _required_material_param(
                doc, params, "soilType" if is_py else ("tzType" if tz else "qzType")
            ),
            _required_material_param(doc, params, "pult" if is_py else ("tult" if tz else "qult")),
            _required_material_param(doc, params, "y50" if is_py else "z50"),
            0.0 if tz else _required_material_param(doc, params, "Cd" if is_py else "suction"),
            _required_material_param(doc, params, "c"),
            0.0 if tz else _required_material_param(doc, params, "pRes" if is_py else "alpha"),
            Float64(_json_get_int(doc, params, "solidElem1", LIQUEFACTION_MISSING_TAG)),
            Float64(_json_get_int(doc, params, "solidElem2", LIQUEFACTION_MISSING_TAG)),
            Float64(_json_get_int(doc, params, "timeSeries", LIQUEFACTION_MISSING_TAG)),
            is_qz=not is_py and not tz,
        )
    if kind == "PySimple3":
        return lower_py_simple_3(
            _required_material_param(doc, params, "pult"),
            _required_material_param(doc, params, "pyield"),
            _required_material_param(doc, params, "ke"),
            _required_material_param(doc, params, "C"),
            _json_get_float(doc, params, "dashpot", PY_SIMPLE_3_DEFAULT_DASHPOT),
        )
    if kind == "Hertzdamp" or kind == "HertzDamp":
        return lower_hertz(
            _required_material_param(doc, params, "Kh"),
            _required_material_param(doc, params, "xiNorm"),
            _required_material_param(doc, params, "gap"),
            _json_get_float(doc, params, "n", HERTZDAMP_DEFAULT_EXPONENT),
        )
    if kind == "CoulombDamper":
        var method = _json_get_int(doc, params, "method", COULOMB_DEFAULT_METHOD)
        if method < 1 or method > 3:
            raise Error("CoulombDamper method must be 1, 2, or 3")
        return lower_coulomb_damper(
            _required_material_param(doc, params, "Tangent"),
            _required_material_param(doc, params, "FrictionForce"),
            _json_get_float(doc, params, "tol", COULOMB_DEFAULT_TOL),
            _json_get_float(doc, params, "dampOutTangent", COULOMB_DEFAULT_OUT_TANGENT),
            Float64(method),
            Float64(_json_get_int(doc, params, "numFlipped", COULOMB_DEFAULT_NUM_FLIPPED)),
        )
    if kind == "ViscoelasticGap":
        return lower_viscoelastic_gap(
            _required_material_param(doc, params, "K"),
            _required_material_param(doc, params, "C"),
            _required_material_param(doc, params, "gap"),
        )
    if kind == "BarSlip":
        var inputs = _read_material_values(doc, params, kind, BAR_SLIP_ARITY)
        var bond = _json_get_string(doc, params, "bond", "")
        if bond != "strong" and bond != "weak":
            raise Error("BarSlip bond must be strong or weak")
        var location = _json_get_string(doc, params, "location", "")
        if location != "beamtop" and location != "beambottom" and location != "column":
            raise Error("BarSlip location must be beamtop, beambottom, or column")
        var damage = _json_get_string(doc, params, "damage", "damage1")
        var damage_mode = BAR_SLIP_DEFAULT_DAMAGE
        if damage == "nodamage":
            damage_mode = 0
        elif damage == "damage2":
            damage_mode = 2
        elif damage != "damage1":
            raise Error("Unknown BarSlip damage mode")
        var unit = _json_get_string(doc, params, "unit", "")
        var unit_code = bar_slip_unit_code(unit)
        if unit_code < 0:
            raise Error("Unknown BarSlip unit")
        if unit_code == BAR_SLIP_DEFAULT_UNIT and _json_has_key(doc, params, "damage"):
            raise Error("BarSlip requires explicit units with a damage option")
        return lower_bar_slip(inputs, bond == "weak", location == "column", damage_mode, unit_code)
    if kind == "Concrete07":
        return lower_concrete07(
            _required_material_param(doc, params, "fpc"),
            _required_material_param(doc, params, "epsc0"),
            _required_material_param(doc, params, "Ec"),
            _required_material_param(doc, params, "fpt"),
            _required_material_param(doc, params, "epst0"),
            _required_material_param(doc, params, "xcrp"),
            _required_material_param(doc, params, "xcrn"),
            _required_material_param(doc, params, "r"),
        )
    if kind == "ConfinedConcrete01":
        return read_confined_concrete(doc, params)
    if kind == "Steel02Fatigue":
        var node = _json_require_key(doc, params, "values")
        var count = _json_expect_array_len(doc, node, "Steel02Fatigue values")
        if not steel02_fatigue_arity(count):
            raise Error("Steel02Fatigue expects 9, 12, 16 or 17 values")
        var values = _read_material_values(doc, params, kind, count)
        return lower_steel02_fatigue(values)
    if kind == "SteelBRB":
        return lower_steelbrb(
            _required_material_param(doc, params, "E"),
            _required_material_param(doc, params, "sigmaY0"),
            _required_material_param(doc, params, "sigmaY_T"),
            _required_material_param(doc, params, "alpha_T"),
            _required_material_param(doc, params, "beta_T"),
            _required_material_param(doc, params, "delta_T"),
            _required_material_param(doc, params, "sigmaY_C"),
            _required_material_param(doc, params, "alpha_C"),
            _required_material_param(doc, params, "beta_C"),
            _required_material_param(doc, params, "delta_C"),
            _json_get_float(doc, params, "Tol", STEELBRB_DEFAULT_TOLERANCE),
        )
    if kind == "SteelMP":
        return lower_steel_mp(
            _required_material_param(doc, params, "Fy"),
            _required_material_param(doc, params, "E0"),
            _required_material_param(doc, params, "b"),
            _json_get_float(doc, params, "R0", STEEL_MP_DEFAULT_R0),
            _json_get_float(doc, params, "cR1", STEEL_MP_DEFAULT_CR1),
            _json_get_float(doc, params, "cR2", STEEL_MP_DEFAULT_CR2),
            _json_get_float(doc, params, "a1", STEEL_MP_DEFAULT_A1),
            _json_get_float(doc, params, "a2", STEEL_MP_DEFAULT_A2),
        )
    if kind == "Backbone":
        return _read_backbone_definition(doc, params)
    if kind == "DegradingPinchedBW":
        return degrading_pinched_bw_definition(_read_material_values(doc, params, kind, 19))
    if kind in ["pyUCLA", "PYUCLA"]:
        return UniMaterialDef(
            UniMaterialTypeTag.PyUCLA,
            _required_material_param(doc, params, "pult"),
            _required_material_param(doc, params, "y50"),
            _required_material_param(doc, params, "Cd"),
            Float64(_json_get_int(doc, params, "soilType", 1)),
        )
    if kind == "Steel2":
        var count = _json_expect_array_len(
            doc, _json_require_key(doc, params, "values"), "Steel2 values"
        )
        return steel2_definition(_read_material_values(doc, params, kind, count))
    if kind in ["ConcreteZBH_original", "ConcreteZBH_smoothed", "ConcreteZBH_fitted"]:
        return concrete_zbh_definition(
            kind,
            _read_material_values(doc, params, kind, 20 if kind == "ConcreteZBH_fitted" else 18),
        )
    if kind in ["SteelZ01", "SteelZ01Material"]:
        var values = _read_material_values(doc, params, kind, 4, 6)
        if len(values) != 4 and len(values) != 6:
            abort("SteelZ01 requires four or six material values")
        return steel_z01_definition(values)
    if kind in ["TendonL01", "TendonL01Material"]:
        var values = _read_material_values(doc, params, kind, 5, 7)
        if len(values) != 5 and len(values) != 7:
            abort("TendonL01 requires five or seven material values")
        return tendon_l01_definition(values)
    if kind in ["ConcreteL01", "ConcreteL01Material"]:
        var values = _read_material_values(doc, params, kind, 2, 2)
        return concrete_z01_definition(values[0], values[1], True)
    if kind in ["ConcreteZ01", "ConcreteZ01Material"]:
        var values = _read_material_values(doc, params, kind, 2, 2)
        return concrete_z01_definition(values[0], values[1])
    if kind == "Steel03":
        return steel03_definition(_read_material_values(doc, params, kind, 6, 10))
    if kind in [
        "TDConcrete",
        "TDConcreteEXP",
        "TDConcreteNL",
        "TDConcreteMC10",
        "TDConcreteMC10NL",
    ]:
        return td_concrete_definition(
            kind, _read_material_values(doc, params, kind, td_concrete_parameter_count(kind))
        )
    if kind == "BoucWenInfill":
        return bouc_wen_infill_definition(_read_material_values(doc, params, kind, 15))
    if kind == "ResilienceLow":
        return resilience_low_definition(_read_material_values(doc, params, kind, 5))
    if kind == "ResilienceMaterialHR":
        return resilience_hr_definition(_read_material_values(doc, params, kind, 7))
    if kind == "SMA":
        return sma_definition(_read_material_values(doc, params, kind, 6))
    if kind == "ASD_SMA_3K":
        return asd_sma_definition(_read_material_values(doc, params, kind, 4, 5))
    if kind == "KikuchiAikenHDR" or kind == "KikuchiAikenLRB":
        var count = _json_expect_array_len(
            doc, _json_require_key(doc, params, "values"), kind + " values"
        )
        return kikuchi_aiken_definition(
            _read_material_values(doc, params, kind, count), kind == "KikuchiAikenHDR"
        )
    if kind == "ECC01":
        return ecc01_definition(_read_material_values(doc, params, kind, 14))
    if kind == "Cast" or kind == "CastFuse":
        return cast_definition(_read_material_values(doc, params, kind, 14))
    if kind == "Bilinear":
        return snap_bilinear_definition(
            _read_material_values(doc, params, kind, 9), _read_snap_damage(doc, params, 3)
        )
    var snap_mode = snap_cyclic_mode(kind)
    if snap_mode >= 0:
        var slots = 4 if snap_cyclic_linked_damage(snap_mode) else 0
        return snap_cyclic_definition(
            snap_mode,
            _read_material_values(doc, params, kind, snap_cyclic_numeric_count(snap_mode)),
            _read_snap_damage(doc, params, slots),
        )
    if kind == "SPSW02":
        var count = _json_expect_array_len(
            doc, _json_require_key(doc, params, "values"), kind + " values"
        )
        if count not in [12, 14]:
            raise Error("SPSW02 expects twelve geometry or fourteen direct properties")
        return spsw02_definition(_read_material_values(doc, params, kind, count), count == 12)
    if kind == "ConcreteSakaiKawashima":
        var values = _read_material_values(doc, params, kind, 3)
        return UniMaterialDef(
            UniMaterialTypeTag.ConcreteSakaiKawashima, values[0], values[1], values[2], 0.0
        )
    if kind in ["Dodd_Restrepo", "DoddRestrepo", "Restrepo"]:
        var count = _json_expect_array_len(
            doc, _json_require_key(doc, params, "values"), kind + " values"
        )
        if count not in [7, 8, 9]:
            raise Error("Dodd_Restrepo expects seven to nine material properties")
        return dodd_restrepo_definition(_read_material_values(doc, params, kind, count))
    if kind == "DowelType":
        var count = _json_expect_array_len(
            doc, _json_require_key(doc, params, "values"), kind + " values"
        )
        var envelope = _json_get_string(doc, params, "envelope", "")
        return dowel_type_definition(envelope, _read_material_values(doc, params, kind, count))
    if kind in ["Masonry", "Masonryt"]:
        return masonry_definition(_read_material_values(doc, params, kind, 21), kind == "Masonryt")
    if kind == "SLModel":
        return sl_model_definition(_read_material_values(doc, params, kind, 16))
    if kind == "OOHysteretic":
        var positive = _read_oo_branch(doc, _json_require_key(doc, params, "positive"))
        var values = positive[0].copy()
        var negative = _json_key(doc, params, "negative")
        if negative >= 0:
            var branch = _read_oo_branch(doc, negative)
            values.extend(branch[0].copy())
        else:
            values.extend(positive[0].copy())
        return oo_hysteretic_definition(
            values^,
            positive[1],
            _json_get_float(doc, params, "pinchX", 0.0),
            _json_get_float(doc, params, "pinchY", 1.0),
        )
    if kind == "ASDConcrete1D":
        return _parse_asd_concrete_1d(doc, params)
    if kind == "LimitState":
        var values = _asd_hardening_values(doc, params, "values")
        var curve_kind = "threePoint"
        if _json_has_key(doc, params, "rotationShear"):
            curve_kind = "rotationShear"
        elif _json_has_key(doc, params, "axial"):
            curve_kind = "axial"
        elif _json_has_key(doc, params, "shear"):
            curve_kind = "shear"
        var curve = _asd_hardening_values(doc, params, curve_kind)
        return limit_state_definition(values, curve, _json_get_bool(doc, params, "degrade", False))
    if kind == "GMG_CyclicReinforcedConcrete":
        return gmg_cyclic_reinforced_concrete_definition(
            _asd_hardening_values(doc, params, "values")
        )
    if kind == "PinchingLimitState":
        var curve_kind = "threePoint"
        if _json_has_key(doc, params, "rotationShear"):
            curve_kind = "rotationShear"
        elif _json_has_key(doc, params, "shear"):
            curve_kind = "shear"
        var curve = _asd_hardening_values(doc, params, curve_kind)
        if _json_has_key(doc, params, "column"):
            return calibrated_pinching_limit_state_definition(
                _required_material_param(doc, params, "Kelas"),
                _json_get_int(doc, params, "nodeT", -1),
                _json_get_int(doc, params, "nodeB", -1),
                _json_get_int(doc, params, "driftAxis", 0),
                _json_get_int(doc, params, "column", -1),
                _asd_hardening_values(doc, params, "values"),
                curve,
            )
        return pinching_limit_state_definition(
            _required_material_param(doc, params, "Kelas"),
            _json_get_int(doc, params, "nodeT", -1),
            _json_get_int(doc, params, "nodeB", -1),
            _json_get_int(doc, params, "driftAxis", 0),
            _asd_hardening_values(doc, params, "values"),
            curve,
        )
    if kind == "ASDSteel1D":
        if _json_has_key(doc, params, "buckling"):
            if _json_get_float(doc, params, "buckling", 0.0) <= 0.0 or (
                _json_get_float(doc, params, "radius", 0.0) <= 0.0
            ):
                raise Error("ASDSteel1D buckling requires positive length and radius")
        if (
            _json_has_key(doc, params, "slip")
            and _json_get_float(doc, params, "radius", 0.0) <= 0.0
        ):
            raise Error("ASDSteel1D slip requires a positive bar radius")
        return asd_steel_1d_definition(
            _required_material_param(doc, params, "E"),
            [
                _required_material_param(doc, params, "sy"),
                _required_material_param(doc, params, "su"),
                _required_material_param(doc, params, "eu"),
                _json_get_float(doc, params, "K_alpha", 0.5),
                Float64(Int(_json_get_bool(doc, params, "implex", False))),
                Float64(
                    Int(
                        _json_has_key(doc, params, "implexErrorTolerance")
                        or _json_has_key(doc, params, "implexTimeReductionLimit")
                    )
                ),
                _json_get_float(doc, params, "implexErrorTolerance", 0.05),
                _json_get_float(doc, params, "implexTimeReductionLimit", 0.01),
                Float64(Int(_json_get_bool(doc, params, "auto_regularization", False))),
                Float64(Int(_json_get_bool(doc, params, "fracture", False))),
                _json_get_float(doc, params, "radius", 0.0),
                _json_get_float(doc, params, "buckling", 0.0),
                _json_get_float(doc, params, "max_iter", 100.0),
                _json_get_float(doc, params, "tolU", 1.0e-6),
                _json_get_float(doc, params, "tolR", 1.0e-6),
            ],
        )
    if kind == "SteelDRC":
        var count = _json_expect_array_len(
            doc, _json_require_key(doc, params, "values"), kind + " values"
        )
        if count not in [5, 15]:
            raise Error("SteelDRC expects five backbone values or fifteen normalized properties")
        var values = _read_material_values(doc, params, kind, count)
        if count == 5:
            values.extend([3.0, 0.0, 0.0, -1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0])
        return steel_drc_definition(values^)
    if kind == "DoddRestr":
        var count = _json_expect_array_len(
            doc, _json_require_key(doc, params, "values"), kind + " values"
        )
        if count not in [9, 12]:
            raise Error("DoddRestr expects nine or twelve material properties")
        return dodd_restr_definition(_read_material_values(doc, params, kind, count))
    if kind == "FRPConfinedConcrete02":
        var count = _json_expect_array_len(
            doc, _json_require_key(doc, params, "values"), kind + " values"
        )
        if count not in [6, 8, 10]:
            raise Error(
                "FRPConfinedConcrete02 expects six unconfined, eight ultimate or ten jacket values"
            )
        return frp_confined_concrete02_definition(_read_material_values(doc, params, kind, count))
    if kind == "FRCC":
        return frcc_definition(_read_material_values(doc, params, kind, 24))
    if kind == "SmoothPSConcrete":
        var count = _json_expect_array_len(
            doc, _json_require_key(doc, params, "values"), kind + " values"
        )
        if count < 3 or count > 6:
            raise Error("SmoothPSConcrete expects three to six material properties")
        return smooth_ps_concrete_definition(_read_material_values(doc, params, kind, count))
    if kind in ["SAWS", "SAWSMaterial"]:
        return saws_definition(_read_material_values(doc, params, kind, 10))
    if kind == "Bond_SP01" or kind == "Bond":
        var count = _json_expect_array_len(
            doc, _json_require_key(doc, params, "values"), kind + " values"
        )
        if count not in [6, 10]:
            raise Error(kind + " expects six or ten material properties")
        return bond_sp01_definition(_read_material_values(doc, params, kind, count))
    if kind == "SteelFractureDI":
        return steel_fracture_di_definition(_read_material_values(doc, params, kind, 15))
    if kind == "UVCuniaxial":
        return uvc_uniaxial_definition(_read_material_values(doc, params, kind, 7, 23))
    if kind == "ConcretewBeta":
        return concrete_beta_definition(_read_material_values(doc, params, kind, 11, 21))
    if kind == "ConcreteD":
        return concrete_d_definition(_read_material_values(doc, params, kind, 7, 9))
    if kind in ["AxialSp", "AxialSpHD"]:
        var hardening = kind == "AxialSpHD"
        return axial_spring_definition(
            _read_material_values(doc, params, kind, 3, 9 if hardening else 7), hardening
        )
    if kind in ["Trilinwp", "Trilinwp2"]:
        var symmetric = kind == "Trilinwp2"
        return trilinwp_definition(
            _read_material_values(doc, params, kind, 16 if symmetric else 20), symmetric
        )
    if kind == "BWBN":
        return bwbn_definition(_read_material_values(doc, params, kind, 14))
    if kind == "BoucWenOriginal":
        return UniMaterialDef(
            UniMaterialTypeTag.BoucWenOriginal,
            _required_material_param(doc, params, "E"),
            _required_material_param(doc, params, "fy"),
            _required_material_param(doc, params, "alphaL"),
            _json_get_float(doc, params, "alphaNL", 0.0),
            _json_get_float(doc, params, "mu", 2.0),
            _json_get_float(doc, params, "eta", 1.0),
            _json_get_float(doc, params, "beta", 0.5),
            _json_get_float(doc, params, "gamma", 0.5),
            _json_get_float(doc, params, "tolerance", 1.0e-8),
            Float64(_json_get_int(doc, params, "maxIterations", 25)),
            0.0,
        )
    if kind == "BoucWen":
        return lower_boucwen(
            _required_material_param(doc, params, "alpha"),
            _required_material_param(doc, params, "k0"),
            _required_material_param(doc, params, "n"),
            _required_material_param(doc, params, "gamma"),
            _required_material_param(doc, params, "beta"),
            _required_material_param(doc, params, "A0"),
            _required_material_param(doc, params, "deltaA"),
            _required_material_param(doc, params, "deltaNu"),
            _required_material_param(doc, params, "deltaEta"),
            _json_get_float(doc, params, "tolerance", BOUCWEN_DEFAULT_TOLERANCE),
            Float64(_json_get_int(doc, params, "maxIterations", BOUCWEN_DEFAULT_ITERATIONS)),
        )
    if kind == "SelfCentering":
        return lower_selfcentering(
            _required_material_param(doc, params, "k1"),
            _required_material_param(doc, params, "k2"),
            _required_material_param(doc, params, "ActF"),
            _required_material_param(doc, params, "beta"),
            _json_get_float(doc, params, "SlipDef", SELFCENTERING_DEFAULT_SLIP),
            _json_get_float(doc, params, "BearDef", SELFCENTERING_DEFAULT_BEAR),
            _json_get_float(doc, params, "rBear", SELFCENTERING_DEFAULT_RBEAR),
        )
    if kind == "HystereticSM":
        var values = _read_material_values(doc, params, kind, HYSTERETIC_SM_ARITY)
        if _json_has_key(doc, params, "defoLimitStates") or _json_has_key(
            doc, params, "forceLimitStates"
        ):
            var deformation = _asd_hardening_values(doc, params, "defoLimitStates")
            values.append(Float64(len(deformation)))
            values.extend(deformation^)
            values.extend(_asd_hardening_values(doc, params, "forceLimitStates"))
        return lower_parameterized_material[UniMaterialTypeTag.HystereticSM](values^)
    if kind == "IMKBilin":
        var values = _read_material_values(doc, params, kind, IMK_BILIN_ARITY)
        return lower_parameterized_material[UniMaterialTypeTag.IMKBilin](values^)
    if kind == "IMKPinching":
        var values = _read_material_values(doc, params, kind, IMK_PINCHING_ARITY)
        return lower_parameterized_material[UniMaterialTypeTag.IMKPinching](values^)
    if kind == "IMKPeakOriented":
        var values = _read_material_values(doc, params, kind, IMK_PEAK_ORIENTED_ARITY)
        return lower_parameterized_material[UniMaterialTypeTag.IMKPeakOriented](values^)
    if kind in ["Hardening", "Hardening02"]:
        var modulus = _required_material_param(doc, params, "E")
        var yield_stress = _required_material_param(doc, params, "sigmaY")
        var isotropic = _required_material_param(doc, params, "Hiso")
        var kinematic = _required_material_param(doc, params, "Hkin")
        if kind == "Hardening" and (modulus <= 0.0 or modulus + isotropic + kinematic == 0.0):
            raise Error("Hardening requires E > 0 and a nonzero return mapping denominator")
        return lower_hardening(
            modulus,
            yield_stress,
            isotropic,
            kinematic,
            _json_get_float(doc, params, "eta", HARDENING_DEFAULT_ETA),
            kind == "Hardening02",
        )
    if kind == "ElasticPP":
        var E = _required_material_param(doc, params, "E")
        var positive = _required_material_param(doc, params, "epsyP")
        var negative = _json_get_float(doc, params, "epsyN", positive)
        var offset = _json_get_float(doc, params, "eps0", ELASTIC_PP_DEFAULT_OFFSET)
        if E <= 0.0:
            raise Error("ElasticPP E must be positive")
        return lower_elastic_pp(E, positive, negative, offset)
    if kind == "ElasticBilin":
        var first = _required_material_param(doc, params, "E1P")
        var second = _required_material_param(doc, params, "E2P")
        var breakpoint = _required_material_param(doc, params, "eps2P")
        var negative_first = first
        var negative_second = second
        var negative_breakpoint = breakpoint
        if (
            _json_has_key(doc, params, "E1N")
            or _json_has_key(doc, params, "E2N")
            or _json_has_key(doc, params, "eps2N")
        ):
            negative_first = _required_material_param(doc, params, "E1N")
            negative_second = _required_material_param(doc, params, "E2N")
            negative_breakpoint = _required_material_param(doc, params, "eps2N")
        return lower_elastic_bilin(
            first,
            second,
            breakpoint,
            negative_first,
            negative_second,
            negative_breakpoint,
        )
    var E = _required_material_param(doc, params, "E")
    var travel = _required_material_param(doc, params, "freeTravel")
    var initial = _required_material_param(doc, params, "freeTravelInitial")
    var mode = _required_material_param(doc, params, "RatType")
    if E <= 0.0 or (mode == 1.0 and travel <= 0.0):
        raise Error("Ratchet requires positive stiffness and positive travel in discrete mode")
    return lower_ratchet(E, travel, initial, mode)


def read_wall_material_def(doc: JsonDocument, params: Int, kind: String) raises -> UniMaterialDef:
    if kind == "ConcreteCM":
        var gap_close = _json_get_float(
            doc, params, "gap_close", Float64(CONCRETE_CM_DEFAULT_GAP_CLOSE)
        )
        var monotonic = _json_get_float(
            doc, params, "monotonic", Float64(CONCRETE_CM_DEFAULT_MONOTONIC)
        )
        if (gap_close != 0.0 and gap_close != 1.0) or (monotonic != 0.0 and monotonic != 1.0):
            abort("ConcreteCM gap_close and monotonic must be 0 or 1")
        return lower_concrete_cm(
            _required_material_param(doc, params, "fpcc"),
            _required_material_param(doc, params, "epcc"),
            _required_material_param(doc, params, "Ec"),
            _required_material_param(doc, params, "rc"),
            _required_material_param(doc, params, "xcrn"),
            _required_material_param(doc, params, "ft"),
            _required_material_param(doc, params, "et"),
            _required_material_param(doc, params, "rt"),
            _required_material_param(doc, params, "xcrp"),
            gap_close,
            monotonic,
        )
    return lower_steelmpf(
        _required_material_param(doc, params, "fyp"),
        _required_material_param(doc, params, "fyn"),
        _required_material_param(doc, params, "E0"),
        _required_material_param(doc, params, "bp"),
        _required_material_param(doc, params, "bn"),
        _required_material_param(doc, params, "R0"),
        _required_material_param(doc, params, "cR1"),
        _required_material_param(doc, params, "cR2"),
        _json_get_float(doc, params, "a1", STEELMPF_DEFAULT_A1),
        _json_get_float(doc, params, "a2", STEELMPF_DEFAULT_A2),
        _json_get_float(doc, params, "a3", STEELMPF_DEFAULT_A3),
        _json_get_float(doc, params, "a4", STEELMPF_DEFAULT_A4),
    )


def _json_int_value(doc: JsonDocument, node_index: Int, field: String) -> Int:
    return Int(_json_number_value(doc, node_index, field))


def _json_bool_value(doc: JsonDocument, node_index: Int, field: String) -> Bool:
    if doc.node_tag(node_index) != JsonValueTag.Bool:
        abort(field + " must be a boolean")
    return doc.node_bool(node_index)


def _json_get_string(
    doc: JsonDocument,
    object_index: Int,
    key: StringSpan,
    default: String,
) -> String:
    var node_index = _json_key(doc, object_index, key)
    if node_index < 0:
        return default
    return _json_string_value(doc, node_index, String(key))


def _json_get_float(
    doc: JsonDocument,
    object_index: Int,
    key: StringSpan,
    default: Float64,
) -> Float64:
    var node_index = _json_key(doc, object_index, key)
    if node_index < 0:
        return default
    return _json_number_value(doc, node_index, String(key))


def _json_get_int(doc: JsonDocument, object_index: Int, key: StringSpan, default: Int) -> Int:
    var node_index = _json_key(doc, object_index, key)
    if node_index < 0:
        return default
    return _json_int_value(doc, node_index, String(key))


def _elliptical_response_code(code: String) -> Int:
    if code == "P":
        return 0
    if code == "Vy":
        return 1
    if code == "Vz":
        return 2
    if code == "T":
        return 3
    if code == "My":
        return 4
    if code == "Mz":
        return 5
    abort("invalid Elliptical2 section response code")


def _append_integrated_section_fibers(
    mut case_input: CaseInput,
    mut parsed: SectionInput,
    integrated: List[IntegratedFiber],
):
    parsed.fiber_offset = len(case_input.fibers)
    parsed.fiber_count = len(integrated)
    for fiber in integrated:
        var item = FiberInput()
        item.y = fiber.y
        item.z = fiber.z
        item.area = fiber.area
        item.material = fiber.material
        case_input.fibers.append(item)


def _json_get_bool(doc: JsonDocument, object_index: Int, key: StringSpan, default: Bool) -> Bool:
    var node_index = _json_key(doc, object_index, key)
    if node_index < 0:
        return default
    return _json_bool_value(doc, node_index, String(key))


def _json_has_key(doc: JsonDocument, object_index: Int, key: StringSpan) -> Bool:
    return _json_key(doc, object_index, key) >= 0


def _asd_hardening_values(doc: JsonDocument, params: Int, key: StringSpan) raises -> List[Float64]:
    var index = _json_key(doc, params, key)
    var result: List[Float64] = []
    for i in range(_json_expect_array_len(doc, index, String(key))):
        result.append(_json_number_value(doc, doc.array_item(index, i), String(key)))
    return result^


def _parse_asd_concrete_1d(doc: JsonDocument, params: Int) raises -> UniMaterialDef:
    var modulus = _required_material_param(doc, params, "E")
    if modulus <= 0.0:
        raise Error("ASDConcrete1D requires positive E")
    var options = ASDConcrete1DOptions()
    options.viscosity = _json_get_float(doc, params, "eta", 0.0)
    options.tangent = _json_get_bool(doc, params, "tangent", False)
    options.implex = _json_get_bool(doc, params, "implex", False)
    options.extrapolation = _json_get_float(doc, params, "implexAlpha", 1.0)
    options.control = _json_has_key(doc, params, "implexErrorTolerance") or _json_has_key(
        doc, params, "implexTimeReductionLimit"
    )
    options.tolerance = _json_get_float(doc, params, "implexErrorTolerance", 0.05)
    options.minimum_step = _json_get_float(doc, params, "implexTimeReductionLimit", 0.01)
    options.regularize = _json_has_key(doc, params, "lch_ref")
    options.reference_length = _json_get_float(doc, params, "lch_ref", 1.0)
    if _json_has_key(doc, params, "fc"):
        var fc = _json_get_float(doc, params, "fc", 0.0)
        var ft = _json_get_float(doc, params, "ft", 0.1 * fc)
        if fc <= 0.0 or ft <= 0.0:
            raise Error("ASDConcrete1D requires positive fc and ft")
        return asd_concrete_1d_definition(modulus, asd_concrete_1d_curves(options, fc, ft))
    var te = _asd_hardening_values(doc, params, "Te")
    var ts = _asd_hardening_values(doc, params, "Ts")
    var td = _asd_hardening_values(doc, params, "Td")
    var ce = _asd_hardening_values(doc, params, "Ce")
    var cs = _asd_hardening_values(doc, params, "Cs")
    var cd = _asd_hardening_values(doc, params, "Cd")
    asd_concrete_1d_check_table(te, ts, td)
    asd_concrete_1d_check_table(ce, cs, cd)
    return asd_concrete_1d_definition(
        modulus, asd_concrete_1d_tables(options, te, ts, td, ce, cs, cd)
    )


def _parse_asd_concrete(doc: JsonDocument, params: Int, modulus: Float64) raises -> ASDConcrete3D:
    var nu = _json_get_float(doc, params, "nu", 0.0)
    var kc = _json_get_float(doc, params, "Kc", 2.0 / 3.0)
    if modulus <= 0.0 or kc < 2.0 / 3.0 or kc > 1.0:
        abort("ASDConcrete3D requires positive E and Kc between 2/3 and 1")
    var auto_regularize = _json_has_key(doc, params, "lch_ref")
    var length = _json_get_float(doc, params, "lch_ref", 1.0)
    var tensile: ASDHardeningLaw
    var compressive: ASDHardeningLaw
    if _json_has_key(doc, params, "fc"):
        var fc = _json_get_float(doc, params, "fc", 0.0)
        var ft = _json_get_float(doc, params, "ft", 0.1 * fc)
        var generated = asd_strength_laws(modulus, fc, ft, length, auto_regularize)
        tensile = generated[0]
        compressive = generated[1]
        length = generated[2]
    else:
        tensile = ASDHardeningLaw(
            modulus,
            _asd_hardening_values(doc, params, "Te"),
            _asd_hardening_values(doc, params, "Ts"),
            _asd_hardening_values(doc, params, "Td"),
        )
        compressive = ASDHardeningLaw(
            modulus,
            _asd_hardening_values(doc, params, "Ce"),
            _asd_hardening_values(doc, params, "Cs"),
            _asd_hardening_values(doc, params, "Cd"),
        )
    var ft_max = tensile.max_stress()
    var ratio = max(5.0, compressive.max_stress() / ft_max) if ft_max > 0.0 else 1.0
    return ASDConcrete3D(
        modulus,
        nu,
        kc,
        _json_get_float(doc, params, "eta", 0.0),
        _json_get_float(doc, params, "cdf", 0.0),
        tensile^,
        compressive^,
        ratio,
        asd_crack_normals(_json_get_int(doc, params, "nct", 0)),
        asd_crack_normals(_json_get_int(doc, params, "ncc", 0)),
        abs(_json_get_float(doc, params, "smoothingAngle", 45.0)) * 3.14159265358979323846 / 180.0,
        length,
        auto_regularize,
        _json_get_bool(doc, params, "tangent", False),
        _json_get_bool(doc, params, "implex", False),
        _json_get_float(doc, params, "implexAlpha", 1.0),
        _json_has_key(doc, params, "implexErrorTolerance")
        or _json_has_key(doc, params, "implexTimeReductionLimit"),
        _json_get_float(doc, params, "implexErrorTolerance", 0.05),
        _json_get_float(doc, params, "implexTimeReductionLimit", 0.01),
        1.0,
    )


def _json_get_array_item(
    doc: JsonDocument, array_index: Int, item_index: Int, field: String
) raises -> Int:
    if doc.node_tag(array_index) != JsonValueTag.Array:
        abort(field + " must be an array")
    return doc.array_item(array_index, item_index)


def _algorithm_options_tag(doc: JsonDocument, tag: Int, options_index: Int) raises -> Int:
    if tag == AnalysisAlgorithmTag.ModifiedNewton:
        var tangent = _json_get_string(doc, options_index, "tangent", "current")
        if tangent == "hall":
            return AnalysisAlgorithmTag.ModifiedNewtonHall
        if tangent == "secant":
            return AnalysisAlgorithmTag.ModifiedNewtonSecant
        if tangent == "initial":
            return AnalysisAlgorithmTag.ModifiedNewtonInitial
        if tangent != "current":
            abort("unsupported ModifiedNewton tangent: " + tangent)
        return tag
    if tag != AnalysisAlgorithmTag.BFGS:
        return tag
    var tangent = _json_get_string(doc, options_index, "tangent", "current")
    if tangent == "initial":
        return AnalysisAlgorithmTag.BFGSInitial
    if tangent == "secant":
        return AnalysisAlgorithmTag.BFGSSecant
    if tangent != "current":
        abort("unsupported BFGS tangent: " + tangent)
    return tag


def _acceleration_tangent(value: String) raises -> Int:
    if value == "current":
        return NewtonTangent.Current
    if value == "initial":
        return NewtonTangent.Initial
    if value == "noTangent":
        return NewtonTangent.NoTangent
    abort("unsupported Newton acceleration tangent: " + value)


def _acceleration_options(doc: JsonDocument, tag: Int, index: Int) raises -> AccelerationOptions:
    var options = AccelerationOptions()
    if tag == AnalysisAlgorithmTag.ModifiedNewton:
        options.factor_once = _json_get_bool(doc, index, "factorOnce", False)
        return options
    if tag == AnalysisAlgorithmTag.ModifiedNewtonHall:
        options.initial_weight = _json_get_float(doc, index, "initialFactor", 0.1)
        options.current_weight = _json_get_float(doc, index, "currentFactor", 0.9)
        return options
    if tag == AnalysisAlgorithmTag.ExpressNewton:
        options.fixed_iterations = max(0, _json_get_int(doc, index, "nIter", 2))
        options.factor_once = _json_get_bool(doc, index, "factorOnce", False)
        var multiplier = _json_get_float(doc, index, "kMultiplier", 1.0)
        var tangent = _acceleration_tangent(_json_get_string(doc, index, "tangent", "current"))
        if tangent == NewtonTangent.Initial:
            options.initial_weight = multiplier
            options.current_weight = 0.0
        elif tangent == NewtonTangent.Current:
            options.current_weight = multiplier
        else:
            abort("ExpressNewton tangent must be initial or current")
        return options
    if tag == AnalysisAlgorithmTag.NewtonHallM:
        var initial = _json_key(doc, index, "initialFactor")
        if initial < 0:
            abort("NewtonHallM requires algorithm_options.initialFactor")
        options.initial_weight = _json_number_value(doc, initial, "initialFactor")
        var method = _json_get_string(doc, index, "method", "exp")
        options.hall_alpha = _json_get_float(doc, index, "alpha", 0.01)
        if method == "exp":
            options.hall_method = HallMethod.Exponential
        elif method == "sigmoid":
            options.hall_method = HallMethod.Sigmoid
            options.hall_midpoint = _json_get_float(doc, index, "c", 100.0)
        elif method == "constant":
            options.current_weight = _json_get_float(doc, index, "c", 100.0)
        else:
            abort("unsupported NewtonHallM method: " + method)
        return options
    options.increment = _acceleration_tangent(_json_get_string(doc, index, "increment", "current"))
    options.iterate = _acceleration_tangent(_json_get_string(doc, index, "iterate", "current"))
    options.max_dim = _json_get_int(doc, index, "maxDim", 3)
    options.terms = _json_get_int(doc, index, "numTerms", 2)
    var cutout = _json_key(doc, index, "cutOut")
    if cutout >= 0:
        if _json_expect_array_len(doc, cutout, "cutOut") != 2:
            abort("SecantNewton cutOut must contain R1 and R2")
        options.cut_out = True
        options.r1 = _json_number_value(doc, doc.array_item(cutout, 0), "cutOut R1")
        options.r2 = _json_number_value(doc, doc.array_item(cutout, 1), "cutOut R2")
    return options


def _line_search_options(doc: JsonDocument, index: Int, options: Int) raises -> LineSearchOptions:
    var name = _json_get_string(doc, options, "type", "InitialInterpolated")
    var kind = LineSearchKind.InitialInterpolated
    if name == "Bisection":
        kind = LineSearchKind.Bisection
    elif name == "Secant":
        kind = LineSearchKind.Secant
    elif name == "RegulaFalsi" or name == "LinearInterpolated":
        kind = LineSearchKind.RegulaFalsi
    elif name != "InitialInterpolated":
        abort("unsupported NewtonLineSearch type: " + name)
    var legacy_tol = _json_get_float(
        doc, index, "line_search_eta", _json_get_float(doc, options, "alpha", 0.8)
    )
    if legacy_tol <= 0.0:
        legacy_tol = 0.8
    return LineSearchOptions(
        kind,
        _json_get_float(doc, options, "tol", legacy_tol),
        _json_get_int(doc, options, "maxIter", 10),
        _json_get_float(doc, options, "minEta", 0.1),
        _json_get_float(doc, options, "maxEta", 10.0),
        _json_get_int(doc, options, "pFlag", 1),
    )


def _test_options(
    doc: JsonDocument, index: Int, tag: Int, defaults: ConvergenceTestOptions
) raises -> ConvergenceTestOptions:
    var print_flag = _json_get_int(doc, index, "test_print_flag", defaults.print_flag)
    var norm_type = defaults.norm_type
    var max_incr = _json_get_int(doc, index, "test_max_incr", defaults.max_incr)
    var max_tol = defaults.max_tol
    var extra_args = _json_key(doc, index, "test_extra_args")
    if extra_args >= 0:
        var length = _json_expect_array_len(doc, extra_args, "test_extra_args")
        norm_type = 2
        if length > 0:
            var arg = doc.array_item(extra_args, 0)
            if doc.node_tag(arg) == JsonValueTag.String:
                norm_type = atol(StringSpan(doc.node_text(arg)))
            else:
                norm_type = _json_int_value(doc, arg, "test_extra_args[0]")
        if length > 1 and (
            tag == NonlinearTestTypeTag.NormDispIncr
            or tag == NonlinearTestTypeTag.NormUnbalance
            or tag == NonlinearTestTypeTag.EnergyIncr
        ):
            var arg = doc.array_item(extra_args, 1)
            if doc.node_tag(arg) == JsonValueTag.String:
                max_tol = atof(StringSpan(doc.node_text(arg)))
            else:
                max_tol = _json_number_value(doc, arg, "test_extra_args[1]")
    return ConvergenceTestOptions(
        norm_type,
        print_flag,
        _json_get_float(doc, index, "test_unbalance_tol", defaults.unbalance_tol),
        max_incr,
        max_tol,
    )


def _json_get_float_alias2(
    doc: JsonDocument,
    object_index: Int,
    key_1: StringSpan,
    key_2: StringSpan,
    default: Float64,
) -> Float64:
    var node_index = _json_key(doc, object_index, key_1)
    if node_index >= 0:
        return _json_number_value(doc, node_index, String(key_1))
    node_index = _json_key(doc, object_index, key_2)
    if node_index >= 0:
        return _json_number_value(doc, node_index, String(key_2))
    return default


def _json_get_float_alias3(
    doc: JsonDocument,
    object_index: Int,
    key_1: StringSpan,
    key_2: StringSpan,
    key_3: StringSpan,
    default: Float64,
) -> Float64:
    var node_index = _json_key(doc, object_index, key_1)
    if node_index >= 0:
        return _json_number_value(doc, node_index, String(key_1))
    node_index = _json_key(doc, object_index, key_2)
    if node_index >= 0:
        return _json_number_value(doc, node_index, String(key_2))
    node_index = _json_key(doc, object_index, key_3)
    if node_index >= 0:
        return _json_number_value(doc, node_index, String(key_3))
    return default


def _numeric_token_start(bytes: Span[Byte, _], idx: Int) -> Bool:
    var ch = bytes[idx]
    if ch >= Byte(ord("0")) and ch <= Byte(ord("9")):
        return True
    if ch == Byte(ord(".")):
        return (
            idx + 1 < len(bytes)
            and bytes[idx + 1] >= Byte(ord("0"))
            and bytes[idx + 1] <= Byte(ord("9"))
        )
    if ch == Byte(ord("+")) or ch == Byte(ord("-")):
        if idx + 1 >= len(bytes):
            return False
        var next = bytes[idx + 1]
        return (next >= Byte(ord("0")) and next <= Byte(ord("9"))) or next == Byte(ord("."))
    return False


def _parse_numeric_values_text(text: String, values_path: String) raises -> List[Float64]:
    var values: List[Float64] = []
    var bytes = text.as_bytes()
    var i = 0
    while i < len(bytes):
        if not _numeric_token_start(bytes, i):
            i += 1
            continue

        var start = i
        if bytes[i] == Byte(ord("+")) or bytes[i] == Byte(ord("-")):
            i += 1
        var digit_count = 0
        while i < len(bytes) and bytes[i] >= Byte(ord("0")) and bytes[i] <= Byte(ord("9")):
            i += 1
            digit_count += 1
        if i < len(bytes) and bytes[i] == Byte(ord(".")):
            i += 1
            while i < len(bytes) and bytes[i] >= Byte(ord("0")) and bytes[i] <= Byte(ord("9")):
                i += 1
                digit_count += 1
        if digit_count == 0:
            i = start + 1
            continue

        if i < len(bytes) and (
            bytes[i] == Byte(ord("e"))
            or bytes[i] == Byte(ord("E"))
            or bytes[i] == Byte(ord("d"))
            or bytes[i] == Byte(ord("D"))
        ):
            var exponent_end = i + 1
            if exponent_end < len(bytes) and (
                bytes[exponent_end] == Byte(ord("+")) or bytes[exponent_end] == Byte(ord("-"))
            ):
                exponent_end += 1
            var exponent_digits = 0
            while (
                exponent_end < len(bytes)
                and bytes[exponent_end] >= Byte(ord("0"))
                and bytes[exponent_end] <= Byte(ord("9"))
            ):
                exponent_end += 1
                exponent_digits += 1
            if exponent_digits > 0:
                i = exponent_end

        var token = String(StringSpan(unsafe_from_utf8=bytes[start:i]))
        token = token.replace("D", "E").replace("d", "e")
        values.append(atof(StringSpan(token)))
    if len(values) == 0:
        abort("Path time_series values_path had no numeric values: " + values_path)
    return values^


def _load_path_time_series_values_native(
    doc: JsonDocument, ts_index: Int, source_info: CaseSourceInfo
) raises -> List[Float64]:
    var values_path = _json_get_string(doc, ts_index, "values_path", "")
    if values_path == "":
        values_path = _json_get_string(doc, ts_index, "path", "")
    if values_path == "":
        abort("Path time_series missing values_path")

    var resolved_path = values_path
    if not values_path.startswith("/") and source_info.case_dir != "":
        var candidate = String(Path(source_info.case_dir) / values_path)
        if Path(candidate).exists():
            resolved_path = candidate
    if not Path(resolved_path).exists():
        abort("Path time_series values_path not found: " + values_path)
    return _parse_numeric_values_text(read_text_native(resolved_path), resolved_path)


def _append_time_series_entry_native(
    doc: JsonDocument,
    ts_index: Int,
    source_info: CaseSourceInfo,
    mut parsed: List[TimeSeriesInput],
    mut values_pool: List[Float64],
    mut time_pool: List[Float64],
) raises:
    if doc.node_tag(ts_index) != JsonValueTag.Object:
        abort("time_series entry must be object")
    var parsed_entry = TimeSeriesInput()
    parsed_entry.tag = _json_get_int(doc, ts_index, "tag", -1)
    parsed_entry.factor = _json_get_float(doc, ts_index, "factor", 1.0)
    parsed_entry.pattern_scale = _json_get_float(doc, ts_index, "pattern_scale", 1.0)

    var typ = _json_get_string(doc, ts_index, "type", "")
    if typ == "PathFile":
        typ = "Path"

    if typ == "Constant":
        parsed_entry.type_tag = TimeSeriesTypeTag.Constant
        parsed.append(parsed_entry)
        return
    if typ == "Linear":
        parsed_entry.type_tag = TimeSeriesTypeTag.Linear
        parsed.append(parsed_entry)
        return
    # Strut JSON only. The generator supplies a calibrated harmonic series.
    if typ == "ContinuousMotion":
        var coefficients = _json_key(doc, ts_index, "coefficients")
        if (
            coefficients < 0
            or _json_expect_array_len(doc, coefficients, "ContinuousMotion coefficients")
            != MOTION_SIZE
        ):
            abort("ContinuousMotion requires 201 coefficients")
        parsed_entry.type_tag = TimeSeriesTypeTag.ContinuousMotion
        parsed_entry.start_time = _json_get_float(doc, ts_index, "start_time", 0.0)
        parsed_entry.values_offset = len(values_pool)
        parsed_entry.values_count = MOTION_SIZE
        for i in range(MOTION_SIZE):
            values_pool.append(
                _json_number_value(
                    doc,
                    _json_get_array_item(doc, coefficients, i, "ContinuousMotion coefficients"),
                    "ContinuousMotion coefficient",
                )
            )
        if not (values_pool[parsed_entry.values_offset + 192] > 0):
            abort("ContinuousMotion duration must be positive")
        parsed.append(parsed_entry)
        return
    if typ == "Path":
        parsed_entry.type_tag = TimeSeriesTypeTag.Path
        var values_index = _json_key(doc, ts_index, "values")
        if values_index >= 0 and (
            _json_has_key(doc, ts_index, "values_path") or _json_has_key(doc, ts_index, "path")
        ):
            abort("Path time_series cannot specify both values and values_path/path")

        parsed_entry.values_offset = len(values_pool)
        if values_index >= 0:
            var values_count = _json_expect_array_len(doc, values_index, "time_series values")
            parsed_entry.values_count = values_count
            for i in range(values_count):
                values_pool.append(
                    _json_number_value(
                        doc,
                        _json_get_array_item(doc, values_index, i, "time_series values"),
                        "time_series values",
                    )
                )
        else:
            var loaded_values = _load_path_time_series_values_native(doc, ts_index, source_info)
            parsed_entry.values_count = len(loaded_values)
            for i in range(len(loaded_values)):
                values_pool.append(loaded_values[i])
        parsed_entry.has_dt = _json_has_key(doc, ts_index, "dt")
        if parsed_entry.has_dt:
            parsed_entry.dt = _json_get_float(doc, ts_index, "dt", 0.0)
        parsed_entry.start_time = _json_get_float(doc, ts_index, "start_time", 0.0)
        parsed_entry.use_last = _json_get_bool(doc, ts_index, "use_last", False)
        var time_index = _json_key(doc, ts_index, "time")
        if time_index >= 0:
            parsed_entry.time_offset = len(time_pool)
            parsed_entry.time_count = _json_expect_array_len(doc, time_index, "time_series time")
            for i in range(parsed_entry.time_count):
                time_pool.append(
                    _json_number_value(
                        doc,
                        _json_get_array_item(doc, time_index, i, "time_series time"),
                        "time_series time",
                    )
                )
            parsed_entry.sorted_path_times = not parsed_entry.has_dt and path_times_increasing(
                time_pool, parsed_entry.time_offset, parsed_entry.time_count
            )
        parsed.append(parsed_entry)
        return
    parsed_entry.type_tag = waveform_tag(typ)
    if parsed_entry.type_tag != TimeSeriesTypeTag.Unknown:
        if not _json_has_key(doc, ts_index, "t_start"):
            abort(typ + " time_series missing t_start")
        parsed_entry.t_start = _json_get_float(doc, ts_index, "t_start", 0.0)
        if typ == "Ramp":
            parsed_entry.ramp_duration = _json_get_float(doc, ts_index, "ramp_duration", 0.0)
            parsed_entry.smoothness = _json_get_float(doc, ts_index, "smoothness", 0.0)
            if parsed_entry.ramp_duration <= 0.0 or not (0.0 <= parsed_entry.smoothness <= 1.0):
                abort("invalid Ramp time_series duration or smoothness")
        else:
            if not _json_has_key(doc, ts_index, "t_finish"):
                abort(typ + " time_series missing t_finish")
            parsed_entry.t_finish = _json_get_float(doc, ts_index, "t_finish", 0.0)
        if typ not in ["Ramp", "Rectangular"]:
            if not _json_has_key(doc, ts_index, "period"):
                abort(typ + " time_series missing period")
            parsed_entry.period = _json_get_float(doc, ts_index, "period", 0.0)
        parsed_entry.phase_shift = _json_get_float(doc, ts_index, "phase_shift", 0.0)
        parsed_entry.zero_shift = _json_get_float(doc, ts_index, "zero_shift", 0.0)
        parsed_entry.pulse_width = _json_get_float(doc, ts_index, "pulse_width", 0.5)
        parsed_entry.gamma_mp = _json_get_float(doc, ts_index, "gamma_mp", 1.0)
        parsed_entry.nu_mp = _json_get_float(doc, ts_index, "nu_mp", 90.0)
        parsed.append(parsed_entry)
        return
    abort("unsupported time_series type: " + typ)


def _append_time_series_inputs_native(
    doc: JsonDocument,
    owner_index: Int,
    source_info: CaseSourceInfo,
    mut parsed: List[TimeSeriesInput],
    mut values_pool: List[Float64],
    mut time_pool: List[Float64],
) raises:
    var ts_index = _json_key(doc, owner_index, "time_series")
    if ts_index < 0:
        return
    if doc.node_tag(ts_index) == JsonValueTag.Array:
        for i in range(doc.node_len(ts_index)):
            _append_time_series_entry_native(
                doc,
                doc.array_item(ts_index, i),
                source_info,
                parsed,
                values_pool,
                time_pool,
            )
        return
    if doc.node_tag(ts_index) == JsonValueTag.Object:
        _append_time_series_entry_native(doc, ts_index, source_info, parsed, values_pool, time_pool)
        return
    if doc.node_tag(ts_index) == JsonValueTag.Null:
        return
    abort("time_series must be list or object")


def parse_analysis_input_from_native(
    doc: JsonDocument,
    analysis_index: Int,
    mut integrator_targets_pool: List[Float64],
    mut solver_chain_pool: List[SolverAttemptInput],
) raises -> AnalysisInput:
    var analysis = AnalysisInput()
    analysis.type = _json_get_string(doc, analysis_index, "type", "static_linear")
    analysis.type_tag = analysis_type_tag(analysis.type)
    analysis.constraints = _json_get_string(doc, analysis_index, "constraints", "Plain")
    analysis.constraints_tag = constraint_handler_tag(analysis.constraints)
    analysis.penalty_sp = _json_get_float(doc, analysis_index, "penalty_sp", 0.0)
    analysis.penalty_mp = _json_get_float(doc, analysis_index, "penalty_mp", 0.0)
    var auto_index = _json_key(doc, analysis_index, "auto_constraints")
    if _json_has_value(doc, auto_index):
        analysis.auto_constraints.orders_of_magnitude = _json_get_float(
            doc, auto_index, "orders_of_magnitude", 3.0
        )
        analysis.auto_constraints.verbose = _json_get_bool(doc, auto_index, "verbose", False)
        if _json_has_key(doc, auto_index, "user_penalty"):
            analysis.auto_constraints.user_penalty = _json_get_float(
                doc, auto_index, "user_penalty", 0.0
            )
    analysis.lagrange_sp = _json_get_float(doc, analysis_index, "lagrange_sp", 1.0)
    analysis.lagrange_mp = _json_get_float(doc, analysis_index, "lagrange_mp", 1.0)
    analysis.supplemental.modal_damping_matrix = _json_get_bool(
        doc, analysis_index, "modal_damping_matrix", True
    )
    analysis.supplemental.modal_damping_num_modes = _json_get_int(
        doc, analysis_index, "modal_damping_num_modes", -1
    )
    var modal_damping = _json_key(doc, analysis_index, "modal_damping")
    for i in range(_json_expect_array_len(doc, modal_damping, "modal_damping")):
        analysis.supplemental.modal_damping.append(
            _json_number_value(doc, doc.array_item(modal_damping, i), "modal_damping")
        )
    analysis.supplemental.impose_support_displacements = _json_get_bool(
        doc, analysis_index, "impose_support_displacements", False
    )
    var motions = _json_key(doc, analysis_index, "support_motions")
    for i in range(_json_expect_array_len(doc, motions, "support_motions")):
        var motion = doc.array_item(motions, i)
        analysis.supplemental.support_motions.append(
            SupportMotionInput(
                _json_get_int(doc, motion, "node", -1),
                _json_get_int(doc, motion, "dof", -1),
                _json_get_int(doc, motion, "time_series", -1),
                _json_get_int(doc, motion, "velocity_series", -1),
                _json_get_int(doc, motion, "acceleration_series", -1),
                _json_get_float(doc, motion, "factor", 1.0),
            )
        )
    analysis.numberer_tag = numberer_tag(_json_get_string(doc, analysis_index, "numberer", ""))
    analysis.steps = _json_get_int(doc, analysis_index, "steps", 1)
    analysis.num_modes = _json_get_int(doc, analysis_index, "num_modes", 0)
    analysis.standard_eigen = _json_get_bool(doc, analysis_index, "standard_eigen", False)
    analysis.largest_eigen = _json_get_bool(doc, analysis_index, "largest_eigen", False)
    analysis.force_beam_mode = _json_get_string(doc, analysis_index, "force_beam_mode", "auto")
    analysis.force_beam_mode_tag = force_beam_mode_tag(analysis.force_beam_mode)
    analysis.dt = _json_get_float(doc, analysis_index, "dt", 0.0)
    var adaptive_index = _json_key(doc, analysis_index, "variable_time_step")
    if _json_has_value(doc, adaptive_index):
        var minimum = _json_get_float(doc, adaptive_index, "minimum", 0.0)
        var maximum = _json_get_float(doc, adaptive_index, "maximum", 0.0)
        var desired = _json_get_int(doc, adaptive_index, "desired_iterations", 0)
        if not (0.0 < minimum and minimum <= maximum and desired > 0):
            abort("invalid variable_time_step bounds or iteration target")
        analysis.variable_time_step = VariableTimeStep(minimum, maximum, desired)
    analysis.start_time = _json_get_float(doc, analysis_index, "start_time", 0.0)
    analysis.has_start_time = _json_has_key(doc, analysis_index, "start_time")
    analysis.creep_enabled = _json_get_bool(doc, analysis_index, "creep_enabled", False)
    analysis.algorithm = _json_get_string(doc, analysis_index, "algorithm", "Newton")
    analysis.algorithm_tag = _algorithm_options_tag(
        doc,
        analysis_algorithm_tag(analysis.algorithm),
        _json_key(doc, analysis_index, "algorithm_options"),
    )
    analysis.max_iters = _json_get_int(doc, analysis_index, "max_iters", 20)
    analysis.tol = _json_get_float(doc, analysis_index, "tol", 1.0e-10)
    if _json_has_key(doc, analysis_index, "rel_tol"):
        abort("analysis rel_tol is unsupported")
    analysis.test_type = _json_get_string(doc, analysis_index, "test_type", "NormUnbalance")
    analysis.test_type_tag = nonlinear_test_type_tag(analysis.test_type)
    analysis.test_options = _test_options(
        doc, analysis_index, analysis.test_type_tag, analysis.test_options
    )

    var step_retry_index = _json_key(doc, analysis_index, "step_retry")
    analysis.step_retry_restore_primary_after_success = _json_get_bool(
        doc, step_retry_index, "restore_primary_after_success", True
    )
    analysis.step_retry_continue_after_failure = (
        _json_get_string(doc, step_retry_index, "continue_after_failure", "") != ""
    )
    analysis.step_retry_enabled = analysis.step_retry_continue_after_failure
    analysis.step_retry_continue_target_disp = _json_get_float(
        doc, step_retry_index, "continue_target_disp", 0.0
    )
    analysis.step_retry_continue_max_steps = _json_get_int(
        doc, step_retry_index, "continue_max_steps", 0
    )

    var system_name = ""
    if _json_has_key(doc, analysis_index, "system"):
        system_name = _json_get_string(doc, analysis_index, "system", "")
    elif _json_has_key(doc, analysis_index, "solver"):
        system_name = _json_get_string(doc, analysis_index, "solver", "")
    analysis.system = canonical_analysis_system_name(system_name)
    analysis.system_tag = analysis_system_tag(analysis.system)

    var system_options_index = _json_key(doc, analysis_index, "system_options")
    var system_options: List[String] = []
    if _json_has_value(doc, system_options_index):
        if doc.node_tag(system_options_index) != JsonValueTag.Array:
            abort("analysis system_options must be a list")
        for i in range(doc.node_len(system_options_index)):
            system_options.append(
                _json_string_value(
                    doc,
                    doc.array_item(system_options_index, i),
                    "analysis system_options",
                )
            )
    _validate_analysis_system_options(analysis.system, analysis.system_tag, system_options)
    _apply_analysis_system_options(analysis, system_options)
    for i in range(len(system_options)):
        if i > 0:
            analysis.system_options_serialized += "\x1f"
        analysis.system_options_serialized += system_options[i]

    analysis.band_threshold = _json_get_int(doc, analysis_index, "band_threshold", 128)

    var integrator_index = _json_key(doc, analysis_index, "integrator")
    if _json_has_key(doc, integrator_index, "displacement_limit"):
        analysis.displacement_limit = _json_get_float(
            doc, integrator_index, "displacement_limit", 0.0
        )
    var default_integrator_type = ""
    if analysis.type_tag == AnalysisTypeTag.StaticNonlinear:
        default_integrator_type = "LoadControl"
    elif (
        analysis.type_tag == AnalysisTypeTag.TransientLinear
        or analysis.type_tag == AnalysisTypeTag.TransientNonlinear
    ):
        default_integrator_type = "Newmark"
    analysis.integrator_type = _json_get_string(
        doc, integrator_index, "type", default_integrator_type
    )
    analysis.integrator_tag = integrator_type_tag(analysis.integrator_type)
    analysis.integrator_form = _json_get_string(doc, integrator_index, "form", "D")
    analysis.integrator_alpha_f = _json_get_float(doc, integrator_index, "alpha_f", 1.0)
    analysis.integrator_alpha_m = _json_get_float(doc, integrator_index, "alpha_m", 1.0)
    analysis.integrator_theta = _json_get_float(doc, integrator_index, "theta", 1.0)
    analysis.integrator_euler_option = _json_get_int(doc, integrator_index, "option", 0)
    analysis.integrator_update_element_disp = _json_get_bool(
        doc, integrator_index, "update_element_disp", False
    )
    var default_gamma = 0.5
    var default_beta = 0.25
    if (
        analysis.integrator_tag in [IntegratorTypeTag.HHT, IntegratorTypeTag.HHT_TP]
        or analysis.integrator_tag == IntegratorTypeTag.GeneralizedAlpha
        or analysis.integrator_tag == IntegratorTypeTag.AlphaOS
        or analysis.integrator_tag == IntegratorTypeTag.AlphaOS_TP
    ):
        var alpha_difference = analysis.integrator_alpha_m - analysis.integrator_alpha_f
        default_gamma = 0.5 + alpha_difference
        var beta_base = 1.0 + alpha_difference
        default_beta = 0.25 * beta_base * beta_base
    elif analysis.integrator_tag in [
        IntegratorTypeTag.HHTGeneralizedExplicit,
        IntegratorTypeTag.HHTGeneralizedExplicit_TP,
    ] and _json_has_key(doc, integrator_index, "rho_inf"):
        var rho = _json_get_float(doc, integrator_index, "rho_inf", 1.0)
        var alpha_i, beta, gamma = hht_generalized_explicit_coefficients(
            rho, analysis.integrator_alpha_f
        )
        analysis.integrator_alpha_m = alpha_i
        default_beta = beta
        default_gamma = gamma
    elif analysis.integrator_tag == IntegratorTypeTag.KRAlphaExplicit or (
        analysis.integrator_tag
        in [
            IntegratorTypeTag.HHTGeneralized,
            IntegratorTypeTag.HHTGeneralized_TP,
            IntegratorTypeTag.AlphaOSGeneralized,
            IntegratorTypeTag.AlphaOSGeneralized_TP,
        ]
        and _json_has_key(doc, integrator_index, "rho_inf")
    ):
        var rho = _json_get_float(doc, integrator_index, "rho_inf", 1.0)
        if rho == -1.0:
            abort("transient integrator rho_inf must differ from -1")
        analysis.integrator_alpha_m = (2.0 - rho) / (1.0 + rho)
        analysis.integrator_alpha_f = 1.0 / (1.0 + rho)
        default_gamma = 0.5 * (3.0 - rho) / (1.0 + rho)
        default_beta = 1.0 / (1.0 + rho) / (1.0 + rho)
    elif analysis.integrator_tag == IntegratorTypeTag.Collocation:
        var theta = analysis.integrator_theta
        default_beta = (
            -6.018722044382699e2 * theta**9.0
            + 6.618777151634235e3 * theta**8.0
            - 3.231561059595987e4 * theta**7.0
            + 9.195359004558867e4 * theta**6.0
            - 1.680788908312227e5 * theta**5.0
            + 2.047005794710718e5 * theta**4.0
            - 1.661421563528177e5 * theta**3.0
            + 8.667950092619179e4 * theta**2.0
            - 2.638652989051994e4 * theta
            + 3.572862280471971e3
        )
    analysis.integrator_gamma = _json_get_float(doc, integrator_index, "gamma", default_gamma)
    analysis.integrator_beta = _json_get_float(doc, integrator_index, "beta", default_beta)
    analysis.integrator_initial_tangent = _json_get_bool(
        doc, integrator_index, "initial_tangent", False
    )
    analysis.integrator_signed_bounds = _json_get_bool(
        doc, integrator_index, "signed_bounds", False
    )
    analysis.has_integrator_num_iter = _json_has_key(
        doc, integrator_index, "num_iter"
    ) or _json_has_key(doc, integrator_index, "numIter")
    analysis.integrator_num_iter = _json_get_int(
        doc,
        integrator_index,
        "num_iter",
        _json_get_int(doc, integrator_index, "numIter", 1),
    )
    analysis.has_integrator_step = _json_has_key(doc, integrator_index, "step")
    analysis.integrator_step = _json_get_float(doc, integrator_index, "step", 1.0)
    analysis.has_integrator_min_step = _json_has_key(doc, integrator_index, "min_step")
    analysis.integrator_min_step = _json_get_float(
        doc, integrator_index, "min_step", analysis.integrator_step
    )
    analysis.has_integrator_max_step = _json_has_key(doc, integrator_index, "max_step")
    analysis.integrator_max_step = _json_get_float(
        doc, integrator_index, "max_step", analysis.integrator_step
    )
    if _json_has_key(doc, integrator_index, "node"):
        analysis.integrator_node = _json_get_int(doc, integrator_index, "node", 0)
    if _json_has_key(doc, integrator_index, "dof"):
        analysis.integrator_dof = _json_get_int(doc, integrator_index, "dof", 0)
    analysis.integrator_cutback = _json_get_float(
        doc,
        integrator_index,
        "cutback",
        _json_get_float(doc, analysis_index, "cutback", 0.5),
    )
    analysis.integrator_max_cutbacks = _json_get_int(
        doc,
        integrator_index,
        "max_cutbacks",
        _json_get_int(doc, analysis_index, "max_cutbacks", 8),
    )
    analysis.has_integrator_min_du = _json_has_key(
        doc, integrator_index, "min_du"
    ) or _json_has_key(doc, integrator_index, "minIncrement")
    analysis.integrator_min_du = _json_get_float(
        doc,
        integrator_index,
        "min_du",
        _json_get_float(
            doc,
            integrator_index,
            "minIncrement",
            _json_get_float(doc, analysis_index, "min_du", 1.0e-10),
        ),
    )
    analysis.has_integrator_max_du = _json_has_key(
        doc, integrator_index, "max_du"
    ) or _json_has_key(doc, integrator_index, "maxIncrement")
    analysis.integrator_max_du = _json_get_float(
        doc,
        integrator_index,
        "max_du",
        _json_get_float(doc, integrator_index, "maxIncrement", 0.0),
    )
    analysis.has_integrator_du = _json_has_key(doc, integrator_index, "du")
    if analysis.has_integrator_du:
        analysis.integrator_du = _json_get_float(doc, integrator_index, "du", 0.0)
    if analysis.integrator_tag == IntegratorTypeTag.HSConstraint:
        analysis.hs_constraint = HSConstraint(
            _json_get_float(doc, integrator_index, "arc_length", 0.0),
            _json_get_float(doc, integrator_index, "psi_u", 1.0),
            _json_get_float(doc, integrator_index, "psi_f", 1.0),
            _json_get_float(doc, integrator_index, "u_ref", 1.0),
        )
    if is_arc_length_integrator(analysis.integrator_tag):
        var length = _json_get_float(doc, integrator_index, "arc_length", 0.0)
        var alpha = _json_get_float(doc, integrator_index, "alpha", 1.0)
        analysis.arc_length = ArcLength(
            length * length, alpha * alpha, analysis.integrator_tag == IntegratorTypeTag.ArcLength1
        )
    if analysis.integrator_tag == IntegratorTypeTag.MinUnbalDispNorm:
        var num_iter = analysis.integrator_num_iter
        analysis.min_unbal_disp_norm = MinUnbalDispNorm(
            analysis.integrator_step,
            1 if num_iter == 0 else num_iter,
            analysis.integrator_min_step,
            analysis.integrator_max_step,
            _json_get_bool(doc, integrator_index, "use_determinant", False),
        )
    if analysis.integrator_tag == IntegratorTypeTag.EQPath:
        var method = _json_get_int(doc, integrator_index, "method", 0)
        if method < 1 or method > 9:
            abort("EQPath method must be between 1 and 9")
        analysis.eq_path = EQPath(
            _json_get_float(doc, integrator_index, "arc_length", 0.0),
            method,
        )
    var targets_index = _json_key(doc, integrator_index, "targets")
    if _json_has_value(doc, targets_index):
        analysis.integrator_targets_offset = len(integrator_targets_pool)
        analysis.integrator_targets_count = _json_expect_array_len(
            doc, targets_index, "integrator targets"
        )
        for i in range(analysis.integrator_targets_count):
            integrator_targets_pool.append(
                _json_number_value(
                    doc,
                    doc.array_item(targets_index, i),
                    "integrator targets",
                )
            )
    var primary_algorithm_options_index = _json_key(doc, analysis_index, "algorithm_options")
    analysis.solver_chain_offset = len(solver_chain_pool)
    analysis.has_solver_chain_override = _json_has_key(doc, analysis_index, "solver_chain")
    if analysis.has_solver_chain_override:
        var solver_chain_index = _json_require_key(doc, analysis_index, "solver_chain")
        for i in range(_json_expect_array_len(doc, solver_chain_index, "solver_chain")):
            var attempt_index = doc.array_item(solver_chain_index, i)
            var attempt = SolverAttemptInput()
            var attempt_algorithm_options_index = _json_key(doc, attempt_index, "algorithm_options")
            attempt.algorithm = _json_get_string(
                doc, attempt_index, "algorithm", analysis.algorithm
            )
            attempt.algorithm_tag = _algorithm_options_tag(
                doc, analysis_algorithm_tag(attempt.algorithm), attempt_algorithm_options_index
            )
            attempt.broyden_count = _json_get_int(
                doc,
                attempt_index,
                "broyden_count",
                _json_get_int(doc, attempt_algorithm_options_index, "max_iters", 0),
            )
            if attempt.algorithm == "BFGS":
                attempt.broyden_count = _json_get_int(
                    doc,
                    attempt_index,
                    "bfgs_count",
                    _json_get_int(doc, attempt_algorithm_options_index, "max_iters", -1),
                )
            if attempt.algorithm_tag == AnalysisAlgorithmTag.NewtonLineSearch:
                attempt.line_search = _line_search_options(
                    doc, attempt_index, attempt_algorithm_options_index
                )
            if (
                attempt.algorithm_tag == AnalysisAlgorithmTag.ModifiedNewton
                or is_accelerated_newton(attempt.algorithm_tag)
                or is_weighted_newton(attempt.algorithm_tag)
            ):
                attempt.acceleration = _acceleration_options(
                    doc, attempt.algorithm_tag, attempt_algorithm_options_index
                )
            attempt.krylov_max_dim = _json_get_int(
                doc,
                attempt_index,
                "krylov_max_dim",
                _json_get_int(doc, attempt_algorithm_options_index, "maxDim", 0),
            )
            attempt.test_type = _json_get_string(
                doc, attempt_index, "test_type", analysis.test_type
            )
            attempt.test_type_tag = nonlinear_test_type_tag(attempt.test_type)
            var test_defaults = (
                analysis.test_options if attempt.test_type_tag
                == analysis.test_type_tag else ConvergenceTestOptions()
            )
            attempt.test_options = _test_options(
                doc, attempt_index, attempt.test_type_tag, test_defaults
            )
            attempt.max_iters = _json_get_int(doc, attempt_index, "max_iters", analysis.max_iters)
            attempt.tol = _json_get_float(doc, attempt_index, "tol", analysis.tol)
            if _json_has_key(doc, attempt_index, "rel_tol"):
                abort("solver_chain rel_tol is unsupported")
            solver_chain_pool.append(attempt^)
            analysis.solver_chain_count += 1
        if analysis.solver_chain_count > 0:
            return analysis^

    var primary_attempt = SolverAttemptInput()
    primary_attempt.algorithm = analysis.algorithm
    primary_attempt.algorithm_tag = analysis.algorithm_tag
    primary_attempt.broyden_count = _json_get_int(
        doc, primary_algorithm_options_index, "max_iters", 0
    )
    if analysis.algorithm == "BFGS":
        primary_attempt.broyden_count = _json_get_int(
            doc,
            analysis_index,
            "bfgs_count",
            _json_get_int(doc, primary_algorithm_options_index, "max_iters", -1),
        )
    if primary_attempt.algorithm_tag == AnalysisAlgorithmTag.NewtonLineSearch:
        primary_attempt.line_search = _line_search_options(
            doc, analysis_index, primary_algorithm_options_index
        )
    if (
        primary_attempt.algorithm_tag == AnalysisAlgorithmTag.ModifiedNewton
        or is_accelerated_newton(primary_attempt.algorithm_tag)
        or is_weighted_newton(primary_attempt.algorithm_tag)
    ):
        primary_attempt.acceleration = _acceleration_options(
            doc, primary_attempt.algorithm_tag, primary_algorithm_options_index
        )
    primary_attempt.krylov_max_dim = _json_get_int(
        doc, primary_algorithm_options_index, "maxDim", 0
    )
    primary_attempt.test_type = analysis.test_type
    primary_attempt.test_type_tag = analysis.test_type_tag
    primary_attempt.test_options = analysis.test_options
    primary_attempt.max_iters = analysis.max_iters
    primary_attempt.tol = analysis.tol
    solver_chain_pool.append(primary_attempt^)
    analysis.solver_chain_count += 1
    return analysis^


def parse_pattern_input_from_native(doc: JsonDocument, pattern_index: Int) raises -> PatternInput:
    var pattern = PatternInput()
    if not _json_has_value(doc, pattern_index):
        return pattern^
    pattern.has_pattern = True
    pattern.type = _json_get_string(doc, pattern_index, "type", "Plain")
    pattern.type_tag = pattern_type_tag(pattern.type)
    if _json_has_key(doc, pattern_index, "time_series"):
        pattern.has_time_series = True
        pattern.time_series = _json_get_int(doc, pattern_index, "time_series", -1)
    if pattern.type_tag == PatternTypeTag.UniformExcitation:
        var excitations = _json_key(doc, pattern_index, "excitations")
        if _json_has_value(doc, excitations):
            for i in range(_json_expect_array_len(doc, excitations, "excitations")):
                pattern.excitations.append(
                    _parse_uniform_excitation(doc, doc.array_item(excitations, i))
                )
        else:
            pattern.excitations.append(_parse_uniform_excitation(doc, pattern_index))
    var constraints = _json_key(doc, pattern_index, "sp_constraints")
    if _json_has_value(doc, constraints):
        for i in range(_json_expect_array_len(doc, constraints, "sp_constraints")):
            pattern.sp_constraints.append(
                parse_nodal_load_input_from_native(doc, doc.array_item(constraints, i))
            )
    return pattern^


def _parse_uniform_excitation(doc: JsonDocument, index: Int) raises -> UniformExcitationInput:
    return UniformExcitationInput(
        _json_get_int(doc, index, "direction", 0),
        _json_get_int(doc, index, "accel", _json_get_int(doc, index, "time_series", -1)),
        _json_get_float(doc, index, "vel0", 0.0),
        _json_get_float(doc, index, "factor", 1.0),
    )


def _parse_rayleigh_coefficients(
    doc: JsonDocument, rayleigh_index: Int, key: StringSpan
) raises -> List[RayleighCoefficient]:
    var coefficients: List[RayleighCoefficient] = []
    var entries = _json_key(doc, rayleigh_index, key)
    if _json_has_value(doc, entries):
        for i in range(_json_expect_array_len(doc, entries, String(key))):
            var entry = doc.array_item(entries, i)
            coefficients.append(
                RayleighCoefficient(
                    _json_get_int(doc, entry, "tag", -1),
                    _json_get_float(doc, entry, "coefficient", 0.0),
                )
            )
    return coefficients^


def parse_rayleigh_input_from_native(
    doc: JsonDocument, rayleigh_index: Int
) raises -> RayleighInput:
    var rayleigh = RayleighInput()
    if not _json_has_value(doc, rayleigh_index):
        return rayleigh^
    rayleigh.has_rayleigh = True
    rayleigh.alpha_m = _json_get_float(doc, rayleigh_index, "alphaM", 0.0)
    rayleigh.beta_k = _json_get_float(doc, rayleigh_index, "betaK", 0.0)
    rayleigh.beta_k_init = _json_get_float(doc, rayleigh_index, "betaKInit", 0.0)
    rayleigh.beta_k_comm = _json_get_float(doc, rayleigh_index, "betaKComm", 0.0)
    rayleigh.node_alpha_m = _parse_rayleigh_coefficients(doc, rayleigh_index, "node_alpha_m")
    rayleigh.element_beta_k_init = _parse_rayleigh_coefficients(
        doc, rayleigh_index, "element_beta_k_init"
    )
    return rayleigh^


def parse_element_load_input_from_native(
    doc: JsonDocument, load_index: Int
) raises -> ElementLoadInput:
    var load_type = _json_get_string(doc, load_index, "type", "")
    var load = ElementLoadInput(
        _json_get_int(doc, load_index, "element", 0),
        load_type,
        element_load_type_tag(load_type),
        _json_get_float_alias2(doc, load_index, "wy", "w", 0.0),
        _json_get_float(doc, load_index, "wz", 0.0),
        _json_get_float_alias3(doc, load_index, "wx", "wa", "axial", 0.0),
        _json_get_float_alias3(doc, load_index, "py", "P", "Ptrans", 0.0),
        _json_get_float(doc, load_index, "pz", 0.0),
        _json_get_float_alias3(doc, load_index, "px", "N", "Paxial", 0.0),
        _json_get_float_alias3(doc, load_index, "x", "xL", "aOverL", 0.0),
    )
    if load.type_tag == ElementLoadTypeTag.SelfWeight:
        load.wx = _json_get_float(doc, load_index, "factor_x", 0.0)
        load.wy = _json_get_float(doc, load_index, "factor_y", 0.0)
        load.wz = _json_get_float(doc, load_index, "factor_z", 0.0)
    if load.type_tag in [ElementLoadTypeTag.BeamThermal, ElementLoadTypeTag.ShellThermal]:
        var temperatures = _json_key(doc, load_index, "temperatures")
        var locations = _json_key(doc, load_index, "locations")
        var count = _json_expect_array_len(doc, temperatures, "beamThermal temperatures")
        if (count != 2 and count != 5 and count != 9) or count != _json_expect_array_len(
            doc, locations, "beamThermal locations"
        ):
            abort("beamThermal requires 2, 5, or 9 temperature/location pairs")
        if load.type_tag == ElementLoadTypeTag.ShellThermal and count == 5:
            abort("shellThermal requires 2 or 9 temperature/location pairs")
        load.thermal.count = count
        for i in range(count):
            load.thermal.temperatures[i] = _json_number_value(
                doc, doc.array_item(temperatures, i), "beamThermal temperature"
            )
            load.thermal.locations[i] = _json_number_value(
                doc, doc.array_item(locations, i), "beamThermal location"
            )
            if i > 0 and load.thermal.locations[i] <= load.thermal.locations[i - 1]:
                abort("thermal load locations must increase")
        if load.type_tag == ElementLoadTypeTag.ShellThermal:
            load.thermal.expand_shell_linear()
    return load^


def parse_nodal_load_input_from_native(doc: JsonDocument, load_index: Int) raises -> NodalLoadInput:
    return NodalLoadInput(
        _json_get_int(doc, load_index, "node", 0),
        _json_get_int(doc, load_index, "dof", 0),
        _json_get_float(doc, load_index, "value", 0.0),
    )


def parse_damping_inputs_from_native(
    doc: JsonDocument,
    dampings_index: Int,
    time_series: List[TimeSeriesInput],
) raises -> List[DampingInput]:
    var parsed: List[DampingInput] = []
    if not _json_has_value(doc, dampings_index):
        return parsed^

    if doc.node_tag(dampings_index) == JsonValueTag.Array:
        for i in range(doc.node_len(dampings_index)):
            var raw = doc.array_item(dampings_index, i)
            var damping = DampingInput()
            damping.tag = _json_get_int(doc, raw, "id", _json_get_int(doc, raw, "tag", -1))
            if damping.tag < 0:
                abort("damping requires id")
            for j in range(len(parsed)):
                if parsed[j].tag == damping.tag:
                    abort("duplicate damping id")
            damping.type = _json_get_string(doc, raw, "type", "")
            if damping.type == "SecStiff":
                damping.type = "SecStif"
            if damping.type != "SecStif":
                abort("unsupported damping type: " + damping.type)
            damping.beta = _json_get_float(doc, raw, "beta", 0.0)
            if damping.beta <= 0.0:
                abort("SecStif damping requires beta > 0")
            damping.activate_time = _json_get_float_alias2(
                doc, raw, "activateTime", "activate_time", 0.0
            )
            damping.deactivate_time = _json_get_float_alias2(
                doc, raw, "deactivateTime", "deactivate_time", 1.0e20
            )
            damping.factor_ts_tag = _json_get_int(
                doc,
                raw,
                "factor",
                _json_get_int(doc, raw, "factor_time_series", -1),
            )
            if damping.factor_ts_tag >= 0:
                damping.factor_ts_index = find_time_series_input(time_series, damping.factor_ts_tag)
                if damping.factor_ts_index < 0:
                    abort("damping factor time_series tag not found")
            parsed.append(damping^)
        return parsed^

    if doc.node_tag(dampings_index) == JsonValueTag.Object:
        var damping = DampingInput()
        damping.tag = _json_get_int(
            doc, dampings_index, "id", _json_get_int(doc, dampings_index, "tag", -1)
        )
        if damping.tag < 0:
            abort("damping requires id")
        damping.type = _json_get_string(doc, dampings_index, "type", "")
        if damping.type == "SecStiff":
            damping.type = "SecStif"
        if damping.type != "SecStif":
            abort("unsupported damping type: " + damping.type)
        damping.beta = _json_get_float(doc, dampings_index, "beta", 0.0)
        if damping.beta <= 0.0:
            abort("SecStif damping requires beta > 0")
        damping.activate_time = _json_get_float_alias2(
            doc, dampings_index, "activateTime", "activate_time", 0.0
        )
        damping.deactivate_time = _json_get_float_alias2(
            doc, dampings_index, "deactivateTime", "deactivate_time", 1.0e20
        )
        damping.factor_ts_tag = _json_get_int(
            doc,
            dampings_index,
            "factor",
            _json_get_int(doc, dampings_index, "factor_time_series", -1),
        )
        if damping.factor_ts_tag >= 0:
            damping.factor_ts_index = find_time_series_input(time_series, damping.factor_ts_tag)
            if damping.factor_ts_index < 0:
                abort("damping factor time_series tag not found")
        parsed.append(damping^)
        return parsed^
    abort("dampings must be list or object")


def parse_stage_input_from_native(
    doc: JsonDocument, stage_index: Int, source_info: CaseSourceInfo
) raises -> StageInput:
    var stage = StageInput()
    stage.has_initial_state_reset = _json_has_key(doc, stage_index, "initial_state_reset")
    if _json_has_key(doc, stage_index, "contact_friction"):
        stage.contact_friction = _json_get_bool(doc, stage_index, "contact_friction", True)
    stage.capture_initial_state = _json_get_bool(doc, stage_index, "initial_state_reset", False)
    stage.preserve_newmark_on_initial_state_reset = _json_get_bool(
        doc, stage_index, "preserve_newmark_on_initial_state_reset", False
    )
    var removed_nodes = _json_key(doc, stage_index, "remove_nodes")
    if _json_has_value(doc, removed_nodes):
        for i in range(_json_expect_array_len(doc, removed_nodes, "removed nodes")):
            stage.removed_nodes.append(
                _json_int_value(doc, doc.array_item(removed_nodes, i), "removed node")
            )
    var removed_elements = _json_key(doc, stage_index, "remove_elements")
    if _json_has_value(doc, removed_elements):
        for i in range(_json_expect_array_len(doc, removed_elements, "removed elements")):
            stage.removed_elements.append(
                _json_int_value(doc, doc.array_item(removed_elements, i), "removed element")
            )
    var stage_analysis_index = _json_key(doc, stage_index, "analysis")
    if stage_analysis_index < 0:
        stage_analysis_index = stage_index
    stage.analysis = parse_analysis_input_from_native(
        doc,
        stage_analysis_index,
        stage.analysis_integrator_targets_pool,
        stage.analysis_solver_chain_pool,
    )
    stage.resume_load_control = _json_get_bool(doc, stage_index, "resume_load_control", False)
    stage.has_resume_static_path = _json_has_key(doc, stage_index, "resume_static_path")
    stage.resume_static_path = _json_get_bool(doc, stage_index, "resume_static_path", False)
    stage.resume_modified_newton = _json_get_bool(doc, stage_index, "resume_modified_newton", False)
    stage.reset_modified_newton_system = _json_get_bool(
        doc, stage_index, "reset_modified_newton_system", False
    )
    stage.reset_superlu_order = _json_get_bool(doc, stage_index, "reset_superlu_order", False)
    stage.refresh_static_reference = _json_get_bool(
        doc, stage_index, "refresh_static_reference", False
    )
    var samples = _json_key(doc, stage_index, "sample_before")
    if _json_has_value(doc, samples):
        for i in range(_json_expect_array_len(doc, samples, "explicit recorder samples")):
            stage.sample_before.append(
                _json_int_value(doc, doc.array_item(samples, i), "explicit recorder index")
            )
    var updates = _json_key(doc, stage_index, "material_stages")
    if _json_has_value(doc, updates):
        for i in range(_json_expect_array_len(doc, updates, "material stages")):
            var update = doc.array_item(updates, i)
            stage.material_stages.append(
                MaterialStageInput(
                    _json_get_int(doc, update, "material", -1),
                    _json_get_int(doc, update, "stage", 0),
                )
            )
    if _json_has_key(doc, stage_index, "bounding_cam_clay_stage"):
        stage.bounding_cam_clay_stage = _json_get_int(
            doc, stage_index, "bounding_cam_clay_stage", 1
        )
    if _json_has_key(doc, stage_index, "j2_cyclic_bounding_surface_stage"):
        stage.j2_cyclic_bounding_surface_stage = _json_get_int(
            doc, stage_index, "j2_cyclic_bounding_surface_stage", 1
        )
    if _json_has_key(doc, stage_index, "cyc_liq_cp_stage"):
        stage.cyc_liq_cp_stage = _json_get_int(doc, stage_index, "cyc_liq_cp_stage", 0)
    if _json_has_key(doc, stage_index, "cyc_liq_cpsp_stage"):
        stage.cyc_liq_cpsp_stage = _json_get_int(doc, stage_index, "cyc_liq_cpsp_stage", 0)
    var soil_updates = _json_key(doc, stage_index, "soil_parameter_updates")
    if _json_has_value(doc, soil_updates):
        for i in range(_json_expect_array_len(doc, soil_updates, "soil parameter updates")):
            var update = doc.array_item(soil_updates, i)
            stage.soil_parameter_updates.append(
                SoilParameterUpdate(
                    _json_get_int(doc, update, "element", -1),
                    _json_get_int(doc, update, "point", 0),
                    _json_get_string(doc, update, "name", ""),
                    _json_get_float(doc, update, "value", 0.0),
                )
            )
    var nd_updates = _json_key(doc, stage_index, "nd_material_parameters")
    if _json_has_value(doc, nd_updates):
        for i in range(_json_expect_array_len(doc, nd_updates, "nD material parameters")):
            var update = doc.array_item(nd_updates, i)
            stage.nd_material_parameters.append(
                NDMaterialParameterUpdate(
                    _json_get_int(doc, update, "element", -1),
                    _json_get_int(doc, update, "material", -1),
                    _json_get_int(doc, update, "point", 0) - 1,
                    _json_get_string(doc, update, "name", ""),
                    _json_get_float(doc, update, "value", 0.0),
                )
            )
    var permeability = _json_key(doc, stage_index, "permeability_updates")
    if _json_has_value(doc, permeability):
        for i in range(_json_expect_array_len(doc, permeability, "permeability updates")):
            var update = doc.array_item(permeability, i)
            stage.permeability_updates.append(
                PermeabilityUpdate(
                    _json_get_int(doc, update, "element", -1),
                    _json_get_string(doc, update, "axis", ""),
                    _json_get_float(doc, update, "value", -1.0),
                )
            )
    var quad_up_parameter_updates = _json_key(doc, stage_index, "quad_up_parameter_updates")
    if not _json_has_value(doc, quad_up_parameter_updates):
        quad_up_parameter_updates = _json_key(doc, stage_index, "ssp_quad_up_updates")
    if _json_has_value(doc, quad_up_parameter_updates):
        for i in range(
            _json_expect_array_len(doc, quad_up_parameter_updates, "u-p quadrilateral updates")
        ):
            var update = doc.array_item(quad_up_parameter_updates, i)
            stage.quad_up_parameter_updates.append(
                ElementParameterUpdate(
                    _json_get_int(doc, update, "element", -1),
                    _json_get_string(doc, update, "parameter", ""),
                    _json_get_float(doc, update, "value", 0.0),
                )
            )
    var asd_updates = _json_key(doc, stage_index, "asd_boundary_updates")
    if _json_has_value(doc, asd_updates):
        for i in range(_json_expect_array_len(doc, asd_updates, "ASD boundary updates")):
            var update = doc.array_item(asd_updates, i)
            stage.asd_boundary_updates.append(
                ElementParameterUpdate(
                    _json_get_int(doc, update, "element", -1),
                    _json_get_string(doc, update, "parameter", ""),
                    _json_get_float(doc, update, "value", 0.0),
                )
            )
    var rocking_updates = _json_key(doc, stage_index, "rocking_updates")
    if _json_has_value(doc, rocking_updates):
        for i in range(_json_expect_array_len(doc, rocking_updates, "rocking updates")):
            var update = doc.array_item(rocking_updates, i)
            stage.rocking_updates.append(
                ElementParameterUpdate(
                    _json_get_int(doc, update, "element", -1),
                    _json_get_string(doc, update, "parameter", ""),
                    _json_get_float(doc, update, "value", 0.0),
                )
            )
    var lysmer_updates = _json_key(doc, stage_index, "lysmer_updates")
    if _json_has_value(doc, lysmer_updates):
        for i in range(_json_expect_array_len(doc, lysmer_updates, "LysmerTriangle updates")):
            var update = doc.array_item(lysmer_updates, i)
            stage.lysmer_updates.append(
                ElementParameterUpdate(
                    _json_get_int(doc, update, "element", -1),
                    _json_get_string(doc, update, "parameter", ""),
                    _json_get_float(doc, update, "value", 0.0),
                )
            )
    var pressures = _json_key(doc, stage_index, "prescribed_pressures")
    if _json_has_value(doc, pressures):
        for i in range(_json_expect_array_len(doc, pressures, "prescribed pressures")):
            var pressure = doc.array_item(pressures, i)
            var load = parse_nodal_load_input_from_native(doc, pressure)
            stage.prescribed_pressures.append(
                PrescribedPressureInput(
                    load.node,
                    load.dof,
                    load.value,
                    _json_get_float(doc, pressure, "displacement", 0.0),
                    _json_get_float(doc, pressure, "acceleration", 0.0),
                )
            )
    stage.pattern = parse_pattern_input_from_native(doc, _json_key(doc, stage_index, "pattern"))
    var additional = _json_key(doc, stage_index, "additional_plain_patterns")
    for i in range(_json_expect_array_len(doc, additional, "additional Plain patterns")):
        var index = doc.array_item(additional, i)
        var series = _json_get_int(doc, index, "time_series", -1)
        var nodal: List[NodalLoadInput] = []
        var loads = _json_key(doc, index, "loads")
        for j in range(_json_expect_array_len(doc, loads, "Plain pattern loads")):
            nodal.append(parse_nodal_load_input_from_native(doc, doc.array_item(loads, j)))
        var elemental: List[ElementLoadInput] = []
        var element_loads = _json_key(doc, index, "element_loads")
        for j in range(_json_expect_array_len(doc, element_loads, "Plain pattern element loads")):
            elemental.append(
                parse_element_load_input_from_native(doc, doc.array_item(element_loads, j))
            )
        stage.additional_plain_patterns.append(PlainPatternInput(series, nodal^, elemental^))
    stage.rayleigh = parse_rayleigh_input_from_native(doc, _json_key(doc, stage_index, "rayleigh"))

    var load_const_index = _json_key(doc, stage_index, "load_const")
    if _json_has_value(doc, load_const_index):
        if doc.node_tag(load_const_index) == JsonValueTag.Bool:
            stage.has_load_const = doc.node_bool(load_const_index)
        else:
            stage.has_load_const = True
            stage.load_const_time = _json_get_float(doc, load_const_index, "time", 0.0)

    var constant_loads = _json_key(doc, stage_index, "constant_loads")
    for i in range(_json_expect_array_len(doc, constant_loads, "constant nodal loads")):
        stage.constant_loads.append(
            parse_nodal_load_input_from_native(doc, doc.array_item(constant_loads, i))
        )
    var constant_element_loads = _json_key(doc, stage_index, "constant_element_loads")
    for i in range(_json_expect_array_len(doc, constant_element_loads, "constant element loads")):
        stage.constant_element_loads.append(
            parse_element_load_input_from_native(doc, doc.array_item(constant_element_loads, i))
        )

    var loads_index = _json_key(doc, stage_index, "loads")
    if _json_has_value(doc, loads_index):
        for i in range(_json_expect_array_len(doc, loads_index, "stage loads")):
            stage.loads.append(
                parse_nodal_load_input_from_native(doc, doc.array_item(loads_index, i))
            )

    var element_loads_index = _json_key(doc, stage_index, "element_loads")
    if _json_has_value(doc, element_loads_index):
        for i in range(_json_expect_array_len(doc, element_loads_index, "stage element_loads")):
            stage.element_loads.append(
                parse_element_load_input_from_native(doc, doc.array_item(element_loads_index, i))
            )

    _append_time_series_inputs_native(
        doc,
        stage_index,
        source_info,
        stage.time_series,
        stage.time_series_values,
        stage.time_series_times,
    )
    return stage^


def _parse_tfp_values(doc: JsonDocument, elem: Int, key: String) raises -> TFPEnds:
    var items = _json_require_key(doc, elem, key)
    if _json_expect_array_len(doc, items, key) != 4:
        abort("TFPbearing requires four entries in " + key)
    var result = TFPEnds(fill=0.0)
    for i in range(4):
        result[i] = _json_number_value(doc, doc.array_item(items, i), key)
    return result^


def _parse_three_surfaces(doc: JsonDocument, elem: Int, key: String) raises -> MultiFPGeometry:
    var items = _json_require_key(doc, elem, key)
    if _json_expect_array_len(doc, items, key) != 3:
        abort("expected three sliding surfaces in " + key)
    var geometry = MultiFPGeometry(fill=0)
    for i in range(3):
        geometry[i] = _json_number_value(doc, doc.array_item(items, i), key)
    return geometry^


def _parse_rubber_bearing(
    doc: JsonDocument, elem: Int, element_type: String
) raises -> RubberBearingParameters:
    var p = RubberBearingParameters()
    p.hdr = element_type == "HDR"
    p.lead_core = element_type == "LeadRubberX"
    p.shear_modulus = _required_material_param(doc, elem, "Gr")
    p.bulk_modulus = _required_material_param(doc, elem, "Kbulk")
    p.inner_diameter = _required_material_param(doc, elem, "D1")
    p.outer_diameter = _required_material_param(doc, elem, "D2")
    p.shim_thickness = _required_material_param(doc, elem, "ts")
    p.rubber_thickness = _required_material_param(doc, elem, "tr")
    p.layers = _required_material_param(doc, elem, "n")
    p.cover = _json_get_float(doc, elem, "tc", p.cover)
    p.cavitation_parameter = _json_get_float(doc, elem, "kc", p.cavitation_parameter)
    p.damage_index = _json_get_float(doc, elem, "PhiM", p.damage_index)
    p.strength_degradation = _json_get_float(doc, elem, "ac", p.strength_degradation)
    if p.hdr:
        p.layers = Float64(Int(p.layers))
        p.cavitation = True
        p.buckling = True
        p.axial_variation = True
        var names = ["a1", "a2", "a3", "b1", "b2", "b3", "c1", "c2", "c3", "c4"]
        for i in range(10):
            p.hdr_coefficients[i] = _required_material_param(doc, elem, names[i])
    else:
        p.yield_force = _required_material_param(doc, elem, "qd")
        p.post_yield_ratio = _required_material_param(doc, elem, "alpha")
        p.damping = _json_get_float(doc, elem, "cd", p.damping)
        p.cavitation = _json_get_bool(doc, elem, "cavitation", False)
        p.buckling = _json_get_bool(doc, elem, "buckling", False)
        p.shear_variation = _json_get_bool(doc, elem, "shear_stiffness_variation", False)
        p.axial_variation = _json_get_bool(doc, elem, "vertical_stiffness_variation", False)
        if p.lead_core:
            p.heating = _json_get_bool(doc, elem, "lead_heating", False)
            p.lead_density = _json_get_float(doc, elem, "lead_density", p.lead_density)
            p.lead_specific_heat = _json_get_float(
                doc, elem, "lead_specific_heat", p.lead_specific_heat
            )
            p.steel_conductivity = _json_get_float(
                doc, elem, "steel_conductivity", p.steel_conductivity
            )
            p.steel_diffusivity = _json_get_float(
                doc, elem, "steel_diffusivity", p.steel_diffusivity
            )
    return p^


def _parse_friction_model(doc: JsonDocument, model: Int) raises -> FrictionModel:
    var kind = _json_get_string(doc, model, "type", "")
    var tag = 0
    var params: List[String] = []
    if kind == "Coulomb":
        tag = FrictionModelTag.Coulomb
        params = ["mu"]
    elif kind == "VelDependent":
        tag = FrictionModelTag.VelDependent
        params = ["muSlow", "muFast", "transRate"]
    elif kind == "VelPressureDep":
        tag = FrictionModelTag.VelPressureDep
        params = ["muSlow", "muFast0", "A", "deltaMu", "alpha", "transRate"]
    elif kind == "VelNormalFrcDep":
        tag = FrictionModelTag.VelNormalFrcDep
        params = ["aSlow", "nSlow", "aFast", "nFast", "alpha0", "alpha1", "alpha2", "maxMuFact"]
    elif kind == "VelDepMultiLinear":
        var result = FrictionModel(FrictionModelTag.VelDepMultiLinear)
        var velocities = _json_require_key(doc, model, "velocities")
        var coefficients = _json_require_key(doc, model, "coefficients")
        var count = _json_expect_array_len(doc, velocities, "friction model velocities")
        if (
            count < 2
            or count > 64
            or count != _json_expect_array_len(doc, coefficients, "friction model coefficients")
        ):
            abort("VelDepMultiLinear requires 2 to 64 velocity/coefficient pairs")
        for i in range(count):
            var velocity = _json_number_value(
                doc, doc.array_item(velocities, i), "friction model velocity"
            )
            var coefficient = _json_number_value(
                doc, doc.array_item(coefficients, i), "friction model coefficient"
            )
            if (
                velocity < 0.0
                or coefficient < 0.0
                or (i > 0 and velocity <= result.velocities[i - 1])
            ):
                abort(
                    "VelDepMultiLinear requires nonnegative coefficients and strictly increasing"
                    " nonnegative velocities"
                )
            result.velocities.append(velocity)
            result.coefficients.append(coefficient)
        return result^
    else:
        abort("unsupported friction model type: " + kind)
    var result = FrictionModel(tag)
    for i in range(len(params)):
        result.parameters[i] = _required_material_param(doc, model, params[i])
    ref p = result.parameters
    if p[0] <= 0.0:
        abort("friction model requires a positive coefficient")
    if tag == FrictionModelTag.VelDependent and (p[1] <= 0.0 or p[2] < 0.0):
        abort("invalid VelDependent coefficients or transition rate")
    if tag == FrictionModelTag.VelPressureDep and (p[1] <= 0.0 or p[2] <= 0.0 or p[5] < 0.0):
        abort("invalid VelPressureDep coefficients, area, or transition rate")
    if tag == FrictionModelTag.VelNormalFrcDep and (p[2] <= 0.0 or p[1] > 1.0 or p[3] > 1.0):
        abort("invalid VelNormalFrcDep coefficients or exponents")
    return result^


def parse_case_input_native(doc: JsonDocument) raises -> CaseInput:
    return parse_case_input_native_from_source(doc, CaseSourceInfo(), True)


def parse_case_input_native_from_source(
    doc: JsonDocument, source_info: CaseSourceInfo
) raises -> CaseInput:
    return parse_case_input_native_from_source(doc, source_info, True)


def parse_case_input_native_from_source(
    doc: JsonDocument, source_info: CaseSourceInfo, include_recorders: Bool
) raises -> CaseInput:
    var case_input = CaseInput()
    var root = doc.root_index

    _parse_case_model_and_nodes(case_input, doc, root)
    _parse_case_sections(case_input, doc, root)
    _parse_case_materials(case_input, doc, root)
    _parse_case_elements(case_input, doc, root)
    _parse_case_loads_and_analysis(case_input, doc, root, source_info)

    if not include_recorders:
        # Explicit samples index recorders, which compute-only runs drop.
        for i in range(len(case_input.stages)):
            case_input.stages[i].sample_before.clear()
        return case_input^

    _parse_case_recorders(case_input, doc, root)
    return case_input^


@inline(.never)
def _parse_case_model_and_nodes(mut case_input: CaseInput, doc: JsonDocument, root: Int) raises:
    var model = _json_require_key(doc, root, "model")
    case_input.model = ModelInput(
        _json_get_int(doc, model, "ndm", 0),
        _json_get_int(doc, model, "ndf", 0),
    )

    var nodes_raw = _json_require_key(doc, root, "nodes")
    for i in range(_json_expect_array_len(doc, nodes_raw, "nodes")):
        var node = doc.array_item(nodes_raw, i)
        var has_z = _json_has_key(doc, node, "z")
        var z = 0.0
        if has_z:
            z = _json_get_float(doc, node, "z", 0.0)
        var parsed = NodeInput(
            _json_get_int(doc, node, "id", 0),
            _json_get_float(doc, node, "x", 0.0),
            _json_get_float(doc, node, "y", 0.0),
            z,
            has_z,
        )
        parsed.temperature = _json_get_float(doc, node, "temperature", 0.0)
        if case_input.model.ndm == 1:
            parsed.coordinate_count = 1
        var constraints = _json_key(doc, node, "constraints")
        if _json_has_value(doc, constraints):
            var count = _json_expect_array_len(doc, constraints, "node constraints")
            parsed.constraint_count = count
            if count > 0:
                parsed.constraint_1 = _json_int_value(
                    doc, doc.array_item(constraints, 0), "node constraints"
                )
            if count > 1:
                parsed.constraint_2 = _json_int_value(
                    doc, doc.array_item(constraints, 1), "node constraints"
                )
            if count > 2:
                parsed.constraint_3 = _json_int_value(
                    doc, doc.array_item(constraints, 2), "node constraints"
                )
            if count > 3:
                parsed.constraint_4 = _json_int_value(
                    doc, doc.array_item(constraints, 3), "node constraints"
                )
            if count > 4:
                parsed.constraint_5 = _json_int_value(
                    doc, doc.array_item(constraints, 4), "node constraints"
                )
            if count > 5:
                parsed.constraint_6 = _json_int_value(
                    doc, doc.array_item(constraints, 5), "node constraints"
                )
            if count > 6:
                for j in range(6, count):
                    var value = _json_int_value(
                        doc, doc.array_item(constraints, j), "node constraints"
                    )
                    if value <= 0 or value > 64:
                        abort("extra node constraint DOF must be in 1..64")
                    parsed.extra_constraints |= UInt64(1) << UInt64(value - 1)
                parsed.constraint_count = 6 + Int(pop_count(parsed.extra_constraints))
        parsed.ndf = _json_get_int(doc, node, "ndf", case_input.model.ndf)
        case_input.nodes.append(parsed)


@inline(.never)
def _parse_case_sections(mut case_input: CaseInput, doc: JsonDocument, root: Int) raises:
    var sections_raw = _json_key(doc, root, "sections")
    if _json_has_value(doc, sections_raw):
        for i in range(_json_expect_array_len(doc, sections_raw, "sections")):
            var sec = doc.array_item(sections_raw, i)
            var parsed = SectionInput(
                _json_get_int(doc, sec, "id", -1),
                _json_get_string(doc, sec, "type", ""),
            )
            var params = _json_key(doc, sec, "params")
            if _json_has_key(doc, params, "shear_center_y") or _json_has_key(
                doc, params, "shear_center_z"
            ):
                parsed.shear_center = SIMD[DType.float64, 2](
                    _json_get_float(doc, params, "shear_center_y", 0.0),
                    _json_get_float(doc, params, "shear_center_z", 0.0),
                )
            parsed.nd_fiber_warping = _json_get_bool(doc, params, "nd_fiber_warping", False)
            parsed.elastic_frame_form = _json_get_string(doc, params, "elastic_frame_form", "")
            parsed.warping_b = _json_get_float(doc, params, "warping_b", 0.0)
            parsed.warping_c = _json_get_float(doc, params, "warping_c", 0.0)
            if parsed.type == "ElasticMembranePlateSection":
                parsed.plate_mod = _json_get_float(doc, params, "Ep_mod", 1.0)
            if parsed.type == "DoublePlateFiber":
                parsed.plate_fiber_material = _json_get_int(doc, params, "material", -1)
                parsed.plate_fiber_gap = _json_get_float(doc, params, "d", 0.0)
            if parsed.type in ["PlateFiberThermal", "LayeredShellThermal"]:
                if parsed.type == "PlateFiberThermal":
                    parsed.plate_fiber_material = _json_get_int(doc, params, "material", -1)
                parsed.thermal_shell = True
                parsed.type = "LayeredShellSection"
            if parsed.type == "PlateFiber":
                parsed.plate_fiber_material = _json_get_int(doc, params, "material", -1)
                var integration = _json_get_string(doc, params, "integration", "Lobatto")
                if (
                    integration != "Lobatto"
                    and integration != "Legendre"
                    and integration != "Gauss"
                ):
                    abort("unsupported PlateFiber thickness integration rule")
                parsed.plate_fiber_gauss = integration != "Lobatto"
            if parsed.type == "HingeRadauSection2d":
                parsed.hinge_radau.section_i = _json_get_int(doc, params, "section_i", -1)
                parsed.hinge_radau.section_j = _json_get_int(doc, params, "section_j", -1)
                parsed.hinge_radau.length_i = _json_get_float(doc, params, "length_i", 0.0)
                parsed.hinge_radau.length_j = _json_get_float(doc, params, "length_j", 0.0)
                parsed.hinge_radau.max_iters = _json_get_int(doc, params, "max_iters", 10)
                parsed.hinge_radau.tolerance = _json_get_float(doc, params, "tol", 1.0e-10)
            if _json_has_key(doc, params, "E"):
                parsed.E = _json_get_float(doc, params, "E", 0.0)
            if _json_has_key(doc, params, "A"):
                parsed.A = _json_get_float(doc, params, "A", 0.0)
            if _json_has_key(doc, params, "I"):
                parsed.I = _json_get_float(doc, params, "I", 0.0)
            if _json_has_key(doc, params, "Iz"):
                parsed.Iz = _json_get_float(doc, params, "Iz", 0.0)
            if _json_has_key(doc, params, "Iy"):
                parsed.Iy = _json_get_float(doc, params, "Iy", 0.0)
            if _json_has_key(doc, params, "G"):
                parsed.G = _json_get_float(doc, params, "G", 0.0)
            if _json_has_key(doc, params, "J"):
                parsed.J = _json_get_float(doc, params, "J", 0.0)
            parsed.mixed_geom_nonlinear = _json_get_bool(doc, params, "mixed_geom_nonlinear", False)
            parsed.mixed_fiber = _json_get_bool(doc, params, "mixed_fiber", False)
            var mixed_sections = _json_key(doc, params, "mixed_sections")
            if _json_has_value(doc, mixed_sections):
                parsed.mixed_point_count = _json_expect_array_len(
                    doc, mixed_sections, "mixed sections"
                )
                if parsed.mixed_point_count < 1 or parsed.mixed_point_count > 20:
                    abort("beam section set requires 1 to 20 integration sections")
                for point in range(parsed.mixed_point_count):
                    parsed.mixed_sections[point] = _json_int_value(
                        doc, doc.array_item(mixed_sections, point), "mixed section tag"
                    )
            var locations = _json_key(doc, params, "mixed_point_locations")
            if _json_has_value(doc, locations):
                var shifts = _json_key(doc, params, "mixed_point_shifts")
                var weights = _json_key(doc, params, "mixed_point_weights")
                var count = parsed.mixed_point_count
                if (
                    _json_expect_array_len(doc, locations, "beam integration locations") != count
                    or _json_expect_array_len(doc, shifts, "beam integration shifts") != count
                    or _json_expect_array_len(doc, weights, "beam integration weights") != count
                ):
                    abort("custom beam integration arrays must match the section count")
                parsed.mixed_quadrature.count = count
                for point in range(count):
                    parsed.mixed_quadrature.locations[point] = _json_number_value(
                        doc, doc.array_item(locations, point), "beam integration location"
                    )
                    parsed.mixed_quadrature.shifts[point] = _json_number_value(
                        doc, doc.array_item(shifts, point), "beam integration shift"
                    )
                    parsed.mixed_quadrature.weights[point] = _json_number_value(
                        doc, doc.array_item(weights, point), "beam integration weight"
                    )
            parsed.mixed_elastic = _json_get_bool(doc, params, "mixed_elastic", False)
            parsed.elastic_force = _json_get_bool(doc, params, "elastic_force", False)
            parsed.timoshenko = _json_get_bool(doc, params, "timoshenko", False)
            parsed.timoshenko_geom_nonlinear = _json_get_bool(
                doc, params, "timoshenko_geom_nonlinear", False
            )
            parsed.shear_rigidity_y = _json_get_float(doc, params, "shear_rigidity_y", 0.0)
            parsed.shear_rigidity_z = _json_get_float(doc, params, "shear_rigidity_z", 0.0)
            parsed.base_torsional_rigidity = _json_get_float(
                doc, params, "base_torsional_rigidity", 0.0
            )
            parsed.added_torsional_rigidity = _json_get_float(
                doc, params, "added_torsional_rigidity", 0.0
            )
            if _json_has_key(doc, params, "nu"):
                parsed.nu = _json_get_float(doc, params, "nu", 0.0)
            if _json_has_key(doc, params, "h"):
                parsed.h = _json_get_float(doc, params, "h", 0.0)
            if _json_has_key(doc, params, "rho"):
                parsed.rho = _json_get_float(doc, params, "rho", 0.0)
            if _json_has_key(doc, params, "axial_material"):
                parsed.axial_material = _json_get_int(doc, params, "axial_material", -1)
            if _json_has_key(doc, params, "flexural_material"):
                parsed.flexural_material = _json_get_int(doc, params, "flexural_material", -1)
            if _json_has_key(doc, params, "moment_y_material"):
                parsed.moment_y_material = _json_get_int(doc, params, "moment_y_material", -1)
            if _json_has_key(doc, params, "torsion_material"):
                parsed.torsion_material = _json_get_int(doc, params, "torsion_material", -1)
            if _json_has_key(doc, params, "shear_y_material"):
                parsed.shear_y_material = _json_get_int(doc, params, "shear_y_material", -1)
            if _json_has_key(doc, params, "shear_z_material"):
                parsed.shear_z_material = _json_get_int(doc, params, "shear_z_material", -1)
            if _json_has_key(doc, params, "base_section"):
                parsed.base_section = _json_get_int(doc, params, "base_section", -1)
            if parsed.type == "Iso2spring":
                parsed.iso2spring = Iso2springDefinition(
                    _json_get_float(doc, params, "tol", 1.0e-12),
                    _json_get_float(doc, params, "k1", 0.0),
                    _json_get_float(doc, params, "Fy", 0.0),
                    _json_get_float(doc, params, "k2", 0.0),
                    _json_get_float(doc, params, "kv", 0.0),
                    _json_get_float(doc, params, "hb", 0.0),
                    _json_get_float(doc, params, "Pe", 0.0),
                    _json_get_float(doc, params, "Po", 0.0),
                )
            if parsed.type == "Elliptical2":
                parsed.elliptical = EllipticalDefinition(
                    _json_get_float(doc, params, "E1", 0.0),
                    _json_get_float(doc, params, "E2", 0.0),
                    _json_get_float(doc, params, "sigY1", 0.0),
                    _json_get_float(doc, params, "sigY2", 0.0),
                    _json_get_float(doc, params, "Hiso", 0.0),
                    _json_get_float(doc, params, "Hkin1", 0.0),
                    _json_get_float(doc, params, "Hkin2", 0.0),
                    _elliptical_response_code(_json_get_string(doc, params, "code1", "Mz")),
                    _elliptical_response_code(_json_get_string(doc, params, "code2", "Vy")),
                )
            if parsed.type == "WFSection2d":
                if case_input.model.ndm != 2:
                    abort("WFSection2d requires a 2D model")
                parsed.type = "FiberSection2d"
                parsed.nd_fiber = _json_has_key(doc, params, "alpha")
                parsed.nd_fiber_alpha = _json_get_float(doc, params, "alpha", 1.0)
                var integrated = wide_flange_fibers(
                    _json_get_int(doc, params, "material", -1),
                    _json_get_float(doc, params, "d", 0.0),
                    _json_get_float(doc, params, "tw", 0.0),
                    _json_get_float(doc, params, "bf", 0.0),
                    _json_get_float(doc, params, "tf", 0.0),
                    _json_get_int(doc, params, "nfdw", 0),
                    _json_get_int(doc, params, "nftf", 0),
                    _json_get_int(doc, params, "nfbf", 1),
                    _json_get_int(doc, params, "nftw", 1),
                )
                _append_integrated_section_fibers(case_input, parsed, integrated)
                case_input.sections.append(parsed)
                continue
            if parsed.type == "RCSection2d":
                if case_input.model.ndm != 2:
                    abort("RCSection2d requires a 2D model")
                parsed.type = "FiberSection2d"
                var integrated = reinforced_concrete_fibers(
                    _json_get_int(doc, params, "core", -1),
                    _json_get_int(doc, params, "cover_material", -1),
                    _json_get_int(doc, params, "steel", -1),
                    _json_get_float(doc, params, "h", 0.0),
                    _json_get_float(doc, params, "b", 0.0),
                    _json_get_float(doc, params, "cover", 0.0),
                    _json_get_float(doc, params, "Atop", 0.0),
                    _json_get_float(doc, params, "Abottom", 0.0),
                    _json_get_float(doc, params, "Aside", 0.0),
                    _json_get_int(doc, params, "nfcore", 1),
                    _json_get_int(doc, params, "nfcover", 1),
                    _json_get_int(doc, params, "nfs", 2),
                )
                _append_integrated_section_fibers(case_input, parsed, integrated)
                case_input.sections.append(parsed)
                continue
            if parsed.type == "NDFiberSection2d" or parsed.type == "NDFiberSection3d":
                parsed.nd_fiber = True
                # The Tcl builder passes the centroid flag in the alpha slot.
                parsed.nd_fiber_alpha = 0.0 if _json_get_bool(
                    doc, params, "no_centroid", False
                ) else 1.0
                parsed.type = (
                    "FiberSection2d" if parsed.type == "NDFiberSection2d" else "FiberSection3d"
                )
            if parsed.type == "FiberSection2d" or parsed.type == "FiberSection3d":
                var patches_raw = _json_key(doc, params, "patches")
                parsed.fiber_patch_offset = len(case_input.fiber_patches)
                parsed.fiber_patch_count = _json_expect_array_len(
                    doc, patches_raw, "section patches"
                )
                for j in range(parsed.fiber_patch_count):
                    var patch = doc.array_item(patches_raw, j)
                    var patch_input = FiberPatchInput()
                    patch_input.type = _json_get_string(doc, patch, "type", "")
                    if patch_input.type == "quad":
                        patch_input.type = "quadr"
                    patch_input.material = _json_get_int(doc, patch, "material", -1)
                    patch_input.num_subdiv_y = _json_get_int(doc, patch, "num_subdiv_y", 0)
                    patch_input.num_subdiv_z = _json_get_int(doc, patch, "num_subdiv_z", 0)
                    if _json_has_key(doc, patch, "y_i"):
                        patch_input.y_i = _json_get_float(doc, patch, "y_i", 0.0)
                    if _json_has_key(doc, patch, "z_i"):
                        patch_input.z_i = _json_get_float(doc, patch, "z_i", 0.0)
                    if _json_has_key(doc, patch, "y_j"):
                        patch_input.y_j = _json_get_float(doc, patch, "y_j", 0.0)
                    if _json_has_key(doc, patch, "z_j"):
                        patch_input.z_j = _json_get_float(doc, patch, "z_j", 0.0)
                    if _json_has_key(doc, patch, "y_k"):
                        patch_input.y_k = _json_get_float(doc, patch, "y_k", 0.0)
                    if _json_has_key(doc, patch, "z_k"):
                        patch_input.z_k = _json_get_float(doc, patch, "z_k", 0.0)
                    if _json_has_key(doc, patch, "y_l"):
                        patch_input.y_l = _json_get_float(doc, patch, "y_l", 0.0)
                    if _json_has_key(doc, patch, "z_l"):
                        patch_input.z_l = _json_get_float(doc, patch, "z_l", 0.0)
                    if _json_has_key(doc, patch, "num_subdiv_circ"):
                        patch_input.num_subdiv_circ = _json_get_int(
                            doc, patch, "num_subdiv_circ", 0
                        )
                    if _json_has_key(doc, patch, "num_subdiv_rad"):
                        patch_input.num_subdiv_rad = _json_get_int(doc, patch, "num_subdiv_rad", 0)
                    if _json_has_key(doc, patch, "y_center"):
                        patch_input.y_center = _json_get_float(doc, patch, "y_center", 0.0)
                    if _json_has_key(doc, patch, "z_center"):
                        patch_input.z_center = _json_get_float(doc, patch, "z_center", 0.0)
                    if _json_has_key(doc, patch, "int_rad"):
                        patch_input.int_rad = _json_get_float(doc, patch, "int_rad", 0.0)
                    if _json_has_key(doc, patch, "ext_rad"):
                        patch_input.ext_rad = _json_get_float(doc, patch, "ext_rad", 0.0)
                    if _json_has_key(doc, patch, "start_ang"):
                        patch_input.start_ang = _json_get_float(doc, patch, "start_ang", 0.0)
                    if _json_has_key(doc, patch, "end_ang"):
                        patch_input.end_ang = _json_get_float(doc, patch, "end_ang", 360.0)
                    case_input.fiber_patches.append(patch_input)

                var layers_raw = _json_key(doc, params, "layers")
                parsed.fiber_layer_offset = len(case_input.fiber_layers)
                parsed.fiber_layer_count = _json_expect_array_len(doc, layers_raw, "section layers")
                for j in range(parsed.fiber_layer_count):
                    var layer = doc.array_item(layers_raw, j)
                    var layer_input = FiberLayerInput()
                    layer_input.type = _json_get_string(doc, layer, "type", "")
                    layer_input.material = _json_get_int(doc, layer, "material", -1)
                    layer_input.num_bars = _json_get_int(doc, layer, "num_bars", 0)
                    layer_input.bar_area = _json_get_float(doc, layer, "bar_area", 0.0)
                    layer_input.y_start = _json_get_float(doc, layer, "y_start", 0.0)
                    layer_input.z_start = _json_get_float(doc, layer, "z_start", 0.0)
                    layer_input.y_end = _json_get_float(doc, layer, "y_end", 0.0)
                    layer_input.z_end = _json_get_float(doc, layer, "z_end", 0.0)
                    if _json_has_key(doc, layer, "y_center"):
                        layer_input.y_center = _json_get_float(doc, layer, "y_center", 0.0)
                    if _json_has_key(doc, layer, "z_center"):
                        layer_input.z_center = _json_get_float(doc, layer, "z_center", 0.0)
                    if _json_has_key(doc, layer, "radius"):
                        layer_input.radius = _json_get_float(doc, layer, "radius", 0.0)
                    if _json_has_key(doc, layer, "start_ang") and _json_has_key(
                        doc, layer, "end_ang"
                    ):
                        layer_input.start_ang = _json_get_float(doc, layer, "start_ang", 0.0)
                        layer_input.end_ang = _json_get_float(doc, layer, "end_ang", 360.0)
                        layer_input.has_angles = True
                    case_input.fiber_layers.append(layer_input)
                var fibers_raw = _json_key(doc, params, "fibers")
                if _json_has_value(doc, fibers_raw):
                    parsed.fiber_offset = len(case_input.fibers)
                    parsed.fiber_count = _json_expect_array_len(doc, fibers_raw, "section fibers")
                    for j in range(parsed.fiber_count):
                        var fiber = doc.array_item(fibers_raw, j)
                        var fiber_input = FiberInput()
                        fiber_input.y = _json_get_float(doc, fiber, "y", 0.0)
                        fiber_input.z = _json_get_float(doc, fiber, "z", 0.0)
                        fiber_input.sectorial = _json_get_float(doc, fiber, "sectorial", 0.0)
                        fiber_input.area = _json_get_float(doc, fiber, "area", 0.0)
                        fiber_input.material = _json_get_int(doc, fiber, "material", -1)
                        case_input.fibers.append(fiber_input)
            elif parsed.type in [
                "LayeredShellSection",
                "LayeredMembraneSection",
                "ReinforcedConcreteLayeredMembraneSection",
            ]:
                var layers_raw = _json_key(doc, params, "layers")
                parsed.shell_layer_offset = len(case_input.shell_layers)
                parsed.shell_layer_count = _json_expect_array_len(doc, layers_raw, "shell layers")
                for j in range(parsed.shell_layer_count):
                    var layer = doc.array_item(layers_raw, j)
                    var layer_input = ShellLayerInput()
                    layer_input.material = _json_get_int(doc, layer, "material", -1)
                    layer_input.thickness = _json_get_float(doc, layer, "thickness", 0.0)
                    layer_input.reinforcement = _json_get_bool(doc, layer, "reinforcement", False)
                    case_input.shell_layers.append(layer_input)
            case_input.sections.append(parsed)


@inline(.never)
def _parse_case_materials(mut case_input: CaseInput, doc: JsonDocument, root: Int) raises:
    var materials_raw = _json_key(doc, root, "materials")
    if _json_has_value(doc, materials_raw):
        for i in range(_json_expect_array_len(doc, materials_raw, "materials")):
            var mat = doc.array_item(materials_raw, i)
            var params = _json_key(doc, mat, "params")
            var parsed = MaterialInput()
            parsed.id = _json_get_int(doc, mat, "id", -1)
            parsed.type = _json_get_string(doc, mat, "type", "")
            if parsed.type in ["ElasticIsotropicThermal", "ElasticIsotropic3DThermal"]:
                parsed.type = "ElasticIsotropicThermal"
                parsed.E = _json_get_float(doc, params, "E", 0.0)
                parsed.nu = _json_get_float(doc, params, "nu", 0.0)
                parsed.rho = _json_get_float(doc, params, "rho", 0.0)
                parsed.alpha = _json_get_float(doc, params, "alpha", 0.0)
                parsed.thermal_isotropic = ThermalIsotropicDefinition(
                    parsed.E,
                    parsed.nu,
                    parsed.rho,
                    parsed.alpha,
                    thermoelastic_softening(_json_get_string(doc, params, "softening", "")),
                )
            elif parsed.type in ["PlateRebarThermal", "PlateRebarMaterialThermal"]:
                parsed.type = "PlateRebarThermal"
            elif parsed.type in ["PlateFiberMaterialThermal", "PlateFiberThermal"]:
                parsed.type = "PlateFiberMaterialThermal"
                parsed.base_material = _json_get_int(doc, params, "material", -1)
            elif parsed.type == "Continuum":
                parsed.base_material = _json_get_int(doc, params, "material", -1)
            elif parsed.type == "SAniSandMS":
                var raw = _json_require_key(doc, params, "values")
                var count = _json_expect_array_len(doc, raw, "SAniSandMS values")
                if count < 19 or count > 24:
                    abort("SAniSandMS requires 19 parameters and at most 5 optional values")
                var values = Array[Float64, 24](fill=0.0)
                values[19] = 3.0
                values[20] = 2.0
                values[21] = 1.0
                values[22] = 1e-7
                values[23] = 1e-7
                for j in range(min(count, 22)):
                    values[j] = _json_number_value(doc, doc.array_item(raw, j), "SAniSandMS value")
                if count == 24:
                    values[22] = _json_number_value(doc, doc.array_item(raw, 22), "SAniSandMS TolF")
                parsed.manzari = sanisand_parameters(values)
                parsed.soil_dimensions = 2
                parsed.rho = values[18]
                case_input.materials.append(parsed^)
                continue
            if parsed.type == "ManzariDafaliasRO":
                var raw = _json_require_key(doc, params, "values")
                var count = _json_expect_array_len(doc, raw, "ManzariDafaliasRO values")
                if count < 21 or count > 27:
                    abort("ManzariDafaliasRO requires 21 parameters and at most 6 optional values")
                var values: List[Float64] = []
                for j in range(count):
                    values.append(
                        _json_number_value(doc, doc.array_item(raw, j), "ManzariDafaliasRO value")
                    )
                parsed.manzari = manzari_ro_parameters(values)
                parsed.soil_dimensions = 2
                parsed.rho = values[20]
                case_input.materials.append(parsed^)
                continue
            if parsed.type == "ManzariDafalias":
                var raw = _json_require_key(doc, params, "values")
                var count = _json_expect_array_len(doc, raw, "ManzariDafalias values")
                if count < 18 or count > 23:
                    abort("ManzariDafalias requires 18 parameters and at most 5 optional values")
                var values = Array[Float64, 23](fill=0.0)
                values[18] = 1.0
                values[20] = 1.0
                values[21] = 1e-7
                values[22] = 1e-7
                for j in range(count):
                    values[j] = _json_number_value(
                        doc, doc.array_item(raw, j), "ManzariDafalias value"
                    )
                parsed.manzari = manzari_parameters(values)
                parsed.soil_dimensions = 2
                parsed.rho = values[17]
                case_input.materials.append(parsed^)
                continue
            if parsed.type == "stressDensity" or parsed.type == "StressDensity":
                parsed.type = "stressDensity"
                var raw = _json_require_key(doc, params, "values")
                var count = _json_expect_array_len(doc, raw, "stressDensity values")
                if count != 17 and count != 26:
                    abort("stressDensity requires 17 or 26 parameters")
                var defaults: List[Float64] = [
                    0.877,
                    0.877,
                    0.873,
                    0.870,
                    0.860,
                    0.850,
                    0.833,
                    0.895,
                    1.0,
                ]
                var values = Array[Float64, 26](fill=0.0)
                for j in range(9):
                    values[j + 17] = defaults[j]
                for j in range(count):
                    values[j] = _json_number_value(
                        doc, doc.array_item(raw, j), "stressDensity value"
                    )
                parsed.pm4sand = stress_density_definition(stress_density_parameters(values))
                parsed.rho = values[0]
                parsed.soil_dimensions = 2
                case_input.materials.append(parsed^)
                continue
            if parsed.type == "PM4Silt":
                var raw = _json_require_key(doc, params, "values")
                var count = _json_expect_array_len(doc, raw, "PM4Silt values")
                if count < 5 or count > 29:
                    abort("PM4Silt requires Su Su_rate G0 hpo rho and at most 24 optional values")
                var defaults: List[Float64] = [
                    1.0,
                    101.3,
                    0.3,
                    0.75,
                    0.5,
                    0.9,
                    0.06,
                    32.0,
                    0.8,
                    0.5,
                    0.3,
                    0.8,
                    -1.0,
                    -1.0,
                    100.0,
                    -1.0,
                    3.0,
                    4.0,
                    0.01,
                    2.0,
                    5.0,
                    0.0,
                    1e-7,
                    1e-10,
                ]
                var values = Array[Float64, 29](fill=0.0)
                for j in range(24):
                    values[j + 5] = defaults[j]
                for j in range(count):
                    values[j] = _json_number_value(doc, doc.array_item(raw, j), "PM4Silt value")
                parsed.pm4sand = pm4silt_definition(values)
                parsed.rho = values[4]
                parsed.soil_dimensions = 2
                case_input.materials.append(parsed^)
                continue
            if parsed.type == "PM4Sand":
                var raw = _json_require_key(doc, params, "values")
                var count = _json_expect_array_len(doc, raw, "PM4Sand values")
                if count < 4 or count > 28:
                    abort("PM4Sand requires Dr G0 hpo rho and at most 24 optional values")
                var defaults: List[Float64] = [
                    101.3,
                    -1.0,
                    0.8,
                    0.5,
                    0.5,
                    0.1,
                    -1.0,
                    -1.0,
                    250.0,
                    -1.0,
                    33.0,
                    0.3,
                    2.0,
                    -1.0,
                    -1.0,
                    10.0,
                    1.5,
                    0.01,
                    -1.0,
                    -1.0,
                    5.0,
                    0.0,
                    1e-8,
                    1e-8,
                ]
                var values = Array[Float64, 28](fill=0.0)
                for j in range(24):
                    values[j + 4] = defaults[j]
                for j in range(count):
                    values[j] = _json_number_value(doc, doc.array_item(raw, j), "PM4Sand value")
                parsed.pm4sand = pm4sand_definition(values)
                parsed.rho = values[3]
                parsed.soil_dimensions = 2
                case_input.materials.append(parsed^)
                continue
            if parsed.type == "Viscous":
                parsed.viscous_coefficient = _json_number_value(
                    doc, _json_require_key(doc, params, "C"), "Viscous C"
                )
                var exponent = _json_get_float(doc, params, "alpha", VISCOUS_DEFAULT_EXPONENT)
                parsed.viscous_exponent = normalize_viscous_exponent(exponent)
                case_input.materials.append(parsed^)
                continue
            if parsed.type in ["ContactMaterial2D", "ContactMaterial3D"]:
                for i in range(4):
                    parsed.contact_parameters[i] = _required_material_param(
                        doc, params, ["mu", "G", "c", "t"][i]
                    )
                if parsed.contact_parameters[1] <= 0.0:
                    abort(parsed.type + " requires positive tangential stiffness")
            if parsed.type == "FluidSolidPorous":
                parsed.base_material = _json_get_int(doc, params, "material", -1)
                parsed.soil_dimensions = _json_get_int(doc, params, "nd", 0)
                parsed.porous_bulk = max(0.0, _required_material_param(doc, params, "bulkModulus"))
                parsed.porous_atmospheric = _json_get_float(doc, params, "atmPressure", 101.0)
                case_input.materials.append(parsed^)
                continue
            if parsed.type == "InitialStateAnalysisWrapper":
                parsed.base_material = _json_get_int(doc, params, "material", -1)
                parsed.soil_dimensions = _json_get_int(doc, params, "nd", 2)
                case_input.materials.append(parsed^)
                continue
            if (
                parsed.type == "PressureIndependMultiYield"
                or parsed.type == "MultiYieldSurfaceClay"
                or parsed.type == "PressureDependMultiYield"
                or parsed.type == "PressureDependMultiYield02"
                or parsed.type == "PressureDependMultiYield03"
            ):
                var variant_03 = parsed.type == "PressureDependMultiYield03"
                var variant_02 = parsed.type == "PressureDependMultiYield02" or variant_03
                parsed.soil_dimensions = _json_get_int(doc, params, "nd", 2)
                if (
                    parsed.type == "MultiYieldSurfaceClay"
                    and parsed.soil_dimensions != 2
                    and parsed.soil_dimensions != 3
                ):
                    abort("MultiYieldSurfaceClay requires nd=2 or nd=3")
                var curve_data = _json_key(doc, params, "reduction_curve")
                var curve: List[Float64] = []
                if _json_has_value(doc, curve_data):
                    for j in range(_json_expect_array_len(doc, curve_data, "soil reduction curve")):
                        curve.append(
                            _json_number_value(
                                doc, doc.array_item(curve_data, j), "soil reduction point"
                            )
                        )
                parsed.rho = _json_get_float(doc, params, "rho", 0.0)
                if parsed.type == "MultiYieldSurfaceClay":
                    parsed.rho = max(0.0, parsed.rho)
                elif parsed.rho < 0.0:
                    abort("soil material requires nonnegative density")
                var shear = _json_get_float(doc, params, "G", 0.0)
                var bulk = _json_get_float(doc, params, "K", 0.0)
                var peak_strain = _json_get_float(doc, params, "peak_shear_strain", 0.0)
                var friction = _json_get_float(doc, params, "friction_angle", 0.0)
                var ref_pressure = _json_get_float(doc, params, "reference_pressure", 100.0)
                var exponent = _json_get_float(doc, params, "pressure_exponent", 0.0)
                var surfaces = _json_get_int(doc, params, "yield_surfaces", 20)
                if (
                    parsed.type == "PressureIndependMultiYield"
                    or parsed.type == "MultiYieldSurfaceClay"
                ):
                    parsed.pimy_index = len(case_input.pimy_definitions)
                    case_input.pimy_definitions.append(
                        PressureIndependMultiYieldDef(
                            parsed.rho,
                            shear,
                            bulk,
                            _json_get_float(doc, params, "cohesion", 0.0),
                            peak_strain,
                            friction,
                            ref_pressure,
                            exponent,
                            surfaces,
                            curve,
                            parsed.type == "MultiYieldSurfaceClay",
                        )
                    )
                else:
                    parsed.pdmy_index = len(case_input.pdmy_definitions)
                    var stress_path: Optional[PressureDependMultiYield03Parameters] = None
                    if variant_03:
                        stress_path = PressureDependMultiYield03Parameters(
                            Int(_required_material_param(doc, params, "stress_path")),
                            _required_material_param(doc, params, "contraction4"),
                            _required_material_param(doc, params, "contraction5"),
                        )
                    case_input.pdmy_definitions.append(
                        PressureDependMultiYieldDef(
                            shear,
                            bulk,
                            friction,
                            peak_strain,
                            ref_pressure,
                            exponent,
                            _json_get_float(doc, params, "phase_angle", 0.0),
                            _json_get_float(doc, params, "contraction", 0.0),
                            _json_get_float(doc, params, "dilate1", 0.0),
                            _json_get_float(doc, params, "dilate2", 3.0 if variant_02 else 0.0),
                            _json_get_float(doc, params, "liquefy_pressure", 0.0),
                            _json_get_float(doc, params, "liquefy_size", 0.0),
                            _json_get_float(doc, params, "liquefy_translation", 0.0),
                            surfaces,
                            curve,
                            _json_get_float(doc, params, "void_ratio", 0.6),
                            _json_get_float(doc, params, "vol_limit1", 0.9),
                            _json_get_float(doc, params, "vol_limit2", 0.02),
                            _json_get_float(doc, params, "vol_limit3", 0.7),
                            _json_get_float(doc, params, "atmospheric_pressure", 101.0),
                            _json_get_float(
                                doc,
                                params,
                                "cohesion",
                                1.73 if variant_03 else (0.1 if variant_02 else 0.3),
                            ),
                            _json_get_float(doc, params, "hv", 0.0),
                            _json_get_float(doc, params, "pv", 1.0),
                            PressureDependMultiYield02Parameters(
                                variant_02,
                                _json_get_float(doc, params, "contraction2", 5.0),
                                _json_get_float(doc, params, "contraction3", 0.0),
                                _json_get_float(doc, params, "dilate3", 0.0),
                                _json_get_float(doc, params, "liquefy1", 1.0),
                                _json_get_float(doc, params, "liquefy2", 0.0),
                            ),
                            stress_path,
                        )
                    )
                case_input.materials.append(parsed^)
                continue
            if (
                parsed.type == "Bilin"
                or parsed.type == "Hysteretic"
                or parsed.type == "ModIMKPeakOriented"
            ):
                var values = _json_require_key(doc, params, "values")
                var count = _json_expect_array_len(doc, values, parsed.type + " values")
                if parsed.type == "Bilin" or parsed.type == "ModIMKPeakOriented":
                    if count != 23 and count != 24:
                        raise Error(parsed.type + " expects 23 or 24 parameters")
                elif count != 12 and count != 13 and count != 16 and count != 17:
                    raise Error("Hysteretic expects 12, 13, 16 or 17 parameters")
                var ordered = List[Float64](capacity=count)
                for p in range(count):
                    ordered.append(_json_number_value(doc, doc.array_item(values, p), parsed.type))
                parsed.uniaxial_values = pack_hysteretic_values(parsed.type, ordered)
                case_input.materials.append(parsed^)
                continue
            if is_small_direct_uniaxial_kind(parsed.type):
                parsed.direct_uniaxial_def = read_small_material_def(doc, params, parsed.type)
                if parsed.type == "HystereticSM":
                    parsed.direct_uniaxial_def.p1 = Float64(parsed.id)
                if parsed.type == "ElasticMultiLinear":
                    parsed.viscous_coefficient = parsed.direct_uniaxial_def.p1
            if parsed.type == "FSAM":
                parsed.fsam = FSAMInput(
                    _required_material_param(doc, params, "rho"),
                    _json_get_int(doc, params, "steel_x", -1),
                    _json_get_int(doc, params, "steel_y", -1),
                    _json_get_int(doc, params, "concrete", -1),
                    _required_material_param(doc, params, "rho_x"),
                    _required_material_param(doc, params, "rho_y"),
                    _required_material_param(doc, params, "friction"),
                    _required_material_param(doc, params, "dowel"),
                )
                case_input.materials.append(parsed^)
                continue
            if parsed.type == "ConcreteCM" or parsed.type == "SteelMPF":
                parsed.direct_uniaxial_def = read_wall_material_def(doc, params, parsed.type)
                case_input.materials.append(parsed^)
                continue
            if parsed.type == "ConcreteS":
                parsed.E = _json_number_value(
                    doc, _json_require_key(doc, params, "E"), "ConcreteS E"
                )
                parsed.nu = _json_number_value(
                    doc, _json_require_key(doc, params, "nu"), "ConcreteS nu"
                )
                parsed.fc = _json_number_value(
                    doc, _json_require_key(doc, params, "fc"), "ConcreteS fc"
                )
                parsed.ft = _json_number_value(
                    doc, _json_require_key(doc, params, "ft"), "ConcreteS ft"
                )
                parsed.Es = _json_number_value(
                    doc, _json_require_key(doc, params, "Es"), "ConcreteS Es"
                )
                case_input.materials.append(parsed^)
                continue
            if parsed.type == "HystereticSmooth" or parsed.type == "HystereticAsym":
                parsed.ka = _json_get_float(doc, params, "ka", 0.0)
                parsed.kb = _json_get_float(doc, params, "kb", 0.0)
                parsed.fbar = _json_get_float(doc, params, "fbar", 0.0)
                if parsed.type == "HystereticSmooth":
                    parsed.beta1 = _json_get_float(
                        doc, params, "beta", SMOOTH_HYSTERETIC_DEFAULT_BETA
                    )
                else:
                    parsed.beta1 = _json_get_float(
                        doc, params, "beta1", SMOOTH_HYSTERETIC_DEFAULT_BETA
                    )
                    parsed.beta2 = _json_get_float(
                        doc, params, "beta2", SMOOTH_HYSTERETIC_DEFAULT_BETA
                    )
                    parsed.gamma = _json_get_float(
                        doc, params, "gamma", SMOOTH_HYSTERETIC_DEFAULT_GAMMA
                    )
                case_input.materials.append(parsed^)
                continue
            if _json_has_key(doc, params, "E"):
                parsed.E = _json_get_float(doc, params, "E", 0.0)
            if parsed.type == "Elastic":
                parsed.viscous_coefficient = _json_get_float(
                    doc, params, "eta", ELASTIC_DEFAULT_VISCOSITY
                )
                if _json_has_key(doc, params, "Eneg"):
                    parsed.elastic_negative_modulus = _json_get_float(doc, params, "Eneg", parsed.E)
            if parsed.type == "ASDConcrete3D":
                parsed.asd_concrete = _parse_asd_concrete(doc, params, parsed.E)
            if (
                parsed.type == "PlasticDamageConcrete3d"
                or parsed.type == "PlasticDamageConcretePlaneStress"
            ):
                parsed.concrete_damage = PlasticDamageConcrete(
                    parsed.E,
                    _json_get_float(doc, params, "nu", 0.0),
                    _json_get_float(doc, params, "ft", 0.0),
                    _json_get_float(doc, params, "fc", 0.0),
                    _json_get_float(doc, params, "beta", 0.6),
                    _json_get_float(doc, params, "Ap", 0.5),
                    _json_get_float(doc, params, "An", 2.0),
                    _json_get_float(doc, params, "Bn", 0.75),
                )
            if parsed.type == "J2Thermal":
                parsed.type = "J2PlasticityThermal"
            if parsed.type in ["J2Plasticity", "J2PlasticityThermal"]:
                parsed.j2 = J2Definition(
                    _json_get_float(doc, params, "K", 0.0),
                    _json_get_float(doc, params, "G", 0.0),
                    _json_get_float(doc, params, "sig0", 0.0),
                    _json_get_float(doc, params, "sigInf", 0.0),
                    _json_get_float(doc, params, "delta", 0.0),
                    _json_get_float(doc, params, "H", 0.0),
                    _json_get_float(doc, params, "eta", 0.0),
                    None,
                )
                if parsed.type == "J2PlasticityThermal":
                    parsed.thermal_isotropic = thermal_j2_elastic_definition(parsed.j2.value())
            if parsed.type in ["Simplified3DJ2", "PlaneStressSimplifiedJ2"]:
                var sig0 = _json_get_float(doc, params, "sig0", 0.0)
                parsed.j2 = J2Definition(
                    _json_get_float(doc, params, "K", 0.0),
                    _json_get_float(doc, params, "G", 0.0),
                    sig0,
                    sig0,
                    0.0,
                    _json_get_float(doc, params, "H_iso", 0.0),
                    0.0,
                    _json_get_float(doc, params, "H_kin", 0.0),
                )
            if parsed.type in ["J2BeamFiber", "J2PlateFibre"]:
                var plate = parsed.type == "J2PlateFibre"
                var strength = _json_get_float(doc, params, "sigmaY", 0.0)
                parsed.j2_fiber = J2FiberDefinition(
                    _json_get_float(doc, params, "E", 0.0),
                    _json_get_float(doc, params, "nu", 0.0),
                    abs(strength) if plate else strength,
                    abs(_json_get_float(doc, params, "sigmaYn", strength)),
                    _json_get_float(doc, params, "Hiso", 0.0),
                    _json_get_float(doc, params, "Hkin", 0.0),
                    5 if plate else case_input.model.ndm,
                )
                parsed.rho = _json_get_float(doc, params, "rho", 0.0) if plate else 0.0
            if parsed.type == "ElasticIsotropic3D":
                parsed.type = "ElasticIsotropic"
                parsed.isotropic_3d = True
            if parsed.type in ["InitStrain", "InitStressNDMaterial"]:
                var strain = Array[Float64, 6](fill=0.0)
                var stress: Optional[Float64] = None
                if parsed.type == "InitStressNDMaterial":
                    stress = _required_material_param(doc, params, "sig0")
                else:
                    var initial = _json_require_key(doc, params, "eps0")
                    if doc.node_tag(initial) == JsonValueTag.Array:
                        if _json_expect_array_len(doc, initial, "InitStrain eps0") != 6:
                            abort("InitStrain eps0 requires six components")
                        for i in range(6):
                            strain[i] = _json_number_value(doc, doc.array_item(initial, i), "eps0")
                    else:
                        var value = _json_number_value(doc, initial, "eps0")
                        for i in range(3):
                            strain[i] = value
                parsed.initial_nd = InitialNDMaterialInput(strain^, stress)
            if parsed.type == "Orthotropic":
                var child = _json_get_int(doc, params, "material", -1)
                var properties = [
                    "Ex",
                    "Ey",
                    "Ez",
                    "Gxy",
                    "Gyz",
                    "Gzx",
                    "vxy",
                    "vyz",
                    "vzx",
                    "Asigmaxx",
                    "Asigmayy",
                    "Asigmazz",
                    "Asigmaxyxy",
                    "Asigmayzyz",
                    "Asigmaxzxz",
                ]
                var values = OrthotropicNDParameters(fill=0.0)
                for i in range(15):
                    values[i] = _required_material_param(doc, params, properties[i])
                parsed.composite_3d = Composite3DInput(
                    [child],
                    [1.0],
                    False,
                    10,
                    1.0e-4,
                    1.0e-8,
                    False,
                    None,
                    values^,
                )
            if parsed.type == "MinMaxND":
                var child = _json_get_int(doc, params, "material", -1)
                var minimum = _json_get_float(doc, params, "min", -1.0e16)
                var maximum = _json_get_float(doc, params, "max", 1.0e16)
                parsed.composite_3d = Composite3DInput(
                    [child],
                    [1.0],
                    False,
                    10,
                    1.0e-4,
                    1.0e-8,
                    False,
                    (minimum, maximum),
                    None,
                )
            if parsed.type in ["Parallel3D", "Series3D"]:
                var children: List[Int] = []
                var child_index = _json_require_key(doc, params, "materials")
                for i in range(_json_expect_array_len(doc, child_index, "composite materials")):
                    children.append(
                        _json_int_value(doc, doc.array_item(child_index, i), "constituent material")
                    )
                var weights: List[Float64] = []
                var weight_index = _json_key(doc, params, "weights")
                if weight_index >= 0:
                    for i in range(_json_expect_array_len(doc, weight_index, "composite weights")):
                        weights.append(
                            _json_number_value(doc, doc.array_item(weight_index, i), "weight")
                        )
                else:
                    weights.resize(len(children), 1.0)
                if len(children) == 0 or len(children) != len(weights):
                    abort("invalid composite 3D material list")
                parsed.composite_3d = Composite3DInput(
                    children^,
                    weights^,
                    parsed.type == "Series3D",
                    abs(_json_get_int(doc, params, "maxIter", 10)),
                    abs(_json_get_float(doc, params, "relTol", 1.0e-4)),
                    abs(_json_get_float(doc, params, "absTol", 1.0e-8)),
                    _json_get_bool(doc, params, "verbose", False),
                    None,
                    None,
                )
            if parsed.type == "PlaneStressLayeredMaterial":
                var layers = _json_require_key(doc, params, "layers")
                var count = _json_expect_array_len(doc, layers, "PlaneStressLayeredMaterial layers")
                if count < 1:
                    abort("PlaneStressLayeredMaterial requires at least one layer")
                for i in range(count):
                    var source = doc.array_item(layers, i)
                    var layer = ShellLayerInput()
                    layer.material = _json_get_int(doc, source, "material", -1)
                    layer.thickness = _required_material_param(doc, source, "thickness")
                    if layer.thickness < 0.0:
                        abort("PlaneStressLayeredMaterial requires nonnegative thickness")
                    parsed.plane_stress_layers.append(layer)
            if parsed.type == "SmearedSteelDoubleLayer":
                parsed.smeared_steel = SmearedSteelInput(
                    _json_get_int(doc, params, "steel1", -1),
                    _json_get_int(doc, params, "steel2", -1),
                    _required_material_param(doc, params, "ratio1"),
                    _required_material_param(doc, params, "ratio2"),
                    _required_material_param(doc, params, "angle"),
                )
            if parsed.type == "OrthotropicRAConcrete":
                parsed.rotating_concrete = RotatingConcreteInput(
                    _json_get_int(doc, params, "concrete", -1),
                    _required_material_param(doc, params, "epscr"),
                    _required_material_param(doc, params, "epsc"),
                    _json_get_float(doc, params, "damageCte1", 0.14),
                    _json_get_float(doc, params, "damageCte2", 0.6),
                )
                parsed.rho = _required_material_param(doc, params, "rho")
            if parsed.type in ["UVCmultiaxial", "UVCplanestress"]:
                var raw = _json_require_key(doc, params, "backstress")
                var backstress: List[Float64] = []
                var count = _json_expect_array_len(doc, raw, "UVC backstress parameters")
                if count > 16 or count % 2 != 0:
                    abort("UVC requires up to eight backstress parameter pairs")
                for i in range(count):
                    backstress.append(
                        _json_number_value(doc, doc.array_item(raw, i), "UVC backstress parameter")
                    )
                parsed.uvc = UVCDefinition(
                    _required_material_param(doc, params, "E"),
                    _required_material_param(doc, params, "nu"),
                    _required_material_param(doc, params, "fy"),
                    _required_material_param(doc, params, "QInf"),
                    _required_material_param(doc, params, "b"),
                    _required_material_param(doc, params, "DInf"),
                    _required_material_param(doc, params, "a"),
                    backstress^,
                    parsed.type == "UVCplanestress",
                )
            if parsed.type in [
                "ConcreteMcftNonLinear5",
                "ConcreteMcftNonlinear5",
                "ConcreteMcftNonLinear7",
                "ConcreteMcftNonlinear7",
            ]:
                _ = _required_material_param(doc, params, "fyv")
                _ = _required_material_param(doc, params, "alphaV")
                parsed.concrete_mcft = ConcreteMcftDefinition(
                    parsed.type.endswith("5"),
                    _required_material_param(doc, params, "fcu"),
                    _required_material_param(doc, params, "ecu"),
                    _required_material_param(doc, params, "Ec"),
                    _required_material_param(doc, params, "fcr"),
                    _required_material_param(doc, params, "Esv"),
                    _required_material_param(doc, params, "RoV"),
                )
                parsed.type = "ConcreteMcftNonLinear5" if parsed.type.endswith("5") else (
                    "ConcreteMcftNonLinear7"
                )
            if parsed.type in [
                "ReinforcedConcretePlaneStress",
                "ReinforceConcretePlaneStress",
                "FAReinforcedConcretePlaneStress",
                "FAReinforceConcretePlaneStress",
                "RAFourSteelRCPlaneStress",
                "FAFourSteelRCPlaneStress",
                "PrestressedConcretePlaneStress",
                "FAPrestressedConcretePlaneStress",
                "RAFourSteelPCPlaneStress",
                "FAFourSteelPCPlaneStress",
            ]:
                var fixed = parsed.type.startswith("FA")
                var four = "FourSteel" in parsed.type
                var prestressed = "Prestressed" in parsed.type or "SteelPC" in parsed.type
                if not four and not prestressed:
                    parsed.type = (
                        "FAReinforcedConcretePlaneStress" if fixed else "ReinforcedConcretePlaneStress"
                    )
                parsed.rho = _json_get_float(doc, params, "rho", 0.0)
                var reinforcement: List[RCReinforcementInput] = []
                for i in range(4 if four else 2):
                    var suffix = String(i + 1)
                    reinforcement.append(
                        RCReinforcementInput(
                            _json_get_int(doc, params, "steel" + suffix, -1),
                            _required_material_param(doc, params, "angle" + suffix),
                            _required_material_param(doc, params, "ratio" + suffix),
                            _required_material_param(doc, params, "pstrain" + suffix) if prestressed
                            and i < (2 if four else 1) else 0.0,
                        )
                    )
                var first_yield = _required_material_param(
                    doc, params, "fy1" if prestressed else "fy"
                )
                parsed.rc_plane_stress = RCPlaneStressInput(
                    fixed,
                    prestressed,
                    _json_get_int(doc, params, "concrete1", -1),
                    _json_get_int(doc, params, "concrete2", -1),
                    abs(_required_material_param(doc, params, "fpc")),
                    first_yield,
                    _required_material_param(doc, params, "fy2") if prestressed else first_yield,
                    _required_material_param(doc, params, "E0"),
                    reinforcement^,
                )
            if parsed.type == "VonPapaDamage":
                var definition = von_papa_definition(
                    _read_material_values(doc, params, parsed.type, 21, 21)
                )
                parsed.rho = definition.density
                parsed.von_papa = definition
            if parsed.type in ["MultiaxialCyclicPlasticity", "MCP"]:
                parsed.type = "MultiaxialCyclicPlasticity"
                parsed.rho = _json_get_float(doc, params, "rho", 0.0)
                parsed.mcp = MCPDefinition(
                    _required_material_param(doc, params, "K"),
                    _required_material_param(doc, params, "G"),
                    _required_material_param(doc, params, "Su"),
                    _required_material_param(doc, params, "Ho"),
                    _required_material_param(doc, params, "h"),
                    _required_material_param(doc, params, "m"),
                    _required_material_param(doc, params, "beta"),
                )
            if parsed.type in ["ASDPlasticMaterial3D", "ASDPlasticMaterial"]:
                parsed.type = "ASDPlasticMaterial3D"
                var backstress = ASDPlasticVoigt(0)
                var bs = _json_key(doc, params, "BackStress")
                if bs >= 0:
                    if _json_expect_array_len(doc, bs, "BackStress") != 6:
                        raise Error("ASDPlasticMaterial3D BackStress requires six components")
                    for component in range(6):
                        backstress[component] = _json_number_value(
                            doc, doc.array_item(bs, component), "BackStress"
                        )
                var nonlinear = _json_has_key(doc, params, "AF_ha") or _json_has_key(
                    doc, params, "AF_cr"
                )
                var dp_yield = _json_has_key(doc, params, "DP_xi_c") or _json_has_key(
                    doc, params, "DP_eta"
                )
                var yield_type = _json_get_string(
                    doc,
                    params,
                    "yield_function",
                    "MohrCoulomb_YF" if _json_has_key(doc, params, "MC_phi") else (
                        "DruckerPrager_YF" if dp_yield else "VonMises_YF"
                    ),
                )
                var mohr_yield = yield_type == "MohrCoulomb_YF"
                dp_yield = yield_type == "DruckerPrager_YF"
                var flow = _json_get_string(
                    doc,
                    params,
                    "plastic_flow",
                    "DruckerPrager_PF" if _json_has_key(doc, params, "DP_etabar") else (
                        "MohrCoulomb_PF" if mohr_yield else "VonMises_PF"
                    ),
                )
                var mohr_flow = flow == "MohrCoulomb_PF"
                var dp_flow = flow == "DruckerPrager_PF"
                var yield_policy = asd_backstress_policy(
                    _json_get_string(
                        doc,
                        params,
                        "yield_backstress",
                        asd_backstress_name(0 if mohr_yield else (2 if nonlinear else 1)),
                    )
                )
                var flow_policy = asd_backstress_policy(
                    _json_get_string(
                        doc,
                        params,
                        "flow_backstress",
                        asd_backstress_name(
                            0 if mohr_flow else (
                                (2 if nonlinear else 1) if dp_flow and mohr_yield else yield_policy
                            )
                        ),
                    )
                )
                if not (mohr_yield or dp_yield or yield_type == "VonMises_YF"):
                    raise Error("Unsupported ASDPlasticMaterial3D yield function " + yield_type)
                if not (mohr_flow or dp_flow or flow == "VonMises_PF"):
                    raise Error("Unsupported ASDPlasticMaterial3D plastic flow " + flow)
                if not asd_backstress_supported(
                    yield_policy, flow_policy, mohr_yield, mohr_flow, dp_flow
                ):
                    raise Error("Unsupported ASDPlasticMaterial3D backstress policies")
                var tangent = _json_get_string(doc, params, "tangent_type", "Elastic")
                if tangent != "Elastic" and tangent != "Continuum" and tangent != "Secant":
                    raise Error("Unsupported ASDPlasticMaterial3D tangent " + tangent)
                var method = _json_get_string(
                    doc,
                    params,
                    "integration_method",
                    "Forward_Euler" if _json_get_float(doc, params, "forward_euler", 0.0)
                    != 0.0 else "Runge_Kutta_45_Error_Control",
                )
                if method not in [
                    "Forward_Euler",
                    "Runge_Kutta_45_Error_Control",
                    "Modified_Euler_Error_Control",
                ]:
                    raise Error("Unsupported ASDPlasticMaterial3D integration method " + method)
                var return_mode = _json_get_int(doc, params, "return_to_yield_surface", 1)
                if return_mode < 0 or return_mode > 2:
                    raise Error(
                        "Unsupported ASDPlasticMaterial3D return mode " + String(return_mode)
                    )
                parsed.asd_plastic = ASDVonMisesDefinition(
                    _required_material_param(doc, params, "YoungsModulus"),
                    _required_material_param(doc, params, "PoissonsRatio"),
                    backstress,
                    0.0 if mohr_yield else (
                        _json_get_float(
                            doc, params, "DP_cohesion", 0.0
                        ) if dp_yield else _required_material_param(doc, params, "YieldStress")
                    ),
                    _json_get_float(doc, params, "TensorLinearHardeningParameter", 0.0),
                    _json_get_float(doc, params, "ScalarLinearHardeningParameter", 0.0),
                    _json_get_float(doc, params, "AF_ha", 0.0),
                    _json_get_float(doc, params, "AF_cr", 0.0),
                    return_mode,
                    2 if method
                    == "Modified_Euler_Error_Control" else (0 if method == "Forward_Euler" else 1),
                    _json_get_float(doc, params, "f_absolute_tol", 1e-6),
                    _json_get_float(doc, params, "stress_absolute_tol", 1e-6),
                    _json_get_float(doc, params, "rk45_dT_min", 0.01),
                    _json_get_int(doc, params, "rk45_niter_max", 110),
                    dp_yield,
                    dp_flow,
                    _json_get_float(doc, params, "DP_eta", 0.0),
                    _json_get_float(doc, params, "DP_etabar", 0.0),
                    _json_get_float(doc, params, "DP_xi_c", 0.0),
                    2 if tangent == "Secant" else (1 if tangent == "Continuum" else 0),
                    _json_get_float(doc, params, "DP_cohesion", 0.0) if dp_flow
                    and not dp_yield else 0.0,
                    _json_get_int(doc, params, "n_max_iterations", 100),
                    _json_get_float(doc, params, "InitialP0", 0.0),
                    mohr_yield,
                    mohr_flow,
                    _json_get_float(doc, params, "MC_phi", 0.0),
                    _json_get_float(doc, params, "MC_c", 0.0),
                    _json_get_float(doc, params, "MC_ds", 0.0),
                    _json_get_float(doc, params, "MC_psi", 0.0),
                    yield_policy,
                    flow_policy,
                )
            if parsed.type == "CapPlasticity":
                parsed.rho = _json_get_float(doc, params, "rho", 0.0)
                var definition = default_cap_plasticity(
                    _json_get_int(doc, params, "ndm", 3),
                    _required_material_param(doc, params, "G"),
                    _required_material_param(doc, params, "K"),
                )
                definition.initial_cap = _json_get_float(doc, params, "X", definition.initial_cap)
                definition.compaction_rate = _json_get_float(
                    doc, params, "D", definition.compaction_rate
                )
                definition.compaction_limit = _json_get_float(
                    doc, params, "W", definition.compaction_limit
                )
                definition.aspect = _json_get_float(doc, params, "R", definition.aspect)
                definition.envelope_offset = _json_get_float(
                    doc, params, "lambda", definition.envelope_offset
                )
                definition.envelope_slope = _json_get_float(
                    doc, params, "theta", definition.envelope_slope
                )
                definition.envelope_exponent = _json_get_float(
                    doc, params, "beta", definition.envelope_exponent
                )
                definition.envelope_intercept = _json_get_float(
                    doc, params, "alpha", definition.envelope_intercept
                )
                definition.tension = -abs(_json_get_float(doc, params, "T", definition.tension))
                definition.tolerance = _json_get_float(doc, params, "tol", definition.tolerance)
                parsed.cap_plasticity = definition
            if parsed.type == "TruncatedDP":
                var dimensions = _json_get_int(doc, params, "ndm", 3)
                parsed.linear_cap = LinearCapDefinition(
                    dimensions,
                    _required_material_param(doc, params, "G"),
                    _required_material_param(doc, params, "K"),
                    _json_get_float(doc, params, "theta", 0.11),
                    _json_get_float(doc, params, "alpha", 2.6614e7),
                    -abs(_json_get_float(doc, params, "T", -2.0684e6)),
                )
            if parsed.type == "LinearElasticGGmax":
                parsed.rho = _json_get_float(doc, params, "rho", 0.0)
                var curve = _json_get_int(doc, params, "curveType", 1)
                var definition = GGMaxDefinition(
                    _required_material_param(doc, params, "G"),
                    _json_get_float(doc, params, "K", _json_get_float(doc, params, "nu", 0.0)),
                    _json_get_float(doc, params, "chi", 0.0),
                    curve,
                    [
                        _json_get_float(doc, params, "p1", 0.0),
                        _json_get_float(doc, params, "p2", 0.0),
                        _json_get_float(doc, params, "p3", 0.0),
                    ],
                    [],
                    [],
                )
                if curve == 0:
                    var table = _json_require_key(doc, params, "curve")
                    var count = _json_expect_array_len(doc, table, "LinearElasticGGmax curve")
                    if count < 4 or count % 2 != 0:
                        abort("LinearElasticGGmax expects at least two strain/ratio pairs")
                    for j in range(0, count, 2):
                        definition.add_curve_point(
                            _json_number_value(doc, doc.array_item(table, j), "strain"),
                            _json_number_value(doc, doc.array_item(table, j + 1), "ratio"),
                        )
                parsed.ggmax = definition^
            if parsed.type == "CycLiqCP":
                parsed.rho = _json_get_float(doc, params, "rho", 0.0)
                parsed.cyc_liq_cp = CycLiqCPDef(
                    _json_get_float(doc, params, "G0", 0.0),
                    _json_get_float(doc, params, "kappa", 0.0),
                    _json_get_float(doc, params, "h", 0.0),
                    _json_get_float(doc, params, "Mfc", 0.0),
                    _json_get_float(doc, params, "dre1", 0.0),
                    _json_get_float(doc, params, "Mdc", 0.0),
                    _json_get_float(doc, params, "dre2", 0.0),
                    _json_get_float(doc, params, "rdr", 0.0),
                    _json_get_float(doc, params, "eta", 0.0),
                    _json_get_float(doc, params, "dir", 0.0),
                    _json_get_float(doc, params, "ein", 0.0),
                    parsed.rho,
                )
            if parsed.type == "CycLiqCPSP":
                parsed.rho = _json_get_float(doc, params, "rho", 0.0)
                parsed.cyc_liq_cpsp = CycLiqCPSPDef(
                    _json_get_float(doc, params, "G0", 0.0),
                    _json_get_float(doc, params, "kappa", 0.0),
                    _json_get_float(doc, params, "h", 0.0),
                    _json_get_float(doc, params, "Mfc", 0.0),
                    _json_get_float(doc, params, "dre1", 0.0),
                    _json_get_float(doc, params, "dre2", 0.0),
                    _json_get_float(doc, params, "rdr", 0.0),
                    _json_get_float(doc, params, "eta", 0.0),
                    _json_get_float(doc, params, "dir", 0.0),
                    _json_get_float(doc, params, "lamdac", 0.0),
                    _json_get_float(doc, params, "ksi", 0.0),
                    _json_get_float(doc, params, "e0", 0.0),
                    _json_get_float(doc, params, "nb", 0.0),
                    _json_get_float(doc, params, "nd", 0.0),
                    _json_get_float(doc, params, "ein", 0.0),
                    parsed.rho,
                )
            if parsed.type == "PressureDependentElastic3D":
                parsed.E = _json_get_float(doc, params, "E", 0.0)
                parsed.nu = _json_get_float(doc, params, "nu", 0.0)
                parsed.rho = _json_get_float(doc, params, "rho", 0.0)
                parsed.pressure_dependent_elastic = PressureDependentElasticDef(
                    parsed.E,
                    parsed.nu,
                    parsed.rho,
                    _json_get_float(doc, params, "pressure_exponent", 0.6),
                    _json_get_float(doc, params, "reference_pressure", 100.0),
                    _json_get_float(doc, params, "cutoff_pressure", 0.5),
                )
            if parsed.type == "J2CyclicBoundingSurface":
                parsed.rho = _json_get_float(doc, params, "rho", 0.0)
                parsed.j2_cyclic_bounding_surface = J2CyclicBoundingSurfaceDef(
                    _json_get_float(doc, params, "G", 0.0),
                    _json_get_float(doc, params, "K", 0.0),
                    _json_get_float(doc, params, "su", 0.0),
                    parsed.rho,
                    _json_get_float(doc, params, "h", 0.0),
                    _json_get_float(doc, params, "m", 0.0),
                    _json_get_float(doc, params, "h0", 0.0),
                    _json_get_float(doc, params, "chi", 0.0),
                    _json_get_float(doc, params, "beta", 0.0),
                )
            if parsed.type == "BoundingCamClay":
                parsed.rho = _json_get_float(doc, params, "rho", 0.0)
                parsed.bounding_cam_clay = BoundingCamClayDef(
                    parsed.rho,
                    _json_get_float(doc, params, "C", 0.0),
                    _json_get_float(doc, params, "bulk", 0.0),
                    _json_get_float(doc, params, "OCR", 0.0),
                    _json_get_float(doc, params, "mu_o", 0.0),
                    _json_get_float(doc, params, "alpha", 0.0),
                    _json_get_float(doc, params, "lambda", 0.0),
                    _json_get_float(doc, params, "h", 0.0),
                    _json_get_float(doc, params, "m", 0.0),
                )
            if parsed.type in ["DruckerPrager", "DruckerPragerThermal"]:
                parsed.drucker_prager = DruckerPragerDefinition(
                    _json_get_float(doc, params, "bulk", 0.0),
                    _json_get_float(doc, params, "shear", 0.0),
                    _json_get_float(doc, params, "yield_stress", 0.0),
                    _json_get_float(doc, params, "friction", 0.0),
                    _json_get_float(doc, params, "dilation", 0.0),
                    _json_get_float(doc, params, "saturation", 0.0),
                    _json_get_float(doc, params, "initial_hardening", 0.0),
                    _json_get_float(doc, params, "saturation_rate", 0.0),
                    _json_get_float(doc, params, "tension_rate", 0.0),
                    _json_get_float(doc, params, "hardening", 0.0),
                    _json_get_float(doc, params, "isotropic_fraction", 1.0),
                )
            if parsed.type == "ElasticOrthotropicPlaneStress":
                for i in range(5):
                    parsed.orthotropic[i] = _required_material_param(
                        doc, params, ["E1", "E2", "nu12", "nu21", "G12"][i]
                    )
                parsed.rho = _required_material_param(doc, params, "rho")
            if parsed.type == "ElasticOrthotropic":
                parsed.orthotropic = [
                    _json_get_float(doc, params, "Ex", 0.0),
                    _json_get_float(doc, params, "Ey", 0.0),
                    _json_get_float(doc, params, "Ez", 0.0),
                    _json_get_float(doc, params, "vxy", 0.0),
                    _json_get_float(doc, params, "vyz", 0.0),
                    _json_get_float(doc, params, "vzx", 0.0),
                    _json_get_float(doc, params, "Gxy", 0.0),
                    _json_get_float(doc, params, "Gyz", 0.0),
                    _json_get_float(doc, params, "Gzx", 0.0),
                ]
            if parsed.type == "PySimple1" or parsed.type == "PySimple2":
                parsed.soil_type = _json_get_int(doc, params, "soilType", 0)
                parsed.soil_ultimate = _json_get_float(doc, params, "pult", 0.0)
                parsed.soil_disp50 = _json_get_float(doc, params, "y50", 0.0)
                parsed.soil_drag_or_suction = _json_get_float(doc, params, "Cd", SOIL_DEFAULT_DRAG)
                parsed.soil_dashpot = _json_get_float(doc, params, "c", SOIL_DEFAULT_DASHPOT)
            elif parsed.type in ["TzSimple1", "TzSimple2"]:
                parsed.soil_type = _json_get_int(doc, params, "tzType", 0)
                parsed.soil_ultimate = _json_get_float(doc, params, "tult", 0.0)
                parsed.soil_disp50 = _json_get_float(doc, params, "z50", 0.0)
                parsed.soil_dashpot = _json_get_float(doc, params, "c", SOIL_DEFAULT_DASHPOT)
            elif parsed.type in ["QzSimple1", "QzSimple2"]:
                parsed.soil_type = _json_get_int(doc, params, "qzType", 0)
                parsed.soil_ultimate = _json_get_float(doc, params, "qult", 0.0)
                parsed.soil_disp50 = _json_get_float(doc, params, "z50", 0.0)
                parsed.soil_drag_or_suction = _json_get_float(
                    doc, params, "suction", SOIL_DEFAULT_DRAG
                )
                parsed.soil_dashpot = _json_get_float(doc, params, "c", SOIL_DEFAULT_DASHPOT)
            if _json_has_key(doc, params, "Fy"):
                parsed.Fy = _json_get_float(doc, params, "Fy", 0.0)
            if _json_has_key(doc, params, "E0"):
                parsed.E0 = _json_get_float(doc, params, "E0", 0.0)
            if _json_has_key(doc, params, "b"):
                parsed.b = _json_get_float(doc, params, "b", 0.0)
            if _json_has_key(doc, params, "fpc"):
                parsed.fpc = _json_get_float(doc, params, "fpc", 0.0)
            if _json_has_key(doc, params, "epsc0"):
                parsed.epsc0 = _json_get_float(doc, params, "epsc0", 0.0)
            if _json_has_key(doc, params, "fpcu"):
                parsed.fpcu = _json_get_float(doc, params, "fpcu", 0.0)
            if _json_has_key(doc, params, "epscu"):
                parsed.epscu = _json_get_float(doc, params, "epscu", 0.0)
            parsed.has_r0 = _json_has_key(doc, params, "R0")
            parsed.has_cr1 = _json_has_key(doc, params, "cR1")
            parsed.has_cr2 = _json_has_key(doc, params, "cR2")
            if parsed.has_r0:
                parsed.R0 = _json_get_float(doc, params, "R0", 0.0)
            if parsed.has_cr1:
                parsed.cR1 = _json_get_float(doc, params, "cR1", 0.0)
            if parsed.has_cr2:
                parsed.cR2 = _json_get_float(doc, params, "cR2", 0.0)
            parsed.has_a1 = _json_has_key(doc, params, "a1")
            parsed.has_a2 = _json_has_key(doc, params, "a2")
            parsed.has_a3 = _json_has_key(doc, params, "a3")
            parsed.has_a4 = _json_has_key(doc, params, "a4")
            if parsed.has_a1:
                parsed.a1 = _json_get_float(doc, params, "a1", 0.0)
            if parsed.has_a2:
                parsed.a2 = _json_get_float(doc, params, "a2", 0.0)
            if parsed.has_a3:
                parsed.a3 = _json_get_float(doc, params, "a3", 0.0)
            if parsed.has_a4:
                parsed.a4 = _json_get_float(doc, params, "a4", 0.0)
            parsed.has_siginit = _json_has_key(doc, params, "sigInit")
            if parsed.has_siginit:
                parsed.sigInit = _json_get_float(doc, params, "sigInit", 0.0)
            parsed.has_rat = _json_has_key(doc, params, "rat")
            parsed.has_ft = _json_has_key(doc, params, "ft")
            parsed.has_ets = _json_has_key(doc, params, "Ets")
            if parsed.has_rat:
                parsed.rat = _json_get_float(doc, params, "rat", 0.0)
            if parsed.has_ft:
                parsed.ft = _json_get_float(doc, params, "ft", 0.0)
            if parsed.has_ets:
                parsed.Ets = _json_get_float(doc, params, "Ets", 0.0)
            if _json_has_key(doc, params, "nu"):
                parsed.nu = _json_get_float(doc, params, "nu", 0.0)
            if _json_has_key(doc, params, "rho"):
                parsed.rho = _json_get_float(doc, params, "rho", 0.0)
            if _json_has_key(doc, params, "material"):
                parsed.base_material = _json_get_int(doc, params, "material", -1)
            if parsed.type == "ASDSteel1D" and _json_has_key(doc, params, "slip"):
                parsed.base_material = _json_get_int(doc, params, "slip", -1)
                if parsed.base_material < 0:
                    raise Error("ASDSteel1D slip requires a material tag")
            if _json_has_key(doc, params, "angle"):
                parsed.angle = _json_get_float(doc, params, "angle", 0.0)
            if _json_has_key(doc, params, "gmod"):
                parsed.gmod = _json_get_float(doc, params, "gmod", 0.0)
            if _json_has_key(doc, params, "K"):
                parsed.K = _json_get_float(doc, params, "K", 0.0)
            if _json_has_key(doc, params, "C"):
                parsed.C = _json_get_float(doc, params, "C", 0.0)
            if _json_has_key(doc, params, "alpha"):
                parsed.alpha = _json_get_float(doc, params, "alpha", 1.0)
            elif _json_has_key(doc, params, "Alpha"):
                parsed.alpha = _json_get_float(doc, params, "Alpha", 1.0)
            if _json_has_key(doc, params, "LGap"):
                parsed.LGap = _json_get_float(doc, params, "LGap", DAMPER_DEFAULT_GAP)
            if _json_has_key(doc, params, "NM"):
                parsed.NM = _json_get_float(doc, params, "NM", DAMPER_DEFAULT_METHOD)
            if _json_has_key(doc, params, "RelTol"):
                parsed.RelTol = _json_get_float(doc, params, "RelTol", DAMPER_DEFAULT_REL_TOL)
            if _json_has_key(doc, params, "AbsTol"):
                parsed.AbsTol = _json_get_float(doc, params, "AbsTol", DAMPER_DEFAULT_ABS_TOL)
            if _json_has_key(doc, params, "MaxHalf"):
                parsed.MaxHalf = _json_get_float(doc, params, "MaxHalf", DAMPER_DEFAULT_MAX_HALF)
            if parsed.type == "Fatigue":
                parsed.E0 = _json_get_float(doc, params, "E0", 0.191)
                parsed.fatigue_dmax = _json_get_float(doc, params, "Dmax", 1.0)
                parsed.fatigue_slope = _json_get_float(doc, params, "m", -0.458)
                parsed.strain_min = _json_get_float(doc, params, "min", -1.0e16)
                parsed.strain_max = _json_get_float(doc, params, "max", 1.0e16)
            if parsed.type == "MinMax":
                parsed.strain_min = _json_get_float(doc, params, "min", -1.0e16)
                parsed.strain_max = _json_get_float(doc, params, "max", 1.0e16)
            if parsed.type == "ENT":
                parsed.ent_a = _json_get_float(doc, params, "a", ENT_DEFAULT_A)
                parsed.ent_b = _json_get_float(doc, params, "b", ENT_DEFAULT_B)
            elif parsed.type == "Parallel" or parsed.type == "Series":
                var children = _json_key(doc, params, "materials")
                var child_count = _json_expect_array_len(doc, children, parsed.type + " materials")
                if child_count == 0:
                    abort(parsed.type + " requires at least one child material")
                if parsed.type == "Series":
                    parsed.series_iterations = _json_get_int(doc, params, "maxIterations", 1)
                    parsed.series_tolerance = _json_get_float(doc, params, "tolerance", 1.0e-10)
                var factors = _json_key(doc, params, "factors")
                var factor_count = _json_expect_array_len(doc, factors, "Parallel factors")
                if factors >= 0 and factor_count != child_count:
                    abort("Parallel requires one factor per material")
                var components = List[ParallelComponentInput](capacity=child_count)
                for j in range(child_count):
                    var child_id = _json_int_value(
                        doc, doc.array_item(children, j), parsed.type + " child material"
                    )
                    var factor = 1.0
                    if factor_count > 0:
                        factor = _json_number_value(
                            doc, doc.array_item(factors, j), "Parallel factor"
                        )
                    components.append(ParallelComponentInput(child_id, factor))
                parsed.parallel_components = components^
            elif parsed.type == "DuctileFracture":
                var names = ductile_fracture_option_names()
                var values = ductile_fracture_option_defaults()
                for j in range(len(names)):
                    values[j] = _json_get_float(doc, params, StringSpan(names[j]), values[j])
                parsed.direct_uniaxial_def = ductile_fracture_properties(values)
            elif parsed.type in ["SimpleFracture", "SimpleFractureMaterial"]:
                parsed.type = "SimpleFracture"
                parsed.initial_offset = _required_material_param(doc, params, "maxStrain")
            elif parsed.type == "Penalty":
                parsed.base_material = _json_get_int(doc, params, "material", -1)
                parsed.direct_uniaxial_def = UniMaterialDef(
                    UniMaterialTypeTag.Penalty,
                    0.0,
                    _required_material_param(doc, params, "penalty"),
                    0.0 if _json_get_bool(doc, params, "noStress", False) else 1.0,
                    0.0,
                )
            elif parsed.type in ["Creep", "CreepShrinkageACI209"]:
                parsed.base_material = _json_get_int(doc, params, "material", -1)
                var array = _json_key(doc, params, "creep")
                if _json_expect_array_len(doc, array, "creep values") != 8:
                    abort("expected eight creep values")
                var values: List[Float64] = []
                for i in range(8):
                    values.append(_json_number_value(doc, doc.array_item(array, i), "creep value"))
                var definition = UniMaterialDef(
                    UniMaterialTypeTag.CreepWrapper,
                    0.0,
                    Float64(parsed.type == "CreepShrinkageACI209"),
                    0.0,
                    0.0,
                )
                definition.parameters = ArcPointer(values^)
                if parsed.base_material < 0:
                    definition.p4 = _required_material_param(doc, params, "E")
                    definition.p5 = _required_material_param(doc, params, "fc")
                    definition.p6 = _required_material_param(doc, params, "fcu")
                    definition.p7 = _required_material_param(doc, params, "epscu")
                parsed.direct_uniaxial_def = definition^
            elif parsed.type == "Multiplier":
                parsed.initial_offset = _required_material_param(doc, params, "multiplier")
            elif parsed.type == "InitStrainMaterial":
                parsed.initial_offset = _required_material_param(doc, params, "epsInit")
            elif parsed.type == "InitStressMaterial":
                parsed.initial_offset = _required_material_param(doc, params, "sigInit")
            case_input.materials.append(parsed^)


@inline(.never)
def _parse_case_elements(mut case_input: CaseInput, doc: JsonDocument, root: Int) raises:
    var friction_models = List[FrictionModel]()
    var friction_ids = List[Int]()
    var friction_raw = _json_key(doc, root, "friction_models")
    if _json_has_value(doc, friction_raw):
        for i in range(_json_expect_array_len(doc, friction_raw, "friction_models")):
            var model = doc.array_item(friction_raw, i)
            var id = _json_int_value(doc, _json_require_key(doc, model, "id"), "friction model id")
            for known in friction_ids:
                if known == id:
                    abort("duplicate friction model id")
            friction_ids.append(id)
            friction_models.append(_parse_friction_model(doc, model))

    var elements_raw = _json_require_key(doc, root, "elements")
    var elem_count = _json_expect_array_len(doc, elements_raw, "elements")
    reserve_huge(case_input.elements, elem_count)
    for i in range(elem_count):
        var elem = doc.array_item(elements_raw, i)
        var parsed = ElementInput()
        parsed.id = _json_get_int(doc, elem, "id", 0)
        parsed.type = _json_get_string(doc, elem, "type", "")
        var nodes = _json_require_key(doc, elem, "nodes")
        if parsed.type in ["element2dGNL", "elastic2dGNL"]:
            parsed.type = "elastic2dGNL"
            if _json_expect_array_len(doc, nodes, "elastic2dGNL nodes") != 2:
                abort("elastic2dGNL requires two nodes")
            var elastic_modulus = _required_material_param(doc, elem, "E")
            parsed.gnl_beam = (
                _required_material_param(doc, elem, "A") * elastic_modulus,
                _required_material_param(doc, elem, "Iz") * elastic_modulus,
                _json_get_bool(doc, elem, "linear", False),
            )
        if parsed.type in ["actuator", "corotActuator"]:
            parsed.actuator = (
                _json_get_int(doc, elem, "port", -1),
                _json_get_bool(doc, elem, "udp", False),
                _json_get_float(doc, elem, "EA", 0.0),
            )
            parsed.area = 1.0
            parsed.type = "corotTruss" if parsed.type == "corotActuator" else "truss"
        if parsed.type in ["componentElement2d", "componentElement"]:
            parsed.type = "componentElement2d"
            if _json_expect_array_len(doc, nodes, "componentElement nodes") != 2:
                abort("componentElement requires two nodes")
            var area = _required_material_param(doc, elem, "A")
            var modulus = _required_material_param(doc, elem, "E")
            var inertia = _required_material_param(doc, elem, "I")
            if modulus <= 0.0 or inertia <= 0.0:
                abort("componentElement requires positive flexural rigidity")
            parsed.component_stiffness = (area * modulus, inertia * modulus)
            var offsets = _json_key(doc, elem, "joint_offsets")
            if _json_has_value(doc, offsets):
                if _json_expect_array_len(doc, offsets, "componentElement joint offsets") != 4:
                    abort("componentElement joint_offsets requires four values")
                for j in range(4):
                    parsed.component_offsets[j] = _json_number_value(
                        doc, doc.array_item(offsets, j), "componentElement joint offset"
                    )
            var stiffness = _json_key(doc, elem, "hinge_stiffness")
            var tags = _json_key(doc, elem, "hinge_materials")
            if _json_has_value(doc, stiffness) == _json_has_value(doc, tags):
                abort("componentElement requires hinge_materials or hinge_stiffness")
            if _json_has_value(doc, stiffness):
                if _json_expect_array_len(doc, stiffness, "componentElement hinge stiffness") != 2:
                    abort("componentElement hinge_stiffness requires two values")
                parsed.component_hinges = (
                    max(
                        0.0,
                        _json_number_value(doc, doc.array_item(stiffness, 0), "hinge stiffness"),
                    ),
                    max(
                        0.0,
                        _json_number_value(doc, doc.array_item(stiffness, 1), "hinge stiffness"),
                    ),
                )
            else:
                if _json_expect_array_len(doc, tags, "componentElement hinge materials") != 2:
                    abort("componentElement hinge_materials requires two tags")
                parsed.material_1 = _json_int_value(doc, doc.array_item(tags, 0), "hinge material")
                parsed.material_2 = _json_int_value(doc, doc.array_item(tags, 1), "hinge material")
                parsed.material_count = 2
        if parsed.type in ["pyMacro2D", "PY_Macro2D"]:
            if _json_expect_array_len(doc, nodes, "pyMacro2D nodes") != 2:
                abort("pyMacro2D requires two nodes")
            parsed.type = "pyMacro2D"
            var params = _json_require_key(doc, elem, "params")
            parsed.py_macro = PyMacroParameters(
                _required_material_param(doc, params, "K"),
                _required_material_param(doc, params, "py"),
                _required_material_param(doc, params, "a"),
                _required_material_param(doc, params, "b"),
                _required_material_param(doc, params, "g"),
                _required_material_param(doc, params, "m1"),
                _required_material_param(doc, params, "m2"),
                _required_material_param(doc, params, "w1"),
                _required_material_param(doc, params, "p1"),
                _required_material_param(doc, params, "S1"),
                _required_material_param(doc, params, "beta"),
                _required_material_param(doc, params, "s1"),
                _required_material_param(doc, params, "tolerance"),
                _json_int_value(doc, _json_require_key(doc, params, "maxNumIter"), "maxNumIter"),
            )
        if parsed.type == "TPB1D":
            if _json_expect_array_len(doc, nodes, "TPB1D nodes") != 2:
                abort("TPB1D requires two nodes")
            parsed.dir_count = 1
            parsed.dir_1 = 1 + abs(_json_get_int(doc, elem, "direction", 1) - 1)
            for key in [
                "friction_coefficients",
                "radii",
                "heights",
                "outside_diameters",
                "inside_diameters",
            ]:
                var group = _json_require_key(doc, elem, key)
                if _json_expect_array_len(doc, group, key) != 3:
                    abort("TPB1D requires three values for " + key)
                for j in range(3):
                    parsed.tpb_properties.append(
                        _json_number_value(doc, doc.array_item(group, j), key)
                    )
            parsed.tpb_properties.append(_required_material_param(doc, elem, "weight"))
        if parsed.type == "PileToe3D" or parsed.type == "PileToe3d":
            if _json_expect_array_len(doc, nodes, "PileToe3D nodes") != 3:
                abort("PileToe3D requires a toe node and two beam reference nodes")
            parsed.pile_toe_radius = _required_material_param(doc, elem, "radius")
            parsed.pile_toe_subgrade = _required_material_param(doc, elem, "k")
        if parsed.type == "zeroLengthContactASDimplex":
            if _json_expect_array_len(doc, nodes, "zeroLengthContactASDimplex nodes") != 2:
                abort("zeroLengthContactASDimplex requires two nodes")
            parsed.contact_normal_stiffness = _required_material_param(doc, elem, "Kn")
            parsed.contact_tangential_stiffness = _required_material_param(doc, elem, "Kt")
            parsed.contact_friction_ratio = _required_material_param(doc, elem, "mu")
            parsed.contact_implex = _json_get_int(doc, elem, "intType", 0) == 1
            parsed.contact_normal_x = 1.0
            var normal = _json_key(doc, elem, "orient")
            if _json_has_value(doc, normal):
                if _json_expect_array_len(doc, normal, "zeroLengthContactASDimplex orient") != 3:
                    abort("zeroLengthContactASDimplex requires a three-component orientation")
                parsed.contact_normal_x = _json_number_value(
                    doc, doc.array_item(normal, 0), "contact orientation"
                )
                parsed.contact_normal_y = _json_number_value(
                    doc, doc.array_item(normal, 1), "contact orientation"
                )
                parsed.contact_normal_z = _json_number_value(
                    doc, doc.array_item(normal, 2), "contact orientation"
                )
        if parsed.type in ["zeroLengthContact3D", "zeroLengthImpact3D"]:
            if parsed.type == "zeroLengthImpact3D":
                parsed.impact_normal = (
                    _required_material_param(doc, elem, "initGap"),
                    _required_material_param(doc, elem, "Kn2"),
                    _required_material_param(doc, elem, "Delta_y"),
                )
            if _json_expect_array_len(doc, nodes, "zeroLengthContact3D nodes") != 2:
                abort("zeroLengthContact3D requires two nodes")
            parsed.contact_normal_stiffness = _required_material_param(doc, elem, "Kn")
            parsed.contact_tangential_stiffness = _required_material_param(doc, elem, "Kt")
            parsed.contact_friction_ratio = _required_material_param(doc, elem, "friction")
            parsed.contact_cohesion = _required_material_param(doc, elem, "cohesion")
            parsed.contact_direction = _json_get_int(doc, elem, "direction", 0)
            var origin = _json_key(doc, elem, "origin")
            if _json_has_value(doc, origin) and not parsed.impact_normal:
                if _json_expect_array_len(doc, origin, "zeroLengthContact3D origin") != 2:
                    abort("zeroLengthContact3D requires a two-component radial origin")
                parsed.contact_origin_x = _json_number_value(
                    doc, doc.array_item(origin, 0), "contact origin"
                )
                parsed.contact_origin_y = _json_number_value(
                    doc, doc.array_item(origin, 1), "contact origin"
                )
        if parsed.type == "zeroLengthContact2D":
            if _json_expect_array_len(doc, nodes, "zeroLengthContact2D nodes") != 2:
                abort("zeroLengthContact2D requires two nodes")
            parsed.contact_normal_stiffness = _required_material_param(doc, elem, "Kn")
            parsed.contact_tangential_stiffness = _required_material_param(doc, elem, "Kt")
            parsed.contact_friction_ratio = _required_material_param(doc, elem, "friction")
            var normal = _json_require_key(doc, elem, "normal")
            if _json_expect_array_len(doc, normal, "zeroLengthContact2D normal") != 2:
                abort("zeroLengthContact2D requires a two-component normal")
            parsed.contact_normal_x = _json_number_value(
                doc, doc.array_item(normal, 0), "contact normal"
            )
            parsed.contact_normal_y = _json_number_value(
                doc, doc.array_item(normal, 1), "contact normal"
            )
        if parsed.type == "BeamContact2D":
            if _json_expect_array_len(doc, nodes, "BeamContact2D nodes") != 4:
                abort("BeamContact2D requires four nodes")
            parsed.contact_gap_tol = _required_material_param(doc, elem, "gap_tol")
            parsed.contact_force_tol = _required_material_param(doc, elem, "force_tol")
            parsed.contact_initial = _json_get_bool(doc, elem, "initial_contact", True)
        if parsed.type in ["BeamContact2Dp", "BeamContact2dp"]:
            if _json_expect_array_len(doc, nodes, "BeamContact2Dp nodes") != 3:
                abort("BeamContact2Dp requires three nodes")
            parsed.type = "BeamContact2Dp"
            parsed.contact_normal_stiffness = _required_material_param(doc, elem, "penalty")
            parsed.contact_gap_tol = 1.0e-10
            parsed.contact_initial = _json_get_bool(doc, elem, "initial_contact", True)
        if parsed.type == "MVLEM" or parsed.type == "MVLEM_3D":
            var spatial = parsed.type == "MVLEM_3D"
            var expected = 4 if spatial else 2
            if _json_expect_array_len(doc, nodes, "MVLEM nodes") != expected:
                abort(parsed.type + " has an invalid node count")
            if spatial:
                parsed.wall.c = _json_get_float(doc, elem, "c", 0.4)
                parsed.wall3d_thickness_modifier = _json_get_float(
                    doc, elem, "thickness_modifier", 0.63
                )
                parsed.wall3d_poisson = _json_get_float(doc, elem, "poisson", 0.25)
            else:
                parsed.wall.c = _required_material_param(doc, elem, "c")
            parsed.material = _json_get_int(doc, elem, "shear_material", -1)
            var fibers = _json_require_key(doc, elem, "fibers")
            for f in range(_json_expect_array_len(doc, fibers, "MVLEM fibers")):
                var fiber = doc.array_item(fibers, f)
                var width = _required_material_param(doc, fiber, "width")
                var thickness = _required_material_param(doc, fiber, "thickness")
                var rho = _required_material_param(doc, fiber, "rho")
                if width <= 0.0 or thickness <= 0.0 or rho < 0.0 or rho > 1.0:
                    abort("MVLEM fiber requires positive width and thickness and rho in [0, 1]")
                parsed.wall.fibers.append(
                    MVLEMFiber(
                        width,
                        thickness,
                        rho,
                        _json_get_int(doc, fiber, "concrete", -1),
                        _json_get_int(doc, fiber, "steel", -1),
                    )
                )
        if parsed.type == "CatenaryCable":
            parsed.cable = CatenaryCable(
                _required_material_param(doc, elem, "weight"),
                _required_material_param(doc, elem, "E"),
                _required_material_param(doc, elem, "A"),
                _required_material_param(doc, elem, "L0"),
                _required_material_param(doc, elem, "alpha"),
                _required_material_param(doc, elem, "temperature_change"),
                _required_material_param(doc, elem, "rho"),
                _required_material_param(doc, elem, "error_tol"),
                _json_get_int(doc, elem, "substeps", 0),
                _json_get_int(doc, elem, "mass_type", 0),
            )
        if parsed.type in ["SFI_MVLEM", "E_SFI", "SFI_MVLEM_3D", "E_SFI_MVLEM_3D"]:
            var spatial = parsed.type in ["SFI_MVLEM_3D", "E_SFI_MVLEM_3D"]
            var expected = 4 if spatial else 2
            if _json_expect_array_len(doc, nodes, "SFI_MVLEM nodes") != expected:
                abort(parsed.type + " has an invalid node count")
            if spatial:
                parsed.wall.c = _json_get_float(doc, elem, "c", 0.4)
                parsed.wall3d_thickness_modifier = _json_get_float(
                    doc, elem, "thickness_modifier", 0.63
                )
                parsed.wall3d_poisson = _json_get_float(doc, elem, "poisson", 0.25)
                parsed.wall3d_modulus = _json_get_float(doc, elem, "elastic_modulus", 0.0)
            else:
                parsed.wall.c = _required_material_param(doc, elem, "c")
            var panels = _json_require_key(doc, elem, "panels")
            for i in range(_json_expect_array_len(doc, panels, "SFI_MVLEM panels")):
                var panel = doc.array_item(panels, i)
                var width = _required_material_param(doc, panel, "width")
                var thickness = _required_material_param(doc, panel, "thickness")
                if width <= 0.0 or thickness <= 0.0:
                    abort("SFI_MVLEM requires positive panel width and thickness")
                parsed.wall.fibers.append(
                    MVLEMFiber(width, thickness, 0.0, _json_get_int(doc, panel, "material", -1), -1)
                )
        var node_count = _json_expect_array_len(doc, nodes, "element nodes")
        var solid_nodes = continuum_nodes(parsed.type)
        if parsed.type in ["adapter", "genericClient"]:
            var directions = List[Int]()
            var groups = _json_require_key(doc, elem, "directions")
            if _json_expect_array_len(doc, groups, "adapter direction groups") != node_count:
                abort("adapter requires one direction group for each node")
            for j in range(node_count):
                var group = doc.array_item(groups, j)
                for k in range(_json_expect_array_len(doc, group, "adapter directions")):
                    var d = _json_int_value(doc, doc.array_item(group, k), "adapter direction")
                    if d < 1 or d > case_input.model.ndf:
                        abort("invalid adapter direction")
                    directions.append(j * case_input.model.ndf + d - 1)
            var stiffness = _asd_hardening_values(doc, elem, "stiffness")
            var mass = _asd_hardening_values(doc, elem, "mass_matrix")
            var width = len(directions)
            if (
                width == 0
                or (parsed.type == "adapter" and len(stiffness) != width * width)
                or (len(mass) != 0 and len(mass) != width * width)
            ):
                abort("wrong adapter matrix dimensions")
            parsed.adapter = AdapterProperties(
                _json_get_int(doc, elem, "port", -1),
                _json_get_bool(doc, elem, "udp", False),
                directions^,
                stiffness^,
                mass^,
                _json_get_string(doc, elem, "address", "127.0.0.1"),
                _json_get_int(doc, elem, "data_size", 256),
            )
        if parsed.type == "genericCopy":
            parsed.generic_copy_source = _json_int_value(
                doc, _json_require_key(doc, elem, "source_element"), "genericCopy source element"
            )
        if parsed.type == "RockingBC":
            parsed.rocking_bc = RockingBCParameters(
                _json_get_int(doc, elem, "points", 9),
                _required_material_param(doc, elem, "E"),
                _required_material_param(doc, elem, "nu"),
                _required_material_param(doc, elem, "sy"),
                _required_material_param(doc, elem, "B"),
                _required_material_param(doc, elem, "width"),
                _required_material_param(doc, elem, "mu"),
                _json_get_float(doc, elem, "convlim", 1.0e-14),
                _json_get_int(doc, elem, "maxtries", 100),
                _json_get_int(doc, elem, "blevery", 1),
                _json_get_float(doc, elem, "af", 1.0),
                _json_get_float(doc, elem, "aflim", 0.4),
                _json_get_float(doc, elem, "convlimmult", 1.0),
                _json_get_float(doc, elem, "NlimN", 0.1),
                _json_get_float(doc, elem, "NlimT", 10.0),
                _json_get_float(doc, elem, "Dtlim", 1.0e-8),
                _json_get_int(doc, elem, "errorifNexceeds", 0) != 0,
            )
        if parsed.type == "BeamGT":
            parsed.beam_gt = BeamGTParameters(
                _required_material_param(doc, elem, "Lp1"),
                _required_material_param(doc, elem, "Lp2"),
                _required_material_param(doc, elem, "Lr"),
                _required_material_param(doc, elem, "fc"),
            )
        if parsed.type == "WheelRail":
            var ys = _json_require_key(doc, elem, "irregularities")
            var xs = _json_require_key(doc, elem, "profile_locations")
            var count = _json_expect_array_len(doc, ys, "WheelRail irregularities")
            if count != _json_expect_array_len(doc, xs, "WheelRail profile locations"):
                abort("WheelRail profile data lengths differ")
            var irregularity: List[Float64] = []
            var locations: List[Float64] = []
            for i in range(count):
                irregularity.append(_json_number_value(doc, doc.array_item(ys, i), "rail offset"))
                locations.append(_json_number_value(doc, doc.array_item(xs, i), "rail position"))
            parsed.wheel_rail = WheelRailParameters(
                _required_material_param(doc, elem, "travel_dt"),
                _required_material_param(doc, elem, "velocity"),
                _required_material_param(doc, elem, "initial_location"),
                _required_material_param(doc, elem, "wheel_radius"),
                _required_material_param(doc, elem, "I"),
                _required_material_param(doc, elem, "E"),
                _required_material_param(doc, elem, "A"),
                _json_get_int(doc, elem, "stationary_steps", 0),
                irregularity^,
                locations^,
            )
        if parsed.type == "QuadBeamEmbedContact":
            if node_count != 6:
                abort("QuadBeamEmbedContact requires six nodes")
            var beam: List[Int] = []
            for j in range(4, 6):
                beam.append(_json_int_value(doc, doc.array_item(nodes, j), "embedded beam node"))
            parsed.solid_extra_nodes = beam^
            var normal = _required_material_param(doc, elem, "Kn")
            parsed.quad_beam_embed = (
                _required_material_param(doc, elem, "radius"),
                _required_material_param(doc, elem, "mu"),
                normal,
                _json_get_float(doc, elem, "Kt", normal),
            )
        elif parsed.type in ["MasonPan12", "MasonPan3D"]:
            if node_count != 12:
                abort(parsed.type + " requires 12 nodes")
            var extra: List[Int] = []
            for n in range(4, 12):
                extra.append(_json_int_value(doc, doc.array_item(nodes, n), "element node"))
            parsed.solid_extra_nodes = extra^
            parsed.material_count = 2
            parsed.material_1 = _json_get_int(doc, elem, "central_material", -1)
            parsed.material_2 = _json_get_int(doc, elem, "side_material", -1)
            parsed.thickness = _required_material_param(doc, elem, "thickness")
            parsed.masonry_width_ratio = _required_material_param(doc, elem, "width_ratio")
            parsed.masonry_central_fraction = _required_material_param(
                doc, elem, "central_fraction"
            )
        elif parsed.type == "zeroLengthContactNTS2D" or parsed.type == "zeroLengthInterface2D":
            if parsed.type == "zeroLengthInterface2D":
                parsed.contact_secondary_dof = _json_get_int(doc, elem, "secondary_dof", 0)
                parsed.contact_primary_dof = _json_get_int(doc, elem, "primary_dof", 0)
                if (parsed.contact_secondary_dof != 2 and parsed.contact_secondary_dof != 3) or (
                    parsed.contact_primary_dof != 2 and parsed.contact_primary_dof != 3
                ):
                    abort("zeroLengthInterface2D requires two or three DOFs per node group")
            parsed.contact_secondary_count = _json_get_int(doc, elem, "secondary_count", 0)
            if (
                node_count < 2
                or parsed.contact_secondary_count < 0
                or parsed.contact_secondary_count > node_count
            ):
                abort(parsed.type + " has invalid secondary or primary node counts")
            parsed.contact_normal_stiffness = _required_material_param(doc, elem, "Kn")
            parsed.contact_tangential_stiffness = _required_material_param(doc, elem, "Kt")
            parsed.contact_friction_ratio = _required_material_param(doc, elem, "phi")
            if node_count > 4:
                var extra_nodes: List[Int] = []
                for n in range(4, node_count):
                    extra_nodes.append(
                        _json_int_value(doc, doc.array_item(nodes, n), "element nodes")
                    )
                parsed.solid_extra_nodes = extra_nodes^
        elif parsed.type == "ASDEmbeddedNodeElement":
            if node_count != 4 and node_count != 5:
                abort(
                    "ASDEmbeddedNodeElement requires a constrained node and three or four retained"
                    " nodes"
                )
            parsed.embedded_rotations = _json_get_bool(doc, elem, "rot", False)
            parsed.embedded_pressure = _json_get_bool(doc, elem, "p", False)
            if parsed.embedded_rotations and parsed.embedded_pressure:
                abort("ASDEmbeddedNodeElement cannot use both -rot and -p")
            parsed.embedded_penalty = _json_get_float(doc, elem, "K", 1.0e18)
            parsed.embedded_pressure_penalty = _json_get_float(
                doc, elem, "KP", parsed.embedded_penalty
            )
        elif (
            parsed.type == "9_4_QuadUP"
            or parsed.type == "quadUP"
            or parsed.type == "SSPbrickUP"
            or parsed.type == "brickUP"
            or parsed.type == "bbarBrickUP"
            or parsed.type == "20_8_BrickUP"
            or parsed.type == "SSPquadUP"
            or parsed.type == "bbarQuadUP"
            or parsed.type == "ASDAbsorbingBoundary3D"
            or parsed.type == "PML2D_12"
            or parsed.type == "PML2D_3"
            or parsed.type == "PML2D_5"
            or parsed.type == "PML3D"
            or parsed.type == "PML3DVISCOUS"
        ):
            var expected = 4
            if parsed.type == "9_4_QuadUP":
                expected = 9
            elif (
                parsed.type == "SSPbrickUP"
                or parsed.type == "brickUP"
                or parsed.type == "bbarBrickUP"
                or parsed.type == "ASDAbsorbingBoundary3D"
                or parsed.type == "PML3D"
                or parsed.type == "PML3DVISCOUS"
            ):
                expected = 8
            elif parsed.type == "20_8_BrickUP":
                expected = 20
            if parsed.type == "PML2D_12" or parsed.type == "PML2D_3" or parsed.type == "PML2D_5":
                expected = 5
            if node_count != expected:
                abort(parsed.type + " has an invalid node count")
            if expected == 20:
                var extra_nodes: List[Int] = []
                for n in range(4, node_count):
                    extra_nodes.append(
                        _json_int_value(doc, doc.array_item(nodes, n), "element nodes")
                    )
                parsed.solid_extra_nodes = extra_nodes^
        elif parsed.type == "Joint3D":
            if node_count != 6:
                abort("Joint3D requires six exterior nodes")
            var exterior: List[Int] = []
            for i in range(4, 6):
                exterior.append(
                    _json_int_value(doc, doc.array_item(nodes, i), "Joint3D exterior nodes")
                )
            parsed.solid_extra_nodes = exterior^
        elif parsed.type == "Inno3DPnPJoint":
            if node_count != 5:
                abort("Inno3DPnPJoint requires five nodes")
            var fifth: List[Int] = [
                _json_int_value(doc, doc.array_item(nodes, 4), "central joint node")
            ]
            parsed.solid_extra_nodes = fifth^
        elif parsed.type == "WheelRail":
            if node_count < 3:
                abort("WheelRail requires a wheel and at least two rail nodes")
            if node_count > 4:
                var trailing: List[Int] = []
                for i in range(4, node_count):
                    trailing.append(_json_int_value(doc, doc.array_item(nodes, i), "rail node"))
                parsed.solid_extra_nodes = trailing^
        elif parsed.type == "ShellMITC9":
            if node_count != 9:
                abort("ShellMITC9 requires nine nodes")
        elif solid_nodes > 0:
            if node_count != solid_nodes:
                abort(parsed.type + " has an invalid node count")
            if solid_nodes > 4:
                var extra_nodes: List[Int] = []
                for n in range(4, node_count):
                    extra_nodes.append(
                        _json_int_value(doc, doc.array_item(nodes, n), "element nodes")
                    )
                parsed.solid_extra_nodes = extra_nodes^
        elif parsed.type in ["genericCopy", "adapter", "genericClient"]:
            if node_count < 1 or node_count > 32:
                abort("genericCopy expects one to 32 nodes")
            if node_count > 4:
                var extra: List[Int] = []
                for i in range(4, node_count):
                    extra.append(_json_int_value(doc, doc.array_item(nodes, i), "genericCopy node"))
                parsed.solid_extra_nodes = extra^
        elif node_count > 4:
            node_count = 4
        parsed.node_count = node_count
        if node_count > 0:
            parsed.node_1 = _json_int_value(doc, doc.array_item(nodes, 0), "element nodes")
        if node_count > 1:
            parsed.node_2 = _json_int_value(doc, doc.array_item(nodes, 1), "element nodes")
        elif parsed.type in ["genericCopy", "adapter", "genericClient"] and node_count == 1:
            parsed.node_2 = parsed.node_1
        if node_count > 2:
            parsed.node_3 = _json_int_value(doc, doc.array_item(nodes, 2), "element nodes")
        if node_count > 3:
            parsed.node_4 = _json_int_value(doc, doc.array_item(nodes, 3), "element nodes")
        if not parsed.solid_extra_nodes:
            for i in range(4, node_count):
                parsed.extra_nodes[i - 4] = _json_int_value(
                    doc, doc.array_item(nodes, i), "element nodes"
                )
        if _json_has_key(doc, elem, "section"):
            parsed.section = _json_get_int(doc, elem, "section", -1)
        if _json_has_key(doc, elem, "material"):
            parsed.material = _json_get_int(doc, elem, "material", -1)
        if parsed.type == "zeroLengthND":
            parsed.material_1 = _json_get_int(doc, elem, "uniaxial_material", -1)
            parsed.material_count = 1 if parsed.material_1 >= 0 else 0
        if parsed.type in ["LehighJoint2D", "LehighJoint2d"]:
            parsed.type = "LehighJoint2D"
            var tags = _json_require_key(doc, elem, "joint_materials")
            if _json_expect_array_len(doc, tags, "LehighJoint2D materials") != 9:
                abort("LehighJoint2D requires nine materials")
            for j in range(9):
                parsed.joint_materials.append(
                    _json_int_value(doc, doc.array_item(tags, j), "LehighJoint2D material")
                )
        if parsed.type == "beamColumnJoint":
            var joint_mats = _json_key(doc, elem, "joint_materials")
            if _json_expect_array_len(doc, joint_mats, "beamColumnJoint materials") != 13:
                abort("beamColumnJoint requires 13 uniaxial materials")
            for i in range(13):
                parsed.joint_materials.append(
                    _json_int_value(doc, doc.array_item(joint_mats, i), "beamColumnJoint material")
                )
            parsed.joint_height_factor = _json_get_float(doc, elem, "height_factor", 1.0)
            parsed.joint_width_factor = _json_get_float(doc, elem, "width_factor", 1.0)
        if parsed.type == "Joint3D":
            parsed.joint_center = _json_get_int(doc, elem, "center_node", -1)
            parsed.joint_center_fix = _json_get_int(doc, elem, "center_fixities", 0)
            parsed.joint_large_displacement = _json_get_int(doc, elem, "large_displacement", 0)
            var materials = _json_require_key(doc, elem, "joint_materials")
            if _json_expect_array_len(doc, materials, "joint_materials") != 3:
                abort("Joint3D requires three rotational materials")
            for i in range(3):
                parsed.joint_materials.append(
                    _json_int_value(doc, doc.array_item(materials, i), "joint material")
                )
        if parsed.type == "Inno3DPnPJoint":
            var materials = _json_require_key(doc, elem, "joint_materials")
            if _json_expect_array_len(doc, materials, "joint_materials") != 32:
                abort("Inno3DPnPJoint requires thirty-two spring materials")
            for i in range(32):
                parsed.joint_materials.append(
                    _json_int_value(doc, doc.array_item(materials, i), "spring material")
                )
        if parsed.type == "Joint2D":
            parsed.joint_center = _json_get_int(doc, elem, "center_node", -1)
            parsed.joint_large_displacement = _json_get_int(doc, elem, "large_displacement", 0)
            var fix = _json_key(doc, elem, "center_fix")
            if _json_has_value(doc, fix):
                if _json_expect_array_len(doc, fix, "Joint2D center_fix") != 4:
                    abort("Joint2D center_fix requires four values")
                for i in range(4):
                    var flag = _json_int_value(doc, doc.array_item(fix, i), "Joint2D center_fix")
                    if flag != 0 and flag != 1:
                        abort("Joint2D center_fix values must be 0 or 1")
                    parsed.joint_center_fix |= flag << i
            var joint_mats = _json_key(doc, elem, "joint_materials")
            if _json_expect_array_len(doc, joint_mats, "Joint2D materials") != 5:
                abort("Joint2D requires four end material tags and a panel material tag")
            for i in range(5):
                var tag = _json_int_value(doc, doc.array_item(joint_mats, i), "Joint2D material")
                parsed.joint_materials.append(-1 if i < 4 and tag == 0 else tag)
            var damage = _json_key(doc, elem, "joint_damage")
            if _json_has_value(doc, damage):
                var count = _json_expect_array_len(doc, damage, "Joint2D damage")
                for i in range(count):
                    var entry = doc.array_item(damage, i)
                    if not _json_has_value(doc, entry):
                        parsed.joint_damage.append(None)
                        continue
                    var model = _json_get_string(doc, entry, "model", "")
                    var measure = _json_get_string(doc, entry, "measure", "")
                    var values = _json_key(doc, entry, "parameters")
                    var args: List[Float64] = []
                    for j in range(
                        _json_expect_array_len(doc, values, "Joint2D damage parameters")
                    ):
                        args.append(
                            _json_number_value(
                                doc, doc.array_item(values, j), "Joint2D damage parameter"
                            )
                        )
                    parsed.joint_damage.append(Joint2DDamageDef(model, measure, args^))
        var mat_ids = _json_key(doc, elem, "materials")
        if _json_has_value(doc, mat_ids):
            var material_count = _json_expect_array_len(doc, mat_ids, "element materials")
            if material_count > 6:
                material_count = 6
            parsed.material_count = material_count
            if material_count > 0:
                parsed.material_1 = _json_int_value(
                    doc, doc.array_item(mat_ids, 0), "element materials"
                )
            if material_count > 1:
                parsed.material_2 = _json_int_value(
                    doc, doc.array_item(mat_ids, 1), "element materials"
                )
            if material_count > 2:
                parsed.material_3 = _json_int_value(
                    doc, doc.array_item(mat_ids, 2), "element materials"
                )
            if material_count > 3:
                parsed.material_4 = _json_int_value(
                    doc, doc.array_item(mat_ids, 3), "element materials"
                )
            if material_count > 4:
                parsed.material_5 = _json_int_value(
                    doc, doc.array_item(mat_ids, 4), "element materials"
                )
            if material_count > 5:
                parsed.material_6 = _json_int_value(
                    doc, doc.array_item(mat_ids, 5), "element materials"
                )
        var damp_mat_ids = _json_key(doc, elem, "dampMats")
        if _json_has_value(doc, damp_mat_ids):
            var damp_material_count = _json_expect_array_len(doc, damp_mat_ids, "element dampMats")
            if damp_material_count > 6:
                damp_material_count = 6
            parsed.damp_material_count = damp_material_count
            if damp_material_count > 0:
                parsed.damp_material_1 = _json_int_value(
                    doc, doc.array_item(damp_mat_ids, 0), "element dampMats"
                )
            if damp_material_count > 1:
                parsed.damp_material_2 = _json_int_value(
                    doc, doc.array_item(damp_mat_ids, 1), "element dampMats"
                )
            if damp_material_count > 2:
                parsed.damp_material_3 = _json_int_value(
                    doc, doc.array_item(damp_mat_ids, 2), "element dampMats"
                )
            if damp_material_count > 3:
                parsed.damp_material_4 = _json_int_value(
                    doc, doc.array_item(damp_mat_ids, 3), "element dampMats"
                )
            if damp_material_count > 4:
                parsed.damp_material_5 = _json_int_value(
                    doc, doc.array_item(damp_mat_ids, 4), "element dampMats"
                )
            if damp_material_count > 5:
                parsed.damp_material_6 = _json_int_value(
                    doc, doc.array_item(damp_mat_ids, 5), "element dampMats"
                )
        if _json_has_key(doc, elem, "damp"):
            parsed.damping_tag = _json_get_int(doc, elem, "damp", -1)
        var dirs = _json_key(doc, elem, "dirs")
        if _json_has_value(doc, dirs):
            var dir_count = _json_expect_array_len(doc, dirs, "element dirs")
            if dir_count > 6:
                dir_count = 6
            parsed.dir_count = dir_count
            if dir_count > 0:
                parsed.dir_1 = _json_int_value(doc, doc.array_item(dirs, 0), "element dirs")
            if dir_count > 1:
                parsed.dir_2 = _json_int_value(doc, doc.array_item(dirs, 1), "element dirs")
            if dir_count > 2:
                parsed.dir_3 = _json_int_value(doc, doc.array_item(dirs, 2), "element dirs")
            if dir_count > 3:
                parsed.dir_4 = _json_int_value(doc, doc.array_item(dirs, 3), "element dirs")
            if dir_count > 4:
                parsed.dir_5 = _json_int_value(doc, doc.array_item(dirs, 4), "element dirs")
            if dir_count > 5:
                parsed.dir_6 = _json_int_value(doc, doc.array_item(dirs, 5), "element dirs")
        if parsed.type in ["BeamEndContact3D", "BeamEndContact3Dp"]:
            var penalty_form = parsed.type == "BeamEndContact3Dp"
            if parsed.node_count != (2 if penalty_form else 3):
                abort(
                    parsed.type
                    + " requires beam end, secondary, and (for Lagrange contact) multiplier nodes"
                )
            if not _json_has_key(doc, elem, "reference_node"):
                abort(parsed.type + " requires a beam reference_node")
            var radius = _required_material_param(doc, elem, "radius")
            var penalty: Optional[Float64] = None
            var gap_tol = radius * 1e-6
            var force_tol = 0.0
            if penalty_form:
                penalty = _required_material_param(doc, elem, "penalty")
            else:
                gap_tol = _required_material_param(doc, elem, "gap_tolerance")
                force_tol = _required_material_param(doc, elem, "force_tolerance")
            parsed.end_contact = EndContactProperties(
                _json_get_int(doc, elem, "reference_node", -1),
                radius,
                penalty,
                gap_tol,
                force_tol,
                _json_get_int(doc, elem, "cFlag", 0) == 0,
            )
        if parsed.type == "zeroLengthRocking":
            parsed.rocking = RockingProperties(
                max(0.0, _required_material_param(doc, elem, "kr")),
                _required_material_param(doc, elem, "radius"),
                _required_material_param(doc, elem, "theta0"),
                _required_material_param(doc, elem, "kappa"),
                _json_get_float(doc, elem, "xi", 1e-8),
                _json_get_float(doc, elem, "dTol", 1e-7),
                _json_get_float(doc, elem, "vTol", 1e-7),
            )
        if parsed.type in ["elasticTubularJoint", "ElasticTubularJoint"]:
            parsed.type = "elasticTubularJoint"
            parsed.tubular_joint = TubularJointProperties(
                _required_material_param(doc, elem, "braceDiameter"),
                _required_material_param(doc, elem, "braceAngle"),
                _required_material_param(doc, elem, "E"),
                _required_material_param(doc, elem, "chordDiameter"),
                _required_material_param(doc, elem, "chordThickness"),
                _required_material_param(doc, elem, "chordAngle"),
            )
        if parsed.type == "fTruss":
            parsed.feap_modulus = _required_material_param(doc, elem, "E")
        if _json_has_key(doc, elem, "area"):
            parsed.area = _json_get_float(doc, elem, "area", 0.0)
        if _json_has_key(doc, elem, "thickness"):
            parsed.thickness = _json_get_float(doc, elem, "thickness", 0.0)
        if parsed.type in ["BeamContact2D", "BeamContact2Dp"]:
            parsed.thickness = _required_material_param(doc, elem, "width")
        parsed.formulation = _json_get_string(doc, elem, "formulation", "PlaneStress")
        parsed.geom_transf = _json_get_string(doc, elem, "geomTransf", "Linear")
        if parsed.type == "ASDShellQ4":
            parsed.shell_eas = _json_get_bool(doc, elem, "eas", True)
            parsed.shell_drilling_stab = _json_get_float(doc, elem, "drilling_stab", 0.01)
        if parsed.type == "ASDShellT3":
            parsed.shell_reduced = _json_get_bool(doc, elem, "reduced_integration", False)
            parsed.shell_nonlinear_drilling = _json_get_bool(doc, elem, "nonlinear_drilling", False)
            var axis = _json_key(doc, elem, "local_x")
            if _json_has_value(doc, axis):
                if _json_expect_array_len(doc, axis, "ASDShellT3 local_x") != 3:
                    abort("ASDShellT3 local_x requires three components")
                for component in range(3):
                    parsed.shell_local_x[component] = _json_number_value(
                        doc, doc.array_item(axis, component), "ASDShellT3 local_x"
                    )
        var vecxz = _json_key(doc, elem, "vecxz")
        if _json_has_value(doc, vecxz):
            var vec_count = _json_expect_array_len(doc, vecxz, "element vecxz")
            if vec_count > 0:
                parsed.geom_vecxz_1 = _json_number_value(
                    doc, doc.array_item(vecxz, 0), "element vecxz"
                )
            if vec_count > 1:
                parsed.geom_vecxz_2 = _json_number_value(
                    doc, doc.array_item(vecxz, 1), "element vecxz"
                )
            if vec_count > 2:
                parsed.geom_vecxz_3 = _json_number_value(
                    doc, doc.array_item(vecxz, 2), "element vecxz"
                )
            parsed.has_geom_vecxz = True
        if parsed.type == "AxEqDispBeamColumn2d":
            parsed.type = "dispBeamColumn2d"
            parsed.axial_equilibrium = (
                _required_material_param(doc, elem, "axial_tolerance"),
                _json_get_int(doc, elem, "axial_max_iters", 20),
            )
        var default_integration = "Legendre" if parsed.axial_equilibrium else "Lobatto"
        parsed.integration = _json_get_string(doc, elem, "integration", default_integration)
        parsed.num_int_pts = _json_get_int(doc, elem, "num_int_pts", 3)
        if parsed.type in ["dispBeamColumn2d", "dispBeamColumn3d"] and _json_get_bool(
            doc, elem, "with_sensitivity", False
        ):
            parsed.sensitivity_beam_section = parsed.section
            parsed.use_cmass = False
        parsed.thermal_beam = _json_get_bool(doc, elem, "thermal", False)
        if parsed.type in ["dispBeamColumnAsym3d", "mixedBeamColumnAsym3d"]:
            parsed.disp_asym_center = SIMD[DType.float64, 2](
                _json_get_float(doc, elem, "shear_center_y", 0.0),
                _json_get_float(doc, elem, "shear_center_z", 0.0),
            )
        var csbdi = _json_get_bool(doc, elem, "csbdi", False)
        if _json_get_bool(doc, elem, "cbdi", False) or csbdi:
            var cbdi_iters = _json_get_int(doc, elem, "max_iters", 10)
            var cbdi_tol = _json_get_float(doc, elem, "tol", 1.0e-12)
            if cbdi_iters <= 0 or cbdi_tol <= 0.0:
                abort("forceBeamColumnCBDI requires positive iteration limit and tolerance")
            parsed.cbdi = CbdiSettings(cbdi_iters, cbdi_tol, csbdi)
        parsed.rho = _json_get_float(doc, elem, "rho", 0.0)
        parsed.warping_constant = _json_get_float(doc, elem, "warping_constant", 0.0)
        parsed.use_cmass = _json_get_bool(doc, elem, "cMass", False)
        if parsed.type == "ASDAbsorbingBoundary2D" or parsed.type == "ASDAbsorbingBoundary3D":
            var boundary = _json_get_string(doc, elem, "boundary", "")
            var bottom = "B" in boundary
            var left = "L" in boundary
            var right = "R" in boundary
            var is_3d = parsed.type == "ASDAbsorbingBoundary3D"
            if not (bottom or left or right or (is_3d and ("F" in boundary or "K" in boundary))):
                abort("ASD absorbing boundary flags are missing")
            var thickness = 1.0
            if not is_3d:
                thickness = _required_material_param(doc, elem, "thickness")
            parsed.asd_boundary_flags = boundary
            parsed.rho = 0.0
            parsed.asd_boundary = ASDAbsorbingParameters(
                _required_material_param(doc, elem, "G"),
                _required_material_param(doc, elem, "v"),
                _required_material_param(doc, elem, "rho"),
                thickness,
                bottom,
                left,
                right,
                _json_get_int(doc, elem, "fx", -1),
                _json_get_int(doc, elem, "fy", -1),
                _json_get_int(doc, elem, "fz", -1),
            )
        if parsed.type == "PML3D" or parsed.type == "PML3DVISCOUS":
            var geometry = _json_key(doc, elem, "geometry")
            if _json_expect_array_len(doc, geometry, "PML geometry") != 6:
                abort("3D PML requires six geometry values")
            var center = ContinuumVector(0.0)
            var normal = ContinuumVector(0.0)
            for axis in range(3):
                center[axis] = _json_number_value(doc, doc.array_item(geometry, axis), "PML point")
                normal[axis] = _json_number_value(
                    doc, doc.array_item(geometry, axis + 3), "PML normal"
                )
            if _json_get_string(doc, elem, "mesh", "General") == "Box":
                # Tcl passes a zero element center to the box classifier.
                for axis in range(3):
                    var size = normal[axis] * (1.0 if axis == 2 else 0.5)
                    normal[axis] = 0.0
                    if center[axis] - size > 0.0:
                        center[axis] -= size
                        normal[axis] = -1.0
                    elif axis < 2 and center[axis] + size <= 0.0:
                        center[axis] += size
                        normal[axis] = 1.0
            var history = PMLHistoryProperties(fill=0.0)
            history[0] = 1.0 / 12.0
            history[1] = 0.25
            history[2] = 0.5
            history[3] = 1.0 / 48.0
            var newmark = _json_key(doc, elem, "newmark")
            if _json_has_value(doc, newmark):
                if _json_expect_array_len(doc, newmark, "PML Newmark") != 4:
                    abort("3D PML Newmark requires gamma, beta, eta, and keisi")
                history[2] = _json_number_value(doc, doc.array_item(newmark, 0), "PML gamma")
                history[1] = _json_number_value(doc, doc.array_item(newmark, 1), "PML beta")
                history[0] = _json_number_value(doc, doc.array_item(newmark, 2), "PML eta")
                history[3] = _json_number_value(doc, doc.array_item(newmark, 3), "PML keisi")
            var stretch = _json_key(doc, elem, "stretch")
            var explicit_stretch = _json_has_value(doc, stretch)
            var alpha = 0.0
            var beta = 0.0
            if explicit_stretch:
                if _json_expect_array_len(doc, stretch, "PML stretch") != 2:
                    abort("PML stretch requires alpha and beta")
                alpha = _json_number_value(doc, doc.array_item(stretch, 0), "PML alpha")
                beta = _json_number_value(doc, doc.array_item(stretch, 1), "PML beta")
            var wave_speed: Optional[Float64] = None
            if _json_has_key(doc, elem, "wave_speed"):
                wave_speed = _required_material_param(doc, elem, "wave_speed")
            parsed.pml_3d_properties = PML3DProperties(
                _required_material_param(doc, elem, "thickness"),
                center,
                normal,
                _json_get_float(doc, elem, "exponent", 2.0),
                _json_get_float(doc, elem, "reflection", 1.0e-8),
                wave_speed,
                explicit_stretch,
                alpha,
                beta,
                history,
            )
        elif element_type_tag(parsed.type) == ElementTypeTag.PML:
            var properties = _json_key(doc, elem, "properties")
            var count = _json_expect_array_len(doc, properties, "PML properties")
            var expected = 10 if parsed.type == "PML2D_3" or parsed.type == "PML2D_5" else 11
            if count != expected:
                abort(parsed.type + " has an invalid number of properties")
            var values = PMLProperties(fill=0.0)
            for j in range(count):
                values[j] = _json_number_value(doc, doc.array_item(properties, j), "PML property")
            if parsed.type == "PML2DVISCOUS":
                var newmark = _json_key(doc, elem, "newmark")
                if _json_expect_array_len(doc, newmark, "PML Newmark") != 3:
                    abort("PML2DVISCOUS Newmark requires eta, beta and gamma")
                for j in range(3):
                    parsed.pml_history[j] = _json_number_value(
                        doc, doc.array_item(newmark, j), "PML Newmark"
                    )
            parsed.pml_properties = values
        if parsed.type == "LysmerTriangle":
            parsed.rho = 0.0
            parsed.lysmer_triangle = LysmerTriangleParameters(
                _required_material_param(doc, elem, "rho"),
                _required_material_param(doc, elem, "vp"),
                _required_material_param(doc, elem, "vs"),
                _json_get_float(doc, elem, "length", 0.0),
                _json_get_int(doc, elem, "stage", 0),
            )
        if parsed.type == "SSPquadUP":
            parsed.up_void_ratio = _json_get_float(doc, elem, "void_ratio", 0.0)
            parsed.up_stabilization = _json_get_float(doc, elem, "stabilization", 0.0)
            parsed.up_side_pressure[0] = _json_get_float(doc, elem, "pressure_lower", 0.0)
            parsed.up_side_pressure[1] = _json_get_float(doc, elem, "pressure_right", 0.0)
            parsed.up_side_pressure[2] = _json_get_float(doc, elem, "pressure_upper", 0.0)
            parsed.up_side_pressure[3] = _json_get_float(doc, elem, "pressure_left", 0.0)
        if parsed.type == "brickUP" or parsed.type == "bbarBrickUP":
            parsed.up_lumped_mass = _json_get_bool(doc, elem, "lumped_mass", False)
        if (
            parsed.type == "SSPbrickUP"
            or parsed.type == "brickUP"
            or parsed.type == "bbarBrickUP"
            or parsed.type == "20_8_BrickUP"
        ):
            parsed.up_perm_z = _json_get_float(doc, elem, "perm_z", 0.0)
            parsed.up_void_ratio = _json_get_float(doc, elem, "void_ratio", 0.0)
            parsed.up_stabilization = _json_get_float(doc, elem, "stabilization", 0.0)
            parsed.up_body_z = _json_get_float(doc, elem, "body_z", 0.0)
        if (
            parsed.type == "quadUP"
            or parsed.type == "9_4_QuadUP"
            or parsed.type == "SSPbrickUP"
            or parsed.type == "brickUP"
            or parsed.type == "bbarBrickUP"
            or parsed.type == "20_8_BrickUP"
            or parsed.type == "SSPquadUP"
            or parsed.type == "bbarQuadUP"
        ):
            parsed.up_bulk = _json_get_float(doc, elem, "fluid_bulk", 0.0)
            parsed.up_perm_x = _json_get_float(doc, elem, "perm_x", 0.0)
            parsed.up_perm_y = _json_get_float(doc, elem, "perm_y", 0.0)
            parsed.quad_density = _json_get_float(doc, elem, "fluid_density", 0.0)
        if parsed.type_tag == ElementTypeTag.FourNodeQuad or solid_nodes > 0:
            parsed.quad_density = _json_get_float(doc, elem, "rho", 0.0)
        if (
            parsed.type_tag == ElementTypeTag.FourNodeQuad
            or parsed.type == "quadUP"
            or parsed.type == "9_4_QuadUP"
            or parsed.type == "SSPbrickUP"
            or parsed.type == "brickUP"
            or parsed.type == "bbarBrickUP"
            or parsed.type == "20_8_BrickUP"
            or parsed.type == "SSPquadUP"
            or parsed.type == "bbarQuadUP"
            or solid_nodes > 0
        ):
            parsed.quad_pressure = _json_get_float(doc, elem, "pressure", 0.0)
            parsed.quad_body_x = _json_get_float(doc, elem, "body_x", 0.0)
            parsed.quad_body_y = _json_get_float(doc, elem, "body_y", 0.0)
            if solid_nodes > 0:
                parsed.continuum_body_z = _json_get_float(doc, elem, "body_z", 0.0)
        parsed.element_mass = _json_get_float(doc, elem, "mass", 0.0)
        var frame_defaults_to_rayleigh = (
            parsed.type == "forceBeamColumn2d" or parsed.type == "forceBeamColumn3d"
        )
        parsed.do_rayleigh = _json_get_bool(doc, elem, "doRayleigh", frame_defaults_to_rayleigh)
        if parsed.tubular_joint:
            parsed.do_rayleigh = True
        if parsed.type == "MVLEM":
            _ = _required_material_param(doc, elem, "density")
            parsed.do_rayleigh = True
        if parsed.type == "componentElement2d":
            parsed.do_rayleigh = True
            parsed.rho = _json_get_float(doc, elem, "rho", 0.0)
        if parsed.gnl_beam:
            parsed.do_rayleigh = True
        if parsed.type in ["MVLEM_3D", "SFI_MVLEM_3D", "E_SFI_MVLEM_3D"]:
            parsed.do_rayleigh = True
            parsed.rho = _json_get_float(doc, elem, "density", 0.0)
        if parsed.type in ["SFI_MVLEM", "E_SFI"]:
            parsed.do_rayleigh = True
        var orient = _json_key(doc, elem, "orient")
        if parsed.type != "zeroLengthContactASDimplex" and _json_has_value(doc, orient):
            var x_vals = _json_key(doc, orient, "x")
            if _json_has_value(doc, x_vals):
                var x_count = _json_expect_array_len(doc, x_vals, "element orient x")
                if x_count > 0:
                    parsed.orient_x_1 = _json_number_value(
                        doc, doc.array_item(x_vals, 0), "element orient x"
                    )
                if x_count > 1:
                    parsed.orient_x_2 = _json_number_value(
                        doc, doc.array_item(x_vals, 1), "element orient x"
                    )
                if x_count > 2:
                    parsed.orient_x_3 = _json_number_value(
                        doc, doc.array_item(x_vals, 2), "element orient x"
                    )
                parsed.has_orient_x = True
            var y_vals = _json_key(doc, orient, "y")
            if _json_has_value(doc, y_vals):
                var y_count = _json_expect_array_len(doc, y_vals, "element orient y")
                if y_count > 0:
                    parsed.orient_y_1 = _json_number_value(
                        doc, doc.array_item(y_vals, 0), "element orient y"
                    )
                if y_count > 1:
                    parsed.orient_y_2 = _json_number_value(
                        doc, doc.array_item(y_vals, 1), "element orient y"
                    )
                if y_count > 2:
                    parsed.orient_y_3 = _json_number_value(
                        doc, doc.array_item(y_vals, 2), "element orient y"
                    )
                parsed.has_orient_y = True
        var p_delta = _json_key(doc, elem, "pDelta")
        if _json_has_value(doc, p_delta):
            var p_delta_count = _json_expect_array_len(doc, p_delta, "element pDelta")
            if p_delta_count > 0:
                parsed.pdelta_1 = _json_number_value(
                    doc, doc.array_item(p_delta, 0), "element pDelta"
                )
            if p_delta_count > 1:
                parsed.pdelta_2 = _json_number_value(
                    doc, doc.array_item(p_delta, 1), "element pDelta"
                )
            if p_delta_count > 2:
                parsed.pdelta_3 = _json_number_value(
                    doc, doc.array_item(p_delta, 2), "element pDelta"
                )
            if p_delta_count > 3:
                parsed.pdelta_4 = _json_number_value(
                    doc, doc.array_item(p_delta, 3), "element pDelta"
                )
            parsed.has_pdelta = p_delta_count > 0
        var shear_dist = _json_key(doc, elem, "shearDist")
        if _json_has_value(doc, shear_dist):
            var shear_dist_count = _json_expect_array_len(doc, shear_dist, "element shearDist")
            if shear_dist_count > 0:
                parsed.shear_dist_1 = _json_number_value(
                    doc, doc.array_item(shear_dist, 0), "element shearDist"
                )
            if shear_dist_count > 1:
                parsed.shear_dist_2 = _json_number_value(
                    doc, doc.array_item(shear_dist, 1), "element shearDist"
                )
            parsed.has_shear_dist = shear_dist_count > 0
        if parsed.type == "ZeroLengthVG_HG":
            parsed.vertical_gate = (
                _json_get_int(doc, elem, "gate_node", -1),
                _json_get_float(doc, elem, "tolerance", 1.0e-12),
            )
        parsed.type_tag = element_type_tag(parsed.type)
        if parsed.type == "TripleFrictionPendulumX":
            var plate = _json_get_int(doc, elem, "plate_model", 1)
            var partition = _json_get_int(doc, elem, "partition", 1)
            var velocity = _json_get_bool(doc, elem, "velocity_dependent", False)
            var temperature = _json_get_bool(doc, elem, "temperature_dependent", False)
            var unit = _json_get_int(doc, elem, "unit", 1)
            if partition != 1 and (temperature or velocity):
                abort("force-based slip partition is unavailable for velocity or thermal friction")
            if unit < 1 or unit > 8:
                abort("TripleFrictionPendulumX unit must be 1 to 8")
            if parsed.material_count != 4:
                abort("TripleFrictionPendulumX requires four material tags")
            parsed.material_4 = parsed.material_3
            parsed.material_3 = parsed.material_2
            parsed.material_2 = parsed.material_1
            parsed.material_1 = plate
            var coefficients = _parse_three_surfaces(doc, elem, "friction_coefficients")
            for i in range(3):
                var friction = FrictionModel(FrictionModelTag.Coulomb)
                friction.parameters[0] = coefficients[i]
                parsed.pendulum_friction.append(friction^)
            parsed.triple_pendulum.lengths = _parse_three_surfaces(doc, elem, "effective_lengths")
            parsed.triple_pendulum.limits = _parse_three_surfaces(doc, elem, "displacement_limits")
            parsed.triple_pendulum.weight = _required_material_param(doc, elem, "weight")
            parsed.triple_pendulum.yield_displacement = _required_material_param(doc, elem, "uy")
            parsed.triple_pendulum.tension_stiffness = _required_material_param(doc, elem, "kvt")
            parsed.triple_pendulum.minimum_vertical_force = _required_material_param(
                doc, elem, "minFv"
            )
            parsed.triple_pendulum.tolerance = _required_material_param(doc, elem, "tol")
            var thickness = _asd_hardening_values(doc, elem, "plate_thicknesses")
            if len(thickness) != 2:
                abort("TripleFrictionPendulumX requires two plate thicknesses")
            parsed.triple_pendulum.sliding = SlidingSurfaceParameters(
                _json_get_bool(doc, elem, "pressure_dependent", False),
                temperature,
                velocity,
                plate == 1,
                _parse_three_surfaces(doc, elem, "diameters"),
                [0.0, thickness[0], thickness[1]],
                _parse_three_surfaces(doc, elem, "reference_pressures"),
                _required_material_param(doc, elem, "diffusivity"),
                _required_material_param(doc, elem, "conductivity"),
                _required_material_param(doc, elem, "initial_temperature"),
                _required_material_param(doc, elem, "rate"),
                _required_material_param(doc, elem, "temperature_model"),
                unit,
            )
        elif parsed.type == "TripleFrictionPendulum":
            var lengths = _json_require_key(doc, elem, "effective_lengths")
            var limits = _json_require_key(doc, elem, "displacement_limits")
            var ids = _json_require_key(doc, elem, "friction_models")
            if (
                _json_expect_array_len(doc, lengths, "effective_lengths") != 3
                or _json_expect_array_len(doc, limits, "displacement_limits") != 3
                or _json_expect_array_len(doc, ids, "friction_models") != 3
            ):
                abort("TripleFrictionPendulum requires three lengths, limits, and friction models")
            for i in range(3):
                parsed.triple_pendulum.lengths[i] = _json_number_value(
                    doc, doc.array_item(lengths, i), "effective length"
                )
                parsed.triple_pendulum.limits[i] = _json_number_value(
                    doc, doc.array_item(limits, i), "displacement limit"
                )
                var id = _json_int_value(doc, doc.array_item(ids, i), "friction model")
                var found = False
                for j in range(len(friction_ids)):
                    if friction_ids[j] == id:
                        parsed.pendulum_friction.append(friction_models[j].copy())
                        found = True
                        break
                if not found:
                    abort("TripleFrictionPendulum friction model not found: " + String(id))
            parsed.triple_pendulum.weight = _required_material_param(doc, elem, "weight")
            parsed.triple_pendulum.yield_displacement = _required_material_param(doc, elem, "uy")
            parsed.triple_pendulum.tension_stiffness = _required_material_param(doc, elem, "kvt")
            parsed.triple_pendulum.minimum_vertical_force = _required_material_param(
                doc, elem, "minFv"
            )
            parsed.triple_pendulum.tolerance = _required_material_param(doc, elem, "tol")
        elif parsed.type == "TFPbearing":
            parsed.tfp = TFPParameters(
                _parse_tfp_values(doc, elem, "radii"),
                _parse_tfp_values(doc, elem, "outside_diameters"),
                _parse_tfp_values(doc, elem, "inside_diameters"),
                _parse_tfp_values(doc, elem, "friction_coefficients"),
                _parse_tfp_values(doc, elem, "heights"),
                _required_material_param(doc, elem, "initial_height"),
                _json_get_float(doc, elem, "preload", 10.0),
                _json_get_float(doc, elem, "yield_displacement", 1.0e12),
                _json_get_float(doc, elem, "vertical_stiffness", 1.0e12),
            )
        elif parsed.type == "MultiFP2d":
            var weight = _required_material_param(doc, elem, "weight")
            parsed.do_rayleigh = True
            if parsed.material_count == 0:
                parsed.multi_fp.append(
                    MultiFP2dParameters(
                        _parse_three_surfaces(doc, elem, "radii"),
                        _parse_three_surfaces(doc, elem, "heights"),
                        _parse_three_surfaces(doc, elem, "outside_diameters"),
                        _parse_three_surfaces(doc, elem, "inside_diameters"),
                        _parse_three_surfaces(doc, elem, "friction_coefficients"),
                        _required_material_param(doc, elem, "vertical_stiffness"),
                        weight,
                    )
                )
            else:
                parsed.multi_fp.append(MultiFP2dParameters(weight))
        elif is_rubber_bearing(parsed.type):
            parsed.rubber_bearing.append(_parse_rubber_bearing(doc, elem, parsed.type))
        elif parsed.type == "FPBearingPTV":
            parsed.fp_ptv = FPPTVParameters(
                _required_material_param(doc, elem, "mu"),
                _json_get_bool(doc, elem, "pressure_dependent", True),
                _required_material_param(doc, elem, "reference_pressure"),
                _json_get_bool(doc, elem, "temperature_dependent", True),
                _required_material_param(doc, elem, "diffusivity"),
                _required_material_param(doc, elem, "conductivity"),
                _json_get_bool(doc, elem, "velocity_dependent", True),
                _required_material_param(doc, elem, "rate"),
                _required_material_param(doc, elem, "contact_radius"),
                _json_get_int(doc, elem, "unit", 1),
            )
            parsed.bearing.iterations = _json_get_int(doc, elem, "maxIter", 30)
            parsed.bearing.tolerance = _json_get_float(doc, elem, "tol", 1e-12)
            parsed.bearing.radius = _required_material_param(doc, elem, "radius")
            parsed.bearing.stiffness = _required_material_param(doc, elem, "kInit")
        elif parsed.type == "elastomericBearingBoucWenMod":
            parsed.bearing.stiffness = _required_material_param(doc, elem, "kInit")
            parsed.bearing.yield_force = _required_material_param(doc, elem, "fy")
            parsed.bearing.alpha1 = _required_material_param(doc, elem, "alpha1")
            parsed.bearing.alpha2 = _required_material_param(doc, elem, "alpha2")
            parsed.bearing.exponent = _required_material_param(doc, elem, "mu")
            parsed.bearing.eta = _required_material_param(doc, elem, "eta")
            parsed.bearing.beta = _required_material_param(doc, elem, "beta")
            parsed.bearing.gamma = _required_material_param(doc, elem, "gamma")
            parsed.bearing.iterations = _json_get_int(doc, elem, "maxIter", 25)
            parsed.bearing.tolerance = _json_get_float(doc, elem, "tol", 1e-12)
            var stiffness = modified_bouc_wen_stiffness(
                _required_material_param(doc, elem, "Gr"),
                _required_material_param(doc, elem, "Kbulk"),
                _required_material_param(doc, elem, "D1"),
                _required_material_param(doc, elem, "D2"),
                _required_material_param(doc, elem, "ts"),
                _required_material_param(doc, elem, "tr"),
                _json_int_value(doc, _json_require_key(doc, elem, "n"), "bearing layer count"),
            )
            var pressure = _json_key(doc, elem, "PMod")
            var temperature = _json_key(doc, elem, "TMod")
            var a1 = 0.0
            var a2 = 1.0
            var t = 1.0
            if _json_has_value(doc, pressure):
                if _json_expect_array_len(doc, pressure, "PMod") != 2:
                    abort("PMod requires two coefficients")
                a1 = _json_number_value(doc, doc.array_item(pressure, 0), "PMod")
                a2 = _json_number_value(doc, doc.array_item(pressure, 1), "PMod")
            if _json_has_value(doc, temperature):
                if _json_expect_array_len(doc, temperature, "TMod") != 4:
                    abort("TMod requires four coefficients")
                for i in range(4):
                    t = _json_number_value(doc, doc.array_item(temperature, i), "TMod")
            parsed.bouc_wen_mod = ModifiedBoucWenParameters(stiffness, a1, a2, t)
        elif parsed.type_tag == ElementTypeTag.Bearing:
            parsed.bearing.stiffness = _required_material_param(doc, elem, "kInit")
            parsed.bearing.iterations = _json_get_int(doc, elem, "maxIter", 25)
            parsed.bearing.tolerance = _json_get_float(doc, elem, "tol", 1e-12)
            if (
                parsed.type == "flatSliderBearing"
                or parsed.type == "singleFPBearing"
                or parsed.type == "RJWatsonEqsBearing"
            ):
                var id = _json_int_value(
                    doc, _json_require_key(doc, elem, "friction_model"), "bearing friction model"
                )
                for j in range(len(friction_ids)):
                    if friction_ids[j] == id:
                        parsed.friction = friction_models[j].copy()
                        break
                if parsed.friction.kind == 0:
                    abort("bearing friction model not found")
                if not parsed.has_shear_dist:
                    parsed.shear_dist_1 = 0.0
                var uplift_default = 1e-6 if parsed.type == "singleFPBearing" else 1e-12
                parsed.bearing.uplift_factor = _json_get_float(
                    doc, elem, "kFactUplift", uplift_default
                )
                if parsed.type == "singleFPBearing":
                    parsed.bearing.radius = _required_material_param(doc, elem, "Reff")
                    parsed.bearing.include_vertical = _json_get_bool(
                        doc, elem, "inclVertDisp", False
                    )
            else:
                parsed.bearing.yield_force = _required_material_param(doc, elem, "qd")
                parsed.bearing.alpha1 = _required_material_param(doc, elem, "alpha1")
                parsed.bearing.alpha2 = _required_material_param(doc, elem, "alpha2")
                parsed.bearing.exponent = _required_material_param(doc, elem, "mu")
                if parsed.type == "elastomericBearingBoucWen":
                    parsed.bearing.eta = _required_material_param(doc, elem, "eta")
                    parsed.bearing.beta = _required_material_param(doc, elem, "beta")
                    parsed.bearing.gamma = _required_material_param(doc, elem, "gamma")
        parsed.geom_tag = geom_transf_tag(parsed.geom_transf)
        case_input.elements.append(parsed^)


@inline(.never)
def _parse_case_loads_and_analysis(
    mut case_input: CaseInput, doc: JsonDocument, root: Int, source_info: CaseSourceInfo
) raises:
    var element_loads_raw = _json_key(doc, root, "element_loads")
    if _json_has_value(doc, element_loads_raw):
        for i in range(_json_expect_array_len(doc, element_loads_raw, "element_loads")):
            case_input.element_loads.append(
                parse_element_load_input_from_native(doc, doc.array_item(element_loads_raw, i))
            )

    var loads_raw = _json_key(doc, root, "loads")
    if _json_has_value(doc, loads_raw):
        for i in range(_json_expect_array_len(doc, loads_raw, "loads")):
            case_input.loads.append(
                parse_nodal_load_input_from_native(doc, doc.array_item(loads_raw, i))
            )

    var masses_raw = _json_key(doc, root, "masses")
    if _json_has_value(doc, masses_raw):
        for i in range(_json_expect_array_len(doc, masses_raw, "masses")):
            var mass = doc.array_item(masses_raw, i)
            case_input.masses.append(
                MassInput(
                    _json_get_int(doc, mass, "node", 0),
                    _json_get_int(doc, mass, "dof", 0),
                    _json_get_float(doc, mass, "value", 0.0),
                )
            )

    var analysis_raw = _json_key(doc, root, "analysis")
    case_input.analysis = parse_analysis_input_from_native(
        doc,
        analysis_raw,
        case_input.analysis_integrator_targets_pool,
        case_input.analysis_solver_chain_pool,
    )
    if case_input.analysis.type_tag == AnalysisTypeTag.Staged:
        if not _json_has_key(doc, analysis_raw, "stages"):
            abort("staged analysis requires analysis.stages")
        var stages_raw = _json_require_key(doc, analysis_raw, "stages")
        if _json_expect_array_len(doc, stages_raw, "analysis stages") < 1:
            abort("staged analysis requires non-empty analysis.stages")
        for i in range(_json_expect_array_len(doc, stages_raw, "analysis stages")):
            case_input.stages.append(
                parse_stage_input_from_native(doc, doc.array_item(stages_raw, i), source_info)
            )

    var mpc_raw = _json_key(doc, root, "mp_constraints")
    if _json_has_value(doc, mpc_raw):
        for i in range(_json_expect_array_len(doc, mpc_raw, "mp_constraints")):
            var mpc = doc.array_item(mpc_raw, i)
            var parsed = MPConstraintInput(
                _json_get_string(doc, mpc, "type", ""),
                _json_get_int(doc, mpc, "retained_node", 0),
                _json_get_int(doc, mpc, "constrained_node", 0),
            )
            var dofs = _json_key(doc, mpc, "dofs")
            if _json_has_value(doc, dofs):
                var dof_count = _json_expect_array_len(doc, dofs, "mp_constraint dofs")
                if dof_count > 6:
                    dof_count = 6
                parsed.dof_count = dof_count
                if dof_count > 0:
                    parsed.dof_1 = _json_int_value(
                        doc, doc.array_item(dofs, 0), "mp_constraint dofs"
                    )
                if dof_count > 1:
                    parsed.dof_2 = _json_int_value(
                        doc, doc.array_item(dofs, 1), "mp_constraint dofs"
                    )
                if dof_count > 2:
                    parsed.dof_3 = _json_int_value(
                        doc, doc.array_item(dofs, 2), "mp_constraint dofs"
                    )
                if dof_count > 3:
                    parsed.dof_4 = _json_int_value(
                        doc, doc.array_item(dofs, 3), "mp_constraint dofs"
                    )
                if dof_count > 4:
                    parsed.dof_5 = _json_int_value(
                        doc, doc.array_item(dofs, 4), "mp_constraint dofs"
                    )
                if dof_count > 5:
                    parsed.dof_6 = _json_int_value(
                        doc, doc.array_item(dofs, 5), "mp_constraint dofs"
                    )
            if parsed.type == "equalDOF_Mixed":
                var retained_dofs = _json_key(doc, mpc, "retained_dofs")
                if _json_expect_array_len(doc, retained_dofs, "retained_dofs") != parsed.dof_count:
                    abort("equalDOF_Mixed requires one retained DOF per constrained DOF")
                for j in range(parsed.dof_count):
                    parsed.retained_dofs[j] = _json_int_value(
                        doc, doc.array_item(retained_dofs, j), "retained_dofs"
                    )
                case_input.mp_constraints.append(parsed^)
                continue
            var perp_dirn = _json_key(doc, mpc, "perp_dirn")
            if _json_has_value(doc, perp_dirn):
                parsed.rigid_perp_dirn = _json_int_value(doc, perp_dirn, "mp_constraint perp_dirn")
            var constrained_dofs = _json_key(doc, mpc, "constrained_dofs")
            if _json_has_value(doc, constrained_dofs):
                var constrained_count = _json_expect_array_len(
                    doc, constrained_dofs, "mp_constraint constrained_dofs"
                )
                if constrained_count > 3:
                    abort("mp_constraint constrained_dofs supports at most 3 entries")
                parsed.rigid_constrained_dof_count = constrained_count
                if constrained_count > 0:
                    parsed.rigid_constrained_dof_1 = _json_int_value(
                        doc,
                        doc.array_item(constrained_dofs, 0),
                        "mp_constraint constrained_dofs",
                    )
                if constrained_count > 1:
                    parsed.rigid_constrained_dof_2 = _json_int_value(
                        doc,
                        doc.array_item(constrained_dofs, 1),
                        "mp_constraint constrained_dofs",
                    )
                if constrained_count > 2:
                    parsed.rigid_constrained_dof_3 = _json_int_value(
                        doc,
                        doc.array_item(constrained_dofs, 2),
                        "mp_constraint constrained_dofs",
                    )
            var retained_dofs = _json_key(doc, mpc, "retained_dofs")
            if _json_has_value(doc, retained_dofs):
                var retained_count = _json_expect_array_len(
                    doc, retained_dofs, "mp_constraint retained_dofs"
                )
                if retained_count > 3:
                    abort("mp_constraint retained_dofs supports at most 3 entries")
                parsed.rigid_retained_dof_count = retained_count
                if retained_count > 0:
                    parsed.rigid_retained_dof_1 = _json_int_value(
                        doc,
                        doc.array_item(retained_dofs, 0),
                        "mp_constraint retained_dofs",
                    )
                if retained_count > 1:
                    parsed.rigid_retained_dof_2 = _json_int_value(
                        doc,
                        doc.array_item(retained_dofs, 1),
                        "mp_constraint retained_dofs",
                    )
                if retained_count > 2:
                    parsed.rigid_retained_dof_3 = _json_int_value(
                        doc,
                        doc.array_item(retained_dofs, 2),
                        "mp_constraint retained_dofs",
                    )
            var matrix = _json_key(doc, mpc, "matrix")
            if _json_has_value(doc, matrix):
                var row_count = _json_expect_array_len(doc, matrix, "mp_constraint matrix")
                if row_count > 3:
                    abort("mp_constraint matrix supports at most 3 rows")
                parsed.rigid_matrix_row_count = row_count
                for row in range(row_count):
                    var row_index = doc.array_item(matrix, row)
                    var col_count = _json_expect_array_len(
                        doc, row_index, "mp_constraint matrix row"
                    )
                    if col_count > 3:
                        abort("mp_constraint matrix supports at most 3 columns")
                    if row == 0:
                        parsed.rigid_matrix_col_count = col_count
                    elif col_count != parsed.rigid_matrix_col_count:
                        abort("mp_constraint matrix rows must have consistent column counts")
                    if col_count > 0:
                        var value_1 = _json_number_value(
                            doc,
                            doc.array_item(row_index, 0),
                            "mp_constraint matrix row",
                        )
                        if row == 0:
                            parsed.rigid_matrix_11 = value_1
                        elif row == 1:
                            parsed.rigid_matrix_21 = value_1
                        else:
                            parsed.rigid_matrix_31 = value_1
                    if col_count > 1:
                        var value_2 = _json_number_value(
                            doc,
                            doc.array_item(row_index, 1),
                            "mp_constraint matrix row",
                        )
                        if row == 0:
                            parsed.rigid_matrix_12 = value_2
                        elif row == 1:
                            parsed.rigid_matrix_22 = value_2
                        else:
                            parsed.rigid_matrix_32 = value_2
                    if col_count > 2:
                        var value_3 = _json_number_value(
                            doc,
                            doc.array_item(row_index, 2),
                            "mp_constraint matrix row",
                        )
                        if row == 0:
                            parsed.rigid_matrix_13 = value_3
                        elif row == 1:
                            parsed.rigid_matrix_23 = value_3
                        else:
                            parsed.rigid_matrix_33 = value_3
            if _json_has_key(doc, mpc, "dx"):
                parsed.rigid_dx = _json_get_float(doc, mpc, "dx", 0.0)
            if _json_has_key(doc, mpc, "dy"):
                parsed.rigid_dy = _json_get_float(doc, mpc, "dy", 0.0)
            if _json_has_key(doc, mpc, "dz"):
                parsed.rigid_dz = _json_get_float(doc, mpc, "dz", 0.0)
            case_input.mp_constraints.append(parsed)

    case_input.pattern = parse_pattern_input_from_native(doc, _json_key(doc, root, "pattern"))
    case_input.rayleigh = parse_rayleigh_input_from_native(doc, _json_key(doc, root, "rayleigh"))
    _append_time_series_inputs_native(
        doc,
        root,
        source_info,
        case_input.time_series,
        case_input.time_series_values,
        case_input.time_series_times,
    )
    case_input.dampings = parse_damping_inputs_from_native(
        doc,
        _json_key(doc, root, "dampings"),
        case_input.time_series,
    )


@inline(.never)
def _parse_case_recorders(mut case_input: CaseInput, doc: JsonDocument, root: Int) raises:
    var recorders_raw = _json_key(doc, root, "recorders")
    if not _json_has_value(doc, recorders_raw):
        return
    for i in range(_json_expect_array_len(doc, recorders_raw, "recorders")):
        var rec = doc.array_item(recorders_raw, i)
        var parsed = RecorderInput()
        parsed.start_stage = _json_get_int(doc, rec, "start_stage", 0)
        parsed.end_stage = _json_get_int(doc, rec, "end_stage", parsed.end_stage)
        parsed.delta_t = _json_get_float_alias2(doc, rec, "delta_t", "sample_dt", 0.0)
        parsed.type_tag = recorder_type_tag(_json_get_string(doc, rec, "type", ""))
        if parsed.type_tag == RecorderTypeTag.Unknown:
            abort("unsupported recorder type")
        if (
            parsed.type_tag == RecorderTypeTag.NodeDisplacement
            or parsed.type_tag == RecorderTypeTag.NodeVelocity
            or parsed.type_tag == RecorderTypeTag.NodeAcceleration
            or parsed.type_tag == RecorderTypeTag.EnvelopeNodeDisplacement
            or parsed.type_tag == RecorderTypeTag.EnvelopeNodeAcceleration
        ):
            if parsed.type_tag == RecorderTypeTag.NodeDisplacement:
                parsed.output = _json_get_string(doc, rec, "output", "node_disp")
            elif parsed.type_tag == RecorderTypeTag.NodeVelocity:
                parsed.output = _json_get_string(doc, rec, "output", "node_velocity")
            elif parsed.type_tag == RecorderTypeTag.NodeAcceleration:
                parsed.output = _json_get_string(doc, rec, "output", "node_accel")
            elif parsed.type_tag == RecorderTypeTag.EnvelopeNodeDisplacement:
                parsed.output = _json_get_string(doc, rec, "output", "envelope_node_displacement")
            else:
                parsed.output = _json_get_string(doc, rec, "output", "envelope_node_acceleration")
            var recorder_nodes = _json_key(doc, rec, "nodes")
            var recorder_dofs = _json_key(doc, rec, "dofs")
            if not _json_has_value(doc, recorder_nodes) or not _json_has_value(doc, recorder_dofs):
                abort("node recorder requires nodes and dofs")
            parsed.node_offset = len(case_input.recorder_nodes_pool)
            parsed.node_count = _json_expect_array_len(doc, recorder_nodes, "recorder nodes")
            for j in range(parsed.node_count):
                case_input.recorder_nodes_pool.append(
                    _json_int_value(doc, doc.array_item(recorder_nodes, j), "recorder nodes")
                )
            parsed.dof_offset = len(case_input.recorder_dofs_pool)
            parsed.dof_count = _json_expect_array_len(doc, recorder_dofs, "recorder dofs")
            for j in range(parsed.dof_count):
                case_input.recorder_dofs_pool.append(
                    _json_int_value(doc, doc.array_item(recorder_dofs, j), "recorder dofs")
                )
            if _json_has_key(doc, rec, "time_series"):
                parsed.time_series_tag = _json_get_int(doc, rec, "time_series", -1)
        elif (
            parsed.type_tag == RecorderTypeTag.ElementForce
            or parsed.type_tag == RecorderTypeTag.QuadStress
            or parsed.type_tag == RecorderTypeTag.QuadStrain
            or parsed.type_tag == RecorderTypeTag.QuadState
            or parsed.type_tag == RecorderTypeTag.ContinuumResponse
            or parsed.type_tag == RecorderTypeTag.SfiWallResponse
            or parsed.type_tag == RecorderTypeTag.ASDResponse
            or parsed.type_tag == RecorderTypeTag.ContactSecondaryForce
            or parsed.type_tag == RecorderTypeTag.ContactFrictionForce
            or parsed.type_tag == RecorderTypeTag.ContactScalarForce
            or parsed.type_tag == RecorderTypeTag.ContactPrimaryForce
            or parsed.type_tag == RecorderTypeTag.ElementLocalForce
            or parsed.type_tag == RecorderTypeTag.ElementBasicForce
            or parsed.type_tag == RecorderTypeTag.ElementDeformation
            or parsed.type_tag == RecorderTypeTag.EnvelopeElementForce
            or parsed.type_tag == RecorderTypeTag.EnvelopeElementLocalForce
        ):
            if (
                parsed.type_tag == RecorderTypeTag.ContactSecondaryForce
                or parsed.type_tag == RecorderTypeTag.ContactFrictionForce
                or parsed.type_tag == RecorderTypeTag.ContactScalarForce
                or parsed.type_tag == RecorderTypeTag.ContactPrimaryForce
            ):
                parsed.output = _json_get_string(
                    doc, rec, "output", _json_get_string(doc, rec, "type", "")
                )
            elif parsed.type_tag == RecorderTypeTag.ElementForce:
                parsed.output = _json_get_string(doc, rec, "output", "element_force")
            elif (
                parsed.type_tag == RecorderTypeTag.QuadStress
                or parsed.type_tag == RecorderTypeTag.QuadStrain
                or parsed.type_tag == RecorderTypeTag.QuadState
            ):
                var output = (
                    "quad_stress" if parsed.type_tag
                    == RecorderTypeTag.QuadStress else "quad_strain"
                )
                if parsed.type_tag == RecorderTypeTag.QuadState:
                    output = "quad_state"
                    parsed.material_response = _json_get_string(doc, rec, "response", "")
                    parsed.material_response_average = _json_get_bool(doc, rec, "average", False)
                    var args = _json_key(doc, rec, "response_args")
                    var argc = _json_expect_array_len(doc, args, "response_args")
                    if argc > 3:
                        abort("material recorder accepts up to 3 response arguments")
                    for j in range(argc):
                        parsed.material_response_args[j] = _json_number_value(
                            doc, doc.array_item(args, j), "response_args"
                        )
                parsed.output = _json_get_string(doc, rec, "output", output)
                parsed.integration_point = _json_get_int(doc, rec, "integration_point", 1) - 1
                if parsed.integration_point < -1 or parsed.integration_point >= 27:
                    abort("solid material recorder integration point must be in 0..27")
                parsed.stress_components = _json_get_int(doc, rec, "stress_components", 0)
                parsed.shell_fiber = _json_get_int(doc, rec, "shell_fiber", 0)
            elif parsed.type_tag == RecorderTypeTag.ContinuumResponse:
                parsed.output = _json_get_string(doc, rec, "output", "continuum_response")
                parsed.continuum_response = _json_get_string(doc, rec, "response", "")
                parsed.continuum_material_response = _json_get_string(
                    doc, rec, "material_response", ""
                )
                parsed.integration_point = _json_get_int(doc, rec, "component", 1) - 1
                parsed.stress_components = _json_get_int(doc, rec, "stress_components", 0)
            elif parsed.type_tag == RecorderTypeTag.ASDResponse:
                parsed.output = _json_get_string(doc, rec, "output", "asd_response")
                parsed.asd_response = _json_get_string(doc, rec, "response", "")
                if (
                    parsed.asd_response != "stage"
                    and parsed.asd_response != "G"
                    and parsed.asd_response != "v"
                    and parsed.asd_response != "rho"
                    and parsed.asd_response != "E"
                ):
                    abort("unsupported ASD absorbing boundary recorder response")
            elif parsed.type_tag == RecorderTypeTag.SfiWallResponse:
                parsed.output = _json_get_string(
                    doc, rec, "output", _json_get_string(doc, rec, "type", "sfi_wall_response")
                )
                parsed.wall_response = _json_get_string(doc, rec, "response", "")
                parsed.integration_point = _json_get_int(doc, rec, "panel", 1) - 1
            elif parsed.type_tag == RecorderTypeTag.ElementLocalForce:
                parsed.output = _json_get_string(doc, rec, "output", "element_local_force")
                parsed.local_element_response = _json_get_string(doc, rec, "response", "")
            elif parsed.type_tag == RecorderTypeTag.ElementBasicForce:
                parsed.material_response = _json_get_string(doc, rec, "material_response", "")
                parsed.material_stress = (
                    _json_get_string(doc, rec, "truss_response", "") == "material"
                )
                parsed.output = _json_get_string(doc, rec, "output", "element_basic_force")
            elif parsed.type_tag == RecorderTypeTag.ElementDeformation:
                parsed.output = _json_get_string(doc, rec, "output", "element_deformation")
            elif parsed.type_tag == RecorderTypeTag.EnvelopeElementForce:
                parsed.output = _json_get_string(doc, rec, "output", "envelope_element_force")
            else:
                parsed.output = _json_get_string(doc, rec, "output", "envelope_element_local_force")
            var recorder_elements = _json_key(doc, rec, "elements")
            if not _json_has_value(doc, recorder_elements):
                abort("element recorder requires elements")
            parsed.element_offset = len(case_input.recorder_elements_pool)
            parsed.element_count = _json_expect_array_len(
                doc, recorder_elements, "recorder elements"
            )
            for j in range(parsed.element_count):
                case_input.recorder_elements_pool.append(
                    _json_int_value(doc, doc.array_item(recorder_elements, j), "recorder elements")
                )
            var recorder_dofs = _json_key(doc, rec, "dofs")
            if _json_has_value(doc, recorder_dofs):
                parsed.dof_offset = len(case_input.recorder_dofs_pool)
                parsed.dof_count = _json_expect_array_len(doc, recorder_dofs, "recorder dofs")
                for j in range(parsed.dof_count):
                    case_input.recorder_dofs_pool.append(
                        _json_int_value(doc, doc.array_item(recorder_dofs, j), "recorder dofs")
                    )
        elif parsed.type_tag == RecorderTypeTag.NodeReaction:
            parsed.output = _json_get_string(doc, rec, "output", "reaction")
            var recorder_nodes = _json_key(doc, rec, "nodes")
            var recorder_dofs = _json_key(doc, rec, "dofs")
            if not _json_has_value(doc, recorder_nodes) or not _json_has_value(doc, recorder_dofs):
                abort("node_reaction recorder requires nodes and dofs")
            parsed.node_offset = len(case_input.recorder_nodes_pool)
            parsed.node_count = _json_expect_array_len(doc, recorder_nodes, "recorder nodes")
            for j in range(parsed.node_count):
                case_input.recorder_nodes_pool.append(
                    _json_int_value(doc, doc.array_item(recorder_nodes, j), "recorder nodes")
                )
            parsed.dof_offset = len(case_input.recorder_dofs_pool)
            parsed.dof_count = _json_expect_array_len(doc, recorder_dofs, "recorder dofs")
            for j in range(parsed.dof_count):
                case_input.recorder_dofs_pool.append(
                    _json_int_value(doc, doc.array_item(recorder_dofs, j), "recorder dofs")
                )
        elif parsed.type_tag == RecorderTypeTag.Drift:
            parsed.output = _json_get_string(doc, rec, "output", "drift")
            if (
                not _json_has_key(doc, rec, "i_node")
                or not _json_has_key(doc, rec, "j_node")
                or not _json_has_key(doc, rec, "dof")
                or not _json_has_key(doc, rec, "perp_dirn")
            ):
                abort("drift recorder requires i_node, j_node, dof, perp_dirn")
            parsed.i_node = _json_get_int(doc, rec, "i_node", 0)
            parsed.j_node = _json_get_int(doc, rec, "j_node", 0)
            parsed.drift_dof = _json_get_int(doc, rec, "dof", 0)
            parsed.perp_dirn = _json_get_int(doc, rec, "perp_dirn", 0)
        elif (
            parsed.type_tag == RecorderTypeTag.SectionForce
            or parsed.type_tag == RecorderTypeTag.SectionDeformation
            or parsed.type_tag == RecorderTypeTag.SectionFiberStressStrain
        ):
            if parsed.type_tag == RecorderTypeTag.SectionForce:
                parsed.output = _json_get_string(doc, rec, "output", "section_force")
            elif parsed.type_tag == RecorderTypeTag.SectionDeformation:
                parsed.output = _json_get_string(doc, rec, "output", "section_deformation")
            else:
                parsed.output = _json_get_string(doc, rec, "output", "section_fiber_stress_strain")
                if not _json_has_key(doc, rec, "fiber_y") or not _json_has_key(
                    doc, rec, "fiber_material"
                ):
                    abort("fiber stressStrain recorder requires fiber_y and fiber_material")
                parsed.fiber_y = _json_get_float(doc, rec, "fiber_y", 0.0)
                parsed.fiber_z = _json_get_float(doc, rec, "fiber_z", 0.0)
                parsed.fiber_material = _json_get_int(doc, rec, "fiber_material", -1)
                if parsed.fiber_material < 0:
                    abort("fiber stressStrain recorder requires a nonnegative material tag")
            var recorder_elements = _json_key(doc, rec, "elements")
            if not _json_has_value(doc, recorder_elements):
                abort("section recorder requires elements")
            parsed.element_offset = len(case_input.recorder_elements_pool)
            parsed.element_count = _json_expect_array_len(
                doc, recorder_elements, "section recorder elements"
            )
            for j in range(parsed.element_count):
                case_input.recorder_elements_pool.append(
                    _json_int_value(
                        doc, doc.array_item(recorder_elements, j), "section recorder elements"
                    )
                )
            var sections_node = _json_key(doc, rec, "sections")
            if not _json_has_value(doc, sections_node):
                sections_node = _json_key(doc, rec, "section")
                if not _json_has_value(doc, sections_node):
                    abort("section recorder requires section or sections")
                parsed.section_offset = len(case_input.recorder_sections_pool)
                parsed.section_count = 1
                case_input.recorder_sections_pool.append(
                    _json_int_value(doc, sections_node, "section recorder section")
                )
            else:
                parsed.section_offset = len(case_input.recorder_sections_pool)
                parsed.section_count = _json_expect_array_len(
                    doc, sections_node, "section recorder sections"
                )
                if parsed.section_count < 1:
                    abort("section recorder requires non-empty sections")
                for j in range(parsed.section_count):
                    case_input.recorder_sections_pool.append(
                        _json_int_value(
                            doc, doc.array_item(sections_node, j), "section recorder sections"
                        )
                    )
        else:
            parsed.output = _json_get_string(doc, rec, "output", "modal")
            var recorder_nodes = _json_key(doc, rec, "nodes")
            var recorder_dofs = _json_key(doc, rec, "dofs")
            if not _json_has_value(doc, recorder_nodes) or not _json_has_value(doc, recorder_dofs):
                abort("modal_eigen recorder requires nodes and dofs")
            parsed.node_offset = len(case_input.recorder_nodes_pool)
            parsed.node_count = _json_expect_array_len(doc, recorder_nodes, "modal recorder nodes")
            for j in range(parsed.node_count):
                case_input.recorder_nodes_pool.append(
                    _json_int_value(doc, doc.array_item(recorder_nodes, j), "modal recorder nodes")
                )
            parsed.dof_offset = len(case_input.recorder_dofs_pool)
            parsed.dof_count = _json_expect_array_len(doc, recorder_dofs, "modal recorder dofs")
            for j in range(parsed.dof_count):
                case_input.recorder_dofs_pool.append(
                    _json_int_value(doc, doc.array_item(recorder_dofs, j), "modal recorder dofs")
                )
            var modes_raw = _json_key(doc, rec, "modes")
            parsed.mode_offset = len(case_input.recorder_modes_pool)
            parsed.mode_count = _json_expect_array_len(doc, modes_raw, "modal recorder modes")
            for j in range(parsed.mode_count):
                case_input.recorder_modes_pool.append(
                    _json_int_value(doc, doc.array_item(modes_raw, j), "modal recorder modes")
                )
        case_input.recorders.append(parsed^)
