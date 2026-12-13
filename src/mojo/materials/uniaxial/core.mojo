from std.math import sqrt
from materials.uniaxial.continuum import ContinuumJ2History
from elements.bearing_state import BearingHistory
from elements.py_macro2d import PyMacroHistory
from std.collections import Array, List
from materials.fsam import FSAMState
from materials.uniaxial.mod_imk_pinching import ModIMKPinchingHistory, ModIMKPinchingParameters
from materials.uniaxial.mod_imk_peak_oriented import IMKPeakHistory, IMKPeakParameters
from materials.uniaxial.bilin import BilinHistory, BilinParameters
from materials.uniaxial.hysteretic import HystereticHistory, HystereticParameters
from materials.uniaxial.trilinwp import TrilinWPEnvelope
from materials.uniaxial.axial_spring import AxialSpringHistory
from materials.uniaxial.concrete_d import ConcreteDHistory
from materials.uniaxial.concrete_beta import ConcreteBetaHistory, prepare_concrete_beta_parameters
from materials.uniaxial.uvc_uniaxial import UVCUniaxialHistory
from materials.uniaxial.td_concrete import TDConcreteHistory
from materials.uniaxial.creep_wrapper import CreepWrapperHistory
from materials.uniaxial.concrete_zbh import ConcreteZBHHistory
from materials.uniaxial.concrete02_thermal import Concrete02ThermalHistory
from materials.uniaxial.py_ucla import PyUCLAHistory
from materials.uniaxial.steel2 import Steel2History
from materials.uniaxial.steel03 import Steel03History
from materials.uniaxial.steel_z01 import SteelZ01Definition, SteelZ01State
from materials.uniaxial.concrete_z01 import ConcreteZ01Definition, ConcreteZ01State
from materials.uniaxial.resilience_hr import ResilienceHRHistory
from materials.uniaxial.resilience_low import ResilienceLowHistory
from materials.uniaxial.shape_memory import ASDSMAHistory
from materials.uniaxial.kikuchi_aiken import KikuchiAikenHistory, kikuchi_aiken_initial
from materials.uniaxial.ecc01 import ECC01History
from materials.uniaxial.spsw02 import SPSW02History, spsw02_geometry_strengths
from materials.uniaxial.frcc import FRCCHistory
from materials.uniaxial.asd_concrete_1d import ASDConcrete1DHistory
from materials.uniaxial.limit_state import LimitStateHistory
from materials.uniaxial.pinching_limit_state import PinchingLimitStateHistory
from materials.uniaxial.asd_steel_1d import ASDSteel1DHistory
from materials.uniaxial.asd_steel_1d_buckling import ASDSteel1DBucklingHistory
from materials.uniaxial.gmg_cyclic_reinforced_concrete import GMGConcreteHistory
from materials.uniaxial.oo_hysteretic import OOHystereticHistory
from materials.uniaxial.oo_hysteretic_rules import OORuleDef
from materials.uniaxial.sl_model import SLModelHistory
from materials.uniaxial.masonry import MasonryHistory
from materials.uniaxial.dowel_type import DowelTypeHistory
from materials.uniaxial.frp_confined_concrete02 import FRPConfinedConcrete02History
from materials.uniaxial.dodd_restr import DoddRestrHistory
from materials.uniaxial.steel_drc import SteelDRCHistory
from materials.uniaxial.dodd_restrepo import DoddRestrepoHistory
from elements.joint2d_damage import Joint2DDamageDef
from materials.uniaxial.snap_bilinear import SnapBilinearHistory
from materials.uniaxial.snap_cyclic import CLOUGH_HENRY, SnapCyclicHistory
from materials.uniaxial.snap_damage import snap_properties
from materials.uniaxial.smooth_ps_concrete import (
    SmoothPSConcreteHistory,
    smooth_ps_concrete_limit,
)
from materials.uniaxial.saws import SAWSHistory
from materials.uniaxial.bond_sp01 import BondSP01History
from materials.uniaxial.steel_fracture_di import SteelFractureDIHistory
from std.memory import ArcPointer
from std.os import abort
from materials.uniaxial.liq_spring import LiquefiedSpringHistory
from materials.uniaxial.py_simple3 import PySimple3Point
from materials.uniaxial.py_simple1 import py_simple1_init_state, py_simple1_initial_tangent
from materials.uniaxial.py_tz_qz_state import PyTzQzState
from materials.uniaxial.qz_simple1 import qz_simple1_init_state, qz_simple1_initial_tangent
from materials.uniaxial.tz_simple1 import tz_simple1_init_state, tz_simple1_initial_tangent
from materials.uniaxial.fatigue import FatigueHistory, FatigueParameters
from materials.uniaxial.concrete_cm import ConcreteCMHistory, ConcreteCMParameters
from materials.uniaxial.steel_mpf import SteelMPFHistory, SteelMPFParameters
from materials.uniaxial.wall_history import WallMaterialHistory
from materials.uniaxial.origin_centered import OriginCenteredExtremes
from materials.uniaxial.concrete01_sitc import SITCBranch
from materials.uniaxial.simple_fracture import SimpleFractureHistory
from materials.uniaxial.ductile_fracture import DuctileFractureHistory
from materials.uniaxial.j2 import UniaxialJ2History
from materials.uniaxial.gng import GNGHistory
from materials.uniaxial.elastic_thermal import ElasticThermalHistory
from materials.uniaxial.contact_gap import elastic_power_response, hook_gap_response
from materials.uniaxial.elastic_pp_gap import ElasticPPGapHistory, ElasticPPGapParameters
from materials.uniaxial.reinforcing_steel import ReinforcingSteelHistory
from materials.uniaxial.pinching4 import Pinching4History
from materials.uniaxial.multilinear import MultilinearHistory, StressStrainPoint
from materials.uniaxial.concrete04 import Concrete04History
from materials.uniaxial.concrete07 import Concrete07History, Concrete07Parameters
from materials.uniaxial.concrete06 import Concrete06History, concrete06_initial_tangent
from materials.uniaxial.steel4 import Steel4History
from materials.uniaxial.bouc_wen import BoucWenHistory, bouc_wen_initial_tangent
from materials.uniaxial.thermal_steel import ThermalSteelHistory
from materials.uniaxial.steel02_fatigue import Steel02FatigueHistory
from materials.uniaxial.steel_brb import SteelBRBHistory
from materials.uniaxial.steel_mp import SteelMPHistory
from materials.uniaxial.self_centering import SelfCenteringHistory
from materials.uniaxial.hysteretic_sm import HystereticSMHistory
from materials.uniaxial.imk import IMKHistory
from materials.uniaxial.min_max import MinMaxHistory, StrainLimits
from materials.uniaxial.ops import initialize_composite_response
from materials.uniaxial.ratchet import RatchetHistory, RatchetParameters
from simd_math import pow_nonneg
from tag_types import UniMaterialTypeTag


def _abs(x: Float64) -> Float64:
    if x < 0.0:
        return -x
    return x


def _sign(x: Float64) -> Float64:
    if x < 0.0:
        return -1.0
    return 1.0


def _pow_abs(x: Float64, p: Float64) -> Float64:
    return pow_nonneg(_abs(x), p)


struct StressTangent(Defaultable, ImplicitlyCopyable, Movable):
    var stress: Float64
    var tangent: Float64

    def __init__(out self):
        self.stress = 0.0
        self.tangent = 0.0

    def __init__(out self, stress: Float64, tangent: Float64):
        self.stress = stress
        self.tangent = tangent


struct EndStrainSlope(Defaultable, ImplicitlyCopyable, Movable):
    var end_strain: Float64
    var unload_slope: Float64

    def __init__(out self):
        self.end_strain = 0.0
        self.unload_slope = 0.0

    def __init__(out self, end_strain: Float64, unload_slope: Float64):
        self.end_strain = end_strain
        self.unload_slope = unload_slope


# The leaf layouts exclude child storage. Specializing the extension keeps
# the usual material fields and operations shared without recursive types.
comptime MaterialExtension = Defaultable & ImplicitlyCopyable & Deinitable


@fieldwise_init
struct UniMaterialParams(ImplicitlyCopyable, Movable):
    """The scalar parameters of a material definition, cheap to copy.

    `UniMaterialDefinition` also carries the Bilin, IMK, Hysteretic and fatigue
    blocks and a shared component list, so a copy is hundreds of bytes and a
    reference-count update. Hot loops that only read `p0`..`p11` take this.
    """

    var mat_type: Int
    var p0: Float64
    var p1: Float64
    var p2: Float64
    var p3: Float64
    var p4: Float64
    var p5: Float64
    var p6: Float64
    var p7: Float64
    var p8: Float64
    var p9: Float64
    var p10: Float64
    var p11: Float64


struct UniMaterialDefinition[Components: MaterialExtension](
    Defaultable, ImplicitlyCopyable, Movable
):
    var mat_type: Int
    var p0: Float64
    var p1: Float64
    var p2: Float64
    var p3: Float64
    var p4: Float64
    var p5: Float64
    var p6: Float64
    var p7: Float64
    var p8: Float64
    var p9: Float64
    var p10: Float64
    var p11: Float64
    var bilin: BilinParameters
    var imk_peak: IMKPeakParameters
    var hysteretic: HystereticParameters
    var fatigue: FatigueParameters
    var strain_limits: Optional[StrainLimits]
    var points: Optional[ArcPointer[List[StressStrainPoint]]]
    var parameters: Optional[ArcPointer[List[Float64]]]
    var components: Self.Components

    @always_inline
    def params(self) -> UniMaterialParams:
        return UniMaterialParams(
            self.mat_type,
            self.p0,
            self.p1,
            self.p2,
            self.p3,
            self.p4,
            self.p5,
            self.p6,
            self.p7,
            self.p8,
            self.p9,
            self.p10,
            self.p11,
        )

    def __init__(out self):
        self.mat_type = UniMaterialTypeTag.Elastic
        self.p0 = 0.0
        self.p1 = 0.0
        self.p2 = 0.0
        self.p3 = 0.0
        self.p4 = 0.0
        self.p5 = 0.0
        self.p6 = 0.0
        self.p7 = 0.0
        self.p8 = 0.0
        self.p9 = 0.0
        self.p10 = 0.0
        self.p11 = 0.0
        self.bilin = BilinParameters()
        self.imk_peak = IMKPeakParameters()
        self.hysteretic = HystereticParameters()
        self.fatigue = FatigueParameters()
        self.strain_limits = None
        self.points = None
        self.parameters = None
        self.components = Self.Components()

    def __init__(out self, mat_type: Int, p0: Float64, p1: Float64, p2: Float64, p3: Float64):
        self.mat_type = mat_type
        self.p0 = p0
        self.p1 = p1
        self.p2 = p2
        self.p3 = p3
        self.p4 = 0.0
        self.p5 = 0.0
        self.p6 = 0.0
        self.p7 = 0.0
        self.p8 = 0.0
        self.p9 = 0.0
        self.p10 = 0.0
        self.p11 = 0.0
        self.bilin = BilinParameters()
        self.imk_peak = IMKPeakParameters()
        self.hysteretic = HystereticParameters()
        self.fatigue = FatigueParameters()
        self.strain_limits = None
        self.points = None
        self.parameters = None
        self.components = Self.Components()

    def __init__(
        out self,
        mat_type: Int,
        p0: Float64,
        p1: Float64,
        p2: Float64,
        p3: Float64,
        p4: Float64,
        p5: Float64,
        p6: Float64,
        p7: Float64,
        p8: Float64,
        p9: Float64,
        p10: Float64,
        p11: Float64 = 0.0,
    ):
        self.mat_type = mat_type
        self.p0 = p0
        self.p1 = p1
        self.p2 = p2
        self.p3 = p3
        self.p4 = p4
        self.p5 = p5
        self.p6 = p6
        self.p7 = p7
        self.p8 = p8
        self.p9 = p9
        self.p10 = p10
        self.p11 = p11
        self.bilin = BilinParameters()
        self.imk_peak = IMKPeakParameters()
        self.hysteretic = HystereticParameters()
        self.fatigue = FatigueParameters()
        self.strain_limits = None
        self.points = None
        self.parameters = None
        self.components = Self.Components()

    def concrete07_params(self) -> Concrete07Parameters:
        return Concrete07Parameters(
            self.p0, self.p1, self.p2, self.p3, self.p4, self.p5, self.p6, self.p7
        )

    def elastic_pp_gap_params(self) -> ElasticPPGapParameters:
        return ElasticPPGapParameters(self.p0, self.p1, self.p2, self.p3, self.p4 != 0.0)

    def ratchet_params(self) -> RatchetParameters:
        return RatchetParameters(self.p0, self.p1, self.p2, Int(self.p3))

    def concrete_cm_params(self) -> ConcreteCMParameters:
        var params = ConcreteCMParameters()
        params.fpcc = self.p0
        params.epcc = self.p1
        params.Ec = self.p2
        params.rc = self.p3
        params.xcrn = self.p4
        params.ft = self.p5
        params.et = self.p6
        params.rt = self.p7
        params.xcrp = self.p8
        params.gap_close = self.p9
        params.monotonic = self.p10
        return params

    def steel01_isotropic(self) -> Bool:
        return self.mat_type == UniMaterialTypeTag.Steel01 and (self.p3 != 0.0 or self.p5 != 0.0)

    def steel_mpf_params(self) -> SteelMPFParameters:
        var params = SteelMPFParameters()
        params.fyp = self.p0
        params.fyn = self.p1
        params.E0 = self.p2
        params.bp = self.p3
        params.bn = self.p4
        params.R0 = self.p5
        params.a1 = self.p6
        params.a2 = self.p7
        params.a3 = self.p8
        params.a4 = self.p9
        params.a5 = self.p10
        params.a6 = self.p11
        return params

    def __init__(out self, mat_type: Int, values: Array[Float64, 24]):
        self = Self()
        self.mat_type = mat_type
        if mat_type == UniMaterialTypeTag.Bilin:
            self.bilin = BilinParameters(values)
        elif mat_type == UniMaterialTypeTag.ModIMKPeakOriented:
            self.imk_peak = IMKPeakParameters(values)
        else:
            self.hysteretic = HystereticParameters(values)


comptime UniMaterialLeafDef = UniMaterialDefinition[Bool]


struct ParallelComponent(ImplicitlyCopyable, Movable):
    var definition: UniMaterialLeafDef
    var factor: Float64
    var descendants: Int

    def __init__(out self, definition: UniMaterialLeafDef, factor: Float64, descendants: Int = 0):
        self.definition = definition
        self.factor = factor
        self.descendants = descendants


comptime UniMaterialDef = UniMaterialDefinition[Optional[ArcPointer[List[ParallelComponent]]]]


struct CoupledForceHistory(ImplicitlyCopyable, Movable):
    var committed: Tuple[Float64, Float64]
    var trial: Tuple[Float64, Float64]

    def __init__(out self):
        self.committed = (0.0, 0.0)
        self.trial = (0.0, 0.0)


@fieldwise_init
struct SeriesComponentHistory(ImplicitlyCopyable, Movable):
    var strain: Float64
    var stress: Float64
    var flexibility: Float64


struct UniPointKind:
    """How `uniaxial_commit` and `uniaxial_revert_trial` treat a point.

    A plain Elastic, Steel01, Steel02, Concrete01 or Concrete02 point keeps its
    material type tag (0 to 4) and commits and reverts only its own history.
    """

    comptime Unclassified = -1
    comptime Generic = -2


struct UniMaterialPointState[Components: Defaultable & Copyable & Deinitable](
    Defaultable, ImplicitlyCopyable, Movable
):
    var trial_only: Bool
    # A `UniPointKind`, set on the first commit or revert.
    var point_kind: Int
    var response_energy: Float64
    var eps_c: Float64
    var sig_c: Float64
    var tangent_c: Float64
    var eps_p_c: Float64
    var alpha_c: Float64

    var eps_t: Float64
    var sig_t: Float64
    var tangent_t: Float64
    var eps_p_t: Float64
    var alpha_t: Float64
    var min_strain_c: Float64
    var end_strain_c: Float64
    var unload_slope_c: Float64
    var min_strain_t: Float64
    var end_strain_t: Float64
    var unload_slope_t: Float64

    # Steel02 history variables
    var s2_epsmin_c: Float64
    var s2_epsmax_c: Float64
    var s2_epspl_c: Float64
    var s2_epss0_c: Float64
    var s2_sigs0_c: Float64
    var s2_epsr_c: Float64
    var s2_sigr_c: Float64
    var s2_kon_c: Int

    var s2_epsmin_t: Float64
    var s2_epsmax_t: Float64
    var s2_epspl_t: Float64
    var s2_epss0_t: Float64
    var s2_sigs0_t: Float64
    var s2_epsr_t: Float64
    var s2_sigr_t: Float64
    var s2_kon_t: Int

    # Concrete02 history variables
    var c2_ecmin_c: Float64
    var c2_dept_c: Float64
    var c2_ecmin_t: Float64
    var c2_dept_t: Float64
    var wall_history: WallMaterialHistory
    var min_max: Optional[MinMaxHistory]
    var coupled_force: Optional[CoupledForceHistory]
    var bearing_history: List[BearingHistory]
    var actuator_control_strain: Float64
    var gate_gap: Optional[SIMD[DType.float64, 2]]
    var component: List[SIMD[DType.float64, 4]]
    var gnl_beam: List[Array[Float64, 6]]
    var py_macro: List[PyMacroHistory]
    var ratchet: Optional[RatchetHistory]
    var retain_trial_tangent: Bool
    var retain_trial_response: Bool
    var fsam: List[FSAMState]
    var fsam_components: Optional[ArcPointer[List[ParallelComponent]]]

    var bilin_history: List[BilinHistory]
    var mod_imk_pinching: List[ModIMKPinchingHistory]
    var mod_imk_pinching_has_commit: Bool
    var imk_peak_history: List[IMKPeakHistory]
    var imk_peak_has_commit: Bool
    var bilin_has_commit: Bool
    var hysteretic_c: HystereticHistory
    var hysteretic_t: HystereticHistory
    # PySimple1 / TzSimple1 / QzSimple1 history variables
    var has_py_tz_qz: Bool
    var py_tz_qz: PyTzQzState
    var py_simple3: List[PySimple3Point]
    var liquefied_spring: List[LiquefiedSpringHistory]
    # ViscousDamper history variables
    var damping_tangent: Float64
    var coulomb_flips: Int
    var vd_vel_c: Float64
    var vd_pugr_c: Float64
    var vd_nugr_c: Float64
    var vd_vel_t: Float64
    var vd_pugr_t: Float64
    var vd_nugr_t: Float64
    var fatigue: FatigueHistory
    var components: Self.Components
    var material_type: Int
    var descendants: Int
    var series_input: SeriesComponentHistory
    var initial_strain_offset: Float64
    var multiplier: Float64
    var penalty_add_stress: Bool
    var multilinear: MultilinearHistory
    var gng: List[GNGHistory]
    var fracture: List[SimpleFractureHistory]
    var ductile_fracture: List[DuctileFractureHistory]
    var uniaxial_j2: List[UniaxialJ2History]
    var continuum_j2: List[ContinuumJ2History]
    var sitc: List[SITCBranch]
    var elastic_thermal: List[ElasticThermalHistory]
    var origin_centered: List[OriginCenteredExtremes]
    var gap_history: List[ElasticPPGapHistory]
    var concrete04: List[Concrete04History]
    var concrete02_thermal: List[Concrete02ThermalHistory]
    var concrete06: List[Concrete06History]
    var steel4: List[Steel4History]
    var steel02_fatigue: List[Steel02FatigueHistory]
    var thermal_steel: List[ThermalSteelHistory]
    var concrete07: List[Concrete07History]
    var steel_brb: List[SteelBRBHistory]
    var steel_mp: List[SteelMPHistory]
    var bouc_wen: List[BoucWenHistory]
    var trilin: List[TrilinWPEnvelope]
    var axial_spring: List[AxialSpringHistory]
    var concrete_d: List[ConcreteDHistory]
    var concrete_beta: List[ConcreteBetaHistory]
    var uvc_uniaxial: List[UVCUniaxialHistory]
    var py_ucla: List[PyUCLAHistory]
    var steel2: List[Steel2History]
    var steel03: List[Steel03History]
    var steel_z01: List[SteelZ01State]
    var concrete_z01: List[ConcreteZ01State]
    var td_concrete: List[TDConcreteHistory]
    var creep_wrapper: List[CreepWrapperHistory]
    var concrete_zbh: List[ConcreteZBHHistory]
    var resilience_low: List[ResilienceLowHistory]
    var resilience_hr: List[ResilienceHRHistory]
    var asd_sma: List[ASDSMAHistory]
    var kikuchi_aiken: List[KikuchiAikenHistory]
    var ecc01: List[ECC01History]
    var spsw02: List[SPSW02History]
    var frcc: List[FRCCHistory]
    var asd_concrete_1d: List[ASDConcrete1DHistory]
    var limit_state: List[LimitStateHistory]
    var pinching_limit_state: List[PinchingLimitStateHistory]
    var asd_steel_1d: List[ASDSteel1DHistory]
    var asd_steel_buckling: List[ASDSteel1DBucklingHistory]
    var gmg_cyclic_concrete: List[GMGConcreteHistory]
    var asd_steel_slip: Optional[ArcPointer[List[ParallelComponent]]]
    var oo_hysteretic: List[OOHystereticHistory]
    var sl_model: List[SLModelHistory]
    var masonry: List[MasonryHistory]
    var dowel_type: List[DowelTypeHistory]
    var frp_confined_concrete02: List[FRPConfinedConcrete02History]
    var dodd_restr: List[DoddRestrHistory]
    var steel_drc: List[SteelDRCHistory]
    var dodd_restrepo: List[DoddRestrepoHistory]
    var snap_bilinear: List[SnapBilinearHistory]
    var snap_cyclic: List[SnapCyclicHistory]
    var smooth_ps_concrete: List[SmoothPSConcreteHistory]
    var saws: List[SAWSHistory]
    var bond_sp01: List[BondSP01History]
    var steel_fracture_di: List[SteelFractureDIHistory]
    var self_centering: List[SelfCenteringHistory]
    var hysteretic_sm: List[HystereticSMHistory]
    var imk: List[IMKHistory]
    var pinching4: List[Pinching4History]
    var reinforcing_steel: List[ReinforcingSteelHistory]

    def __init__(out self):
        self.trial_only = False
        self.point_kind = UniPointKind.Unclassified
        self.response_energy = 0.0
        self.eps_c = 0.0
        self.sig_c = 0.0
        self.tangent_c = 0.0
        self.eps_p_c = 0.0
        self.alpha_c = 0.0
        self.eps_t = 0.0
        self.sig_t = 0.0
        self.tangent_t = 0.0
        self.eps_p_t = 0.0
        self.alpha_t = 0.0
        self.min_strain_c = 0.0
        self.end_strain_c = 0.0
        self.unload_slope_c = 0.0
        self.min_strain_t = 0.0
        self.end_strain_t = 0.0
        self.unload_slope_t = 0.0
        self.s2_epsmin_c = 0.0
        self.s2_epsmax_c = 0.0
        self.s2_epspl_c = 0.0
        self.s2_epss0_c = 0.0
        self.s2_sigs0_c = 0.0
        self.s2_epsr_c = 0.0
        self.s2_sigr_c = 0.0
        self.s2_kon_c = 0
        self.s2_epsmin_t = 0.0
        self.s2_epsmax_t = 0.0
        self.s2_epspl_t = 0.0
        self.s2_epss0_t = 0.0
        self.s2_sigs0_t = 0.0
        self.s2_epsr_t = 0.0
        self.s2_sigr_t = 0.0
        self.s2_kon_t = 0
        self.c2_ecmin_c = 0.0
        self.c2_dept_c = 0.0
        self.c2_ecmin_t = 0.0
        self.c2_dept_t = 0.0
        self.wall_history = WallMaterialHistory()
        self.min_max = None
        self.coupled_force = None
        self.bearing_history = []
        self.actuator_control_strain = 0.0
        self.gate_gap = None
        self.component = []
        self.gnl_beam = []
        self.py_macro = []
        self.ratchet = None
        self.retain_trial_tangent = False
        self.retain_trial_response = False
        self.fsam = []
        self.fsam_components = None
        self.bilin_history = []
        self.mod_imk_pinching = []
        self.mod_imk_pinching_has_commit = False
        self.imk_peak_history = []
        self.imk_peak_has_commit = False
        self.bilin_has_commit = False
        self.hysteretic_c = HystereticHistory()
        self.hysteretic_t = HystereticHistory()
        self.has_py_tz_qz = False
        self.py_simple3 = []
        self.liquefied_spring = []
        self.py_tz_qz = PyTzQzState()
        self.damping_tangent = 0.0
        self.coulomb_flips = 0
        self.vd_vel_c = 0.0
        self.vd_pugr_c = 0.0
        self.vd_nugr_c = 0.0
        self.vd_vel_t = 0.0
        self.vd_pugr_t = 0.0
        self.vd_nugr_t = 0.0
        self.fatigue = FatigueHistory()
        self.components = Self.Components()
        self.material_type = UniMaterialTypeTag.Elastic
        self.descendants = 0
        self.series_input = SeriesComponentHistory(0.0, 0.0, 0.0)
        self.initial_strain_offset = 0.0
        self.multiplier = 1.0
        self.penalty_add_stress = False
        self.multilinear = MultilinearHistory()
        self.gng = []
        self.fracture = []
        self.ductile_fracture = []
        self.uniaxial_j2 = []
        self.continuum_j2 = []
        self.sitc = []
        self.elastic_thermal = []
        self.origin_centered = []
        self.gap_history = []
        self.concrete04 = []
        self.concrete02_thermal = []
        self.concrete06 = []
        self.steel4 = []
        self.steel02_fatigue = []
        self.thermal_steel = []
        self.concrete07 = []
        self.steel_brb = []
        self.steel_mp = []
        self.bouc_wen = []
        self.trilin = []
        self.axial_spring = []
        self.concrete_d = []
        self.concrete_beta = []
        self.uvc_uniaxial = []
        self.py_ucla = []
        self.steel2 = []
        self.steel03 = []
        self.steel_z01 = []
        self.concrete_z01 = []
        self.td_concrete = []
        self.creep_wrapper = []
        self.concrete_zbh = []
        self.resilience_low = []
        self.resilience_hr = []
        self.asd_sma = []
        self.kikuchi_aiken = []
        self.ecc01 = []
        self.spsw02 = []
        self.frcc = []
        self.asd_concrete_1d = []
        self.limit_state = []
        self.pinching_limit_state = []
        self.asd_steel_1d = []
        self.asd_steel_buckling = []
        self.gmg_cyclic_concrete = []
        self.asd_steel_slip = None
        self.oo_hysteretic = []
        self.sl_model = []
        self.masonry = []
        self.dowel_type = []
        self.frp_confined_concrete02 = []
        self.dodd_restr = []
        self.steel_drc = []
        self.dodd_restrepo = []
        self.snap_bilinear = []
        self.snap_cyclic = []
        self.smooth_ps_concrete = []
        self.saws = []
        self.bond_sp01 = []
        self.steel_fracture_di = []
        self.self_centering = []
        self.hysteretic_sm = []
        self.imk = []
        self.pinching4 = []
        self.reinforcing_steel = []

    def __init__(out self, mat_def: UniMaterialDefinition):
        self.trial_only = False
        self.point_kind = UniPointKind.Unclassified
        self.response_energy = 0.0
        self.eps_c = 0.0
        self.sig_c = 0.0
        self.eps_p_c = 0.0
        self.alpha_c = 0.0
        self.eps_t = 0.0
        self.sig_t = 0.0
        self.eps_p_t = 0.0
        self.alpha_t = 0.0
        self.min_strain_c = 0.0
        self.end_strain_c = 0.0
        self.unload_slope_c = 0.0
        self.min_strain_t = 0.0
        self.end_strain_t = 0.0
        self.unload_slope_t = 0.0

        self.s2_epsmin_c = 0.0
        self.s2_epsmax_c = 0.0
        self.s2_epspl_c = 0.0
        self.s2_epss0_c = 0.0
        self.s2_sigs0_c = 0.0
        self.s2_epsr_c = 0.0
        self.s2_sigr_c = 0.0
        self.s2_kon_c = 0
        self.s2_epsmin_t = 0.0
        self.s2_epsmax_t = 0.0
        self.s2_epspl_t = 0.0
        self.s2_epss0_t = 0.0
        self.s2_sigs0_t = 0.0
        self.s2_epsr_t = 0.0
        self.s2_sigr_t = 0.0
        self.s2_kon_t = 0

        self.c2_ecmin_c = 0.0
        self.c2_dept_c = 0.0
        self.c2_ecmin_t = 0.0
        self.c2_dept_t = 0.0
        self.wall_history = WallMaterialHistory()
        self.min_max = None
        self.coupled_force = None
        self.bearing_history = []
        self.actuator_control_strain = 0.0
        self.gate_gap = None
        self.component = []
        self.gnl_beam = []
        self.py_macro = []
        self.ratchet = None
        self.fsam = []
        self.fsam_components = None
        self.bilin_history = []
        self.mod_imk_pinching = []
        self.mod_imk_pinching_has_commit = False
        self.imk_peak_history = []
        self.imk_peak_has_commit = False
        self.bilin_has_commit = False
        self.hysteretic_c = HystereticHistory()
        self.hysteretic_t = HystereticHistory()

        if mat_def.mat_type == UniMaterialTypeTag.Bilin:
            # Committed and trial histories are allocated only for Bilin.
            self.bilin_history.append(BilinHistory())
            self.bilin_history.append(BilinHistory())
        if mat_def.mat_type == UniMaterialTypeTag.ModIMKPinching:
            var history = ModIMKPinchingHistory(
                ModIMKPinchingParameters(mat_def.parameters.value()[])
            )
            self.mod_imk_pinching = [history, history]
        if mat_def.mat_type == UniMaterialTypeTag.ModIMKPeakOriented:
            self.imk_peak_history = [
                IMKPeakHistory(mat_def.imk_peak),
                IMKPeakHistory(mat_def.imk_peak),
            ]

        self.has_py_tz_qz = False
        self.py_simple3 = []
        self.liquefied_spring = []
        self.py_tz_qz = PyTzQzState()

        self.damping_tangent = 0.0
        self.coulomb_flips = 0
        self.vd_vel_c = 0.0
        self.vd_pugr_c = 0.0
        self.vd_nugr_c = 0.0
        self.vd_vel_t = 0.0
        self.vd_pugr_t = 0.0
        self.vd_nugr_t = 0.0
        self.fatigue = FatigueHistory()
        self.components = Self.Components()
        self.material_type = mat_def.mat_type
        self.descendants = 0
        self.series_input = SeriesComponentHistory(0.0, 0.0, 0.0)
        self.initial_strain_offset = 0.0
        self.multiplier = 1.0
        self.penalty_add_stress = False
        self.multilinear = MultilinearHistory()
        self.gng = []
        self.fracture = []
        self.ductile_fracture = []
        self.uniaxial_j2 = []
        self.continuum_j2 = []
        self.sitc = []
        self.elastic_thermal = []
        self.origin_centered = []
        self.gap_history = []
        self.concrete04 = []
        self.concrete02_thermal = []
        self.concrete06 = []
        self.steel4 = []
        self.steel02_fatigue = []
        self.thermal_steel = []
        self.concrete07 = []
        self.steel_brb = []
        self.steel_mp = []
        self.bouc_wen = []
        self.trilin = []
        self.axial_spring = []
        self.concrete_d = []
        self.concrete_beta = []
        self.uvc_uniaxial = []
        self.py_ucla = []
        self.steel2 = []
        self.steel03 = []
        self.steel_z01 = []
        self.concrete_z01 = []
        self.td_concrete = []
        self.creep_wrapper = []
        self.concrete_zbh = []
        self.resilience_low = []
        self.resilience_hr = []
        self.asd_sma = []
        self.kikuchi_aiken = []
        self.ecc01 = []
        self.spsw02 = []
        self.frcc = []
        self.asd_concrete_1d = []
        self.limit_state = []
        self.pinching_limit_state = []
        self.asd_steel_1d = []
        self.asd_steel_buckling = []
        self.gmg_cyclic_concrete = []
        self.asd_steel_slip = None
        self.oo_hysteretic = []
        self.sl_model = []
        self.masonry = []
        self.dowel_type = []
        self.frp_confined_concrete02 = []
        self.dodd_restr = []
        self.steel_drc = []
        self.dodd_restrepo = []
        self.snap_bilinear = []
        self.snap_cyclic = []
        self.smooth_ps_concrete = []
        self.saws = []
        self.bond_sp01 = []
        self.steel_fracture_di = []
        self.self_centering = []
        self.hysteretic_sm = []
        self.imk = []
        self.pinching4 = []
        self.reinforcing_steel = []
        self.fatigue.params = mat_def.fatigue
        if (
            mat_def.mat_type == UniMaterialTypeTag.IMKBilin
            or mat_def.mat_type == UniMaterialTypeTag.IMKPinching
            or mat_def.mat_type == UniMaterialTypeTag.IMKPeakOriented
        ):
            self.imk.append(IMKHistory(mat_def.parameters.value()[]))
        if mat_def.mat_type == UniMaterialTypeTag.HystereticSM:
            self.hysteretic_sm.append(HystereticSMHistory(mat_def.parameters.value()[]))
        if mat_def.mat_type == UniMaterialTypeTag.SelfCentering:
            var history = SelfCenteringHistory(mat_def.p0, mat_def.p2, mat_def.p3)
            self.self_centering = [history, history]
        if mat_def.mat_type in [
            UniMaterialTypeTag.Steel02Thermal,
            UniMaterialTypeTag.SteelECThermal,
            UniMaterialTypeTag.StainlessECThermal,
        ]:
            self.thermal_steel = [ThermalSteelHistory(mat_def)]
            if mat_def.mat_type == UniMaterialTypeTag.Steel02Thermal:
                self.s2_epsmax_c = mat_def.p0 / mat_def.p1
                self.s2_epsmin_c = -self.s2_epsmax_c
                self.eps_c = mat_def.p10 / mat_def.p1
                self.sig_c = mat_def.p10
            elif mat_def.mat_type == UniMaterialTypeTag.StainlessECThermal:
                self.eps_c = self.thermal_steel[0].initial_strain
                self.sig_c = mat_def.p10
        if mat_def.mat_type == UniMaterialTypeTag.Cast:
            self.s2_epsmax_c = mat_def.p0 / mat_def.p1
            self.s2_epsmin_c = -self.s2_epsmax_c
        if mat_def.mat_type == UniMaterialTypeTag.Steel02Fatigue:
            ref fatigue_params = mat_def.parameters.value()[]
            self.steel02_fatigue.append(
                Steel02FatigueHistory(
                    fatigue_params[0],
                    fatigue_params[1],
                    fatigue_params[2],
                    fatigue_params[3],
                    fatigue_params[4],
                )
            )
        if mat_def.mat_type == UniMaterialTypeTag.Concrete07:
            var history = Concrete07History(mat_def.p2)
            self.concrete07 = [history, history]
        if mat_def.mat_type == UniMaterialTypeTag.SteelBRB:
            var history = SteelBRBHistory(0.0, 0.0)
            self.steel_brb = [history, history]
        if mat_def.mat_type == UniMaterialTypeTag.SteelMP:
            var history = SteelMPHistory(mat_def.p0 / mat_def.p1)
            self.steel_mp = [history, history]
        if mat_def.mat_type in [
            UniMaterialTypeTag.BoucWen,
            UniMaterialTypeTag.BoucWenOriginal,
            UniMaterialTypeTag.BWBN,
            UniMaterialTypeTag.DegradingPinchedBW,
            UniMaterialTypeTag.BoucWenInfill,
        ]:
            var history = BoucWenHistory(0.0, 0.0, 0.0)
            self.bouc_wen = [history, history]
        if mat_def.mat_type == UniMaterialTypeTag.ConcreteZBH:
            self.concrete_zbh = [ConcreteZBHHistory(mat_def.parameters.value()[], Int(mat_def.p1))]
        if mat_def.mat_type == UniMaterialTypeTag.TDConcrete:
            self.td_concrete = [TDConcreteHistory(mat_def.p0)]
        if mat_def.mat_type == UniMaterialTypeTag.CreepWrapper:
            self.creep_wrapper = [CreepWrapperHistory(mat_def.p1 != 0.0)]
        if mat_def.mat_type == UniMaterialTypeTag.PyUCLA:
            self.py_ucla = [PyUCLAHistory(), PyUCLAHistory()]
        if mat_def.mat_type == UniMaterialTypeTag.Steel2:
            var history = Steel2History(mat_def.p0, mat_def.p1)
            self.steel2 = [history, history]
            self.eps_c = mat_def.p10 / mat_def.p1
            self.eps_t = self.eps_c
            self.sig_c = mat_def.p10
            self.sig_t = self.sig_c
        if mat_def.mat_type == UniMaterialTypeTag.Steel03:
            var history = Steel03History(mat_def)
            self.steel03 = [history, history]
        if mat_def.mat_type == UniMaterialTypeTag.ResilienceLow:
            var history = ResilienceLowHistory(mat_def.p1, mat_def.p2)
            self.resilience_low = [history, history]
        if mat_def.mat_type == UniMaterialTypeTag.ResilienceHR:
            var history = ResilienceHRHistory(mat_def.p2, mat_def.p3)
            self.resilience_hr = [history, history]
        if mat_def.mat_type == UniMaterialTypeTag.ASDSMA3K:
            var history = ASDSMAHistory(mat_def.p0, mat_def.p3, mat_def.p4)
            self.asd_sma = [history, history]
        if mat_def.mat_type in [
            UniMaterialTypeTag.KikuchiAikenHDR,
            UniMaterialTypeTag.KikuchiAikenLRB,
        ]:
            self.kikuchi_aiken = [KikuchiAikenHistory()]
        if mat_def.mat_type == UniMaterialTypeTag.ECC01:
            self.ecc01 = [ECC01History(), ECC01History()]
        if mat_def.mat_type == UniMaterialTypeTag.SPSW02:
            self.spsw02 = [SPSW02History(mat_def)]
        if mat_def.mat_type == UniMaterialTypeTag.FRCC:
            self.frcc = [FRCCHistory(mat_def)]
        if mat_def.mat_type == UniMaterialTypeTag.ASDConcrete1D:
            self.asd_concrete_1d = [ASDConcrete1DHistory(mat_def.p0, mat_def.parameters.value()[])]
        if mat_def.mat_type == UniMaterialTypeTag.LimitState:
            self.limit_state = [
                LimitStateHistory(
                    mat_def.hysteretic,
                    mat_def.p0 == 1.0,
                    mat_def.p4 == 2.0,
                    mat_def.parameters.value()[][6],
                )
            ]
        if mat_def.mat_type == UniMaterialTypeTag.PinchingLimitState:
            self.pinching_limit_state = [
                PinchingLimitStateHistory(mat_def.p0, mat_def.parameters.value()[])
            ]
        if mat_def.mat_type == UniMaterialTypeTag.ASDSteel1D:
            self.asd_steel_1d = [ASDSteel1DHistory(mat_def.p0, mat_def.parameters.value()[])]
            ref asd_values = mat_def.parameters.value()[]
            if len(asd_values) >= 15 and asd_values[11] > 0.0:
                self.asd_steel_buckling = [ASDSteel1DBucklingHistory(mat_def.p0, asd_values)]
                self.asd_steel_1d[0].element_length = asd_values[11]
        if mat_def.mat_type == UniMaterialTypeTag.GMGCyclicReinforcedConcrete:
            self.gmg_cyclic_concrete = [GMGConcreteHistory(mat_def.parameters.value()[])]
        if mat_def.mat_type == UniMaterialTypeTag.OOHysteretic:
            self.oo_hysteretic = [
                OOHystereticHistory(mat_def.parameters.value()[], mat_def.p1, mat_def.p2)
            ]
        if mat_def.mat_type == UniMaterialTypeTag.SLModel:
            self.sl_model = [SLModelHistory(mat_def.parameters.value()[])]
        if mat_def.mat_type == UniMaterialTypeTag.Masonry:
            self.masonry = [MasonryHistory(mat_def.parameters.value()[], mat_def.p1 != 0.0)]
        if mat_def.mat_type == UniMaterialTypeTag.DowelType:
            self.dowel_type = [DowelTypeHistory(Int(mat_def.p1), mat_def.parameters.value()[])]
        if mat_def.mat_type == UniMaterialTypeTag.FRPConfinedConcrete02:
            self.frp_confined_concrete02 = [
                FRPConfinedConcrete02History(mat_def.parameters.value()[])
            ]
        if mat_def.mat_type == UniMaterialTypeTag.DoddRestr:
            self.dodd_restr = [DoddRestrHistory(mat_def.p0)]
        if mat_def.mat_type == UniMaterialTypeTag.SteelDRC:
            self.steel_drc = [SteelDRCHistory(mat_def.parameters.value()[])]
        if mat_def.mat_type == UniMaterialTypeTag.DoddRestrepo:
            self.dodd_restrepo = [DoddRestrepoHistory(mat_def)]
        if mat_def.mat_type == UniMaterialTypeTag.SnapBilinear:
            self.snap_bilinear = [SnapBilinearHistory(mat_def)]
        if mat_def.mat_type == UniMaterialTypeTag.SnapCyclic:
            self.snap_cyclic = [SnapCyclicHistory(mat_def)]
            if Int(mat_def.p1) == CLOUGH_HENRY:
                self.tangent_t = 0.0
                self.tangent_c = 0.0
        if mat_def.mat_type == UniMaterialTypeTag.SmoothPSConcrete:
            var history = SmoothPSConcreteHistory(mat_def.p0)
            self.smooth_ps_concrete = [history, history]
        if mat_def.mat_type == UniMaterialTypeTag.SAWS:
            self.saws = [SAWSHistory(), SAWSHistory()]
        if mat_def.mat_type == UniMaterialTypeTag.BondSP01:
            self.bond_sp01 = [BondSP01History(), BondSP01History()]
        if mat_def.mat_type == UniMaterialTypeTag.SteelFractureDI:
            self.steel_fracture_di = [SteelFractureDIHistory(), SteelFractureDIHistory()]
            self.s2_epsmax_c = mat_def.p0 / mat_def.p2
            self.s2_epsmin_c = -mat_def.p1 / mat_def.p2
            self.s2_epsmax_t = self.s2_epsmax_c
            self.s2_epsmin_t = self.s2_epsmin_c
        if mat_def.mat_type == UniMaterialTypeTag.UVCUniaxial:
            self.uvc_uniaxial = [UVCUniaxialHistory(), UVCUniaxialHistory()]
        if mat_def.mat_type == UniMaterialTypeTag.ConcretewBeta:
            self.concrete_beta = [ConcreteBetaHistory(), ConcreteBetaHistory()]
        if mat_def.mat_type in [UniMaterialTypeTag.SteelZ01, UniMaterialTypeTag.TendonL01]:
            self.steel_z01.append(SteelZ01State(mat_def.p1))
        if mat_def.mat_type in [UniMaterialTypeTag.ConcreteZ01, UniMaterialTypeTag.ConcreteL01]:
            self.concrete_z01.append(ConcreteZ01State(concrete_z01_parameters(mat_def)))
        if mat_def.mat_type == UniMaterialTypeTag.ConcreteD:
            self.concrete_d = [ConcreteDHistory(), ConcreteDHistory()]
        if mat_def.mat_type == UniMaterialTypeTag.AxialSpring:
            self.axial_spring.append(AxialSpringHistory())
        if mat_def.mat_type == UniMaterialTypeTag.TrilinWP:
            self.trilin.append(TrilinWPEnvelope(mat_def.hysteretic))
        if mat_def.mat_type == UniMaterialTypeTag.Steel4:
            var history = Steel4History(mat_def.parameters.value()[])
            self.eps_t = history.committed.point.strain
            self.eps_c = self.eps_t
            self.sig_t = history.committed.point.stress
            self.sig_c = self.sig_t
            self.steel4.append(history^)
        if mat_def.mat_type == UniMaterialTypeTag.Concrete06:
            var history = Concrete06History(mat_def)
            self.concrete06 = [history, history]
        if mat_def.mat_type in [
            UniMaterialTypeTag.Concrete02Thermal,
            UniMaterialTypeTag.ConcreteECThermal,
        ]:
            self.concrete02_thermal = [
                Concrete02ThermalHistory(mat_def.p0, mat_def.p1, mat_def.p2, mat_def.p3, mat_def.p6)
            ]
        if mat_def.mat_type == UniMaterialTypeTag.Concrete04:
            var history = Concrete04History(mat_def.p3, mat_def.p4 > 0.0)
            self.concrete04 = [history, history]
        if mat_def.mat_type == UniMaterialTypeTag.ReinforcingSteel:
            self.reinforcing_steel.append(ReinforcingSteelHistory(mat_def.parameters.value()[]))
        if mat_def.mat_type == UniMaterialTypeTag.BarSlip:
            self.pinching4.append(
                Pinching4History(mat_def.parameters.value()[], False, Int(mat_def.p2))
            )
        if mat_def.mat_type in [UniMaterialTypeTag.Pinching4, UniMaterialTypeTag.ShearPanel]:
            self.pinching4.append(Pinching4History(mat_def.parameters.value()[], mat_def.p1 != 0.0))
        if mat_def.mat_type == UniMaterialTypeTag.MultiLinear:
            self.multilinear = MultilinearHistory(mat_def.points.value()[])
        elif mat_def.mat_type == UniMaterialTypeTag.ElasticMultiLinear:
            self.multilinear.trial_segment = Int(mat_def.p2)

        var tangent = (
            0.0 if mat_def.mat_type == UniMaterialTypeTag.Bilin
            or mat_def.mat_type == UniMaterialTypeTag.SteelBRB else uni_mat_initial_tangent(mat_def)
        )
        self.tangent_c = tangent
        self.tangent_t = 0.0 if mat_def.mat_type == UniMaterialTypeTag.ConcreteD else tangent
        if mat_def.mat_type in [
            UniMaterialTypeTag.ResilienceHR,
            UniMaterialTypeTag.ConcreteSakaiKawashima,
            UniMaterialTypeTag.SLModel,
        ]:
            self.tangent_c = 0.0
            self.tangent_t = 0.0
        self.fatigue.initial_tangent = tangent
        self.retain_trial_tangent = (
            mat_def.mat_type == UniMaterialTypeTag.Hysteretic
            or mat_def.mat_type == UniMaterialTypeTag.TrilinWP
            or mat_def.mat_type == UniMaterialTypeTag.IMKBilin
            or mat_def.mat_type == UniMaterialTypeTag.IMKPinching
            or mat_def.mat_type == UniMaterialTypeTag.IMKPeakOriented
            or mat_def.mat_type == UniMaterialTypeTag.HystereticSM
            or mat_def.mat_type == UniMaterialTypeTag.ElasticPP
            or mat_def.mat_type == UniMaterialTypeTag.Pinching4
            or mat_def.mat_type == UniMaterialTypeTag.ASDConcrete1D
            or mat_def.mat_type == UniMaterialTypeTag.LimitState
            or mat_def.mat_type == UniMaterialTypeTag.PinchingLimitState
            or mat_def.mat_type == UniMaterialTypeTag.ASDSteel1D
            or mat_def.mat_type == UniMaterialTypeTag.OOHysteretic
            or mat_def.mat_type == UniMaterialTypeTag.ShearPanel
            or mat_def.mat_type == UniMaterialTypeTag.ImpactMaterial
            or mat_def.mat_type == UniMaterialTypeTag.HyperbolicGapMaterial
            or mat_def.mat_type == UniMaterialTypeTag.BarSlip
        )
        self.retain_trial_response = (
            mat_def.mat_type == UniMaterialTypeTag.ElasticBilin
            or mat_def.mat_type == UniMaterialTypeTag.SteelBRB
            or mat_def.mat_type == UniMaterialTypeTag.BoucWen
            or mat_def.mat_type == UniMaterialTypeTag.BoucWenOriginal
            or mat_def.mat_type == UniMaterialTypeTag.BWBN
            or mat_def.mat_type == UniMaterialTypeTag.DegradingPinchedBW
            or mat_def.mat_type == UniMaterialTypeTag.BoucWenInfill
            or mat_def.mat_type == UniMaterialTypeTag.SMA
            or mat_def.mat_type == UniMaterialTypeTag.Hardening
            or mat_def.mat_type == UniMaterialTypeTag.InitStrain
            or mat_def.mat_type == UniMaterialTypeTag.HookGap
            or mat_def.mat_type == UniMaterialTypeTag.ElasticPowerFunc
            or mat_def.mat_type == UniMaterialTypeTag.Elastic2
            or mat_def.mat_type == UniMaterialTypeTag.Cable
            or mat_def.mat_type == UniMaterialTypeTag.FlagShape
            or mat_def.mat_type == UniMaterialTypeTag.PathIndependent
            or mat_def.mat_type == UniMaterialTypeTag.UniaxialJ2Plasticity
            or mat_def.mat_type == UniMaterialTypeTag.ElasticMultiLinear
        )
        if mat_def.mat_type == UniMaterialTypeTag.ElasticBilin and mat_def.p2 == 0.0:
            self.tangent_t = mat_def.p1
        if mat_def.mat_type == UniMaterialTypeTag.Concrete01WithSITC:
            self.sitc = [SITCBranch(0.0, 0), SITCBranch(0.0, 0)]
            self.unload_slope_c = tangent
            self.unload_slope_t = tangent
        if mat_def.mat_type == UniMaterialTypeTag.ContinuumJ2:
            self.continuum_j2 = [ContinuumJ2History(), ContinuumJ2History()]
        if mat_def.mat_type == UniMaterialTypeTag.UniaxialJ2Plasticity:
            self.uniaxial_j2 = [UniaxialJ2History(0.0, 0.0, 0.0), UniaxialJ2History(0.0, 0.0, 0.0)]
        if mat_def.mat_type == UniMaterialTypeTag.HystereticPoly:
            self.tangent_c = mat_def.p9
            self.tangent_t = mat_def.p9
        if mat_def.mat_type == UniMaterialTypeTag.SimpleFracture:
            self.fracture = [SimpleFractureHistory()]
        if mat_def.mat_type == UniMaterialTypeTag.DuctileFracture:
            self.ductile_fracture = [
                DuctileFractureHistory(mat_def.parameters.value()[], mat_def.p0)
            ]
        if mat_def.mat_type == UniMaterialTypeTag.GNG:
            self.gng = [GNGHistory(mat_def.p0, mat_def.p1, mat_def.p2, mat_def.p3)]
        if mat_def.mat_type == UniMaterialTypeTag.ElasticThermal:
            self.elastic_thermal = [ElasticThermalHistory(mat_def.p0, mat_def.p3, mat_def.p2)]
            self.damping_tangent = mat_def.p2
        if mat_def.mat_type == UniMaterialTypeTag.OriginCentered:
            self.origin_centered = [OriginCenteredExtremes(), OriginCenteredExtremes()]
        if mat_def.mat_type == UniMaterialTypeTag.Multiplier:
            self.multiplier = mat_def.p1
        if mat_def.mat_type == UniMaterialTypeTag.Penalty:
            self.multiplier = mat_def.p1
            self.penalty_add_stress = mat_def.p2 != 0.0
        if mat_def.mat_type == UniMaterialTypeTag.Elastic2:
            self.initial_strain_offset = 99999.99
        if mat_def.mat_type == UniMaterialTypeTag.HookGap:
            var response = hook_gap_response(mat_def.p0, mat_def.p1, mat_def.p2, 0.0)
            self.sig_t = response[0]
            self.tangent_t = response[1]
        if mat_def.mat_type == UniMaterialTypeTag.ElasticPPGap:
            var history = ElasticPPGapHistory(mat_def.elastic_pp_gap_params())
            var response = history.evaluate(0.0)
            self.gap_history.append(history)
            self.sig_c = response[0]
            self.sig_t = response[0]
            self.tangent_c = response[1]
            self.tangent_t = response[1]
        if mat_def.mat_type == UniMaterialTypeTag.Ratchet:
            self.ratchet = RatchetHistory(mat_def.ratchet_params())
            self.tangent_t = mat_def.p0
            self.tangent_c = mat_def.p0
        if mat_def.strain_limits:
            self.min_max = MinMaxHistory(mat_def.strain_limits.value(), tangent)

        if mat_def.mat_type == UniMaterialTypeTag.ConcreteCM:
            self.wall_history.concrete = [ConcreteCMHistory(), ConcreteCMHistory()]
        if mat_def.mat_type == UniMaterialTypeTag.SteelMPF:
            self.wall_history.steel = [SteelMPFHistory(), SteelMPFHistory()]

        if (
            mat_def.mat_type == UniMaterialTypeTag.Concrete01
            or mat_def.mat_type == UniMaterialTypeTag.ConfinedConcrete01
            or mat_def.mat_type == UniMaterialTypeTag.Steel01Thermal
        ):
            self.unload_slope_c = tangent
            self.unload_slope_t = tangent

        if (
            mat_def.mat_type == UniMaterialTypeTag.Steel02
            or mat_def.mat_type == UniMaterialTypeTag.Steel02Fatigue
        ):
            var Fy = mat_def.p0
            var E0 = mat_def.p1
            var epsy = Fy / E0
            self.s2_epsmax_c = epsy
            self.s2_epsmax_t = epsy
            self.s2_epsmin_c = -epsy
            self.s2_epsmin_t = -epsy
            var sigini = mat_def.p10
            if sigini != 0.0:
                var epsini = sigini / E0
                self.eps_c = epsini
                self.eps_t = epsini
                self.sig_c = sigini
                self.sig_t = sigini

        if mat_def.mat_type == UniMaterialTypeTag.PySimple3:
            self.py_simple3 = [PySimple3Point(), PySimple3Point()]
        if (
            mat_def.mat_type == UniMaterialTypeTag.PySimple1
            or mat_def.mat_type == UniMaterialTypeTag.PySimple2
            or mat_def.mat_type == UniMaterialTypeTag.PyLiq1
        ):
            self.has_py_tz_qz = True
            var t0 = py_simple1_init_state(
                mat_def.p0,
                mat_def.p1,
                mat_def.p2,
                mat_def.p3,
                mat_def.p4,
                self.py_tz_qz,
                mat_def.mat_type == UniMaterialTypeTag.PySimple2,
            )
            self.tangent_c = t0
            self.tangent_t = t0
        elif (
            mat_def.mat_type == UniMaterialTypeTag.TzSimple1
            or mat_def.mat_type == UniMaterialTypeTag.TzSimple2
            or mat_def.mat_type == UniMaterialTypeTag.TzLiq1
        ):
            self.has_py_tz_qz = True
            var t0 = tz_simple1_init_state(
                mat_def.p0,
                mat_def.p1,
                mat_def.p2,
                mat_def.p4 if mat_def.mat_type == UniMaterialTypeTag.TzLiq1 else mat_def.p3,
                self.py_tz_qz,
                mat_def.mat_type == UniMaterialTypeTag.TzSimple2,
            )
            self.tangent_c = t0
            self.tangent_t = t0
        elif (
            mat_def.mat_type == UniMaterialTypeTag.QzSimple1
            or mat_def.mat_type == UniMaterialTypeTag.QzSimple2
            or mat_def.mat_type == UniMaterialTypeTag.QzLiq1
        ):
            self.has_py_tz_qz = True
            var t0 = qz_simple1_init_state(
                mat_def.p0,
                mat_def.p1,
                mat_def.p2,
                mat_def.p3,
                mat_def.p4,
                self.py_tz_qz,
                mat_def.mat_type == UniMaterialTypeTag.QzSimple2,
            )
            self.tangent_c = t0
            self.tangent_t = t0
        if (
            mat_def.mat_type == UniMaterialTypeTag.PyLiq1
            or mat_def.mat_type == UniMaterialTypeTag.TzLiq1
            or mat_def.mat_type == UniMaterialTypeTag.QzLiq1
        ):
            self.liquefied_spring = [LiquefiedSpringHistory(self.tangent_t, mat_def.p1)]

        comptime if Self.Components != Bool:
            var components = rebind[Optional[ArcPointer[List[ParallelComponent]]]](
                mat_def.components
            )
            if components:
                ref definitions = components.value()[]
                var states = List[UniMaterialLeafState](capacity=len(definitions))
                for i in range(len(definitions)):
                    var child = UniMaterialLeafState(definitions[i].definition)
                    child.descendants = definitions[i].descendants
                    if (
                        child.material_type == UniMaterialTypeTag.ASDSteel1D
                        and child.descendants > 0
                    ):
                        child.asd_steel_slip = components
                    states.append(child^)
                # Component definitions are stored in preorder. Initialize the
                # response of each parent after its children.
                for i in range(len(definitions) - 1, -1, -1):
                    var end = i + 1 + definitions[i].descendants
                    if end > i + 1:
                        var parent = states[i]
                        initialize_composite_response(
                            definitions[i].definition.params(),
                            parent,
                            definitions,
                            states,
                            i + 1,
                            end,
                        )
                        states[i] = parent^
                initialize_composite_response(
                    mat_def.params(), self, definitions, states, 0, len(definitions)
                )
                self.components = rebind_var[Self.Components](Optional(states^))
                if self.material_type == UniMaterialTypeTag.ASDSteel1D:
                    self.asd_steel_slip = components^

    def initialize_composite_response(
        mut self,
        definitions: List[ParallelComponent],
        states: List[UniMaterialPointState[Bool]],
        start: Int,
        end: Int,
    ):
        if self.material_type == UniMaterialTypeTag.Parallel:
            var i = start
            while i < end:
                self.sig_t += definitions[i].factor * states[i].sig_t
                i += definitions[i].descendants + 1
        elif self.material_type == UniMaterialTypeTag.TensionOnly:
            self.sync_tension_only(states[start].tension_only_response())
        self.sig_c = self.sig_t
        self.eps_c = self.eps_t
        self.tangent_c = self.tangent_t

    def tension_only_response(self) -> Tuple[Float64, Float64, Float64]:
        var scale = 1.0e-4 if self.sig_t < 0.0 else 1.0
        return (self.eps_t, scale * self.sig_t, scale * self.tangent_t)

    def sync_tension_only(mut self, response: Tuple[Float64, Float64, Float64]):
        self.eps_t = response[0]
        self.sig_t = response[1]
        self.tangent_t = response[2]

    def __init__(out self, *, copy: Self):
        self = Self()
        self.copy_from(copy)

    def copy_from(mut self, existing: Self):
        """Update a rollback snapshot, reusing storage for fixed material histories."""
        self.trial_only = existing.trial_only
        self.point_kind = existing.point_kind
        self.response_energy = existing.response_energy
        self.eps_c = existing.eps_c
        self.sig_c = existing.sig_c
        self.tangent_c = existing.tangent_c
        self.eps_p_c = existing.eps_p_c
        self.alpha_c = existing.alpha_c
        self.eps_t = existing.eps_t
        self.sig_t = existing.sig_t
        self.tangent_t = existing.tangent_t
        self.eps_p_t = existing.eps_p_t
        self.alpha_t = existing.alpha_t
        self.min_strain_c = existing.min_strain_c
        self.end_strain_c = existing.end_strain_c
        self.unload_slope_c = existing.unload_slope_c
        self.min_strain_t = existing.min_strain_t
        self.end_strain_t = existing.end_strain_t
        self.unload_slope_t = existing.unload_slope_t
        self.s2_epsmin_c = existing.s2_epsmin_c
        self.s2_epsmax_c = existing.s2_epsmax_c
        self.s2_epspl_c = existing.s2_epspl_c
        self.s2_epss0_c = existing.s2_epss0_c
        self.s2_sigs0_c = existing.s2_sigs0_c
        self.s2_epsr_c = existing.s2_epsr_c
        self.s2_sigr_c = existing.s2_sigr_c
        self.s2_kon_c = existing.s2_kon_c
        self.s2_epsmin_t = existing.s2_epsmin_t
        self.s2_epsmax_t = existing.s2_epsmax_t
        self.s2_epspl_t = existing.s2_epspl_t
        self.s2_epss0_t = existing.s2_epss0_t
        self.s2_sigs0_t = existing.s2_sigs0_t
        self.s2_epsr_t = existing.s2_epsr_t
        self.s2_sigr_t = existing.s2_sigr_t
        self.s2_kon_t = existing.s2_kon_t
        self.c2_ecmin_c = existing.c2_ecmin_c
        self.c2_dept_c = existing.c2_dept_c
        self.c2_ecmin_t = existing.c2_ecmin_t
        self.c2_dept_t = existing.c2_dept_t
        if len(self.bilin_history) != len(existing.bilin_history):
            self.bilin_history = existing.bilin_history.copy()
        else:
            for i in range(len(self.bilin_history)):
                self.bilin_history[i] = existing.bilin_history[i]
        if len(self.mod_imk_pinching) != len(existing.mod_imk_pinching):
            self.mod_imk_pinching = existing.mod_imk_pinching.copy()
        else:
            for i in range(len(self.mod_imk_pinching)):
                self.mod_imk_pinching[i] = existing.mod_imk_pinching[i]
        self.mod_imk_pinching_has_commit = existing.mod_imk_pinching_has_commit
        if len(self.imk_peak_history) != len(existing.imk_peak_history):
            self.imk_peak_history = existing.imk_peak_history.copy()
        else:
            for i in range(len(self.imk_peak_history)):
                self.imk_peak_history[i] = existing.imk_peak_history[i]
        self.imk_peak_has_commit = existing.imk_peak_has_commit
        self.bilin_has_commit = existing.bilin_has_commit
        self.hysteretic_c = existing.hysteretic_c
        self.hysteretic_t = existing.hysteretic_t
        self.has_py_tz_qz = existing.has_py_tz_qz
        if len(self.liquefied_spring) != len(existing.liquefied_spring):
            self.liquefied_spring = existing.liquefied_spring.copy()
        elif len(self.liquefied_spring) > 0:
            self.liquefied_spring[0] = existing.liquefied_spring[0]
        if len(self.py_simple3) != len(existing.py_simple3):
            self.py_simple3 = existing.py_simple3.copy()
        elif len(self.py_simple3) > 0:
            self.py_simple3[0] = existing.py_simple3[0]
            self.py_simple3[1] = existing.py_simple3[1]
        self.py_tz_qz = existing.py_tz_qz
        self.damping_tangent = existing.damping_tangent
        self.coulomb_flips = existing.coulomb_flips
        self.vd_vel_c = existing.vd_vel_c
        self.vd_pugr_c = existing.vd_pugr_c
        self.vd_nugr_c = existing.vd_nugr_c
        self.vd_vel_t = existing.vd_vel_t
        self.vd_pugr_t = existing.vd_pugr_t
        self.vd_nugr_t = existing.vd_nugr_t
        self.fatigue = existing.fatigue
        self.components = existing.components.copy()
        self.material_type = existing.material_type
        self.descendants = existing.descendants
        self.series_input = existing.series_input
        self.initial_strain_offset = existing.initial_strain_offset
        self.multiplier = existing.multiplier
        self.penalty_add_stress = existing.penalty_add_stress
        self.multilinear = existing.multilinear
        if len(self.imk) != len(existing.imk):
            self.imk = existing.imk.copy()
        else:
            for i in range(len(self.imk)):
                self.imk[i] = existing.imk[i]
        if len(self.hysteretic_sm) != len(existing.hysteretic_sm):
            self.hysteretic_sm = existing.hysteretic_sm.copy()
        else:
            for i in range(len(self.hysteretic_sm)):
                self.hysteretic_sm[i] = existing.hysteretic_sm[i]
        if len(self.self_centering) != len(existing.self_centering):
            self.self_centering = existing.self_centering.copy()
        else:
            for i in range(len(self.self_centering)):
                self.self_centering[i] = existing.self_centering[i]
        if len(self.thermal_steel) or len(existing.thermal_steel):
            self.thermal_steel = existing.thermal_steel.copy()
        if len(self.steel02_fatigue) != len(existing.steel02_fatigue):
            self.steel02_fatigue = existing.steel02_fatigue.copy()
        else:
            for i in range(len(self.steel02_fatigue)):
                self.steel02_fatigue[i] = existing.steel02_fatigue[i]
        if len(self.concrete07) != len(existing.concrete07):
            self.concrete07 = existing.concrete07.copy()
        else:
            for i in range(len(self.concrete07)):
                self.concrete07[i] = existing.concrete07[i]
        if len(self.steel_brb) != len(existing.steel_brb):
            self.steel_brb = existing.steel_brb.copy()
        else:
            for i in range(len(self.steel_brb)):
                self.steel_brb[i] = existing.steel_brb[i]
        if len(self.steel_mp) != len(existing.steel_mp):
            self.steel_mp = existing.steel_mp.copy()
        else:
            for i in range(len(self.steel_mp)):
                self.steel_mp[i] = existing.steel_mp[i]
        if len(self.concrete_zbh) or len(existing.concrete_zbh):
            self.concrete_zbh = existing.concrete_zbh.copy()
        if len(self.td_concrete) or len(existing.td_concrete):
            self.td_concrete = existing.td_concrete.copy()
        if len(self.creep_wrapper) or len(existing.creep_wrapper):
            self.creep_wrapper = existing.creep_wrapper.copy()
        if len(self.py_ucla) != len(existing.py_ucla):
            self.py_ucla = existing.py_ucla.copy()
        elif len(self.py_ucla):
            self.py_ucla[0] = existing.py_ucla[0]
            self.py_ucla[1] = existing.py_ucla[1]
        if len(self.steel2) != len(existing.steel2):
            self.steel2 = existing.steel2.copy()
        elif len(self.steel2):
            self.steel2[0] = existing.steel2[0]
            self.steel2[1] = existing.steel2[1]
        self.steel_z01 = existing.steel_z01.copy()
        self.concrete_z01 = existing.concrete_z01.copy()
        if len(self.steel03) != len(existing.steel03):
            self.steel03 = existing.steel03.copy()
        elif len(self.steel03) != 0:
            self.steel03[0] = existing.steel03[0]
            self.steel03[1] = existing.steel03[1]
        if len(self.resilience_low) != len(existing.resilience_low):
            self.resilience_low = existing.resilience_low.copy()
        elif len(self.resilience_low) != 0:
            self.resilience_low[0] = existing.resilience_low[0]
            self.resilience_low[1] = existing.resilience_low[1]
        if len(self.resilience_hr) != len(existing.resilience_hr):
            self.resilience_hr = existing.resilience_hr.copy()
        elif len(self.resilience_hr) != 0:
            self.resilience_hr[0] = existing.resilience_hr[0]
            self.resilience_hr[1] = existing.resilience_hr[1]
        if len(self.asd_sma) != len(existing.asd_sma):
            self.asd_sma = existing.asd_sma.copy()
        elif len(self.asd_sma) != 0:
            self.asd_sma[0] = existing.asd_sma[0]
            self.asd_sma[1] = existing.asd_sma[1]
        if len(self.kikuchi_aiken) or len(existing.kikuchi_aiken):
            self.kikuchi_aiken = existing.kikuchi_aiken.copy()
        if len(self.ecc01) or len(existing.ecc01):
            self.ecc01 = existing.ecc01.copy()
        if len(self.spsw02) or len(existing.spsw02):
            self.spsw02 = existing.spsw02.copy()
        if len(self.frcc) or len(existing.frcc):
            self.frcc = existing.frcc.copy()
        if len(self.asd_concrete_1d) or len(existing.asd_concrete_1d):
            self.asd_concrete_1d = existing.asd_concrete_1d.copy()
        if len(self.limit_state) or len(existing.limit_state):
            self.limit_state = existing.limit_state.copy()
        if len(self.pinching_limit_state) or len(existing.pinching_limit_state):
            self.pinching_limit_state = existing.pinching_limit_state.copy()
        if len(self.asd_steel_1d) or len(existing.asd_steel_1d):
            self.asd_steel_1d = existing.asd_steel_1d.copy()
            self.asd_steel_buckling = existing.asd_steel_buckling.copy()
            self.asd_steel_slip = existing.asd_steel_slip
        if len(self.gmg_cyclic_concrete) or len(existing.gmg_cyclic_concrete):
            self.gmg_cyclic_concrete = existing.gmg_cyclic_concrete.copy()
        if len(self.oo_hysteretic) or len(existing.oo_hysteretic):
            self.oo_hysteretic = existing.oo_hysteretic.copy()
        if len(self.sl_model) or len(existing.sl_model):
            self.sl_model = existing.sl_model.copy()
        if len(self.masonry) or len(existing.masonry):
            self.masonry = existing.masonry.copy()
        if len(self.dowel_type) or len(existing.dowel_type):
            self.dowel_type = existing.dowel_type.copy()
        if len(self.frp_confined_concrete02) or len(existing.frp_confined_concrete02):
            self.frp_confined_concrete02 = existing.frp_confined_concrete02.copy()
        if len(self.dodd_restr) or len(existing.dodd_restr):
            self.dodd_restr = existing.dodd_restr.copy()
        if len(self.steel_drc) or len(existing.steel_drc):
            self.steel_drc = existing.steel_drc.copy()
        if len(self.dodd_restrepo) or len(existing.dodd_restrepo):
            self.dodd_restrepo = existing.dodd_restrepo.copy()
        if len(self.snap_bilinear) or len(existing.snap_bilinear):
            self.snap_bilinear = existing.snap_bilinear.copy()
        if len(self.snap_cyclic) or len(existing.snap_cyclic):
            self.snap_cyclic = existing.snap_cyclic.copy()
        if len(self.smooth_ps_concrete) or len(existing.smooth_ps_concrete):
            self.smooth_ps_concrete = existing.smooth_ps_concrete.copy()
        if len(self.saws) or len(existing.saws):
            self.saws = existing.saws.copy()
        if len(self.bond_sp01) or len(existing.bond_sp01):
            self.bond_sp01 = existing.bond_sp01.copy()
        if len(self.steel_fracture_di) != len(existing.steel_fracture_di):
            self.steel_fracture_di = existing.steel_fracture_di.copy()
        elif len(self.steel_fracture_di) != 0:
            self.steel_fracture_di[0] = existing.steel_fracture_di[0]
            self.steel_fracture_di[1] = existing.steel_fracture_di[1]
        if len(self.uvc_uniaxial) != len(existing.uvc_uniaxial):
            self.uvc_uniaxial = existing.uvc_uniaxial.copy()
        elif len(self.uvc_uniaxial) != 0:
            self.uvc_uniaxial[0] = existing.uvc_uniaxial[0]
            self.uvc_uniaxial[1] = existing.uvc_uniaxial[1]
        if len(self.concrete_beta) != len(existing.concrete_beta):
            self.concrete_beta = existing.concrete_beta.copy()
        elif len(self.concrete_beta) != 0:
            self.concrete_beta[0] = existing.concrete_beta[0]
            self.concrete_beta[1] = existing.concrete_beta[1]
        if len(self.concrete_d) != len(existing.concrete_d):
            self.concrete_d = existing.concrete_d.copy()
        elif len(self.concrete_d) != 0:
            self.concrete_d[0] = existing.concrete_d[0]
            self.concrete_d[1] = existing.concrete_d[1]
        if len(self.axial_spring) != len(existing.axial_spring):
            self.axial_spring = existing.axial_spring.copy()
        elif len(self.axial_spring) != 0:
            self.axial_spring[0] = existing.axial_spring[0]
        if len(self.trilin) != len(existing.trilin):
            self.trilin = existing.trilin.copy()
        elif len(self.trilin) != 0:
            self.trilin[0] = existing.trilin[0]
        if len(self.bouc_wen) != len(existing.bouc_wen):
            self.bouc_wen = existing.bouc_wen.copy()
        else:
            for i in range(len(self.bouc_wen)):
                self.bouc_wen[i] = existing.bouc_wen[i]
        if len(self.steel4) != len(existing.steel4):
            self.steel4 = existing.steel4.copy()
        else:
            for i in range(len(self.steel4)):
                self.steel4[i] = existing.steel4[i]
        if len(self.concrete06) != len(existing.concrete06):
            self.concrete06 = existing.concrete06.copy()
        else:
            for i in range(len(self.concrete06)):
                self.concrete06[i] = existing.concrete06[i]
        if len(self.concrete02_thermal) or len(existing.concrete02_thermal):
            self.concrete02_thermal = existing.concrete02_thermal.copy()
        if len(self.concrete04) != len(existing.concrete04):
            self.concrete04 = existing.concrete04.copy()
        else:
            for i in range(len(self.concrete04)):
                self.concrete04[i] = existing.concrete04[i]
        if len(self.reinforcing_steel) != len(existing.reinforcing_steel):
            self.reinforcing_steel = existing.reinforcing_steel.copy()
        elif len(self.reinforcing_steel) > 0:
            self.reinforcing_steel[0] = existing.reinforcing_steel[0]
        if len(self.pinching4) != len(existing.pinching4):
            self.pinching4 = existing.pinching4.copy()
        elif len(self.pinching4) > 0:
            self.pinching4[0] = existing.pinching4[0]
        if len(self.sitc) != len(existing.sitc):
            self.sitc = existing.sitc.copy()
        else:
            for i in range(len(self.sitc)):
                self.sitc[i] = existing.sitc[i]
        if len(self.uniaxial_j2) != len(existing.uniaxial_j2):
            self.uniaxial_j2 = existing.uniaxial_j2.copy()
        else:
            for i in range(len(self.uniaxial_j2)):
                self.uniaxial_j2[i] = existing.uniaxial_j2[i]
        if len(self.continuum_j2) != len(existing.continuum_j2):
            self.continuum_j2 = existing.continuum_j2.copy()
        else:
            for i in range(len(self.continuum_j2)):
                self.continuum_j2[i] = existing.continuum_j2[i]
        if len(self.fracture) != len(existing.fracture):
            self.fracture = existing.fracture.copy()
        elif len(self.fracture) > 0:
            self.fracture[0] = existing.fracture[0]
        if len(self.ductile_fracture) or len(existing.ductile_fracture):
            self.ductile_fracture = existing.ductile_fracture.copy()
        if len(self.gng) != len(existing.gng):
            self.gng = existing.gng.copy()
        elif len(self.gng) > 0:
            self.gng[0] = existing.gng[0]
        if len(self.elastic_thermal) != len(existing.elastic_thermal):
            self.elastic_thermal = existing.elastic_thermal.copy()
        elif len(self.elastic_thermal) > 0:
            self.elastic_thermal[0] = existing.elastic_thermal[0]
        if len(self.origin_centered) != len(existing.origin_centered):
            self.origin_centered = existing.origin_centered.copy()
        else:
            for i in range(len(self.origin_centered)):
                self.origin_centered[i] = existing.origin_centered[i]
        if len(self.gap_history) != len(existing.gap_history):
            self.gap_history = existing.gap_history.copy()
        elif len(self.gap_history) > 0:
            self.gap_history[0] = existing.gap_history[0]
        self.wall_history = existing.wall_history
        self.min_max = existing.min_max
        self.coupled_force = existing.coupled_force
        self.actuator_control_strain = existing.actuator_control_strain
        self.gate_gap = existing.gate_gap
        if len(self.component) != len(existing.component):
            self.component = existing.component.copy()
        else:
            for i in range(len(self.component)):
                self.component[i] = existing.component[i]
        if len(self.gnl_beam) != len(existing.gnl_beam):
            self.gnl_beam = existing.gnl_beam.copy()
        else:
            for i in range(len(self.gnl_beam)):
                self.gnl_beam[i] = existing.gnl_beam[i].copy()
        if len(self.py_macro) != len(existing.py_macro):
            self.py_macro = existing.py_macro.copy()
        elif len(self.py_macro) != 0:
            self.py_macro[0] = existing.py_macro[0].copy()
        if len(self.bearing_history) != len(existing.bearing_history):
            self.bearing_history = existing.bearing_history.copy()
        elif len(self.bearing_history) != 0:
            self.bearing_history[0] = existing.bearing_history[0].copy()
        self.ratchet = existing.ratchet
        self.retain_trial_tangent = existing.retain_trial_tangent
        self.retain_trial_response = existing.retain_trial_response
        if len(self.fsam) != len(existing.fsam):
            self.fsam = existing.fsam.copy()
        else:
            for i in range(len(self.fsam)):
                self.fsam[i] = existing.fsam[i]
        self.fsam_components = existing.fsam_components


comptime UniMaterialLeafState = UniMaterialPointState[Bool]
comptime UniMaterialState = UniMaterialPointState[Optional[List[UniMaterialLeafState]]]


def uni_mat_is_elastic(mat_def: UniMaterialDef) -> Bool:
    return (
        mat_def.mat_type == UniMaterialTypeTag.Elastic
        and not mat_def.strain_limits
        and (mat_def.p3 == 0.0 or mat_def.p2 == mat_def.p0)
    )


def hyperbolic_gap_definition(
    kmax: Float64, kur: Float64, rf: Float64, ultimate: Float64, gap: Float64
) raises -> UniMaterialDef:
    if kmax == 0.0 and ultimate == 0.0:
        raise Error("HyperbolicGapMaterial requires nonzero Kmax or Fult")
    var definition = UniMaterialDef(
        UniMaterialTypeTag.HyperbolicGapMaterial,
        kmax if kmax != 0.0 else abs(ultimate) / 0.002,
        kur,
        rf,
        -abs(ultimate),
    )
    definition.p4 = -abs(gap)
    return definition^


def gng_definition(
    modulus: Float64, strength: Float64, ratchet_step: Float64, ratio: Float64
) raises -> UniMaterialDef:
    if modulus == 0.0 and strength == 0.0:
        raise Error("GNG requires nonzero E or sigY")
    return UniMaterialDef(
        UniMaterialTypeTag.GNG,
        modulus if modulus != 0.0 else abs(strength) / 0.002,
        strength,
        ratchet_step,
        ratio if -1.0 < ratio and ratio < 1.0 else 0.0,
    )


def degrading_pinched_bw_definition(var values: List[Float64]) -> UniMaterialDef:
    var stiffness = values[3] * values[4] + (1.0 - values[3]) * values[4]
    var definition = UniMaterialDef(UniMaterialTypeTag.DegradingPinchedBW, stiffness, 0.0, 0.0, 0.0)
    definition.parameters = ArcPointer(values^)
    return definition^


def steel2_definition(values: List[Float64]) raises -> UniMaterialDef:
    if len(values) not in [3, 6, 10, 11]:
        raise Error("Steel2 expects 3, 6, 10 or 11 coefficients")
    var optional: List[Float64] = [15.0, 0.925, 0.15, 0.0, 1.0, 0.0, 1.0, 0.0]
    for i in range(len(values) - 3):
        optional[i] = values[3 + i]
    return UniMaterialDef(
        UniMaterialTypeTag.Steel2,
        values[0],
        values[1],
        values[2],
        optional[0],
        optional[1],
        optional[2],
        optional[3],
        optional[4],
        optional[5],
        optional[6],
        optional[7],
    )


def steel_z01_definition(values: List[Float64]) -> UniMaterialDef:
    var definition = UniMaterialDef(
        UniMaterialTypeTag.SteelZ01, values[0], values[1], abs(values[2]), values[3]
    )
    definition.p4 = values[4] if len(values) == 6 else 1.9
    definition.p5 = values[5] if len(values) == 6 else 10.0
    return definition^


def concrete_z01_definition(
    strength: Float64, strain: Float64, l01: Bool = False
) -> UniMaterialDef:
    var tag = UniMaterialTypeTag.ConcreteL01 if l01 else UniMaterialTypeTag.ConcreteZ01
    return UniMaterialDef(tag, -abs(strength), -abs(strain), 0.0, 0.0)


def tendon_l01_definition(values: List[Float64]) -> UniMaterialDef:
    var definition = UniMaterialDef(
        UniMaterialTypeTag.TendonL01, values[0], values[1], values[2], values[3]
    )
    definition.p4 = values[5] if len(values) == 7 else 1.9
    definition.p5 = values[6] if len(values) == 7 else 10.0
    definition.p6 = values[4]
    return definition^


def steel_z01_parameters(mat: UniMaterialDefinition) -> SteelZ01Definition:
    return SteelZ01Definition(
        mat.p0,
        mat.p1,
        mat.p2,
        mat.p3,
        mat.p4,
        mat.p5,
        mat.mat_type == UniMaterialTypeTag.TendonL01,
        mat.p6,
    )


def concrete_z01_parameters(mat: UniMaterialDefinition) -> ConcreteZ01Definition:
    return ConcreteZ01Definition(mat.p0, mat.p1, mat.mat_type == UniMaterialTypeTag.ConcreteL01)


def steel03_definition(values: List[Float64]) -> UniMaterialDef:
    var definition = UniMaterialDef(
        UniMaterialTypeTag.Steel03, values[0], values[1], values[2], values[3]
    )
    definition.p4 = values[4]
    definition.p5 = values[5]
    if len(values) == 10:
        definition.p6 = values[6]
        definition.p7 = values[7]
        definition.p8 = values[8]
        definition.p9 = values[9]
    else:
        definition.p7 = 55.0
        definition.p9 = 55.0
    return definition^


def thermal_steel_grade(kind: String, grade: String) raises -> Int:
    if kind == "SteelECThermal":
        if grade == "":
            return 0
        if grade == "EC3":
            return 3
        if grade in ["EC2Nh", "EC2NH"]:
            return 21
        if grade in ["EC2NC", "EC2Nc"]:
            return 22
        if grade in ["EC2X", "EC2x"]:
            return 23
    elif kind == "StainlessECThermal":
        if grade == "Grade14301":
            return 1
        if grade in ["Grade14401", "Grade14404"]:
            return 2
        if grade == "Grade14571":
            return 3
        if grade == "Grade14003":
            return 4
        if grade == "Grade14462":
            return 5
    raise Error("invalid grade for " + kind)


def thermal_steel_definition(
    kind: String,
    values: List[Float64],
    grade: String = "",
) raises -> UniMaterialDef:
    if kind == "Steel02Thermal":
        return UniMaterialDef(
            UniMaterialTypeTag.Steel02Thermal,
            values[0],
            values[1],
            values[2],
            values[3] if len(values) >= 6 else 15.0,
            values[4] if len(values) >= 6 else 0.925,
            values[5] if len(values) >= 6 else 0.15,
            values[6] if len(values) >= 10 else 0.0,
            values[7] if len(values) >= 10 else 1.0,
            values[8] if len(values) >= 10 else 0.0,
            values[9] if len(values) >= 10 else 1.0,
            values[10] if len(values) == 11 else 0.0,
        )
    var material_tag = UniMaterialTypeTag.SteelECThermal if kind == "SteelECThermal" else (
        UniMaterialTypeTag.StainlessECThermal
    )
    var definition = UniMaterialDef(
        material_tag, values[0], values[1], values[2], Float64(thermal_steel_grade(kind, grade))
    )
    if kind == "SteelECThermal" and len(values) == 7:
        definition.p6 = values[3]
        definition.p7 = values[4]
        definition.p8 = values[5]
        definition.p9 = values[6]
    if kind == "StainlessECThermal" and len(values) == 4:
        definition.p10 = values[3]
    return definition^


def concrete_zbh_definition(kind: String, var values: List[Float64]) -> UniMaterialDef:
    var variant = 0.0
    if kind == "ConcreteZBH_smoothed":
        variant = 1.0
    elif kind == "ConcreteZBH_fitted":
        variant = 2.0
    var definition = UniMaterialDef(UniMaterialTypeTag.ConcreteZBH, values[2], variant, 0.0, 0.0)
    definition.parameters = ArcPointer(values^)
    return definition^


def td_concrete_parameter_count(kind: String) -> Int:
    if kind == "TDConcrete":
        return 12
    if kind == "TDConcreteEXP":
        return 13
    if kind == "TDConcreteNL":
        return 14
    if kind == "TDConcreteMC10":
        return 16
    if kind == "TDConcreteMC10NL":
        return 18
    return 0


def td_concrete_definition(kind: String, values: List[Float64]) -> UniMaterialDef:
    var nonlinear = kind in ["TDConcreteNL", "TDConcreteMC10NL"]
    var model_code = kind in ["TDConcreteMC10", "TDConcreteMC10NL"]
    var ft = 3 if nonlinear else 1
    var modulus = values[ft + 1]
    var modulus_creep = modulus
    var beta = ft + 2
    if model_code:
        modulus_creep = values[ft + 2]
        beta += 1
    elif kind == "TDConcreteEXP":
        modulus_creep = abs(values[9])
    var normalized: List[Float64] = [
        values[0],
        values[1] if nonlinear else 0.0,
        values[2] if nonlinear else 0.0,
        values[ft],
        modulus,
        values[beta],
        modulus_creep,
        values[beta + 1],
    ]
    for i in range(beta + 2, len(values)):
        if kind != "TDConcreteEXP" or i != 9:
            normalized.append(values[i])
    # Keep the casting-time index common to the ACI and Model Code models.
    if not model_code:
        var casting_time = normalized.pop()
        normalized.append(0.0)
        normalized.append(0.0)
        normalized.append(casting_time)
    var definition = UniMaterialDef(
        UniMaterialTypeTag.TDConcrete,
        modulus,
        1.0 if model_code else 0.0,
        1.0 if nonlinear else 0.0,
        0.0,
    )
    definition.parameters = ArcPointer(normalized^)
    return definition^


def bouc_wen_infill_definition(var values: List[Float64]) -> UniMaterialDef:
    var stiffness = values[1] * values[5] + (1.0 - values[1]) * values[5]
    var definition = UniMaterialDef(UniMaterialTypeTag.BoucWenInfill, stiffness, 0.0, 0.0, 0.0)
    definition.parameters = ArcPointer(values^)
    return definition^


def resilience_low_definition(values: List[Float64]) -> UniMaterialDef:
    var definition = UniMaterialDef(
        UniMaterialTypeTag.ResilienceLow, values[0], values[1], values[2], values[3]
    )
    definition.p4 = values[4]
    return definition^


def resilience_hr_definition(values: List[Float64]) -> UniMaterialDef:
    var definition = UniMaterialDef(
        UniMaterialTypeTag.ResilienceHR, values[0], values[1], values[2], values[3]
    )
    definition.p4 = values[4]
    definition.p5 = values[5]
    definition.p6 = values[6]
    return definition^


def sma_definition(values: List[Float64]) -> UniMaterialDef:
    var definition = UniMaterialDef(
        UniMaterialTypeTag.SMA, values[0], values[1], values[2], values[3]
    )
    definition.p4 = values[4]
    definition.p5 = values[5]
    return definition^


def asd_sma_definition(values: List[Float64]) -> UniMaterialDef:
    var definition = UniMaterialDef(
        UniMaterialTypeTag.ASDSMA3K, values[0], values[1], values[2], values[3]
    )
    definition.p4 = values[4] if len(values) >= 5 else 0.0
    return definition^


def steel_fracture_di_definition(values: List[Float64]) -> UniMaterialDef:
    var definition = UniMaterialDef(
        UniMaterialTypeTag.SteelFractureDI,
        values[0],
        values[1],
        values[2],
        values[3],
        values[4],
        values[5],
        values[6],
        values[7],
        values[8],
        values[9],
        values[10],
    )
    var fracture: List[Float64] = []
    for i in range(11, 15):
        fracture.append(values[i])
    definition.parameters = ArcPointer(fracture^)
    return definition^


def uvc_uniaxial_definition(values: List[Float64]) raises -> UniMaterialDef:
    var count = Int(values[6])
    if count < 0 or count > 8 or Float64(count) != values[6] or len(values) != 7 + 2 * count:
        raise Error("UVCuniaxial requires zero to eight pairs of backstress properties")
    var definition = UniMaterialDef(
        UniMaterialTypeTag.UVCUniaxial, values[0], values[1], values[2], values[3]
    )
    definition.p4 = values[4]
    definition.p5 = values[5]
    var backstresses: List[Float64] = []
    for i in range(7, len(values)):
        backstresses.append(values[i])
    definition.parameters = ArcPointer(backstresses^)
    return definition^


def concrete_beta_definition(var values: List[Float64]) raises -> UniMaterialDef:
    if len(values) == 11:
        values.extend([0.5, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    elif len(values) != 21:
        raise Error("ConcretewBeta requires eleven or twenty-one material properties")
    prepare_concrete_beta_parameters(values)
    var definition = UniMaterialDef(UniMaterialTypeTag.ConcretewBeta, values[18], 0.0, 0.0, 0.0)
    definition.parameters = ArcPointer(values^)
    return definition^


def concrete_d_definition(values: List[Float64]) raises -> UniMaterialDef:
    if len(values) not in [7, 9]:
        raise Error("ConcreteD requires seven or nine material properties")
    return UniMaterialDef(
        UniMaterialTypeTag.ConcreteD,
        values[0],
        values[1],
        values[2],
        values[3],
        values[4],
        values[5],
        values[6],
        values[7] if len(values) == 9 else 0.25,
        values[8] if len(values) == 9 else 1.15,
        0.0,
        0.0,
    )


def axial_spring_definition(values: List[Float64], hardening: Bool) -> UniMaterialDef:
    var defaults: Array[Float64, 9] = [
        0.0,
        0.0,
        0.0,
        1.0,
        1.0,
        1.0,
        1.0,
        0.0,
        1.0,
    ] if hardening else Array[Float64, 9](fill=0.0)
    for i in range(len(values)):
        defaults[i] = values[i]
    return UniMaterialDef(
        UniMaterialTypeTag.AxialSpring,
        defaults[0],
        defaults[1],
        defaults[2],
        defaults[3],
        defaults[4],
        defaults[6 if hardening else 5],
        defaults[7 if hardening else 6],
        defaults[5] if hardening else 0.0,
        defaults[8] if hardening else 0.0,
        Float64(Int(hardening)),
        0.0,
    )


def trilinwp_definition(values: List[Float64], symmetric: Bool) -> UniMaterialDef:
    var envelope = Array[Float64, 24](fill=0.0)
    var count = 6 if symmetric else 12
    for i in range(count):
        envelope[i] = values[i]
    if symmetric:
        for i in range(6):
            envelope[6 + i] = -envelope[i]
    for i in range(5):
        envelope[12 + i] = values[count + i]
    var definition = UniMaterialDef(UniMaterialTypeTag.TrilinWP, envelope)
    definition.p0 = values[count + 5]
    definition.p1 = values[count + 6]
    definition.p2 = values[15 if symmetric else 19]
    definition.p3 = Float64(Int(symmetric))
    return definition^


def bwbn_definition(values: List[Float64]) -> UniMaterialDef:
    var definition = UniMaterialDef(
        UniMaterialTypeTag.BWBN, values[0], values[1], values[2], values[3]
    )
    definition.p4 = values[4]
    definition.p5 = values[5]
    var parameters: List[Float64] = []
    for i in range(6, 14):
        parameters.append(values[i])
    definition.parameters = ArcPointer(parameters^)
    return definition^


def elastic_thermal_definition(
    positive: Float64, expansion: Float64, viscosity: Float64, negative: Float64, mode: Int
) -> UniMaterialDef:
    var definition = UniMaterialDef(
        UniMaterialTypeTag.ElasticThermal,
        positive,
        expansion,
        viscosity,
        positive if negative < 1.0e-10 else negative,
    )
    definition.p4 = Float64(mode)
    return definition^


def kikuchi_aiken_definition(values: List[Float64], hdr: Bool) raises -> UniMaterialDef:
    var required = 3 if hdr else 8
    var count = 5
    if len(values) not in [required, required + count]:
        raise Error("KikuchiAiken material has an invalid number of properties")
    var kind = values[0]
    if kind != Float64(Int(kind)) or (kind < 1.0 or kind > (6.0 if hdr else 1.0)):
        raise Error("invalid KikuchiAiken rubber type")
    var definition = UniMaterialDef(
        UniMaterialTypeTag.KikuchiAikenHDR if hdr else UniMaterialTypeTag.KikuchiAikenLRB,
        kind,
        values[1],
        values[2],
        0.0,
    )
    if hdr:
        definition.p3 = values[3] if len(values) > required and values[3] != 0.0 else 1.0
        definition.p4 = values[4] if len(values) > required and values[4] != 0.0 else 1.0
        definition.p5 = values[5] if len(values) > required and values[5] != 0.0 else 1.0
        definition.p6 = values[6] if len(values) > required and values[6] != 0.0 else 1.0
        definition.p7 = values[7] if len(values) > required and values[7] != 0.0 else 1.0
    else:
        definition.p3 = values[3]
        definition.p4 = values[4]
        definition.p5 = values[5]
        definition.p6 = values[6]
        definition.p7 = values[7]
        var corrections: List[Float64] = [15.0, 1.0, 1.0, 1.0, 1.0]
        if len(values) > required:
            corrections[0] = values[8]
            for i in range(1, 5):
                if values[8 + i] != 0.0:
                    corrections[i] = values[8 + i]
        definition.parameters = ArcPointer(corrections^)
    return definition^


def ecc01_definition(values: List[Float64]) -> UniMaterialDef:
    var definition = UniMaterialDef(
        UniMaterialTypeTag.ECC01,
        values[0],
        values[1],
        values[2],
        values[3],
        values[4],
        -abs(values[5]),
        -abs(values[6]),
        -abs(values[7]),
        0.0,
        0.0,
        0.0,
    )
    var shape: List[Float64] = []
    for i in range(8, 14):
        shape.append(values[i])
    definition.parameters = ArcPointer(shape^)
    return definition^


def cast_definition(values: List[Float64]) -> UniMaterialDef:
    var legs = values[0]
    var width = values[1]
    var height = values[2]
    var yield_stress = values[3]
    var elastic_modulus = values[4]
    var length = values[5]
    var ratio = height / length
    var stiffness = (1.0 / 6.0) * legs * width * elastic_modulus * (ratio * ratio * ratio)
    var force = legs * width * (height * height) * yield_stress / (4.0 * length)
    return UniMaterialDef(
        UniMaterialTypeTag.Cast,
        force,
        stiffness,
        values[6],
        values[7],
        values[8],
        values[9],
        values[10],
        values[11],
        values[12],
        values[13],
        length,
    )


def spsw02_definition(values: List[Float64], geometry: Bool) -> UniMaterialDef:
    var stiffness = values[0]
    var hardening = values[1]
    var options: List[Float64] = []
    var tension: Float64
    var compression: Float64
    var offset: Int
    if geometry:
        var strengths = spsw02_geometry_strengths(
            stiffness, values[2], values[3], values[4], values[5]
        )
        tension = strengths[0]
        compression = strengths[1]
        options.extend([0.2, 0.5, 0.2, 0.5])
        offset = 6
    else:
        tension = values[2]
        compression = values[3]
        for i in range(4, 8):
            options.append(values[i])
        offset = 8
    options.extend(
        [
            values[offset],
            values[offset + 1],
            values[offset + 3],
            values[offset + 4],
            values[offset + 5],
        ]
    )
    var defn = UniMaterialDef(UniMaterialTypeTag.SPSW02, stiffness, hardening, tension, compression)
    defn.p4 = values[offset + 2]
    defn.parameters = ArcPointer(options^)
    return defn^


def frcc_definition(values: List[Float64]) -> UniMaterialDef:
    var definition = UniMaterialDef(UniMaterialTypeTag.FRCC, values[0], 0.0, 0.0, 0.0)
    definition.parameters = ArcPointer(values.copy())
    return definition^


def saws_definition(values: List[Float64]) -> UniMaterialDef:
    var definition = UniMaterialDef(UniMaterialTypeTag.SAWS, values[3], 0.0, 0.0, 0.0)
    var parameters: List[Float64] = []
    for i in range(10):
        if i != 3:
            parameters.append(values[i])
    definition.parameters = ArcPointer(parameters^)
    return definition^


def smooth_ps_concrete_definition(values: List[Float64]) -> UniMaterialDef:
    var modulus = values[2]
    var strength = values[0]
    var residual = values[1]
    var peak = values[3] if len(values) > 3 else 0.002
    var ultimate = values[4] if len(values) > 4 else 0.005
    var smoothing = values[5] if len(values) > 5 else 0.2
    var limit, limit_stress = smooth_ps_concrete_limit(modulus, strength, residual, peak, ultimate)
    return UniMaterialDef(
        UniMaterialTypeTag.SmoothPSConcrete,
        modulus,
        strength,
        residual,
        peak,
        ultimate,
        smoothing,
        limit,
        limit_stress,
        0.0,
        0.0,
        0.0,
    )


def ductile_fracture_properties(values: List[Float64]) -> UniMaterialDef:
    var definition = UniMaterialDef(UniMaterialTypeTag.DuctileFracture, 0.0, 0.0, 0.0, 0.0)
    definition.parameters = ArcPointer(values.copy())
    return definition^


def snap_bilinear_definition(
    values: List[Float64], damage: List[Optional[Joint2DDamageDef]]
) raises -> UniMaterialDef:
    if (
        values[0] <= 0.0
        or values[1] <= 0.0
        or values[2] >= 0.0
        or values[4] >= 0.0
        or values[4] == values[3]
        or values[5] < values[1] / values[0]
        or values[6] > values[2] / values[0]
        or values[8] < 0.0
        or values[8] > 1.0
    ):
        raise Error("Bilinear has invalid stiffness, strengths, cap points, or residual ratio")
    var definition = UniMaterialDef(UniMaterialTypeTag.SnapBilinear, values[0], 0.0, 0.0, 0.0)
    definition.parameters = ArcPointer(snap_properties(values, damage))
    return definition^


def dodd_restrepo_definition(values: List[Float64]) -> UniMaterialDef:
    return UniMaterialDef(
        UniMaterialTypeTag.DoddRestrepo,
        values[4],
        values[0],
        values[1],
        values[2],
        values[3],
        values[5],
        values[6],
        values[7] if len(values) >= 8 else 1.0,
        values[8] if len(values) == 9 else 1.0,
        0.0,
        0.0,
    )


def dowel_type_definition(envelope: String, var values: List[Float64]) raises -> UniMaterialDef:
    var count = len(values) - 11
    var mode: Int
    if envelope == "-exponential":
        if count not in [5, 6, 10, 12]:
            raise Error("DowelType -exponential expects 5, 6, 10 or 12 envelope values")
        mode = 1
    elif envelope == "-bezier":
        if count not in [7, 8, 14, 16]:
            raise Error("DowelType -bezier expects 7, 8, 14 or 16 envelope values")
        mode = 2
    elif envelope == "-piecewise":
        if count < 6 or count > 40 or count % 2 != 0:
            raise Error("DowelType -piecewise expects 3 to 20 displacement-force points")
        var positive = False
        for i in range(11, len(values), 2):
            positive = positive or values[i] >= 1e-12
        if not positive:
            raise Error("DowelType -piecewise requires a positive displacement point")
        mode = 3
    else:
        raise Error("unknown DowelType envelope " + envelope)
    var history = DowelTypeHistory(mode, values)
    var definition = UniMaterialDef(
        UniMaterialTypeTag.DowelType, history.initial_tangent(), Float64(mode), 0.0, 0.0
    )
    definition.parameters = ArcPointer(values^)
    return definition^


def masonry_definition(var values: List[Float64], tensile_model: Bool) -> UniMaterialDef:
    var definition = UniMaterialDef(
        UniMaterialTypeTag.Masonry, values[5], 1.0 if tensile_model else 0.0, 0.0, 0.0
    )
    definition.parameters = ArcPointer(values^)
    return definition^


def sl_model_definition(var values: List[Float64]) -> UniMaterialDef:
    var definition = UniMaterialDef(UniMaterialTypeTag.SLModel, values[1], 0.0, 0.0, 0.0)
    definition.parameters = ArcPointer(values^)
    return definition^


def oo_hysteretic_branch(
    backbone: UniMaterialDef, unloading: OORuleDef, stiffness: OORuleDef, strength: OORuleDef
) -> List[Float64]:
    ref points = backbone.parameters.value()[]
    var values: List[Float64] = [backbone.p2, Float64(len(points))]
    values.extend(points.copy())
    values.extend(unloading.parameters())
    values.extend(stiffness.parameters())
    values.extend(strength.parameters())
    return values^


def oo_hysteretic_definition(
    var values: List[Float64], initial: Float64, pinch_strain: Float64, pinch_force: Float64
) -> UniMaterialDef:
    var definition = UniMaterialDef(
        UniMaterialTypeTag.OOHysteretic, initial, pinch_strain, pinch_force, 0.0
    )
    definition.parameters = ArcPointer(values^)
    return definition^


def calibrated_pinching_limit_state_definition(
    stiffness: Float64,
    top: Int,
    bottom: Int,
    axis: Int,
    column: Int,
    values: List[Float64],
    curve: List[Float64],
) raises -> UniMaterialDef:
    if len(values) != 13:
        raise Error("calibrated PinchingLimitState expects 13 column parameters")
    var initial = stiffness
    if stiffness in [-4.0, -3.0, -2.0, -1.0]:
        var gross = abs(values[0] * values[2])
        var shear_modulus = 57.0 * sqrt(abs(values[10]) * 1000.0) / 2.4
        var span = abs(values[3]) * (2.0 if stiffness <= -3.0 else 1.0)
        var springs = 2.0 if stiffness in [-4.0, -2.0] else 1.0
        initial = springs * gross * shear_modulus * 5.0 / (6.0 * span)
    var damage: List[Float64] = []
    damage.resize(25, 0.0)
    var definition = pinching_limit_state_definition(initial, top, bottom, axis, damage, curve)
    var data = definition.parameters.value()[].copy()
    data.append(Float64(column))
    for value in values:
        data.append(abs(value))
    definition.parameters = ArcPointer(data^)
    return definition^


def pinching_limit_state_definition(
    stiffness: Float64,
    top: Int,
    bottom: Int,
    axis: Int,
    values: List[Float64],
    curve: List[Float64],
) raises -> UniMaterialDef:
    if stiffness <= 0.0 or len(values) != 25 or len(curve) not in [15, 16, 29]:
        raise Error(
            "PinchingLimitState requires positive stiffness, 25 parameters and a ThreePoint curve"
        )
    if curve[9] not in [1.0, 2.0] or curve[10] not in [0.0, 1.0, 2.0]:
        raise Error("invalid ThreePoint PinchingLimitState deformation or force mode")
    var definition = UniMaterialDef(
        UniMaterialTypeTag.PinchingLimitState,
        stiffness,
        Float64(top),
        Float64(bottom),
        Float64(axis),
    )
    var data = values.copy()
    for i in range(29 if len(curve) == 29 else 15):
        data.append(curve[i])
    _set_limit_curve_kind(definition, curve)
    definition.parameters = ArcPointer(data^)
    return definition^


def _set_limit_curve_kind(mut definition: UniMaterialDef, curve: List[Float64]):
    if len(curve) == 29:
        definition.p4 = 3.0
    elif len(curve) >= 16:
        definition.p4 = 2.0 if len(curve) == 17 else 1.0
        definition.p5 = curve[15]


def limit_state_definition(
    backbone: List[Float64], curve: List[Float64], degrade: Bool
) raises -> UniMaterialDef:
    if len(backbone) != 17 or len(curve) not in [15, 16, 17, 29]:
        raise Error("LimitState requires 17 backbone parameters and a ThreePoint limit curve")
    if curve[9] not in [1.0, 2.0] or curve[10] not in [0.0, 1.0, 2.0]:
        raise Error("invalid ThreePoint LimitState deformation or force mode")
    for start in [0, 6]:
        var direction = 1.0 if start == 0 else -1.0
        if backbone[start + 1] * direction <= 0.0 or (
            (backbone[start + 3] - backbone[start + 1]) * direction <= 0.0
            or (backbone[start + 5] - backbone[start + 3]) * direction <= 0.0
        ):
            raise Error("LimitState backbone strains must increase in magnitude")
    var values = Array[Float64, 24](fill=0.0)
    for i in range(17):
        values[i] = backbone[i]
    var definition = UniMaterialDef(UniMaterialTypeTag.LimitState, values)
    definition.p0 = 1.0 if degrade else 0.0
    var owned_curve: List[Float64] = []
    for i in range(29 if len(curve) == 29 else 15):
        owned_curve.append(curve[i])
    _set_limit_curve_kind(definition, curve)
    definition.parameters = ArcPointer(owned_curve^)
    return definition^


def asd_concrete_1d_definition(modulus: Float64, var values: List[Float64]) -> UniMaterialDef:
    var definition = UniMaterialDef(UniMaterialTypeTag.ASDConcrete1D, modulus, 0.0, 0.0, 0.0)
    definition.parameters = ArcPointer(values^)
    return definition^


def gmg_cyclic_reinforced_concrete_definition(var values: List[Float64]) raises -> UniMaterialDef:
    if len(values) != 31:
        raise Error("GMG_CyclicReinforcedConcrete expects 31 material parameters")
    var definition = UniMaterialDef(
        UniMaterialTypeTag.GMGCyclicReinforcedConcrete, values[0], 0.0, 0.0, 0.0
    )
    definition.parameters = ArcPointer(values^)
    return definition^


def asd_steel_1d_definition(modulus: Float64, var values: List[Float64]) raises -> UniMaterialDef:
    if modulus <= 0.0 or values[0] <= 0.0 or values[1] <= values[0] or values[2] <= 0.0:
        raise Error("ASDSteel1D requires positive E, sy and eu and su greater than sy")
    var definition = UniMaterialDef(UniMaterialTypeTag.ASDSteel1D, modulus, 0.0, 0.0, 0.0)
    definition.parameters = ArcPointer(values^)
    return definition^


def configure_asd_concrete_1d_length(mut state: UniMaterialState, length: Float64):
    if len(state.asd_concrete_1d):
        state.asd_concrete_1d[0].length = length
    if len(state.asd_steel_1d):
        state.asd_steel_1d[0].element_length = length
    if state.components:
        ref components = state.components.value()
        for i in range(len(components)):
            if len(components[i].asd_concrete_1d):
                components[i].asd_concrete_1d[0].length = length
            if len(components[i].asd_steel_1d):
                components[i].asd_steel_1d[0].element_length = length


def has_asd_concrete_1d(state: UniMaterialState) -> Bool:
    if len(state.asd_concrete_1d) or len(state.asd_steel_1d):
        return True
    if state.components:
        for component in state.components.value():
            if len(component.asd_concrete_1d) or len(component.asd_steel_1d):
                return True
    return False


def asd_concrete_1d_controlled(state: UniMaterialState) -> Bool:
    if len(state.asd_steel_1d):
        return True
    if len(state.asd_concrete_1d):
        ref options = state.asd_concrete_1d[0].options
        return options.control and options.implex
    if state.components:
        for component in state.components.value():
            if len(component.asd_steel_1d):
                return True
            if len(component.asd_concrete_1d):
                ref options = component.asd_concrete_1d[0].options
                if options.control and options.implex:
                    return True
    return False


def asd_concrete_1d_update_failed(state: UniMaterialState) -> Bool:
    if len(state.asd_steel_1d) and state.asd_steel_1d[0].needs_step_reduction():
        return True
    if len(state.asd_concrete_1d) and state.asd_concrete_1d[0].needs_step_reduction():
        return True
    if state.components:
        for component in state.components.value():
            if len(component.asd_steel_1d) and component.asd_steel_1d[0].needs_step_reduction():
                return True
            if (
                len(component.asd_concrete_1d)
                and component.asd_concrete_1d[0].needs_step_reduction()
            ):
                return True
    return False


def steel_drc_definition(var values: List[Float64]) -> UniMaterialDef:
    var definition = UniMaterialDef(UniMaterialTypeTag.SteelDRC, values[0], 0.0, 0.0, 0.0)
    definition.parameters = ArcPointer(values^)
    return definition^


def frp_confined_concrete02_definition(var values: List[Float64]) -> UniMaterialDef:
    var definition = UniMaterialDef(
        UniMaterialTypeTag.FRPConfinedConcrete02, values[1], 0.0, 0.0, 0.0
    )
    definition.parameters = ArcPointer(values^)
    return definition^


def shear_panel_definition(var values: List[Float64]) -> UniMaterialDef:
    var history = Pinching4History(values, False)
    var definition = UniMaterialDef(
        UniMaterialTypeTag.ShearPanel, history.initial_tangent, 0.0, 0.0, 0.0
    )
    definition.parameters = ArcPointer(values^)
    return definition^


def dodd_restr_definition(values: List[Float64]) -> UniMaterialDef:
    return UniMaterialDef(
        UniMaterialTypeTag.DoddRestr,
        values[0],
        values[1],
        values[2],
        values[3],
        values[4],
        values[5],
        values[6],
        values[7],
        values[8],
        values[9] if len(values) == 12 else 0.0,
        values[10] if len(values) == 12 else 0.0,
        values[11] if len(values) == 12 else 0.0,
    )


def snap_cyclic_definition(
    mode: Int, values: List[Float64], damage: List[Optional[Joint2DDamageDef]]
) -> UniMaterialDef:
    var definition = UniMaterialDef(
        UniMaterialTypeTag.SnapCyclic, values[0], Float64(mode), 0.0, 0.0
    )
    definition.parameters = ArcPointer(snap_properties(values, damage))
    return definition^


def bond_sp01_definition(values: List[Float64]) -> UniMaterialDef:
    var definition = UniMaterialDef(
        UniMaterialTypeTag.BondSP01, values[0], values[1], values[2], values[3]
    )
    definition.p4 = values[4]
    definition.p5 = values[5]
    if len(values) == 10:
        definition.p6 = values[6]
        definition.p7 = values[7]
        definition.p8 = values[8]
        definition.p9 = values[9]
    return definition^


def concrete02_thermal_definition(
    values: List[Float64], mat_type: Int = UniMaterialTypeTag.Concrete02Thermal
) -> UniMaterialDef:
    return UniMaterialDef(
        mat_type,
        values[0],
        values[1],
        values[2],
        values[3],
        values[4],
        values[5],
        values[6],
        0.0,
        0.0,
        0.0,
        0.0,
    )


def concrete02_is_definition(values: List[Float64]) -> UniMaterialDef:
    var fpc = -abs(values[1])
    var epsc0 = -abs(values[2])
    var explicit = len(values) == 8
    return UniMaterialDef(
        UniMaterialTypeTag.Concrete02IS,
        fpc,
        epsc0,
        -abs(values[3]),
        -abs(values[4]),
        values[5] if explicit else 0.1,
        values[6] if explicit else abs(0.1 * fpc),
        values[7] if explicit else 0.1 * fpc / epsc0,
        values[0],
        0.0,
        0.0,
        0.0,
    )


def origin_centered_definition(values: List[Float64]) -> UniMaterialDef:
    return UniMaterialDef(
        UniMaterialTypeTag.OriginCentered,
        values[0] / values[1],
        values[1],
        values[0],
        values[3],
        values[2],
        values[5],
        values[4],
        (values[2] - values[0]) / (values[3] - values[1]),
        (values[4] - values[2]) / (values[5] - values[3]),
        0.0,
        0.0,
    )


def elastic_power_definition(var values: List[Float64], eta: Float64) -> UniMaterialDef:
    var tangent = elastic_power_response(values, 0.0)[1]
    var definition = UniMaterialDef(UniMaterialTypeTag.ElasticPowerFunc, tangent, eta, 0.0, 0.0)
    definition.parameters = ArcPointer(values^)
    return definition^


def _uniaxial_tag_needs_rate(tag: Int) -> Bool:
    return (
        tag == UniMaterialTypeTag.ViscousDamper
        or tag == UniMaterialTypeTag.SteelDRC
        or tag == UniMaterialTypeTag.ASDConcrete1D
        or tag == UniMaterialTypeTag.ASDSteel1D
        or tag == UniMaterialTypeTag.ViscoelasticGap
        or tag == UniMaterialTypeTag.Viscous
        or tag == UniMaterialTypeTag.BilinearOilDamper
        or tag == UniMaterialTypeTag.Maxwell
        or tag == UniMaterialTypeTag.Hertzdamp
        or tag == UniMaterialTypeTag.JankowskiImpact
        or tag == UniMaterialTypeTag.ElasticPowerFunc
        or tag == UniMaterialTypeTag.ElasticThermal
        or tag == UniMaterialTypeTag.Elastic2
        or tag == UniMaterialTypeTag.CoulombDamper
        or tag == UniMaterialTypeTag.Damper
        or tag == UniMaterialTypeTag.PySimple2
        or tag == UniMaterialTypeTag.TzSimple2
        or tag == UniMaterialTypeTag.QzSimple2
        or tag == UniMaterialTypeTag.PySimple3
        or tag == UniMaterialTypeTag.PyLiq1
        or tag == UniMaterialTypeTag.TzLiq1
        or tag == UniMaterialTypeTag.QzLiq1
    )


def uni_mat_needs_trial_rate(mat_def: UniMaterialDef) -> Bool:
    if _uniaxial_tag_needs_rate(mat_def.mat_type):
        return True
    if mat_def.components:
        ref definitions = mat_def.components.value()[]
        for i in range(len(definitions)):
            if _uniaxial_tag_needs_rate(definitions[i].definition.mat_type):
                return True
    return False


def _has_trial_damping(mat_def: UniMaterialDefinition) -> Bool:
    return (
        mat_def.mat_type == UniMaterialTypeTag.ModIMKPeakOriented
        or mat_def.mat_type == UniMaterialTypeTag.CoulombDamper
        or mat_def.mat_type == UniMaterialTypeTag.Viscous
        or mat_def.mat_type == UniMaterialTypeTag.Damper
        or mat_def.mat_type == UniMaterialTypeTag.PySimple2
        or mat_def.mat_type == UniMaterialTypeTag.TzSimple2
        or mat_def.mat_type == UniMaterialTypeTag.QzSimple2
        or mat_def.mat_type == UniMaterialTypeTag.PySimple3
        or mat_def.mat_type == UniMaterialTypeTag.PyLiq1
        or mat_def.mat_type == UniMaterialTypeTag.TzLiq1
        or mat_def.mat_type == UniMaterialTypeTag.QzLiq1
        or (
            mat_def.mat_type in [UniMaterialTypeTag.ElasticPowerFunc, UniMaterialTypeTag.Elastic2]
            and mat_def.p1 != 0.0
        )
        or (mat_def.mat_type == UniMaterialTypeTag.Maxwell and mat_def.p4 != 0.0)
        or (mat_def.mat_type == UniMaterialTypeTag.ElasticThermal and mat_def.p2 != 0.0)
    )


def uni_mat_has_trial_damping(mat_def: UniMaterialDef) -> Bool:
    if _has_trial_damping(mat_def):
        return True
    if mat_def.components:
        ref definitions = mat_def.components.value()[]
        for i in range(len(definitions)):
            if _has_trial_damping(definitions[i].definition):
                return True
    return False


def uni_mat_initial_tangent(mat_def: UniMaterialDefinition) -> Float64:
    if (
        mat_def.mat_type == UniMaterialTypeTag.QbSandCPT
        or mat_def.mat_type == UniMaterialTypeTag.TzSandCPT
    ):
        ref first = mat_def.points.value()[][0]
        return first.stress / first.strain
    if mat_def.mat_type == UniMaterialTypeTag.DrainHardening:
        # DrainMaterial initializes its stiffness before the derived constructor sets E.
        return 0.0
    if mat_def.mat_type == UniMaterialTypeTag.PySimple3:
        return mat_def.p2
    if (
        mat_def.mat_type == UniMaterialTypeTag.IMKBilin
        or mat_def.mat_type == UniMaterialTypeTag.IMKPinching
        or mat_def.mat_type == UniMaterialTypeTag.IMKPeakOriented
    ):
        return mat_def.p0
    if mat_def.mat_type == UniMaterialTypeTag.HystereticSM:
        return mat_def.p0
    if (
        mat_def.mat_type == UniMaterialTypeTag.ViscoelasticGap
        or mat_def.mat_type == UniMaterialTypeTag.Hertzdamp
        or mat_def.mat_type == UniMaterialTypeTag.BilinearOilDamper
        or mat_def.mat_type == UniMaterialTypeTag.Damper
        or mat_def.mat_type == UniMaterialTypeTag.PySimple2
        or mat_def.mat_type == UniMaterialTypeTag.PySimple3
        or mat_def.mat_type == UniMaterialTypeTag.PyLiq1
        or mat_def.mat_type == UniMaterialTypeTag.TzLiq1
        or mat_def.mat_type == UniMaterialTypeTag.QzLiq1
    ):
        return 0.0
    if (
        mat_def.mat_type == UniMaterialTypeTag.Maxwell
        or mat_def.mat_type == UniMaterialTypeTag.CoulombDamper
    ):
        return mat_def.p0
    if mat_def.mat_type == UniMaterialTypeTag.Concrete07:
        return mat_def.p2
    if mat_def.mat_type == UniMaterialTypeTag.PyUCLA:
        return 0.5 * mat_def.p0 / mat_def.p1
    if mat_def.mat_type == UniMaterialTypeTag.Steel2:
        return mat_def.p1
    if mat_def.mat_type == UniMaterialTypeTag.ConfinedConcrete01:
        return mat_def.p0
    if mat_def.mat_type in [
        UniMaterialTypeTag.SteelBRB,
        UniMaterialTypeTag.AxialSpring,
        UniMaterialTypeTag.UVCUniaxial,
        UniMaterialTypeTag.SMA,
        UniMaterialTypeTag.ASDSMA3K,
        UniMaterialTypeTag.BoucWenInfill,
        UniMaterialTypeTag.TDConcrete,
        UniMaterialTypeTag.ConcreteZBH,
    ]:
        return mat_def.p0
    if mat_def.mat_type == UniMaterialTypeTag.SteelFractureDI:
        return mat_def.p2
    if mat_def.mat_type == UniMaterialTypeTag.ConcretewBeta:
        return mat_def.p0
    if mat_def.mat_type in [UniMaterialTypeTag.SteelZ01, UniMaterialTypeTag.TendonL01]:
        return mat_def.p1
    if mat_def.mat_type in [UniMaterialTypeTag.ConcreteZ01, UniMaterialTypeTag.ConcreteL01]:
        return concrete_z01_parameters(mat_def).initial_tangent()
    if mat_def.mat_type == UniMaterialTypeTag.Steel03:
        return mat_def.p1
    if mat_def.mat_type == UniMaterialTypeTag.ResilienceLow:
        return mat_def.p3
    if mat_def.mat_type in [UniMaterialTypeTag.ConcreteD, UniMaterialTypeTag.ResilienceHR]:
        return mat_def.p4
    if mat_def.mat_type == UniMaterialTypeTag.SteelMP:
        return mat_def.p1
    if mat_def.mat_type == UniMaterialTypeTag.SelfCentering:
        return mat_def.p0
    if mat_def.mat_type in [
        UniMaterialTypeTag.BoucWenOriginal,
        UniMaterialTypeTag.Backbone,
        UniMaterialTypeTag.DegradingPinchedBW,
    ]:
        return mat_def.p0
    if mat_def.mat_type in [UniMaterialTypeTag.BoucWen, UniMaterialTypeTag.BWBN]:
        return bouc_wen_initial_tangent(mat_def)
    if mat_def.mat_type == UniMaterialTypeTag.Steel4:
        return mat_def.p0
    if mat_def.mat_type == UniMaterialTypeTag.Concrete06:
        return concrete06_initial_tangent(mat_def)
    if mat_def.mat_type == UniMaterialTypeTag.Concrete04:
        return mat_def.p3
    if (
        mat_def.mat_type == UniMaterialTypeTag.Elastic
        or mat_def.mat_type == UniMaterialTypeTag.Hardening
        or mat_def.mat_type == UniMaterialTypeTag.ENT
        or mat_def.mat_type == UniMaterialTypeTag.ElasticPP
        or mat_def.mat_type == UniMaterialTypeTag.ElasticBilin
        or mat_def.mat_type == UniMaterialTypeTag.Parallel
        or mat_def.mat_type == UniMaterialTypeTag.Series
        or mat_def.mat_type == UniMaterialTypeTag.TensionOnly
        or mat_def.mat_type == UniMaterialTypeTag.Multiplier
        or mat_def.mat_type == UniMaterialTypeTag.CreepWrapper
        or mat_def.mat_type == UniMaterialTypeTag.Penalty
        or mat_def.mat_type == UniMaterialTypeTag.PathIndependent
        or mat_def.mat_type == UniMaterialTypeTag.SimpleFracture
        or mat_def.mat_type == UniMaterialTypeTag.DuctileFracture
        or mat_def.mat_type == UniMaterialTypeTag.InitStrain
        or mat_def.mat_type == UniMaterialTypeTag.InitStress
        or mat_def.mat_type == UniMaterialTypeTag.ElasticMultiLinear
        or mat_def.mat_type == UniMaterialTypeTag.MultiLinear
        or mat_def.mat_type == UniMaterialTypeTag.Pinching4
        or mat_def.mat_type == UniMaterialTypeTag.ShearPanel
        or mat_def.mat_type == UniMaterialTypeTag.BarSlip
        or mat_def.mat_type == UniMaterialTypeTag.ReinforcingSteel
    ):
        return mat_def.p0
    if (
        mat_def.mat_type == UniMaterialTypeTag.Steel01
        or mat_def.mat_type == UniMaterialTypeTag.Steel01Thermal
    ):
        return mat_def.p1
    if mat_def.mat_type in [UniMaterialTypeTag.Concrete01, UniMaterialTypeTag.Concrete01WithSITC]:
        return (2.0 * mat_def.p0) / mat_def.p1
    if (
        mat_def.mat_type == UniMaterialTypeTag.Steel02
        or mat_def.mat_type == UniMaterialTypeTag.Steel02Thermal
        or mat_def.mat_type == UniMaterialTypeTag.SteelECThermal
        or mat_def.mat_type == UniMaterialTypeTag.StainlessECThermal
        or mat_def.mat_type == UniMaterialTypeTag.Steel02Fatigue
    ):
        return mat_def.p1
    if mat_def.mat_type == UniMaterialTypeTag.ElasticThermal:
        return max(mat_def.p0, mat_def.p3)
    if mat_def.mat_type in [UniMaterialTypeTag.KikuchiAikenHDR, UniMaterialTypeTag.KikuchiAikenLRB]:
        return kikuchi_aiken_initial(mat_def)
    if mat_def.mat_type == UniMaterialTypeTag.ECC01:
        return mat_def.p5 / mat_def.p6
    if mat_def.mat_type == UniMaterialTypeTag.Cast:
        return mat_def.p1
    if mat_def.mat_type == UniMaterialTypeTag.SnapCyclic:
        return mat_def.p0
    if mat_def.mat_type in [
        UniMaterialTypeTag.SPSW02,
        UniMaterialTypeTag.SnapBilinear,
        UniMaterialTypeTag.DoddRestr,
        UniMaterialTypeTag.SteelDRC,
    ]:
        return mat_def.p0
    if mat_def.mat_type in [
        UniMaterialTypeTag.ConcreteSakaiKawashima,
        UniMaterialTypeTag.SmoothPSConcrete,
    ]:
        return mat_def.p0
    if mat_def.mat_type in [
        UniMaterialTypeTag.FRCC,
        UniMaterialTypeTag.ASDConcrete1D,
        UniMaterialTypeTag.ASDSteel1D,
        UniMaterialTypeTag.GMGCyclicReinforcedConcrete,
        UniMaterialTypeTag.PinchingLimitState,
        UniMaterialTypeTag.OOHysteretic,
        UniMaterialTypeTag.SLModel,
        UniMaterialTypeTag.Masonry,
        UniMaterialTypeTag.DowelType,
        UniMaterialTypeTag.FRPConfinedConcrete02,
        UniMaterialTypeTag.SAWS,
        UniMaterialTypeTag.DoddRestrepo,
    ]:
        return mat_def.p0
    if mat_def.mat_type == UniMaterialTypeTag.BondSP01:
        return mat_def.p0 / mat_def.p1
    if mat_def.mat_type == UniMaterialTypeTag.Concrete02IS:
        return mat_def.p7
    if mat_def.mat_type in [
        UniMaterialTypeTag.Concrete02,
        UniMaterialTypeTag.Concrete02Thermal,
        UniMaterialTypeTag.ConcreteECThermal,
    ]:
        return (2.0 * mat_def.p0) / mat_def.p1
    if mat_def.mat_type == UniMaterialTypeTag.ModIMKPinching:
        return mat_def.p0
    if mat_def.mat_type == UniMaterialTypeTag.ModIMKPeakOriented:
        return mat_def.imk_peak.initial_tangent()
    if mat_def.mat_type == UniMaterialTypeTag.Bilin:
        return mat_def.bilin.Ke0 * (1.0 + mat_def.bilin.nFactor)
    if mat_def.mat_type in [
        UniMaterialTypeTag.Hysteretic,
        UniMaterialTypeTag.TrilinWP,
        UniMaterialTypeTag.LimitState,
    ]:
        return mat_def.hysteretic.positive.slope1
    if (
        mat_def.mat_type == UniMaterialTypeTag.PySimple1
        or mat_def.mat_type == UniMaterialTypeTag.PySimple2
        or mat_def.mat_type == UniMaterialTypeTag.PyLiq1
    ):
        return py_simple1_initial_tangent(
            mat_def.p0,
            mat_def.p1,
            mat_def.p2,
            mat_def.p3,
            mat_def.p4,
            mat_def.mat_type == UniMaterialTypeTag.PySimple2,
        )
    if mat_def.mat_type == UniMaterialTypeTag.TzLiq1:
        return tz_simple1_initial_tangent(mat_def.p0, mat_def.p1, mat_def.p2, mat_def.p4)
    if (
        mat_def.mat_type == UniMaterialTypeTag.TzSimple1
        or mat_def.mat_type == UniMaterialTypeTag.TzSimple2
    ):
        return tz_simple1_initial_tangent(
            mat_def.p0,
            mat_def.p1,
            mat_def.p2,
            mat_def.p3,
            mat_def.mat_type == UniMaterialTypeTag.TzSimple2,
        )
    if (
        mat_def.mat_type == UniMaterialTypeTag.QzSimple1
        or mat_def.mat_type == UniMaterialTypeTag.QzSimple2
    ):
        return qz_simple1_initial_tangent(
            mat_def.p0,
            mat_def.p1,
            mat_def.p2,
            mat_def.p3,
            mat_def.p4,
            mat_def.mat_type == UniMaterialTypeTag.QzSimple2,
        )
    if mat_def.mat_type == UniMaterialTypeTag.ViscousDamper:
        return 0.0
    if mat_def.mat_type == UniMaterialTypeTag.HystereticSmooth:
        return mat_def.p1 - 2.0 * mat_def.p3 + 0.5 * (mat_def.p0 - mat_def.p1)
    if mat_def.mat_type == UniMaterialTypeTag.HystereticAsym:
        return 0.5 * (mat_def.p0 - mat_def.p1)
    if (
        mat_def.mat_type == UniMaterialTypeTag.ConcreteCM
        or mat_def.mat_type == UniMaterialTypeTag.SteelMPF
    ):
        return mat_def.p2
    if (
        mat_def.mat_type == UniMaterialTypeTag.HookGap
        or mat_def.mat_type == UniMaterialTypeTag.JankowskiImpact
    ):
        return 0.0
    if mat_def.mat_type == UniMaterialTypeTag.Cable:
        return 1.0e-8
    if mat_def.mat_type in [
        UniMaterialTypeTag.ElasticPowerFunc,
        UniMaterialTypeTag.Elastic2,
        UniMaterialTypeTag.OriginCentered,
        UniMaterialTypeTag.FlagShape,
        UniMaterialTypeTag.HyperbolicGapMaterial,
        UniMaterialTypeTag.GNG,
        UniMaterialTypeTag.UniaxialJ2Plasticity,
        UniMaterialTypeTag.ContinuumJ2,
        UniMaterialTypeTag.HystereticPoly,
    ]:
        return mat_def.p0
    if mat_def.mat_type == UniMaterialTypeTag.ImpactMaterial:
        return mat_def.p0
    if mat_def.mat_type == UniMaterialTypeTag.ElasticPPGap:
        return mat_def.elastic_pp_gap_params().initial_tangent()
    if mat_def.mat_type == UniMaterialTypeTag.Ratchet:
        return mat_def.ratchet_params().initial_tangent()
    if mat_def.mat_type == UniMaterialTypeTag.Viscous:
        return 0.0
    abort("unsupported uniaxial material")
