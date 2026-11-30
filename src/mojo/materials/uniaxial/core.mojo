from elements.bearing_state import BearingHistory
from std.collections import Array, List
from materials.fsam import FSAMState
from materials.uniaxial.mod_imk_pinching import ModIMKPinchingHistory, ModIMKPinchingParameters
from materials.uniaxial.mod_imk_peak_oriented import IMKPeakHistory, IMKPeakParameters
from materials.uniaxial.bilin import BilinHistory, BilinParameters
from materials.uniaxial.hysteretic import HystereticHistory, HystereticParameters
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
from materials.uniaxial.elastic_pp_gap import ElasticPPGapHistory, ElasticPPGapParameters
from materials.uniaxial.reinforcing_steel import ReinforcingSteelHistory
from materials.uniaxial.pinching4 import Pinching4History
from materials.uniaxial.multilinear import MultilinearHistory, StressStrainPoint
from materials.uniaxial.concrete04 import Concrete04History
from materials.uniaxial.concrete07 import Concrete07History, Concrete07Parameters
from materials.uniaxial.concrete06 import Concrete06History, concrete06_initial_tangent
from materials.uniaxial.steel4 import Steel4History
from materials.uniaxial.bouc_wen import BoucWenHistory, bouc_wen_initial_tangent
from materials.uniaxial.ramberg_osgood_steel import RambergOsgoodHistory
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


struct UniMaterialPointState[Components: Defaultable & Copyable & Deinitable](
    Defaultable, ImplicitlyCopyable, Movable
):
    var trial_only: Bool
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
    var initial_stress_strain: Float64
    var multilinear: MultilinearHistory
    var gap_history: List[ElasticPPGapHistory]
    var concrete04: List[Concrete04History]
    var concrete06: List[Concrete06History]
    var steel4: List[Steel4History]
    var ramberg_osgood: List[RambergOsgoodHistory]
    var steel02_fatigue: List[Steel02FatigueHistory]
    var concrete07: List[Concrete07History]
    var steel_brb: List[SteelBRBHistory]
    var steel_mp: List[SteelMPHistory]
    var bouc_wen: List[BoucWenHistory]
    var self_centering: List[SelfCenteringHistory]
    var hysteretic_sm: List[HystereticSMHistory]
    var imk: List[IMKHistory]
    var pinching4: List[Pinching4History]
    var reinforcing_steel: List[ReinforcingSteelHistory]

    def __init__(out self):
        self.trial_only = False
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
        self.initial_stress_strain = 0.0
        self.multilinear = MultilinearHistory()
        self.gap_history = []
        self.concrete04 = []
        self.concrete06 = []
        self.steel4 = []
        self.ramberg_osgood = []
        self.steel02_fatigue = []
        self.concrete07 = []
        self.steel_brb = []
        self.steel_mp = []
        self.bouc_wen = []
        self.self_centering = []
        self.hysteretic_sm = []
        self.imk = []
        self.pinching4 = []
        self.reinforcing_steel = []

    def __init__(out self, mat_def: UniMaterialDefinition):
        self.trial_only = False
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
        self.initial_stress_strain = 0.0
        self.multilinear = MultilinearHistory()
        self.gap_history = []
        self.concrete04 = []
        self.concrete06 = []
        self.steel4 = []
        self.ramberg_osgood = []
        self.steel02_fatigue = []
        self.concrete07 = []
        self.steel_brb = []
        self.steel_mp = []
        self.bouc_wen = []
        self.self_centering = []
        self.hysteretic_sm = []
        self.imk = []
        self.pinching4 = []
        self.reinforcing_steel = []
        self.fatigue.params = mat_def.fatigue
        if (
            mat_def.mat_type == UniMaterialTypeTag.IMKBilin
            or mat_def.mat_type == UniMaterialTypeTag.IMKPinching
        ):
            self.imk.append(IMKHistory(mat_def.parameters.value()[]))
        if mat_def.mat_type == UniMaterialTypeTag.HystereticSM:
            self.hysteretic_sm.append(HystereticSMHistory(mat_def.parameters.value()[]))
        if mat_def.mat_type == UniMaterialTypeTag.SelfCentering:
            var history = SelfCenteringHistory(mat_def.p0, mat_def.p2, mat_def.p3)
            self.self_centering = [history, history]
        if mat_def.mat_type == UniMaterialTypeTag.RambergOsgoodSteel:
            var history = RambergOsgoodHistory(0, 0.0, 0.0)
            self.ramberg_osgood = [history, history]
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
        if mat_def.mat_type == UniMaterialTypeTag.BoucWen:
            var history = BoucWenHistory(0.0, 0.0)
            self.bouc_wen = [history, history]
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
        if mat_def.mat_type == UniMaterialTypeTag.Concrete04:
            var history = Concrete04History(mat_def.p3, mat_def.p4 > 0.0)
            self.concrete04 = [history, history]
        if mat_def.mat_type == UniMaterialTypeTag.ReinforcingSteel:
            self.reinforcing_steel.append(ReinforcingSteelHistory(mat_def.parameters.value()[]))
        if mat_def.mat_type == UniMaterialTypeTag.BarSlip:
            self.pinching4.append(
                Pinching4History(mat_def.parameters.value()[], False, Int(mat_def.p2))
            )
        if mat_def.mat_type == UniMaterialTypeTag.Pinching4:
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
        self.tangent_t = tangent
        self.fatigue.initial_tangent = tangent
        self.retain_trial_tangent = (
            mat_def.mat_type == UniMaterialTypeTag.Hysteretic
            or mat_def.mat_type == UniMaterialTypeTag.IMKBilin
            or mat_def.mat_type == UniMaterialTypeTag.IMKPinching
            or mat_def.mat_type == UniMaterialTypeTag.HystereticSM
            or mat_def.mat_type == UniMaterialTypeTag.ElasticPP
            or mat_def.mat_type == UniMaterialTypeTag.Pinching4
            or mat_def.mat_type == UniMaterialTypeTag.BarSlip
        )
        self.retain_trial_response = (
            mat_def.mat_type == UniMaterialTypeTag.ElasticBilin
            or mat_def.mat_type == UniMaterialTypeTag.SteelBRB
            or mat_def.mat_type == UniMaterialTypeTag.BoucWen
            or mat_def.mat_type == UniMaterialTypeTag.Hardening
            or mat_def.mat_type == UniMaterialTypeTag.InitStrain
            or mat_def.mat_type == UniMaterialTypeTag.ElasticMultiLinear
        )
        if mat_def.mat_type == UniMaterialTypeTag.ElasticBilin and mat_def.p2 == 0.0:
            self.tangent_t = mat_def.p1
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
            or mat_def.mat_type == UniMaterialTypeTag.TzLiq1
        ):
            self.has_py_tz_qz = True
            var t0 = tz_simple1_init_state(
                mat_def.p0,
                mat_def.p1,
                mat_def.p2,
                mat_def.p4 if mat_def.mat_type == UniMaterialTypeTag.TzLiq1 else mat_def.p3,
                self.py_tz_qz,
            )
            self.tangent_c = t0
            self.tangent_t = t0
        elif mat_def.mat_type == UniMaterialTypeTag.QzSimple1:
            self.has_py_tz_qz = True
            var t0 = qz_simple1_init_state(
                mat_def.p0, mat_def.p1, mat_def.p2, mat_def.p3, mat_def.p4, self.py_tz_qz
            )
            self.tangent_c = t0
            self.tangent_t = t0
        if (
            mat_def.mat_type == UniMaterialTypeTag.PyLiq1
            or mat_def.mat_type == UniMaterialTypeTag.TzLiq1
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
        self.initial_stress_strain = existing.initial_stress_strain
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
        if len(self.ramberg_osgood) != len(existing.ramberg_osgood):
            self.ramberg_osgood = existing.ramberg_osgood.copy()
        else:
            for i in range(len(self.ramberg_osgood)):
                self.ramberg_osgood[i] = existing.ramberg_osgood[i]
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
        if len(self.gap_history) != len(existing.gap_history):
            self.gap_history = existing.gap_history.copy()
        elif len(self.gap_history) > 0:
            self.gap_history[0] = existing.gap_history[0]
        self.wall_history = existing.wall_history
        self.min_max = existing.min_max
        self.coupled_force = existing.coupled_force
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


def _uniaxial_tag_needs_rate(tag: Int) -> Bool:
    return (
        tag == UniMaterialTypeTag.ViscousDamper
        or tag == UniMaterialTypeTag.ViscoelasticGap
        or tag == UniMaterialTypeTag.BilinearOilDamper
        or tag == UniMaterialTypeTag.Maxwell
        or tag == UniMaterialTypeTag.Hertzdamp
        or tag == UniMaterialTypeTag.CoulombDamper
        or tag == UniMaterialTypeTag.Damper
        or tag == UniMaterialTypeTag.PySimple2
        or tag == UniMaterialTypeTag.PySimple3
        or tag == UniMaterialTypeTag.PyLiq1
        or tag == UniMaterialTypeTag.TzLiq1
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
        mat_def.mat_type == UniMaterialTypeTag.CoulombDamper
        or mat_def.mat_type == UniMaterialTypeTag.Damper
        or mat_def.mat_type == UniMaterialTypeTag.PySimple2
        or mat_def.mat_type == UniMaterialTypeTag.PySimple3
        or mat_def.mat_type == UniMaterialTypeTag.PyLiq1
        or mat_def.mat_type == UniMaterialTypeTag.TzLiq1
        or (mat_def.mat_type == UniMaterialTypeTag.Maxwell and mat_def.p4 != 0.0)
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
    if mat_def.mat_type == UniMaterialTypeTag.PySimple3:
        return mat_def.p2
    if (
        mat_def.mat_type == UniMaterialTypeTag.IMKBilin
        or mat_def.mat_type == UniMaterialTypeTag.IMKPinching
    ):
        return mat_def.p0
    if mat_def.mat_type == UniMaterialTypeTag.HystereticSM:
        return mat_def.p0
    if mat_def.mat_type == UniMaterialTypeTag.RambergOsgoodSteel:
        return mat_def.p1
    if (
        mat_def.mat_type == UniMaterialTypeTag.ViscoelasticGap
        or mat_def.mat_type == UniMaterialTypeTag.Hertzdamp
        or mat_def.mat_type == UniMaterialTypeTag.BilinearOilDamper
        or mat_def.mat_type == UniMaterialTypeTag.Damper
        or mat_def.mat_type == UniMaterialTypeTag.PySimple2
        or mat_def.mat_type == UniMaterialTypeTag.PySimple3
        or mat_def.mat_type == UniMaterialTypeTag.PyLiq1
        or mat_def.mat_type == UniMaterialTypeTag.TzLiq1
    ):
        return 0.0
    if (
        mat_def.mat_type == UniMaterialTypeTag.Maxwell
        or mat_def.mat_type == UniMaterialTypeTag.CoulombDamper
    ):
        return mat_def.p0
    if mat_def.mat_type == UniMaterialTypeTag.Concrete07:
        return mat_def.p2
    if mat_def.mat_type == UniMaterialTypeTag.ConfinedConcrete01:
        return mat_def.p0
    if mat_def.mat_type == UniMaterialTypeTag.SteelBRB:
        return mat_def.p0
    if mat_def.mat_type == UniMaterialTypeTag.SteelMP:
        return mat_def.p1
    if mat_def.mat_type == UniMaterialTypeTag.SelfCentering:
        return mat_def.p0
    if mat_def.mat_type == UniMaterialTypeTag.BoucWen:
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
        or mat_def.mat_type == UniMaterialTypeTag.InitStrain
        or mat_def.mat_type == UniMaterialTypeTag.InitStress
        or mat_def.mat_type == UniMaterialTypeTag.ElasticMultiLinear
        or mat_def.mat_type == UniMaterialTypeTag.MultiLinear
        or mat_def.mat_type == UniMaterialTypeTag.Pinching4
        or mat_def.mat_type == UniMaterialTypeTag.BarSlip
        or mat_def.mat_type == UniMaterialTypeTag.ReinforcingSteel
    ):
        return mat_def.p0
    if (
        mat_def.mat_type == UniMaterialTypeTag.Steel01
        or mat_def.mat_type == UniMaterialTypeTag.Steel01Thermal
    ):
        return mat_def.p1
    if mat_def.mat_type == UniMaterialTypeTag.Concrete01:
        return (2.0 * mat_def.p0) / mat_def.p1
    if (
        mat_def.mat_type == UniMaterialTypeTag.Steel02
        or mat_def.mat_type == UniMaterialTypeTag.Steel02Fatigue
    ):
        return mat_def.p1
    if mat_def.mat_type == UniMaterialTypeTag.Concrete02:
        return (2.0 * mat_def.p0) / mat_def.p1
    if mat_def.mat_type == UniMaterialTypeTag.ModIMKPinching:
        return mat_def.p0
    if mat_def.mat_type == UniMaterialTypeTag.ModIMKPeakOriented:
        return mat_def.imk_peak.initial_tangent()
    if mat_def.mat_type == UniMaterialTypeTag.Bilin:
        return mat_def.bilin.Ke0 * (1.0 + mat_def.bilin.nFactor)
    if mat_def.mat_type == UniMaterialTypeTag.Hysteretic:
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
    if mat_def.mat_type == UniMaterialTypeTag.TzSimple1:
        return tz_simple1_initial_tangent(mat_def.p0, mat_def.p1, mat_def.p2, mat_def.p3)
    if mat_def.mat_type == UniMaterialTypeTag.QzSimple1:
        return qz_simple1_initial_tangent(
            mat_def.p0, mat_def.p1, mat_def.p2, mat_def.p3, mat_def.p4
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
    if mat_def.mat_type == UniMaterialTypeTag.ElasticPPGap:
        return mat_def.elastic_pp_gap_params().initial_tangent()
    if mat_def.mat_type == UniMaterialTypeTag.Ratchet:
        return mat_def.ratchet_params().initial_tangent()
    if mat_def.mat_type == UniMaterialTypeTag.Viscous:
        return 0.0
    abort("unsupported uniaxial material")
