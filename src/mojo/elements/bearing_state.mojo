from solver.rocking_numeric import invert_small_lapack, has_rocking_lapack
from elements.tfp_state import TFPHistory
from elements.fp_ptv_state import FPPTVHistory
from std.collections import List
from elements.triple_pendulum_thermal import (
    SlidingSurfaceParameters,
    SlidingSurfaceHistory,
    initial_factor,
)
from elements.friction_model import FrictionModel, friction_response
from elements.multi_fp_2d import MultiFP2dHistory
from elements.rubber_bearing import RubberBearingHistory

comptime BearingVector = Array[Float64, 12]
comptime BearingMatrix = Array[BearingVector, 12]
comptime BearingShear = Array[Float64, 2]
comptime BearingShearMatrix = Array[BearingShear, 2]
comptime BEARING_EPSILON = 2.220446049250313e-16


@fieldwise_init
struct BearingLaw(ImplicitlyCopyable):
    var stiffness: Float64
    var yield_force: Float64
    var alpha1: Float64
    var alpha2: Float64
    var exponent: Float64
    var eta: Float64
    var beta: Float64
    var gamma: Float64
    var iterations: Int
    var tolerance: Float64
    var radius: Float64
    var include_vertical: Bool
    var uplift_factor: Float64

    def __init__(out self):
        self = BearingLaw(0, 0, 0, 0, 2, 1, 0.5, 0.5, 25, 1e-12, 0, False, 1e-12)


@fieldwise_init
struct ModifiedBoucWenParameters(ImplicitlyCopyable):
    var stiffness: SIMD[DType.float64, 4]
    var pressure_scale: Float64
    var pressure_constant: Float64
    var temperature_scale: Float64


struct BearingHistory(Copyable, Movable):
    var internal: BearingShear
    var committed_internal: BearingShear
    var displacement: BearingVector
    var committed_displacement: BearingVector
    var force: BearingVector
    var shear_tangent: BearingShearMatrix
    var bouc_wen_secant: BearingShearMatrix
    var friction_interval: Int
    var contact: Bool
    var local_update_failed: Bool
    var uplift_scale: Float64
    var ptv: List[FPPTVHistory]
    var tfp: List[TFPHistory]
    var triple: List[TriplePendulumHistory]
    var rubber: List[RubberBearingHistory]
    var multi_fp: List[MultiFP2dHistory]

    def __init__(out self, stiffness: Float64 = 0.0):
        self.internal = BearingShear(fill=0)
        self.committed_internal = BearingShear(fill=0)
        self.displacement = BearingVector(fill=0)
        self.committed_displacement = BearingVector(fill=0)
        self.force = BearingVector(fill=0)
        self.shear_tangent = [[stiffness, 0.0], [0.0, stiffness]]
        self.bouc_wen_secant = [[0.0, 0.0], [0.0, 0.0]]
        self.friction_interval = 0
        self.contact = True
        self.local_update_failed = False
        self.uplift_scale = 1.0
        self.ptv = []
        self.tfp = []
        self.triple = []
        self.rubber = []
        self.multi_fp = []

    def commit(mut self):
        self.committed_displacement = self.displacement.copy()
        self.committed_internal = self.internal.copy()
        if len(self.tfp) != 0:
            self.tfp[0].commit()
        if len(self.triple) != 0:
            self.triple[0].commit()
        if len(self.rubber) != 0:
            self.rubber[0].commit(self.displacement, self.force)
        if len(self.multi_fp) != 0:
            self.multi_fp[0].commit(self.force[1])


def bearing_sign(value: Float64) -> Float64:
    if value > 0.0:
        return 1.0
    if value < 0.0:
        return -1.0
    return 0.0


comptime PendulumSurfaces = Array[Float64, 3]


@fieldwise_init
struct TriplePendulumParameters(Copyable, Movable):
    var lengths: PendulumSurfaces
    var limits: PendulumSurfaces
    var weight: Float64
    var yield_displacement: Float64
    var tension_stiffness: Float64
    var minimum_vertical_force: Float64
    var tolerance: Float64
    var sliding: Optional[SlidingSurfaceParameters]

    def __init__(out self):
        self = TriplePendulumParameters(
            PendulumSurfaces(fill=0), PendulumSurfaces(fill=0), 0, 0, 0, 0, 0, None
        )


@fieldwise_init
struct PendulumSegment(Copyable, Movable):
    var displacement: BearingShear
    var plastic: BearingShear
    var backstress: BearingShear
    var tangent: BearingShearMatrix

    def __init__(out self, elastic: Float64):
        self = PendulumSegment(
            BearingShear(fill=0),
            BearingShear(fill=0),
            BearingShear(fill=0),
            [[elastic, 0.0], [0.0, elastic]],
        )


@fieldwise_init
struct PendulumShearState(Copyable, Movable):
    var segments: Array[PendulumSegment, 3]
    var friction: PendulumSurfaces
    var force: BearingShear
    var tangent: BearingShearMatrix

    def __init__(out self, elastic: Float64):
        self = PendulumShearState(
            Array[PendulumSegment, 3](fill=PendulumSegment(elastic)),
            PendulumSurfaces(fill=0),
            BearingShear(fill=0),
            [[elastic / 3.0, 0.0], [0.0, elastic / 3.0]],
        )


def condense_pendulum_tangent(mut trial: PendulumShearState) -> Bool:
    # StiffnessForm eliminates the two internal slider nodes. Adding
    # compliances in series changes the rounding of the displacement
    # increments that feed the thermal history.
    ref first = trial.segments[0].tangent
    ref middle = trial.segments[1].tangent
    ref last = trial.segments[2].tangent
    var ktt = Array[Float64, 16](fill=0.0)
    for i in range(2):
        for j in range(2):
            ktt[4 * j + i] = first[i][j] + middle[i][j]
            ktt[4 * j + 2 + i] = -middle[i][j]
            ktt[4 * (j + 2) + i] = -middle[i][j]
            ktt[4 * (j + 2) + 2 + i] = middle[i][j] + last[i][j]
    try:
        if not invert_small_lapack[4](ktt):
            return False
    except:
        return False
    for i in range(2):
        var a = last[i][0] * ktt[10] + last[i][1] * ktt[11]
        var b = last[i][0] * ktt[14] + last[i][1] * ktt[15]
        for j in range(2):
            trial.tangent[i][j] = last[i][j] - (a * last[0][j] + b * last[1][j])
    return True


struct TriplePendulumHistory(Copyable, Movable):
    var trial: PendulumShearState
    var committed: PendulumShearState
    var elastic: Float64
    var normal: Float64
    var committed_normal: Float64
    var vertical_tangent: Float64
    var speeds: PendulumSurfaces
    var thermal: List[SlidingSurfaceHistory]
    var friction_intervals: Array[Int, 3]

    def __init__(out self, parameters: TriplePendulumParameters, friction: List[FrictionModel]):
        self.friction_intervals = Array[Int, 3](fill=0)
        var friction_at_rest = friction_response(
            friction[0], parameters.weight, 0.0, self.friction_intervals[0]
        ).coefficient
        self.thermal = []
        if parameters.sliding:
            friction_at_rest *= initial_factor(parameters.sliding.value())
            self.thermal.append(SlidingSurfaceHistory())
        self.elastic = 3.0 * friction_at_rest / parameters.yield_displacement
        self.committed = PendulumShearState(self.elastic)
        # Initialize the condensed tangent once. An incomplete subdivision
        # can leave individual segments ahead of the last complete tangent.
        if parameters.sliding and has_rocking_lapack():
            _ = condense_pendulum_tangent(self.committed)
        self.trial = self.committed.copy()
        self.normal = parameters.weight
        self.committed_normal = parameters.weight
        self.vertical_tangent = 0.0
        self.speeds = PendulumSurfaces(fill=0)

    def commit(mut self):
        self.committed = self.trial.copy()
        self.committed_normal = self.normal
        if len(self.thermal):
            self.thermal[0].commit()
