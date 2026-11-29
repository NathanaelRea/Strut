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


struct BearingHistory(Copyable, Movable):
    var internal: BearingShear
    var committed_internal: BearingShear
    var displacement: BearingVector
    var committed_displacement: BearingVector
    var force: BearingVector
    var shear_tangent: BearingShearMatrix
    var friction_interval: Int
    var contact: Bool
    var uplift_scale: Float64

    def __init__(out self, stiffness: Float64 = 0.0):
        self.internal = BearingShear(fill=0)
        self.committed_internal = BearingShear(fill=0)
        self.displacement = BearingVector(fill=0)
        self.committed_displacement = BearingVector(fill=0)
        self.force = BearingVector(fill=0)
        self.shear_tangent = [[stiffness, 0.0], [0.0, stiffness]]
        self.friction_interval = 0
        self.contact = True
        self.uplift_scale = 1.0

    def commit(mut self):
        self.committed_displacement = self.displacement.copy()
        self.committed_internal = self.internal.copy()


def bearing_sign(value: Float64) -> Float64:
    if value > 0.0:
        return 1.0
    if value < 0.0:
        return -1.0
    return 0.0
