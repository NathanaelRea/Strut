from std.math import cos, sin, sqrt
from std.os import abort

comptime EndPoint = SIMD[DType.float64, 4]


@fieldwise_init
struct EndContactProperties(ImplicitlyCopyable, Movable):
    var reference_node: Int
    var radius: Float64
    var penalty: Optional[Float64]
    var gap_tolerance: Float64
    var force_tolerance: Float64
    var initially_active: Bool


def _norm(point: EndPoint) -> Float64:
    return sqrt((point * point).reduce_add())


def _rotated(initial: EndPoint, omega: EndPoint) -> EndPoint:
    var square = (omega * omega).reduce_add()
    var theta = sqrt(square)
    var sinc = sin(theta) / theta if theta > 0.005 else 1.0 - square / 6 + square * square / 120
    var cosc = (
        (1 - cos(theta)) / square if theta
        > 0.1 else 0.5
        - square / 24
        + square * square / 720
        - square * square * square / 40320
        + square * square * square * square / 3628800
    )
    var cross = EndPoint(
        omega[1] * initial[2] - omega[2] * initial[1],
        omega[2] * initial[0] - omega[0] * initial[2],
        omega[0] * initial[1] - omega[1] * initial[0],
        0,
    )
    return cos(theta) * initial + sinc * cross + cosc * (omega * initial).reduce_add() * omega


struct BeamEndContact(Copyable, Movable):
    var props: EndContactProperties
    var initial: EndPoint
    var normal: EndPoint
    var separation: EndPoint
    var projection: EndPoint
    var gap: Float64
    var multiplier: Float64
    var active: Bool
    var previous: Bool
    var in_bounds: Bool
    var force: List[Float64]

    def __init__(
        out self,
        props: EndContactProperties,
        primary: EndPoint,
        reference: EndPoint,
        secondary: EndPoint,
    ):
        self.props = props
        var axis = primary - reference
        var length = _norm(axis)
        if length == 0:
            abort("BeamEndContact3D beam reference coincides with contact end")
        self.initial = axis / length
        self.normal = self.initial
        self.separation = secondary - primary
        self.gap = (self.separation * self.normal).reduce_add()
        self.projection = self.separation - self.gap * self.normal
        self.in_bounds = _norm(self.projection) <= props.radius
        self.previous = props.initially_active
        self.active = self.in_bounds and self.previous
        self.multiplier = 0
        self.force = List[Float64](length=9 if props.penalty else 12, fill=0)

    def update(mut self, u: List[Float64], tangent: Bool, mut k: List[Float64]) -> List[Float64]:
        var delta = self.separation
        var rot = EndPoint(u[3], u[4], u[5], 0)
        for i in range(3):
            delta[i] += u[i + 6] - u[i]
        var omega = rot - (self.normal * rot).reduce_add() * self.normal
        self.normal = _rotated(self.initial, omega)
        self.gap = (delta * self.normal).reduce_add()
        if self.props.penalty:
            self.active = self.in_bounds and self.gap < self.props.gap_tolerance
            if not self.active:
                self.gap = 0
            self.multiplier = self.props.penalty.value() * self.gap if self.previous else 0.0
        else:
            self.multiplier = u[9]
        self.projection = delta - self.gap * self.normal
        var dofs = len(u)
        self.force = List[Float64](length=dofs, fill=0)
        if tangent:
            k = List[Float64](length=dofs * dofs, fill=0)
        if self.active:
            for i in range(3):
                var f = self.multiplier * self.normal[i]
                self.force[i] = -f if self.props.penalty else f
                self.force[6 + i] = -self.force[i]
                if tangent and self.props.penalty:
                    for j in range(3):
                        var v = self.props.penalty.value() * self.normal[i] * self.normal[j]
                        k[dofs * i + j] = v
                        k[dofs * i + 6 + j] = -v
                        k[dofs * (6 + i) + j] = -v
                        k[dofs * (6 + i) + 6 + j] = v
                elif tangent:
                    k[dofs * i + 9] = self.normal[i]
                    k[dofs * (6 + i) + 9] = -self.normal[i]
                    k[dofs * 9 + i] = self.normal[i]
                    k[dofs * 9 + 6 + i] = -self.normal[i]
        if not self.props.penalty:
            self.force[9] = -self.gap if self.active else self.multiplier
            if tangent:
                k[10 * dofs + 10] = 1
                k[11 * dofs + 11] = 1
                if not self.active:
                    k[9 * dofs + 9] = 1
        return self.force.copy()

    def commit(mut self):
        self.previous = self.gap < self.props.gap_tolerance
        self.in_bounds = _norm(self.projection) <= self.props.radius
        self.active = self.previous and self.in_bounds
        if not self.props.penalty and self.multiplier <= -self.props.force_tolerance:
            self.active = False
