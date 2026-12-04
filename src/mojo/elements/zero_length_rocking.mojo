from std.math import cos, sin


@fieldwise_init
struct RockingProperties(ImplicitlyCopyable, Movable):
    var rotational: Float64
    var radius: Float64
    var angle: Float64
    var penalty: Float64
    var smoothing: Float64
    var displacement_tolerance: Float64
    var velocity_tolerance: Float64


struct ZeroLengthRocking(Copyable, Movable):
    var properties: RockingProperties
    var active: Bool
    var counter: Int
    var rotation: Float64
    var moment: Float64

    def __init__(out self, properties: RockingProperties):
        self.properties = properties
        self.active = False
        self.counter = 0
        self.rotation = 0
        self.moment = 0

    def evaluate(
        mut self, u: List[Float64], form_tangent: Bool, mut tangent: List[Float64]
    ) -> List[Float64]:
        var dofs = len(u)
        var ndf = dofs // 2
        var dx = u[ndf] - u[0]
        var dy = u[ndf + 1] - u[1]
        var rotation = u[ndf + 2] - u[2]
        self.rotation = rotation
        var sign = 1.0 if rotation > 0 else -1.0 if rotation < 0 else 0.0
        var s = sin(u[2] + self.properties.angle)
        var c = cos(u[2] + self.properties.angle)
        var radius = self.properties.radius
        var kr = self.properties.rotational
        var penalty = self.properties.penalty
        if not self.active:
            kr += penalty
        var signed_sine = sign * radius * sin(rotation)
        var signed_cosine = sign * radius * cos(rotation)
        var projected = dx * c + dy * s
        var lateral = -dx * s + dy * c
        var normal = projected + sign * radius * (1 - cos(rotation))
        var shear = lateral - signed_sine
        var xi = self.properties.smoothing
        if abs(rotation) < xi:
            var xi2 = xi * xi
            var alpha = -sin(xi) / (8 * xi2) - cos(xi) / (8 * xi * xi2)
            var beta = -0.5 * sin(xi) - 6 * alpha * xi2
            var gamma = sin(xi) - alpha * xi2 * xi2 - beta * xi2
            var r2 = rotation * rotation
            signed_cosine = radius * (4 * alpha * r2 + 2 * beta) * rotation
            shear = lateral - radius * (alpha * r2 * r2 + beta * r2 + gamma)
        var a: List[Float64] = [-c, -s, lateral - signed_sine, c, s, signed_sine]
        var b: List[Float64] = [s, -c, -projected + signed_cosine, -s, c, -signed_cosine]
        var force = List[Float64](length=dofs, fill=0)
        for i in range(6):
            force[i] = penalty * (a[i] * normal + b[i] * shear)
        force[2] -= kr * rotation
        force[5] += kr * rotation
        if form_tangent:
            tangent = List[Float64](length=dofs * dofs, fill=0)
            for i in range(6):
                for j in range(6):
                    tangent[i * dofs + j] = penalty * (a[i] * a[j] + b[i] * b[j])
            tangent[2 * dofs + 2] += kr
            tangent[5 * dofs + 5] += kr
            tangent[2 * dofs + 5] -= kr
            tangent[5 * dofs + 2] -= kr
        self.moment = (
            abs(force[5] - force[2])
            - radius * s * (force[3] - force[0])
            + radius * c * (force[4] - force[1])
        )
        return force^

    def commit(mut self, velocity: Float64):
        self.counter += 1
        if not self.active and self.moment > 0 and self.counter > 10:
            self.active = True
            self.counter = 0
        elif (
            self.active
            and self.counter >= 50
            and abs(self.rotation) <= self.properties.displacement_tolerance
            and abs(velocity) <= self.properties.velocity_tolerance
        ):
            self.active = False
            self.counter = 0
