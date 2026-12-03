from std.math import abs, hypot, pow
from std.os import abort
from elements.utils import _ensure_zero_vector

comptime WheelDofs = Array[Int, 5]
comptime WheelShape = Array[Float64, 5]


@fieldwise_init
struct WheelRailParameters(Copyable, Movable):
    var step: Float64
    var speed: Float64
    var location: Float64
    var radius: Float64
    var inertia: Float64
    var modulus: Float64
    var area: Float64
    var stationary_steps: Int
    var irregularity: List[Float64]
    var locations: List[Float64]


struct WheelRail(Copyable, Movable):
    var parameters: WheelRailParameters
    var rail_x: List[Float64]
    var rail_length: List[Float64]
    var location: Float64
    var beam: Int
    var step: Int
    var irregularity: Float64
    var contact_stiffness_constant: Float64
    var dofs: WheelDofs
    var shape: WheelShape
    var flexibility: Float64
    var contact: SIMD[DType.float64, 8]
    var force: List[Float64]

    def __init__(
        out self,
        parameters: WheelRailParameters,
        var x: List[Float64],
        y: List[Float64],
    ):
        if (
            len(x) < 2
            or parameters.radius <= 0.0
            or parameters.modulus <= 0.0
            or parameters.inertia <= 0.0
        ):
            abort("WheelRail requires at least two rail nodes and positive radius, E and I")
        if len(parameters.locations) < 2 or len(parameters.locations) != len(
            parameters.irregularity
        ):
            abort("WheelRail requires matching rail irregularity samples and locations")
        self.parameters = parameters.copy()
        self.rail_length = []
        for i in range(len(x) - 1):
            if x[i + 1] <= x[i]:
                abort("WheelRail requires increasing rail node x-coordinates")
            self.rail_length.append(hypot(x[i + 1] - x[i], y[i + 1] - y[i]))
        for i in range(len(parameters.locations) - 1):
            if parameters.locations[i + 1] <= parameters.locations[i]:
                abort("WheelRail roughness positions must be strictly increasing")
        self.location = parameters.location
        self.rail_x = x^
        self.beam = 0
        self.step = 1
        self.irregularity = 0.0
        self.contact_stiffness_constant = 4.57e-8 * pow(parameters.radius, -0.149)
        self.dofs = WheelDofs(fill=0)
        self.shape = WheelShape(fill=0.0)
        self.flexibility = 0.0
        self.contact = 0.0
        self.force = List[Float64](length=3 * (len(self.rail_x) + 1), fill=0.0)
        self.update_position()

    def update_position(mut self):
        while (
            self.beam < len(self.rail_length) - 1
            and self.location > self.rail_x[self.beam + 1] + 1.0e-14
        ):
            self.beam += 1
        var a = self.location - self.rail_x[self.beam]
        var length = self.rail_length[self.beam]
        var b = length - a
        var p = 2.0 * a / length
        var q = 2.0 - p
        self.shape = [
            -1.0,
            0.25 * q * q * (1.0 + p),
            0.125 * length * q * q * p,
            0.25 * p * p * (3.0 - p),
            -0.125 * length * p * p * q,
        ]
        var rear = 3 * (self.beam + 1)
        self.dofs = [1, rear + 1, rear + 2, rear + 4, rear + 5]
        self.flexibility = pow(a * b, 3.0) / (
            3.0 * self.parameters.modulus * self.parameters.inertia * length * length * length
        )
        self.irregularity = 0.0
        ref locations = self.parameters.locations
        ref values = self.parameters.irregularity
        for i in range(1, len(locations)):
            if (
                self.location > locations[i - 1] + 1.0e-14
                and self.location <= locations[i] + 1.0e-14
            ):
                self.irregularity = values[i - 1] + (self.location - locations[i - 1]) * (
                    values[i] - values[i - 1]
                ) / (locations[i] - locations[i - 1])
                break

    def commit(mut self):
        self.step += 1
        if self.step > self.parameters.stationary_steps:
            self.location += self.parameters.step * self.parameters.speed
            self.update_position()

    def evaluate(
        mut self,
        u: List[Float64],
        tangent: Bool,
        mut stiffness: List[Float64],
    ) -> List[Float64]:
        var rail = 0.0
        var local_x = (self.location - self.rail_x[self.beam]) / self.rail_length[self.beam]
        var rail_x = (1.0 - local_x) * u[self.dofs[1] - 1] + local_x * u[self.dofs[3] - 1]
        for i in range(1, 5):
            rail += self.shape[i] * u[self.dofs[i]]
        var closure = rail - u[1] + self.irregularity
        var normal = 0.0
        var g = self.contact_stiffness_constant
        if closure > 0.0:
            var low = 0.0
            var high = pow(closure / g, 1.5)
            var last = 0.5 * (low + high)
            var last_bisection_error = 0.0
            for _ in range(128):
                var residual = closure - last * self.flexibility - g * pow(last, 0.666666666666667)
                var slope = -(2.0 / 3.0) * g * pow(last, -1.0 / 3.0) - self.flexibility
                normal = last - residual / slope
                if normal > high or normal < low:
                    normal = 0.5 * (low + high)
                    last_bisection_error = (
                        closure - normal * self.flexibility - g * pow(normal, 0.666666666666667)
                    )
                    var high_error = (
                        closure - high * self.flexibility - g * pow(high, 0.666666666666667)
                    )
                    if last_bisection_error == 0.0:
                        break
                    if last_bisection_error * high_error < 0.0:
                        low = normal
                    else:
                        high = normal
                if abs(normal - last) < 1.0e-5 and abs(last_bisection_error - residual) < 1.0e-11:
                    break
                last = normal
        var compliance = self.flexibility * normal
        self.contact = SIMD[DType.float64, 8](
            closure - compliance, compliance, normal, 0.0, rail_x, rail, 0.0, 0.0
        )
        _ensure_zero_vector(self.force, len(u))
        for i in range(5):
            self.force[self.dofs[i]] = normal * self.shape[i]
        if tangent:
            _ensure_zero_vector(stiffness, len(u) * len(u))
            if normal > 0.0:
                var derivative = 1.0 / (
                    self.flexibility + (2.0 / 3.0) * g * pow(normal, -1.0 / 3.0)
                )
                for i in range(5):
                    for j in range(5):
                        stiffness[self.dofs[i] * len(u) + self.dofs[j]] = (
                            derivative * self.shape[i] * self.shape[j]
                        )
            elif self.step <= self.parameters.stationary_steps:
                var empirical: Array[WheelShape, 5] = [
                    [821077.0, -1.64002e6, -1.64002e6, -612730.0, 8.19009e6],
                    [0.0, 1.64002e6, 1639.94, 0.00305968, -0.0408973],
                    [0.0, 0.0, 16419.9, 0.030635, -0.409484],
                    [0.0, 0.0, 0.0, 0.00114313, -0.0152797],
                    [0.0, 0.0, 0.0, 0.0, 0.204237],
                ]
                for i in range(5):
                    for j in range(i, 5):
                        stiffness[self.dofs[i] * len(u) + self.dofs[j]] = empirical[i][j]
        return self.force.copy()

    def record(self, response: String) -> List[Float64]:
        var values: List[Float64] = []
        if response == "activeData":
            for i in range(5):
                values.append(Float64(self.dofs[i]))
            values.append(Float64(self.beam))
            values.append(self.location)
        elif response == "contactData":
            for i in range(7):
                values.append(self.contact[i])
            values[3] = self.irregularity
        elif response == "localForce":
            for i in range(5):
                values.append(self.force[self.dofs[i]])
        else:
            return self.force.copy()
        return values^
