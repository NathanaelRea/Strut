from std.collections import List
from std.math import sqrt
from std.os import abort
from std.utils import StaticTuple

from elements.continuum import ContinuumVector


comptime LysmerTriangleVector = StaticTuple[Float64, 9]


@fieldwise_init
struct LysmerTriangleParameters(ImplicitlyCopyable, Movable):
    var density: Float64
    var vp: Float64
    var vs: Float64
    var length: Float64
    var stage: Int


struct LysmerTriangle(Copyable, Movable):
    var element: Int
    var properties: LysmerTriangleParameters
    var area: Float64
    var normal: ContinuumVector
    var stiffness: List[Float64]
    var damping: List[Float64]
    var spring_force: LysmerTriangleVector
    var resisting_force: LysmerTriangleVector

    def __init__(
        out self,
        element: Int,
        a: ContinuumVector,
        b: ContinuumVector,
        c: ContinuumVector,
        var properties: LysmerTriangleParameters,
    ):
        self.element = element
        var x = b - a
        var y = c - a
        var n = ContinuumVector(
            x[1] * y[2] - x[2] * y[1],
            x[2] * y[0] - x[0] * y[2],
            x[0] * y[1] - x[1] * y[0],
            0.0,
        )
        var norm = sqrt((n * n).reduce_add())
        if norm <= 0.0:
            abort("LysmerTriangle requires a nonzero area")
        self.area = 0.5 * norm
        self.normal = n / norm
        if properties.length == 0.0:
            var z = b - c
            properties.length = (
                sqrt((x * x).reduce_add()) + sqrt((y * y).reduce_add()) + sqrt((z * z).reduce_add())
            ) / 3.0
        self.properties = properties
        self.stiffness = []
        self.stiffness.resize(81, 0.0)
        self.damping = []
        self.damping.resize(81, 0.0)
        self.spring_force = LysmerTriangleVector(fill=0.0)
        self.resisting_force = LysmerTriangleVector(fill=0.0)
        self._form_matrices()

    def _form_matrices(mut self):
        var stage = self.properties.stage
        var elastic = stage == 1 or stage == 2
        var viscous = stage == 0 or stage == 2 or stage == 3
        var density = self.properties.density
        var vp = self.properties.vp
        var vs = self.properties.vs
        var stiffness = 0.0
        if elastic:
            var shear = density * vs * vs
            var constrained = density * vp * vp
            stiffness = shear * (3.0 * constrained - 4.0 * shear) / (constrained - shear)
            stiffness /= self.properties.length
        # OpenSees gives the triple product a 9-by-3 interpolation matrix.
        # Its release implementation interprets the buffer as 3-by-9.
        for i in range(9):
            for j in range(9):
                var row = i // 3
                var col = j // 3
                var projection = self.normal[row] * self.normal[col]
                var slot = 9 * i + j
                self.stiffness[slot] = 0.25 * self.area * stiffness * projection
                self.damping[slot] = 0.0
                if viscous:
                    self.damping[slot] = (
                        0.25
                        * self.area
                        * density
                        * ((vs if row == col else 0.0) + (vp - vs) * projection)
                    )

    def update_parameter(mut self, name: String, value: Float64):
        if name == "stage":
            self.properties.stage = Int(value)
        elif name == "rho":
            self.properties.density = value
        elif name == "Vp":
            self.properties.vp = value
        elif name == "Vs":
            self.properties.vs = value
        else:
            abort("unsupported LysmerTriangle parameter " + name)
        self._form_matrices()

    def _capture_spring_force(mut self, displacement: LysmerTriangleVector):
        for i in range(9):
            var force = 0.0
            for j in range(9):
                force += self.stiffness[9 * i + j] * displacement[j]
            self.spring_force[i] = force

    def evaluate(
        mut self,
        displacement: LysmerTriangleVector,
        form_tangent: Bool,
        mut force: LysmerTriangleVector,
        mut matrix: List[Float64],
    ):
        var stage = self.properties.stage
        self.resisting_force = LysmerTriangleVector(fill=0.0)
        if stage == 0:
            self.spring_force = LysmerTriangleVector(fill=0.0)
        elif stage == 1 or stage == 2:
            self._capture_spring_force(displacement)
        elif stage == 3:
            for i in range(9):
                self.resisting_force[i] = -self.spring_force[i]
        force = self.resisting_force
        if form_tangent:
            matrix = self.stiffness.copy()

    def record(mut self, displacement: LysmerTriangleVector) -> List[Float64]:
        var stage = self.properties.stage
        if stage == 1 or stage == 2:
            self._capture_spring_force(displacement)
        var result: List[Float64] = []
        for i in range(9):
            if stage == 3:
                self.resisting_force[i] -= self.spring_force[i]
            result.append(self.resisting_force[i])
        return result^
