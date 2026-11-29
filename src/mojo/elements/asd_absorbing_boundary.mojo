from std.collections import List
from std.math import abs, log10, pow, round, sqrt
from std.os import abort
from std.utils import StaticTuple

from elements.continuum import ContinuumVector


comptime BoundaryVector = StaticTuple[Float64, 8]


@fieldwise_init
struct ASDAbsorbingParameters(ImplicitlyCopyable, Movable):
    var shear: Float64
    var poisson: Float64
    var density: Float64
    var thickness: Float64
    var bottom: Bool
    var left: Bool
    var right: Bool
    var series_x: Int
    var series_y: Int


def _add_pair(mut matrix: List[Float64], one: Int, two: Int, value: Float64):
    matrix[8 * one + one] += value
    matrix[8 * two + two] += value
    matrix[8 * one + two] -= value
    matrix[8 * two + one] -= value


def _multiply(matrix: List[Float64], vector: BoundaryVector, mut result: BoundaryVector):
    for i in range(8):
        for j in range(8):
            result[i] += matrix[8 * i + j] * vector[j]


struct ASDAbsorbingBoundary2D(Copyable, Movable):
    var element: Int
    var properties: ASDAbsorbingParameters
    var order: StaticTuple[Int, 4]
    var lx: Float64
    var ly: Float64
    var absorbing: Bool
    var origin: BoundaryVector
    var reaction: BoundaryVector
    var base_action: BoundaryVector
    var stiffness: List[Float64]
    var damping: List[Float64]
    var mass: List[Float64]
    var free_field_stiffness: List[Float64]

    def __init__(
        out self,
        element: Int,
        points: StaticTuple[ContinuumVector, 4],
        properties: ASDAbsorbingParameters,
    ):
        self.element = element
        self.properties = properties
        self.order = StaticTuple[Int, 4](fill=0)
        var xmin = points[0][0]
        var xmax = xmin
        var ymin = points[0][1]
        var ymax = ymin
        for i in range(1, 4):
            xmin = min(xmin, points[i][0])
            xmax = max(xmax, points[i][0])
            ymin = min(ymin, points[i][1])
            ymax = max(ymax, points[i][1])
        var tolerance = max(1.0e-10 * max(xmax - xmin, ymax - ymin), 2.220446049250313e-16)
        var direction = -1.0 if properties.right else 1.0
        for i in range(1, 4):
            var j = i
            while j > 0:
                var previous = points[self.order[j - 1]]
                var dx = direction * (points[i][0] - previous[0])
                if dx > tolerance or (
                    abs(dx) <= tolerance and points[i][1] >= previous[1] - tolerance
                ):
                    break
                self.order[j] = self.order[j - 1]
                j -= 1
            self.order[j] = i
        self.lx = abs(points[self.order[2]][0] - points[self.order[0]][0])
        self.ly = abs(points[self.order[1]][1] - points[self.order[0]][1])
        self.absorbing = False
        self.origin = BoundaryVector(fill=0.0)
        self.reaction = BoundaryVector(fill=0.0)
        self.base_action = BoundaryVector(fill=0.0)
        self.stiffness = []
        self.damping = []
        self.mass = []
        self.free_field_stiffness = []
        self._form_matrices()

    def input_dof(self, index: Int) -> Int:
        return 2 * self.order[index // 2] + index % 2

    def input_matrix(self, matrix: List[Float64]) -> List[Float64]:
        var result: List[Float64] = []
        result.resize(64, 0.0)
        for i in range(8):
            for j in range(8):
                result[8 * self.input_dof(i) + self.input_dof(j)] = matrix[8 * i + j]
        return result^

    def _form_matrices(mut self):
        self.stiffness = []
        self.damping = []
        self.mass = []
        self.free_field_stiffness = []
        self.stiffness.resize(64, 0.0)
        self.damping.resize(64, 0.0)
        self.mass.resize(64, 0.0)
        self.free_field_stiffness.resize(64, 0.0)
        var t = self.properties.thickness
        var mu = self.properties.shear
        var v = self.properties.poisson
        var rho = self.properties.density
        var bottom = self.properties.bottom
        var order = round(log10(mu * t))
        var single = pow(10.0, order + 8.0)
        if not self.absorbing:
            var multiple = pow(10.0, order + 3.0)
            var fixed_dir = 1 if bottom else 0
            for node in range(4):
                var d = 2 * node + fixed_dir
                self.stiffness[9 * d] += single
            if bottom:
                _add_pair(self.stiffness, 0, 2, multiple)
                _add_pair(self.stiffness, 4, 6, multiple)
            else:
                _add_pair(self.stiffness, 1, 5, multiple)
                _add_pair(self.stiffness, 3, 7, multiple)
            return

        var lam = 2.0 * mu * v / (1.0 - 2.0 * v)
        var vp = sqrt((lam + 2.0 * mu) / rho)
        var vs = sqrt(mu / rho)
        if bottom:
            for i in range(2):
                var d = 4 * i
                self.stiffness[9 * d] += single
                self.stiffness[9 * (d + 1)] += single
        else:
            var half_mass = rho * t * self.lx * self.ly / 2.0
            for i in range(4):
                self.mass[9 * i] = half_mass
            var column = self.lx * t / self.ly
            _add_pair(self.free_field_stiffness, 0, 2, column * mu)
            _add_pair(self.free_field_stiffness, 1, 3, column * (lam + 2.0 * mu))
            self.stiffness = self.free_field_stiffness.copy()
            var normal = -1.0 if self.properties.right else 1.0
            for node in range(2, 4):
                var row = 16 * node
                self.stiffness[row + 1] -= lam * normal * t / 2.0
                self.stiffness[row + 3] += lam * normal * t / 2.0
                self.stiffness[row + 8] -= mu * normal * t / 2.0
                self.stiffness[row + 10] += mu * normal * t / 2.0

        var corner = bottom and (self.properties.left or self.properties.right)
        var length = self.lx if bottom else self.ly
        var scale = length * rho * t / (1.0 if corner else 2.0)
        var first = 2 if bottom else 4
        var stride = 4 if bottom else 2
        for i in range(1 if corner else 2):
            var soil = first + i * stride
            var outside = i * stride
            for axis in range(2):
                var coefficient = scale * (vs if (axis == 0) == bottom else vp)
                var row = soil + axis
                self.damping[8 * row + outside + axis] -= coefficient
                self.damping[9 * row] += coefficient

    def update_parameter(mut self, name: String, value: Float64, u: BoundaryVector):
        if name == "stage":
            if self.absorbing or Int(value) != 1:
                abort("ASDAbsorbingBoundary2D only accepts a transition from stage 0 to stage 1")
            self.reaction = BoundaryVector(fill=0.0)
            var relative = BoundaryVector(fill=0.0)
            for i in range(8):
                relative[i] = self.origin[i] - u[i]
            _multiply(self.stiffness, relative, self.reaction)
            self.origin = u
            self.absorbing = True
        elif name == "G":
            self.properties.shear = value
        elif name == "v":
            self.properties.poisson = value
        elif name == "rho":
            self.properties.density = value
        else:
            abort("unsupported ASDAbsorbingBoundary2D parameter " + name)
        self._form_matrices()

    def set_base_velocity(mut self, vx: Float64, vy: Float64):
        if not self.absorbing or not self.properties.bottom:
            return
        for i in range(2):
            var d = 2 + 4 * i
            self.base_action[d] = -2.0 * vx * self.damping[9 * d]
            self.base_action[d + 1] = -2.0 * vy * self.damping[9 * (d + 1)]

    def resisting_force(self, u: BoundaryVector) -> BoundaryVector:
        var relative = BoundaryVector(fill=0.0)
        var force = BoundaryVector(fill=0.0)
        for i in range(8):
            relative[i] = u[i] - self.origin[i]
            force[i] = self.base_action[i] - self.reaction[i]
        _multiply(self.stiffness, relative, force)
        return force

    def response(self, name: String) -> Float64:
        if name == "stage":
            return Float64(Int(self.absorbing))
        if name == "G":
            return self.properties.shear
        if name == "v":
            return self.properties.poisson
        if name == "rho":
            return self.properties.density
        return 2.0 * self.properties.shear * (1.0 + self.properties.poisson)
