from std.collections import List
from std.math import abs, log10, pow, round, sqrt
from std.os import abort
from std.utils import StaticTuple

from elements.asd_boundary_3d import ASDGeometry3D, BoundaryOrder
from elements.continuum import ContinuumVector


comptime BoundaryVector = StaticTuple[Float64, 24]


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
    var series_z: Int


def _add_pair(mut matrix: List[Float64], one: Int, two: Int, value: Float64):
    matrix[8 * one + one] += value
    matrix[8 * two + two] += value
    matrix[8 * one + two] -= value
    matrix[8 * two + one] -= value


def _multiply(
    width: Int, matrix: List[Float64], vector: BoundaryVector, mut result: BoundaryVector
):
    for i in range(width):
        for j in range(width):
            result[i] += matrix[width * i + j] * vector[j]


struct ASDAbsorbingBoundary(Copyable, Movable):
    var element: Int
    var properties: ASDAbsorbingParameters
    var order: BoundaryOrder
    var dimension: Int
    var dofs: Int
    var geometry_3d: Optional[ASDGeometry3D]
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
        var points: List[ContinuumVector],
        properties: ASDAbsorbingParameters,
        boundary: String,
        dimension: Int,
    ):
        self.element = element
        self.properties = properties
        self.order = BoundaryOrder(fill=0)
        self.dimension = dimension
        self.dofs = len(points) * dimension
        self.geometry_3d = None
        self.lx = 0.0
        self.ly = 0.0
        self.absorbing = False
        self.origin = BoundaryVector(fill=0.0)
        self.reaction = BoundaryVector(fill=0.0)
        self.base_action = BoundaryVector(fill=0.0)
        self.stiffness = []
        self.damping = []
        self.mass = []
        self.free_field_stiffness = []
        if dimension == 3:
            var geometry = ASDGeometry3D(points^, boundary)
            self.order = geometry.order
            self.geometry_3d = geometry^
        else:
            self._sort_2d(points)
        self._form_matrices()

    def _sort_2d(mut self, points: List[ContinuumVector]):
        var properties = self.properties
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

    def input_dof(self, index: Int) -> Int:
        return self.dimension * self.order[index // self.dimension] + index % self.dimension

    def input_matrix(self, matrix: List[Float64]) -> List[Float64]:
        var result: List[Float64] = []
        result.resize(self.dofs * self.dofs, 0.0)
        for i in range(self.dofs):
            for j in range(self.dofs):
                result[self.dofs * self.input_dof(i) + self.input_dof(j)] = matrix[
                    self.dofs * i + j
                ]
        return result^

    def _form_matrices(mut self):
        self.stiffness = []
        self.damping = []
        self.mass = []
        self.free_field_stiffness = []
        var count = self.dofs * self.dofs
        self.stiffness.resize(count, 0.0)
        self.damping.resize(count, 0.0)
        self.mass.resize(count, 0.0)
        self.free_field_stiffness.resize(count, 0.0)
        if self.geometry_3d:
            self.geometry_3d.value().form_matrices(
                self.absorbing,
                self.properties.shear,
                self.properties.poisson,
                self.properties.density,
                self.stiffness,
                self.damping,
                self.mass,
                self.free_field_stiffness,
            )
            return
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
                abort("ASD absorbing boundaries only accept a transition from stage 0 to stage 1")
            self.reaction = BoundaryVector(fill=0.0)
            var relative = BoundaryVector(fill=0.0)
            for i in range(self.dofs):
                relative[i] = self.origin[i] - u[i]
            _multiply(self.dofs, self.stiffness, relative, self.reaction)
            self.origin = u
            self.absorbing = True
        elif name == "G":
            self.properties.shear = value
        elif name == "v":
            self.properties.poisson = value
        elif name == "rho":
            self.properties.density = value
        else:
            abort("unsupported ASD absorbing boundary parameter " + name)
        self._form_matrices()

    def set_base_velocity(mut self, vx: Float64, vy: Float64, vz: Float64):
        if not self.absorbing or not self.properties.bottom:
            return
        if self.geometry_3d:
            ref geometry = self.geometry_3d.value()
            var mu = self.properties.shear
            var v = self.properties.poisson
            var rho = self.properties.density
            var lam = 2.0 * mu * v / (1.0 - 2.0 * v)
            var shear = -rho * geometry.sizes[0] * geometry.sizes[1] * sqrt(mu / rho) / 2.0
            var normal = (
                -rho * geometry.sizes[0] * geometry.sizes[1] * sqrt((lam + 2.0 * mu) / rho) / 2.0
            )
            for pair in geometry.pairs:
                var i = 3 * pair.interior
                self.base_action[i] = pair.weight * shear * vx
                self.base_action[i + 1] = pair.weight * shear * vy
                self.base_action[i + 2] = pair.weight * normal * vz
            return
        for i in range(2):
            var d = 2 + 4 * i
            self.base_action[d] = -2.0 * vx * self.damping[9 * d]
            self.base_action[d + 1] = -2.0 * vy * self.damping[9 * (d + 1)]

    def resisting_force(self, u: BoundaryVector) -> BoundaryVector:
        var relative = BoundaryVector(fill=0.0)
        var force = BoundaryVector(fill=0.0)
        for i in range(self.dofs):
            relative[i] = u[i] - self.origin[i]
            force[i] = self.base_action[i] - self.reaction[i]
        _multiply(self.dofs, self.stiffness, relative, force)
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
