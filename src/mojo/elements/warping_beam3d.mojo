from std.utils import StaticTuple
from elements.corotational3d import (
    Corotational3dState,
    Corotational3dTrial,
    WarpingMatrix,
    WarpingVector,
    warping3d_basic_coordinates,
    warping3d_global_response,
)
from materials import UniMaterialDef, UniMaterialState, uniaxial_commit, uniaxial_set_trial_strain
from materials.uniaxial.ops import uniaxial_revert_trial

comptime _SectionVector = Array[Float64, 8]
comptime _SectionForce = Array[Float64, 6]
comptime _SectionMatrix = Array[Float64, 36]
comptime _Interpolation = Array[WarpingVector, 8]


struct WarpingFiberPoint(Copyable, Movable):
    var y: Float64
    var z: Float64
    var omega: Float64
    var area: Float64
    var material: UniMaterialDef
    var state: UniMaterialState

    def __init__(
        out self, y: Float64, z: Float64, omega: Float64, area: Float64, material: UniMaterialDef
    ):
        self.y = -y
        self.z = z
        self.omega = omega
        self.area = area
        self.material = material.copy()
        self.state = UniMaterialState(material)


struct WarpingFiberSection(Copyable, Movable):
    var fibers: List[WarpingFiberPoint]
    var torsion: UniMaterialDef
    var torsion_state: UniMaterialState
    var deformation: _SectionVector
    var force: _SectionForce

    def __init__(out self, var fibers: List[WarpingFiberPoint], torsion: UniMaterialDef):
        self.fibers = fibers^
        self.torsion = torsion.copy()
        self.torsion_state = UniMaterialState(torsion)
        self.deformation = _SectionVector(fill=0.0)
        self.force = _SectionForce(fill=0.0)

    def commit(mut self):
        uniaxial_commit(self.torsion_state)
        for i in range(len(self.fibers)):
            uniaxial_commit(self.fibers[i].state)

    def revert(mut self):
        uniaxial_revert_trial(self.torsion_state)
        for i in range(len(self.fibers)):
            uniaxial_revert_trial(self.fibers[i].state)

    def evaluate(mut self, e: _SectionVector) -> _SectionMatrix:
        var stiffness = _SectionMatrix(fill=0.0)
        self.deformation = e.copy()
        self.force = _SectionForce(fill=0.0)
        for i in range(len(self.fibers)):
            ref point = self.fibers[i]
            var y = point.y
            var z = point.z
            var omega = point.omega
            var radius = y * y + z * z
            var strain = (
                e[0]
                - y * e[1]
                - z * e[2]
                - omega * e[3]
                + 0.5 * e[5] * e[5]
                + 0.5 * e[6] * e[6]
                + 0.5 * radius * e[4] * e[4]
                - y * e[7] * e[2]
                + z * e[7] * e[1]
            )
            uniaxial_set_trial_strain(point.material, point.state, strain)
            var stress = point.state.sig_t * point.area
            var modulus = point.state.tangent_t * point.area
            var basis: _SectionForce = [1.0, -y, -z, radius, omega, 0.0]
            for a in range(5):
                self.force[a] += (stress * basis[a]) if a != 4 else (-stress * omega)
                for b in range(5):
                    stiffness[6 * a + b] += basis[a] * modulus * basis[b]
        uniaxial_set_trial_strain(self.torsion, self.torsion_state, e[4])
        self.force[5] = self.torsion_state.sig_t
        stiffness[35] = self.torsion_state.tangent_t
        return stiffness^


def elastic_warping_stiffness(
    length: Float64, ea: Float64, eiy: Float64, eiz: Float64, gj: Float64, ecw: Float64
) -> WarpingMatrix:
    var stiffness = WarpingMatrix(fill=0.0)
    var k = 12.0 * ecw / length / length / length + 1.2 * gj / length
    var cross = 0.1 * gj + 6.0 * ecw / length / length
    var end = 4.0 * ecw / length + (2.0 / 15.0) * gj * length
    var other = 2.0 * ecw / length - gj * length / 30.0
    stiffness[0] = k
    stiffness[4] = -k
    stiffness[36] = -k
    stiffness[40] = k
    for i in [3, 7]:
        stiffness[i] = cross
        stiffness[9 * i] = cross
        stiffness[36 + i] = -cross
        stiffness[9 * i + 4] = -cross
        stiffness[10 * i] = end
    stiffness[34] = other
    stiffness[66] = other
    for a in [1, 2]:
        var rigidity = eiz if a == 1 else eiy
        var b = a + 4
        stiffness[10 * a] = 4.0 * rigidity / length
        stiffness[10 * b] = 4.0 * rigidity / length
        stiffness[9 * a + b] = 2.0 * rigidity / length
        stiffness[9 * b + a] = 2.0 * rigidity / length
    stiffness[80] = ea / length
    return stiffness^


def _interpolation(x: Float64, length: Float64) -> _Interpolation:
    var a = _Interpolation(fill=WarpingVector(fill=0.0))
    var x2 = x * x
    var slope_i = 1.0 - 4.0 * x + 3.0 * x2
    var slope_j = 3.0 * x2 - 2.0 * x
    var curve_i = (6.0 * x - 4.0) / length
    var curve_j = (6.0 * x - 2.0) / length
    a[0][8] = 1.0 / length
    a[1][1] = slope_i
    a[1][5] = slope_j
    a[2][2] = slope_i
    a[2][6] = slope_j
    a[3][1] = curve_i
    a[3][5] = curve_j
    a[4][2] = curve_i
    a[4][6] = curve_j
    a[5][0] = 1.0 - 3.0 * x2 + 2.0 * x2 * x
    a[5][3] = length * x * (1.0 - x) * (1.0 - x)
    a[5][4] = 3.0 * x2 - 2.0 * x2 * x
    a[5][7] = length * x2 * (x - 1.0)
    a[6][0] = (6.0 * x2 - 6.0 * x) / length
    a[6][3] = slope_i
    a[6][4] = -a[6][0]
    a[6][7] = slope_j
    a[7][0] = (12.0 * x - 6.0) / length / length
    a[7][3] = curve_i
    a[7][4] = -a[7][0]
    a[7][7] = curve_j
    return a^


struct WarpingBeam3d(Copyable, Movable):
    var axes: StaticTuple[Float64, 9]
    var length: Float64
    var transform: Corotational3dState
    var points: List[WarpingFiberSection]
    var weights: List[Float64]
    var interpolation: List[_Interpolation]
    var elastic_stiffness: WarpingMatrix
    var basic: WarpingVector
    var basic_force: WarpingVector
    var force: List[Float64]
    var tangent: List[Float64]

    def __init__(
        out self,
        axes: StaticTuple[Float64, 9],
        length: Float64,
        elastic: WarpingMatrix,
        var points: List[WarpingFiberSection],
        xis: List[Float64],
        var weights: List[Float64],
    ):
        self.axes = axes
        self.length = length
        self.transform = Corotational3dState()
        self.points = points^
        self.weights = weights^
        self.interpolation = []
        for x in xis:
            self.interpolation.append(_interpolation(x, length))
        self.elastic_stiffness = elastic.copy()
        self.basic = WarpingVector(fill=0.0)
        self.basic_force = WarpingVector(fill=0.0)
        self.force = List[Float64](length=14, fill=0.0)
        self.tangent = List[Float64](length=196, fill=0.0)

    def commit(mut self):
        self.transform.commit()
        for i in range(len(self.points)):
            self.points[i].commit()

    def revert(mut self):
        self.transform.revert()
        for i in range(len(self.points)):
            self.points[i].revert()

    def evaluate(
        mut self, u: List[Float64], form_tangent: Bool, mut matrix: List[Float64]
    ) -> List[Float64]:
        var ordinary: List[Float64] = []
        for i in range(6):
            ordinary.append(u[i])
        for i in range(7, 13):
            ordinary.append(u[i])
        self.transform.update(ordinary)
        var trial = Corotational3dTrial(self.axes, self.length, ordinary, self.transform)
        self.basic = warping3d_basic_coordinates(trial, self.axes, self.length, u)
        self.basic_force = WarpingVector(fill=0.0)
        var stiffness = self.elastic_stiffness.copy()
        if len(self.points) == 0:
            for i in range(9):
                for j in range(9):
                    self.basic_force[i] += stiffness[9 * i + j] * self.basic[j]
        else:
            for i in range(len(self.points)):
                self.integrate_point(i, stiffness, form_tangent)
        warping3d_global_response(
            trial, self.basic_force, stiffness, form_tangent, self.force, self.tangent
        )
        if form_tangent:
            for i in range(196):
                matrix[i] = self.tangent[i]
        return self.force.copy()

    def integrate_point(mut self, i: Int, mut stiffness: WarpingMatrix, form_tangent: Bool):
        ref map = self.interpolation[i]
        ref v = self.basic
        var g = _SectionVector(fill=0.0)
        for a in range(8):
            for b in range(9):
                g[a] += map[a][b] * v[b]
        ref section = self.points[i]
        var strain: _SectionVector = [g[0], g[3], g[4], -g[7], g[6], g[1], g[2], g[5]]
        var k = section.evaluate(strain)
        ref s = section.force
        var b = Array[WarpingVector, 6](fill=WarpingVector(fill=0.0))
        for j in range(9):
            b[0][j] = map[0][j] + g[1] * map[1][j] + g[2] * map[2][j]
            b[1][j] = map[3][j] + g[5] * map[4][j] + g[4] * map[5][j]
            b[2][j] = map[4][j] - g[5] * map[3][j] - g[3] * map[5][j]
            b[3][j] = g[6] * map[6][j]
            b[4][j] = -map[7][j]
            b[5][j] = map[6][j]
        var measure = self.length * self.weights[i]
        for a in range(9):
            for row in range(6):
                self.basic_force[a] += measure * b[row][a] * s[row]
        if form_tangent:
            var weighted = Array[WarpingVector, 6](fill=WarpingVector(fill=0.0))
            for j in range(9):
                for a in range(6):
                    for col in range(6):
                        weighted[a][j] += k[6 * a + col] * b[col][j]
            for a in range(9):
                for j in range(9):
                    var value = (
                        s[0] * (map[1][a] * map[1][j] + map[2][a] * map[2][j])
                        + s[1] * (map[3][a] * map[5][j] + map[5][a] * map[4][j])
                        + s[2] * (map[4][a] * map[5][j] + map[5][a] * map[3][j])
                        + s[3] * map[6][a] * map[6][j]
                    )
                    for row in range(6):
                        value += b[row][a] * weighted[row][j]
                    stiffness[9 * a + j] += measure * value

    def record(self, kind: String, section: Int) -> List[Float64]:
        if kind == "force":
            return self.force.copy()
        var result: List[Float64] = []
        if kind == "basicDeformation":
            for value in self.basic:
                result.append(value)
        elif 1 <= section <= len(self.points):
            if kind == "section force":
                for value in self.points[section - 1].force:
                    result.append(value)
            elif kind == "section deformation":
                for value in self.points[section - 1].deformation:
                    result.append(value)
        return result^
