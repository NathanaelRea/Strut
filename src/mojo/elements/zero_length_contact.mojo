from std.collections import List
from std.math import sqrt


comptime ZeroLengthContactVector = Array[Float64, 12]
comptime ContactNodeDofs = Array[Int, 12]


@fieldwise_init
struct ZeroLengthContact2D(Copyable, Movable):
    var element: Int
    var node_dofs: Int
    var dofs: ContactNodeDofs
    var xi: Float64
    var yi: Float64
    var xj: Float64
    var yj: Float64
    var nx: Float64
    var ny: Float64
    var kn: Float64
    var kt: Float64
    var friction: Float64
    var stick: Float64
    var gap: Float64
    var pressure: Float64

    def evaluate(
        mut self, u: List[Float64], form_tangent: Bool, mut tangent: List[Float64]
    ) -> ZeroLengthContactVector:
        var force = ZeroLengthContactVector(fill=0.0)
        var size = 2 * self.node_dofs
        if form_tangent:
            tangent.resize(size * size, 0.0)
            for i in range(size * size):
                tangent[i] = 0.0
        var primary = self.node_dofs
        var usx = u[self.dofs[0]]
        var usy = u[self.dofs[1]]
        var upx = u[self.dofs[primary]]
        var upy = u[self.dofs[primary + 1]]
        self.gap = ((self.xj + upx) - (self.xi + usx)) * self.nx + (
            (self.yj + upy) - (self.yi + usy)
        ) * self.ny
        self.pressure = 0.0
        if self.gap < 0.0:
            return force^
        self.pressure = self.kn * self.gap
        var slip = self.slip(usx, usy, upx, upy)
        var trial = self.kt * (slip - self.stick)
        var norm = sqrt(trial * trial)
        var bound = self.friction * self.pressure
        var sliding = norm - bound > 0.0
        var direction = trial / norm if sliding else 0.0
        var shear = bound * direction if sliding else trial
        var normal = ZeroLengthContactVector(fill=0.0)
        var shear_axis = ZeroLengthContactVector(fill=0.0)
        normal[0] = self.nx
        normal[1] = self.ny
        normal[primary] = -self.nx
        normal[primary + 1] = -self.ny
        shear_axis[0] = self.ny
        shear_axis[1] = -self.nx
        shear_axis[primary] = -self.ny
        shear_axis[primary + 1] = self.nx
        for i in range(size):
            force[i] = -self.pressure * normal[i] + shear * shear_axis[i]
            if form_tangent:
                for j in range(size):
                    var value = self.kn * (normal[i] * normal[j])
                    if sliding:
                        value -= self.friction * self.kn * direction * shear_axis[i] * normal[j]
                    else:
                        value += self.kt * (shear_axis[i] * shear_axis[j])
                    tangent[i * size + j] = value
        return force^

    def slip(self, usx: Float64, usy: Float64, upx: Float64, upy: Float64) -> Float64:
        return self.ny * usx - self.nx * usy - self.ny * upx + self.nx * upy

    def commit(mut self, u: List[Float64]):
        var scratch: List[Float64] = []
        _ = self.evaluate(u, False, scratch)
        if self.gap < 0.0:
            return
        var first = self.node_dofs
        var slip = self.slip(
            u[self.dofs[0]], u[self.dofs[1]], u[self.dofs[first]], u[self.dofs[first + 1]]
        )
        var trial = self.kt * (slip - self.stick)
        if sqrt(trial * trial) - self.friction * self.pressure > 0.0:
            self.stick = slip


comptime ContactPoint3D = SIMD[DType.float64, 4]


struct ImpactNormal(Copyable, Movable):
    var initial_gap: Float64
    var secondary_stiffness: Float64
    var yield_gap: Float64
    var committed_gap: Float64
    var committed_pressure: Float64
    var gap: Float64
    var pressure: Float64
    var tangent: Float64

    def __init__(out self, gap: Float64, secondary: Float64, yield_gap: Float64, primary: Float64):
        self.initial_gap = gap
        self.secondary_stiffness = secondary
        self.yield_gap = yield_gap
        self.committed_gap = 0
        self.committed_pressure = 0
        self.gap = 0
        self.pressure = 0
        self.tangent = primary

    def evaluate(mut self, gap: Float64, primary: Float64):
        self.gap = gap
        var increment = gap - self.committed_gap
        if gap <= 0:
            self.pressure = 0
            self.tangent = 0
        elif increment != 0:
            self.pressure = self.committed_pressure + primary * increment
            self.tangent = primary
            var limit = self.secondary_stiffness * gap
            if increment > 0:
                limit += (primary - self.secondary_stiffness) * self.yield_gap
            if (increment > 0 and self.pressure > limit) or (
                increment < 0 and self.pressure < limit
            ):
                self.pressure = limit
                self.tangent = self.secondary_stiffness

    def commit(mut self):
        self.committed_gap = self.gap
        self.committed_pressure = self.pressure

    def revert(mut self):
        self.gap = self.committed_gap
        self.pressure = self.committed_pressure


@fieldwise_init
struct ZeroLengthContact3D(Copyable, Movable):
    var dofs: ContactNodeDofs
    var secondary: ContactPoint3D
    var primary: ContactPoint3D
    var origin: ContactPoint3D
    var direction: Int
    var kn: Float64
    var kt: Float64
    var friction: Float64
    var cohesion: Float64
    var stick1: Float64
    var stick2: Float64
    var slip1: Float64
    var slip2: Float64
    var sliding: Bool
    var impact: Optional[ImpactNormal]

    def evaluate(
        mut self, u: List[Float64], form_tangent: Bool, mut tangent: List[Float64]
    ) -> ZeroLengthContactVector:
        var force = ZeroLengthContactVector(fill=0.0)
        if form_tangent:
            tangent.resize(36, 0.0)
            for i in range(36):
                tangent[i] = 0.0
        self.sliding = False
        var ui = ContactPoint3D(u[self.dofs[0]], u[self.dofs[1]], u[self.dofs[2]], 0.0)
        var uj = ContactPoint3D(u[self.dofs[3]], u[self.dofs[4]], u[self.dofs[5]], 0.0)
        var secondary = self.secondary + ui - self.origin
        var primary = self.primary + uj - self.origin
        var normal = ContactPoint3D(0.0)
        var t1 = ContactPoint3D(0.0)
        var t2 = ContactPoint3D(0.0)
        var offset = self.impact.value().initial_gap if self.impact else 0.0
        var gap: Float64
        if self.direction == 0:
            var rs = sqrt(secondary[0] * secondary[0] + secondary[1] * secondary[1])
            var rm = sqrt(primary[0] * primary[0] + primary[1] * primary[1])
            gap = rs - rm - offset
            if gap < 0.0:
                return force^
            normal[0] = -primary[0] / rm
            normal[1] = -primary[1] / rm
            t1[2] = 1.0
            t2[0] = -primary[1] / rm
            t2[1] = primary[0] / rm
        else:
            var axis = self.direction - 1
            gap = primary[axis] - secondary[axis] - offset
            if gap < 0.0 or (not self.impact and self.direction == 2 and gap == 0.0):
                return force^
            normal[axis] = 1.0
            t1[(axis + 1) % 3] = 1.0
            t2[(axis + 2) % 3] = 1.0

        var n = Array[Float64, 6](fill=0.0)
        var first = Array[Float64, 6](fill=0.0)
        var second = Array[Float64, 6](fill=0.0)
        for i in range(3):
            n[i] = normal[i]
            n[i + 3] = -normal[i]
            first[i] = t1[i]
            first[i + 3] = -t1[i]
            second[i] = t2[i]
            second[i + 3] = -t2[i]
        self.slip1 = 0.0
        self.slip2 = 0.0
        for i in range(6):
            var displacement = u[self.dofs[i]]
            self.slip1 += first[i] * displacement
            self.slip2 += second[i] * displacement
        var normal_tangent = self.kn
        var pressure = self.kn * gap
        if self.impact:
            ref impact = self.impact.value()
            impact.evaluate(gap, self.kn)
            pressure = impact.pressure
            normal_tangent = impact.tangent
        var trial1 = self.kt * (self.slip1 - self.stick1)
        var trial2 = self.kt * (self.slip2 - self.stick2)
        var norm = sqrt(trial1 * trial1 + trial2 * trial2)
        var bound = self.friction * pressure + self.cohesion
        self.sliding = norm - bound > 0.0
        var shear1 = bound * trial1 / norm if self.sliding else trial1
        var shear2 = bound * trial2 / norm if self.sliding else trial2
        for i in range(6):
            force[i] = -pressure * n[i] + shear1 * first[i] + shear2 * second[i]
        if not form_tangent:
            return force^
        if self.sliding:
            var p1 = trial1 / norm
            var p2 = trial2 / norm
            var c1 = self.friction * normal_tangent
            var c2 = self.kt * bound / norm
            for i in range(6):
                for j in range(6):
                    tangent[i * 6 + j] = (
                        normal_tangent * (n[i] * n[j])
                        - c1 * (p1 * first[i] * n[j] + p2 * second[i] * n[j])
                        + c2
                        * (
                            (1.0 - p1 * p1) * first[i] * first[j]
                            - p1 * p2 * first[i] * second[j]
                            - p1 * p2 * second[i] * first[j]
                            + (1.0 - p1 * p2) * second[i] * second[j]
                        )
                    )
        else:
            for i in range(6):
                for j in range(6):
                    tangent[i * 6 + j] = normal_tangent * (n[i] * n[j]) + self.kt * (
                        first[i] * first[j] + second[i] * second[j]
                    )
        return force^

    def commit(mut self, u: List[Float64]):
        var scratch: List[Float64] = []
        _ = self.evaluate(u, False, scratch)
        if self.impact:
            self.impact.value().commit()
        if self.sliding:
            self.stick1 = self.slip1
            self.stick2 = self.slip2
