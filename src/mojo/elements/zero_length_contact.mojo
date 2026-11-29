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
