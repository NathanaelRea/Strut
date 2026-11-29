from std.collections import List
from std.math import sqrt


comptime SegmentContactPoint = SIMD[DType.float64, 2]


struct SegmentContact2D(Copyable, Movable):
    var points: List[SegmentContactPoint]
    var dofs: List[Int]
    var secondary_count: Int
    var kn: Float64
    var kt: Float64
    var friction: Float64
    var slip: List[Float64]
    var stick: List[Float64]
    var last_pair_sliding: Bool

    def __init__(
        out self,
        var points: List[SegmentContactPoint],
        var dofs: List[Int],
        secondary_count: Int,
        kn: Float64,
        kt: Float64,
        friction: Float64,
    ):
        self.points = points^
        self.dofs = dofs^
        self.secondary_count = secondary_count
        self.kn = kn
        self.kt = kt
        self.friction = friction
        self.slip = []
        self.slip.resize(len(self.points), 0.0)
        self.stick = self.slip.copy()
        self.last_pair_sliding = False

    def evaluate(
        mut self, u: List[Float64], form_tangent: Bool, mut tangent: List[Float64]
    ) -> List[Float64]:
        var size = len(self.dofs)
        var positions = self.points.copy()
        for i in range(len(positions)):
            positions[i] += SegmentContactPoint(u[self.dofs[2 * i]], u[self.dofs[2 * i + 1]])
        var force: List[Float64] = []
        force.resize(size, 0.0)
        if form_tangent:
            tangent.resize(size * size, 0.0)
            for i in range(size * size):
                tangent[i] = 0.0
        for secondary in range(self.secondary_count):
            for primary in range(self.secondary_count, len(self.points) - 1):
                self.form_pair(secondary, primary, positions, False, form_tangent, force, tangent)
        for primary in range(self.secondary_count, len(self.points)):
            for secondary in range(self.secondary_count - 1):
                self.form_pair(primary, secondary, positions, True, form_tangent, force, tangent)
        return force^

    def form_pair(
        mut self,
        point: Int,
        start: Int,
        positions: List[SegmentContactPoint],
        include_endpoints: Bool,
        form_tangent: Bool,
        mut force: List[Float64],
        mut tangent: List[Float64],
    ):
        self.last_pair_sliding = False
        var chord = positions[start + 1] - positions[start]
        var length = sqrt(chord[0] * chord[0] + chord[1] * chord[1])
        var direction = (1.0 / length) * chord
        var normal = SegmentContactPoint(-direction[1], direction[0])
        var offset = positions[point] - positions[start]
        var original_chord = self.points[start + 1] - self.points[start]
        var original_length = sqrt(
            original_chord[0] * original_chord[0] + original_chord[1] * original_chord[1]
        )
        var original_offset = self.points[point] - self.points[start]
        var alpha = 0.0
        var original_alpha = 0.0
        var gap = 0.0
        for i in range(2):
            alpha += (1.0 / length) * offset[i] * direction[i]
            original_alpha += (1.0 / original_length) * original_offset[i] * direction[i]
            gap += offset[i] * normal[i]
        self.slip[point] = (alpha - original_alpha) * original_length
        var inside = (
            alpha >= 0.0 and alpha <= 1.0 if include_endpoints else alpha > 0.0 and alpha < 1.0
        )
        if not (gap >= 0.0 and inside):
            return
        var n: Array[Float64, 6] = [
            normal[0],
            normal[1],
            -(1.0 - alpha) * normal[0],
            -(1.0 - alpha) * normal[1],
            -alpha * normal[0],
            -alpha * normal[1],
        ]
        var t: Array[Float64, 6] = [
            direction[0],
            direction[1],
            -(1.0 - alpha) * direction[0],
            -(1.0 - alpha) * direction[1],
            -alpha * direction[0],
            -alpha * direction[1],
        ]
        var indices: Array[Int, 6] = [
            2 * point,
            2 * point + 1,
            2 * start,
            2 * start + 1,
            2 * start + 2,
            2 * start + 3,
        ]
        var pressure = self.kn * gap
        var trial = self.kt * (self.slip[point] - self.stick[point])
        var norm = sqrt(trial * trial)
        var capacity = self.friction * pressure
        self.last_pair_sliding = norm - capacity > 0.0
        var sign = trial / norm if self.last_pair_sliding else 0.0
        var shear = capacity * sign if self.last_pair_sliding else trial
        var size = len(self.dofs)
        for i in range(6):
            var row = indices[i]
            force[row] += pressure * n[i] + shear * t[i]
            if form_tangent:
                for j in range(6):
                    var k = self.kn * (n[i] * n[j])
                    if self.last_pair_sliding:
                        k -= self.friction * self.kn * sign * t[i] * n[j]
                    else:
                        k += self.kt * (t[i] * t[j])
                    tangent[row * size + indices[j]] += k

    def commit(mut self, u: List[Float64]):
        var scratch: List[Float64] = []
        _ = self.evaluate(u, False, scratch)
        if self.last_pair_sliding:
            self.stick = self.slip.copy()
