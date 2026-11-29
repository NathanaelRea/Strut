from std.collections import Array, List
from std.math import abs, cbrt, log10, pow, round, sqrt
from std.os import abort
from std.utils import StaticTuple

from elements.continuum import (
    BRICK_R,
    BRICK_S,
    BRICK_T,
    ContinuumTangent,
    ContinuumVector,
    _add_energy,
    _point,
    _strain_column,
    _zeros,
)

comptime BoundaryOrder = StaticTuple[Int, 8]


@fieldwise_init
struct BoundaryPair(ImplicitlyCopyable, Movable):
    var exterior: Int
    var interior: Int
    var weight: Float64


struct ASDGeometry3D(Copyable, Movable):
    var points: List[ContinuumVector]
    var order: BoundaryOrder
    var ranks: BoundaryOrder
    var sizes: ContinuumVector
    var mask: Int
    var pairs: List[BoundaryPair]

    def __init__(out self, var points: List[ContinuumVector], boundary: String):
        var bottom = "B" in boundary
        var left = "L" in boundary
        var right = "R" in boundary
        var front = "F" in boundary
        var back = "K" in boundary
        self.mask = (1 if left or right else 0) | (2 if front or back else 0) | (4 if bottom else 0)
        var x_first = back or (front and not (left or right))
        var axes: Array[Int, 3] = [0, 1, 2]
        var center = _point(points, axes, 3, 0.0, 0.0, 0.0, 1.0)

        # OpenSees projects each center Jacobian axis to Cartesian axes and
        # scales the resulting brick back to the original center volume.
        var projected = center.jacobian.copy()
        var column_norm = ContinuumVector(0.0)
        for j in range(3):
            for i in range(3):
                column_norm[j] += projected[3 * i + j] * projected[3 * i + j]
            column_norm[j] = sqrt(column_norm[j])
            if column_norm[j] == 0.0:
                abort("ASDAbsorbingBoundary3D requires a nonsingular brick")
            for i in range(3):
                projected[3 * i + j] /= column_norm[j]
        for i in range(3):
            var column = 0
            for j in range(1, 3):
                if abs(projected[3 * i + j]) > abs(projected[3 * i + column]):
                    column = j
            for j in range(3):
                if i != j:
                    projected[3 * j + column] = 0.0
        for i in range(3):
            for j in range(3):
                projected[3 * i + j] *= column_norm[j]
        var det = (
            projected[0] * (projected[4] * projected[8] - projected[5] * projected[7])
            - projected[1] * (projected[3] * projected[8] - projected[5] * projected[6])
            + projected[2] * (projected[3] * projected[7] - projected[4] * projected[6])
        )
        if det == 0.0:
            abort("ASDAbsorbingBoundary3D has a singular projected brick")
        var scale = cbrt(center.determinant / det)
        var equivalent: List[ContinuumVector] = []
        var minimum = ContinuumVector(0.0)
        var maximum = ContinuumVector(0.0)
        for n in range(8):
            var natural = ContinuumVector(
                Float64(materialize[BRICK_R]()[n]),
                Float64(materialize[BRICK_S]()[n]),
                Float64(materialize[BRICK_T]()[n]),
                0.0,
            )
            var point = ContinuumVector(0.0)
            for i in range(3):
                for j in range(3):
                    point[i] += scale * projected[3 * i + j] * natural[j]
                minimum[i] = min(minimum[i], point[i])
                maximum[i] = max(maximum[i], point[i])
            equivalent.append(point)
        var tolerance = max(1.0e-10 * (maximum - minimum).reduce_max(), 2.220446049250313e-16)
        self.order = BoundaryOrder(fill=0)
        self.ranks = BoundaryOrder(fill=0)
        var primary = 0 if x_first else 1
        var secondary = 1 - primary
        var directions = ContinuumVector(-1.0 if right else 1.0, -1.0 if back else 1.0, 1.0, 0.0)
        for i in range(1, 8):
            var j = i
            while j > 0:
                var delta = (equivalent[i] - equivalent[self.order[j - 1]]) * directions
                var difference = delta[primary]
                if abs(difference) <= tolerance:
                    difference = delta[secondary]
                if abs(difference) <= tolerance:
                    difference = delta[2]
                if difference >= -tolerance:
                    break
                self.order[j] = self.order[j - 1]
                j -= 1
            self.order[j] = i
        for i in range(8):
            self.ranks[self.order[i]] = i
        var first = equivalent[self.order[0]]
        var x_node = 4 if x_first else 2
        var y_node = 2 if x_first else 4
        self.sizes = ContinuumVector(
            abs(equivalent[self.order[x_node]][0] - first[0]),
            abs(equivalent[self.order[y_node]][1] - first[1]),
            abs(equivalent[self.order[1]][2] - first[2]),
            0.0,
        )
        self.points = points^
        self.pairs = []
        if bottom:
            if self.mask == 7:
                self.pairs.append(BoundaryPair(0, 1, 4.0))
            elif self.mask != 4:
                self.pairs.append(BoundaryPair(0, 1, 2.0))
                self.pairs.append(BoundaryPair(4, 5, 2.0))
            else:
                for i in range(4):
                    self.pairs.append(BoundaryPair(2 * i, 2 * i + 1, 1.0))
        elif self.mask == 3:
            for i in range(2):
                self.pairs.append(BoundaryPair(i, i + 2, 2.0))
                self.pairs.append(BoundaryPair(i, i + 4, 2.0))
        else:
            for i in range(4):
                var rank = 4 * (i // 2) + i % 2
                self.pairs.append(BoundaryPair(rank, rank + 2, 1.0))

    def volume(self) -> Float64:
        return self.sizes[0] * self.sizes[1] * self.sizes[2]

    def form_matrices(
        self,
        absorbing: Bool,
        mu: Float64,
        poisson: Float64,
        rho: Float64,
        mut stiffness: List[Float64],
        mut damping: List[Float64],
        mut mass: List[Float64],
        mut free_field: List[Float64],
    ):
        var oom = round(log10(mu * cbrt(self.volume())))
        var sp = pow(10.0, oom + 8.0)
        if not absorbing:
            var mp = pow(10.0, oom + 3.0)
            # Sorted ranks differ along the vertical, primary and secondary
            # sorting directions by bits 1, 4 and 2 respectively.
            var exterior_rank_bits = 0
            if self.mask & 4 != 0:
                exterior_rank_bits |= 1
            if self.mask & 3 == 3:
                exterior_rank_bits |= 6
            elif self.mask & 3 != 0:
                exterior_rank_bits |= 2
            for n in range(8):
                var target = n | exterior_rank_bits
                for d in range(3):
                    var dof = 3 * n + d
                    if self.mask & (1 << d) != 0:
                        stiffness[25 * dof] += sp
                    elif target != n:
                        var partner = 3 * target + d
                        stiffness[25 * dof] += mp
                        stiffness[25 * partner] += mp
                        stiffness[24 * dof + partner] -= mp
                        stiffness[24 * partner + dof] -= mp
            return

        var lam = 2.0 * mu * poisson / (1.0 - 2.0 * poisson)
        var vp = sqrt((lam + 2.0 * mu) / rho)
        var vs = sqrt(mu / rho)
        var traction = _zeros(24 * 6)
        for pair in self.pairs:
            var d = self.points[self.order[pair.interior]] - self.points[self.order[pair.exterior]]
            var norm = sqrt((d * d).reduce_add())
            if norm == 0.0:
                abort("ASDAbsorbingBoundary3D dashpot connects coincident nodes")
            var normal = d / norm
            var axis = 0 if abs(normal[0]) > 0.99 else (1 if abs(normal[1]) > 0.99 else 2)
            var area = self.sizes[(axis + 1) % 3] * self.sizes[(axis + 2) % 3] * pair.weight / 4.0
            for i in range(3):
                var row = 3 * pair.interior + i
                var column = 3 * pair.exterior + i
                var value = rho * area * (vp if i == axis else vs)
                damping[24 * row + column] -= value
                damping[25 * row] += value
            if self.mask & 4 == 0:
                if axis == 2:
                    abort("ASDAbsorbingBoundary3D free-field normal requires an X or Y direction")
                normal *= area / 8.0
                var x = 18 * pair.interior
                var y = x + 6
                var z = y + 6
                traction[x] += normal[0]
                traction[x + 3] += normal[1]
                traction[x + 5] += normal[2]
                traction[y + 1] += normal[1]
                traction[y + 3] += normal[0]
                traction[y + 4] += normal[2]
                traction[z + 2] += normal[2]
                traction[z + 4] += normal[1]
                traction[z + 5] += normal[0]

        if self.mask & 4 != 0:
            for n in range(0, 8, 2):
                for d in range(3):
                    stiffness[25 * (3 * n + d)] += sp
            return

        var edge = self.mask == 3
        var half_mass = rho * self.volume() / (2.0 if edge else 4.0)
        for n in range(8):
            if n & (6 if edge else 2) == 0:
                for d in range(3):
                    mass[25 * (3 * n + d)] = half_mass
        var elastic = ContinuumTangent(fill=0.0)
        for i in range(3):
            for j in range(3):
                elastic[6 * i + j] = lam
            elastic[7 * i] += 2.0 * mu
            elastic[7 * (i + 3)] = mu
        var axes: Array[Int, 3] = [0, 1, 2]
        var gauss = 0.577350269189626
        var side_mask = 1 if edge else 5
        for i in range(8):
            var point = _point(
                self.points,
                axes,
                3,
                gauss * Float64(materialize[BRICK_R]()[i]),
                gauss * Float64(materialize[BRICK_S]()[i]),
                gauss * Float64(materialize[BRICK_T]()[i]),
                1.0,
            )
            var gradients = StaticTuple[ContinuumVector, 8](fill=ContinuumVector(0.0))
            for n in range(8):
                gradients[self.ranks[n] & side_mask] += point.shape[n]
            var b = _zeros(6 * 24)
            for n in range(8):
                if n & side_mask == n:
                    for d in range(3):
                        _strain_column(b, 24, 3 * n + d, d, gradients[n], 6)
            _add_energy(free_field, b, elastic, 24, 6, point.determinant)
            for row in range(24):
                for j in range(6):
                    var value = 0.0
                    for k in range(6):
                        value += traction[6 * row + k] * elastic[6 * k + j]
                    if value != 0.0:
                        for col in range(24):
                            stiffness[24 * row + col] += value * b[24 * j + col]
        for i in range(24 * 24):
            stiffness[i] += free_field[i]
