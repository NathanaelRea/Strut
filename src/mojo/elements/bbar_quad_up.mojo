from std.collections import List
from std.utils import StaticTuple

from elements.quad4 import PlaneMatrix
from elements.quad_up import QuadUPPoint, QuadUPShape, QuadUPVector
from materials.multi_yield import SoilTangent, SoilVector


comptime BbarQuadUPTangent = StaticTuple[Float64, 16]


def bbar_quad_up_soil_tangent(tangent: SoilTangent) -> BbarQuadUPTangent:
    var result = BbarQuadUPTangent(fill=0.0)
    for row in range(4):
        for col in range(4):
            result[4 * row + col] = tangent[6 * row + col]
    return result


def bbar_quad_up_elastic_tangent(tangent: PlaneMatrix) -> BbarQuadUPTangent:
    var result = BbarQuadUPTangent(fill=0.0)
    for row in range(4):
        for col in range(4):
            # Preserve the release Matrix indexing aliases for its 3-row plane-strain tangent.
            var offset = 3 * col + row
            if offset < 9:
                result[4 * row + col] = tangent[3 * (offset % 3) + offset // 3]
    return result


@fieldwise_init
struct BbarQuadUPAverage(ImplicitlyCopyable, Movable):
    var dx: QuadUPShape
    var dy: QuadUPShape

    def fluid_gradient(self, var point: QuadUPPoint) -> QuadUPPoint:
        for i in range(4):
            point.dx[i] = (2.0 * point.dx[i] + self.dx[i]) / 3.0
            point.dy[i] = (2.0 * point.dy[i] + self.dy[i]) / 3.0
        return point^


def bbar_quad_up_average(points: List[QuadUPPoint]) -> BbarQuadUPAverage:
    var dx = QuadUPShape(fill=0.0)
    var dy = QuadUPShape(fill=0.0)
    var volume = 0.0
    for point in points:
        volume += point.weight
        for i in range(4):
            dx[i] += point.weight * point.dx[i]
            dy[i] += point.weight * point.dy[i]
    for i in range(4):
        dx[i] /= volume
        dy[i] /= volume
    return BbarQuadUPAverage(dx, dy)


struct BbarQuadUPPoint(ImplicitlyCopyable, Movable):
    var weight: Float64
    var B: StaticTuple[Float64, 48]

    def __init__(out self, point: QuadUPPoint, average: BbarQuadUPAverage):
        self.weight = point.weight
        self.B = StaticTuple[Float64, 48](fill=0.0)
        for i in range(4):
            var x = 3 * i
            var y = x + 1
            var correction_x = (average.dx[i] - point.dx[i]) / 3.0
            var correction_y = (average.dy[i] - point.dy[i]) / 3.0
            self.B[x] = (2.0 * point.dx[i] + average.dx[i]) / 3.0
            self.B[y] = correction_y
            self.B[12 + x] = correction_x
            self.B[12 + y] = (2.0 * point.dy[i] + average.dy[i]) / 3.0
            self.B[24 + x] = correction_x
            self.B[24 + y] = correction_y
            self.B[36 + x] = point.dy[i]
            self.B[36 + y] = point.dx[i]

    def strain(self, u: QuadUPVector) -> SoilVector:
        var result = SoilVector(fill=0.0)
        for j in range(12):
            result[0] += self.B[j] * u[j]
            result[1] += self.B[12 + j] * u[j]
            result[3] += self.B[36 + j] * u[j]
        return result

    def add_force(self, stress: SoilVector, mut force: QuadUPVector):
        for j in range(12):
            force[j] += self.weight * (
                self.B[j] * stress[0]
                + self.B[12 + j] * stress[1]
                + self.B[24 + j] * stress[2]
                + self.B[36 + j] * stress[3]
            )

    def add_stiffness(self, tangent: BbarQuadUPTangent, mut matrix: List[Float64]):
        var db = StaticTuple[Float64, 48](fill=0.0)
        for row in range(4):
            for col in range(4):
                var value = self.weight * tangent[4 * row + col]
                for j in range(12):
                    db[12 * row + j] += value * self.B[12 * col + j]
        for row in range(4):
            for i in range(12):
                for j in range(12):
                    matrix[12 * i + j] += self.B[12 * row + i] * db[12 * row + j]
