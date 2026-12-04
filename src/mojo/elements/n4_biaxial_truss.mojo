from std.math import sqrt
from std.os import abort
from elements.corot_truss import TrussVector

comptime N4Displacements = Array[TrussVector, 4]


struct N4BiaxialGeometry(ImplicitlyCopyable, Movable):
    var dimension: Int
    var length: Float64
    var axis_first: TrussVector
    var axis_second: TrussVector
    var x_axis: TrussVector
    var y_axis: TrussVector
    var length_x: Float64
    var length_y: Float64

    def __init__(
        out self,
        dimension: Int,
        first: TrussVector,
        second: TrussVector,
        third: TrussVector,
        fourth: TrussVector,
    ):
        var diagonal1 = second - first
        var diagonal2 = fourth - third
        var edge_x = third - first
        var edge_y = fourth - first
        var length = sqrt((diagonal1 * diagonal1).reduce_add())
        var length2 = sqrt((diagonal2 * diagonal2).reduce_add())
        var length_x = sqrt((edge_x * edge_x).reduce_add())
        var length_y = sqrt((edge_y * edge_y).reduce_add())
        if length == 0.0 or length2 == 0.0 or abs(length - length2) > 1.0e-6:
            abort("N4BiaxialTruss requires nonzero diagonals of equal length")
        if length_x == 0.0 or length_y == 0.0:
            abort("N4BiaxialTruss requires nonzero sides")
        var x = edge_x / length_x
        var y = edge_y / length_y
        if abs((x * y).reduce_add()) > 1.0e-6:
            abort("N4BiaxialTruss requires perpendicular sides")
        if dimension == 3:
            var other_x = fourth - second
            var other_y = third - second
            if (
                abs(sqrt((other_x * other_x).reduce_add()) - length_x) > 1.0e-6
                or abs(sqrt((other_y * other_y).reduce_add()) - length_y) > 1.0e-6
            ):
                abort("N4BiaxialTruss requires equal opposite sides in 3D")
        self.dimension = dimension
        self.length = length
        self.axis_first = diagonal1 / length
        self.axis_second = diagonal2 / length2
        self.x_axis = x
        self.y_axis = y
        self.length_x = length_x
        self.length_y = length_y

    def axis(self, diagonal: Int) -> TrussVector:
        return self.axis_first if diagonal == 0 else self.axis_second

    def axial(self, diagonal: Int, deltas: N4Displacements) -> Float64:
        var first = diagonal * 2
        return (
            (deltas[first + 1] - deltas[first]) * self.axis(diagonal)
        ).reduce_add() / self.length

    def transverse(self, deltas: N4Displacements) -> Tuple[Float64, Float64]:
        var x = Array[Float64, 4](fill=0.0)
        var y = Array[Float64, 4](fill=0.0)
        for i in range(4):
            x[i] = (deltas[i] * self.x_axis).reduce_add()
            y[i] = (deltas[i] * self.y_axis).reduce_add()
        var dx = 0.5 / self.length_x
        var dy = 0.5 / self.length_y
        var eps_x = -dx * x[0] + dx * x[2] + dx * x[1] - dx * x[3]
        # OpenSees divides the second diagonal node's y displacement by 2Lx.
        var eps_y = -dy * y[0] - dy * y[2] + dx * y[1] + dy * y[3]
        var gamma = (
            -dy * x[0]
            - dx * y[0]
            - dy * x[2]
            + dx * y[2]
            + dy * x[1]
            + dx * y[1]
            + dy * x[3]
            - dx * y[3]
        )
        var cx = self.length_x / self.length
        var cy = self.length_y / self.length
        var normal = cy * cy * eps_x + cx * cx * eps_y
        return (normal - cx * cy * gamma, normal + cx * cy * gamma)

    def add_block(
        self,
        ndf: Int,
        diagonal: Int,
        axis: TrussVector,
        coefficient: Float64,
        mut matrix: List[Float64],
    ):
        var width = 4 * ndf
        var first = 2 * diagonal * ndf
        var second = first + ndf
        for i in range(self.dimension):
            for j in range(self.dimension):
                var value = axis[i] * axis[j] * coefficient
                matrix[(first + i) * width + first + j] += value
                matrix[(first + i) * width + second + j] -= value
                matrix[(second + i) * width + first + j] -= value
                matrix[(second + i) * width + second + j] += value
