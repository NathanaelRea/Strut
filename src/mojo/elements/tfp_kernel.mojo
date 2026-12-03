from std.math import abs, ceil, sqrt

from elements.tfp_state import TFPHistory, TFPMatrix, TFPParameters, TFPVector, TFPEnds

comptime TFPBlock = Array[TFPEnds, 4]


struct TFPInterfaceTangent(Movable):
    var force: TFPBlock
    var movement: Array[TFPEnds, 8]
    var rim: TFPMatrix
    var diagonal: TFPVector
    var plastic: TFPVector
    var contact: Bool

    def __init__(out self, plastic: TFPVector):
        self.force = TFPBlock(fill=TFPEnds(fill=0.0))
        self.movement = Array[TFPEnds, 8](fill=TFPEnds(fill=0.0))
        self.rim = TFPMatrix(fill=TFPVector(fill=0.0))
        self.diagonal = TFPVector(fill=0.0)
        self.plastic = plastic.copy()
        self.contact = False


def _tfp_solve(mut matrix: TFPBlock, mut right: TFPBlock):
    for column in range(4):
        var pivot = column
        for row in range(column + 1, 4):
            if abs(matrix[row][column]) > abs(matrix[pivot][column]):
                pivot = row
        if pivot != column:
            var old_matrix = matrix[column].copy()
            var old_right = right[column].copy()
            matrix[column] = matrix[pivot].copy()
            right[column] = right[pivot].copy()
            matrix[pivot] = old_matrix^
            right[pivot] = old_right^
        if matrix[column][column] == 0.0:
            continue
        for row in range(column + 1, 4):
            var scale = matrix[row][column] / matrix[column][column]
            for j in range(column + 1, 4):
                matrix[row][j] -= scale * matrix[column][j]
            for j in range(4):
                right[row][j] -= scale * right[column][j]
    for reverse in range(4):
        var row = 3 - reverse
        if matrix[row][row] == 0.0:
            continue
        for column in range(4):
            for j in range(row + 1, 4):
                right[row][column] -= matrix[row][j] * right[j][column]
            right[row][column] /= matrix[row][row]


def _tfp_interface(
    geo: TFPParameters,
    v: TFPVector,
    plastic: TFPVector,
    rim_force: TFPVector,
    compression: Float64,
    p: TFPEnds,
    planar: Bool,
) -> TFPInterfaceTangent:
    var result = TFPInterfaceTangent(plastic)
    var projected = TFPVector(fill=0.0)
    var slide_radius = TFPEnds(fill=0.0)
    var normal = TFPEnds(fill=0.0)
    var net_x = p[0] - p[2]
    var net_y = p[1] - p[3]
    var net = sqrt(net_x * net_x + net_y * net_y)
    var force_norm2 = 0.0
    for i in range(4):
        var effective = geo.radii[i] - geo.heights[i]
        projected[i] = sqrt(effective * effective - v[i + 4] * v[i + 4])
        projected[i + 4] = sqrt(effective * effective - v[i] * v[i])
        slide_radius[i] = sqrt(v[i] * v[i] + v[i + 4] * v[i + 4])
        normal[i] = compression + net * slide_radius[i] / geo.radii[i]
        force_norm2 += p[i] * p[i]
    var force_norm = sqrt(force_norm2)
    for i in range(2):
        normal[i] = compression + force_norm * (
            slide_radius[i] / geo.radii[i] + slide_radius[i + 2] / geo.radii[i + 2]
        )
    var radius = projected.copy()
    if planar:
        radius[0] /= 1.0 + abs(v[2]) * radius[0] / projected[2]
        radius[1] /= 1.0 + abs(v[3]) * radius[1] / projected[3]
        radius[4] /= 1.0 + abs(v[4]) * radius[4] / projected[6]
        radius[5] /= 1.0 + abs(v[5]) * radius[5] / projected[7]
    var stiffness = TFPMatrix(fill=TFPVector(fill=0.0))
    for i in range(4):
        var j = i + 4
        var capacity = geo.friction[i] * normal[i]
        var initial = capacity / geo.yield_displacement
        var qx = initial * (v[i] - plastic[i])
        var qy = initial * (v[j] - plastic[j])
        var norm = sqrt(qx * qx + qy * qy)
        stiffness[i][i] = normal[i] / radius[i]
        stiffness[j][j] = normal[i] / radius[j]
        if norm > capacity:
            var delta = (norm - capacity) / initial / norm
            result.plastic[i] += delta * qx
            result.plastic[j] += delta * qy
            var factor = capacity * initial / (norm * norm * norm)
            stiffness[i][i] += factor * qy * qy
            stiffness[j][j] += factor * qx * qx
            stiffness[i][j] = -factor * qx * qy
            stiffness[j][i] = stiffness[i][j]
        else:
            stiffness[i][i] += initial
            stiffness[j][j] += initial
        if slide_radius[i] > (geo.outside[i] - geo.inside[i]) * 0.5:
            result.contact = True
            var x = v[i]
            var y = v[j]
            var x2 = x * x
            var y2 = y * y
            var rim = 2.0 * initial / (x2 + y2)
            var h = 0.1
            var spin = sqrt(rim_force[i] * rim_force[i] + rim_force[j] * rim_force[j]) / (2.0 * h)
            var xp = sqrt((x + h) * (x + h) + y2)
            var xm = sqrt((x - h) * (x - h) + y2)
            result.rim[i][i] = rim * x2 + spin * ((x + h) / xp - (x - h) / xm)
            result.rim[i][j] = rim * x * y + spin * (
                x / sqrt(x2 + (y + h) * (y + h)) - x / sqrt(x2 + (y - h) * (y - h))
            )
            result.rim[j][i] = rim * x * y + spin * (y / xp - y / xm)
            result.rim[j][j] = rim * y2 + spin * (
                (y + h) / sqrt(x2 + (y + h) * y + h) - (y - h) / sqrt(x2 + (y - h) * y - h)
            )
    for i in range(8):
        for j in range(8):
            stiffness[i][j] += result.rim[i][j]
        result.diagonal[i] = stiffness[i][i]
    if not planar:
        stiffness[0][2] += normal[0] / radius[2]
        stiffness[1][3] += normal[1] / radius[5]
        stiffness[4][6] += normal[2] / radius[6]
        stiffness[5][7] += normal[3] / radius[7]

    var transform = TFPMatrix(fill=TFPVector(fill=0.0))
    for axis in range(2):
        var row = 4 * axis
        var col = 4 + 2 * axis
        var a = projected[row]
        var b = projected[row + 1]
        var c = projected[row + 2]
        var d = projected[row + 3]
        transform[row][col] = a
        transform[row + 1][col + 1] = b
        transform[row + 2][axis] = c / (c + d)
        transform[row + 3][axis] = d / (c + d)
        transform[row + 2][axis + 2] = -c / (c + d)
        transform[row + 3][axis + 2] = -d / (c + d)
        transform[row + 2][col] = -c * (a + d) / (c + d)
        transform[row + 3][col] = d * (-a + c) / (c + d)
        transform[row + 2][col + 1] = c * (-b + d) / (c + d)
        transform[row + 3][col + 1] = d * (-b - c) / (c + d)
    var first = TFPMatrix(fill=TFPVector(fill=0.0))
    var second = TFPMatrix(fill=TFPVector(fill=0.0))
    for i in range(8):
        for j in range(8):
            for k in range(8):
                first[i][j] += stiffness[i][k] * transform[k][j]
    for i in range(8):
        for j in range(8):
            for k in range(8):
                second[i][j] += transform[k][i] * first[k][j]
    var internal = TFPBlock(fill=TFPEnds(fill=0.0))
    var internal_move = TFPBlock(fill=TFPEnds(fill=0.0))
    for i in range(4):
        for j in range(4):
            internal[i][j] = second[i + 4][j + 4]
            internal_move[i][j] = -second[i + 4][j]
    _tfp_solve(internal, internal_move)
    for i in range(4):
        for j in range(4):
            result.force[i][j] = second[i][j]
            for k in range(4):
                result.force[i][j] += second[k + 4][i] * internal_move[k][j]
    for i in range(8):
        for j in range(4):
            result.movement[i][j] = transform[i][j]
            for k in range(4):
                result.movement[i][j] += transform[i][k + 4] * internal_move[k][j]
    return result^


def _tfp_increment(movement: Array[TFPEnds, 8], delta: TFPEnds) -> TFPVector:
    var value = TFPVector(fill=0.0)
    for i in range(8):
        for j in range(4):
            value[i] += movement[i][j] * delta[j]
    return value^


def _tfp_force_increment(stiffness: TFPBlock, delta: TFPEnds) -> TFPEnds:
    var value = TFPEnds(fill=0.0)
    for i in range(4):
        for j in range(4):
            value[i] += stiffness[i][j] * delta[j]
    return value^


def _tfp_store_tangent(horizontal: TFPBlock, axial: Float64, mut out: TFPMatrix):
    out = TFPMatrix(fill=TFPVector(fill=0.0))
    for i in range(4):
        for j in range(4):
            out[i][j] = horizontal[i][j]
    out[4][4] = axial


def update_tfp(
    geo: TFPParameters,
    horizontal: TFPEnds,
    vertical_displacement: Float64,
    planar: Bool,
    mut history: TFPHistory,
):
    ref committed = history.committed
    ref trial = history.trial
    var delta = TFPEnds(fill=0.0)
    for i in range(4):
        delta[i] = horizontal[i] - committed.horizontal[i]
    var current = _tfp_interface(
        geo,
        committed.interface_displacement,
        committed.plastic,
        committed.rim,
        committed.compression,
        committed.force,
        planar,
    )
    trial.plastic = current.plastic.copy()
    trial.horizontal = horizontal.copy()
    var displacement = _tfp_increment(current.movement, delta)
    var force = _tfp_force_increment(current.force, delta)
    for i in range(8):
        trial.interface_displacement[i] = committed.interface_displacement[i] + displacement[i]
        trial.rim[i] = committed.rim[i] + trial.last_rim_increment[i]
    for i in range(4):
        trial.force[i] = committed.force[i] + force[i]
    var candidate = _tfp_interface(
        geo,
        trial.interface_displacement,
        committed.plastic,
        trial.rim,
        committed.compression,
        trial.force,
        planar,
    )
    var subdivide = current.contact or candidate.contact
    for i in range(8):
        subdivide = subdivide or (
            current.diagonal[i] * 2.0 < candidate.diagonal[i]
            or current.diagonal[i] > candidate.diagonal[i] * 2.0
        )
    if subdivide:
        var maximum = 0.0
        for i in range(4):
            maximum = max(maximum, abs(delta[i]))
        var subdivisions = Int(ceil(maximum / 0.0001))
        var total = TFPVector(fill=0.0)
        trial.force = committed.force.copy()
        trial.rim = committed.rim.copy()
        trial.plastic = committed.plastic.copy()
        if subdivisions > 0:
            for i in range(4):
                delta[i] /= Float64(subdivisions)
            for _ in range(subdivisions):
                for i in range(4):
                    trial.interface_displacement[i] = committed.interface_displacement[i] + total[i]
                candidate = _tfp_interface(
                    geo,
                    trial.interface_displacement,
                    trial.plastic,
                    trial.rim,
                    committed.compression,
                    trial.force,
                    planar,
                )
                var df = _tfp_force_increment(candidate.force, delta)
                for i in range(4):
                    trial.force[i] += df[i]
                var dv = _tfp_increment(candidate.movement, delta)
                trial.plastic = candidate.plastic.copy()
                for i in range(8):
                    var rim = 0.0
                    for j in range(8):
                        rim += candidate.rim[i][j] * dv[j]
                    trial.last_rim_increment[i] = rim
                    trial.rim[i] += rim
                    total[i] += dv[i]
        for i in range(8):
            trial.interface_displacement[i] = committed.interface_displacement[i] + total[i]
    var axial_tangent = geo.vertical_stiffness
    if vertical_displacement < 0.0:
        trial.compression = 0.0
        axial_tangent *= 2.220446049250313e-16
    else:
        trial.compression = vertical_displacement * axial_tangent
    _tfp_store_tangent(candidate.force, axial_tangent, history.tangent)


comptime TFPGlobalVector = Array[Float64, 12]
comptime TFPGlobalMatrix = Array[Float64, 144]


def tfp_forces(history: TFPHistory, ndf: Int) -> TFPGlobalVector:
    var result = TFPGlobalVector(fill=0.0)
    result[0] = history.trial.force[0]
    result[ndf] = history.trial.force[2]
    if ndf == 6:
        result[1] = history.trial.force[1]
        result[ndf + 1] = history.trial.force[3]
    var vertical = 1 if ndf == 3 else 2
    result[vertical] = history.trial.compression
    result[ndf + vertical] = -history.trial.compression
    return result^


def tfp_tangent(history: TFPHistory, ndf: Int) -> TFPGlobalMatrix:
    var result = TFPGlobalMatrix(fill=0.0)
    var planar = ndf == 3
    var count = 1 if planar else 2
    for ni in range(2):
        for nj in range(2):
            for i in range(count):
                for j in range(count):
                    result[(ni * ndf + i) * (2 * ndf) + nj * ndf + j] = history.tangent[ni * 2 + i][
                        nj * 2 + j
                    ]
    var row = count
    var other = ndf + count
    var axial = history.tangent[4][4]
    result[row * 2 * ndf + row] = axial
    result[row * 2 * ndf + other] = -axial
    result[other * 2 * ndf + row] = -axial
    result[other * 2 * ndf + other] = axial
    return result^


def tfp_response(history: TFPHistory, plastic: Bool) -> List[Float64]:
    var values = List[Float64](capacity=8)
    for i in range(8):
        values.append(
            history.trial.plastic[i] if plastic else history.trial.interface_displacement[i]
        )
    return values^
