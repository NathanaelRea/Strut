from std.math import atan2, sqrt
from materials.uniaxial.core import UniMaterialDef, UniMaterialState, uni_mat_initial_tangent
from materials.uniaxial.ops import uniaxial_set_trial_strain

comptime ComponentRotations = SIMD[DType.float64, 4]
comptime ComponentBasic = SIMD[DType.float64, 4]
comptime ComponentRow = Array[Float64, 6]
comptime ComponentTransform = Array[ComponentRow, 3]


@fieldwise_init
struct ComponentUpdate(Copyable, Movable):
    var force: ComponentBasic
    var basic_tangent: ComponentBasic


def component_projection(c: Float64, s: Float64, length: Float64) -> ComponentTransform:
    var cl = c / length
    var sl = s / length
    return [
        [-c, -s, 0.0, c, s, 0.0],
        [-sl, cl, 1.0, sl, -cl, 0.0],
        [-sl, cl, 0.0, sl, -cl, 1.0],
    ]


def component_tangent(k1: Float64, k2: Float64, twice_ei: Float64) -> ComponentBasic:
    var a = k1 + 2.0 * twice_ei
    var d = k2 + 2.0 * twice_ei
    var inv_det = 1.0 / (a * d - twice_ei * twice_ei)
    return ComponentBasic(
        k1 - inv_det * k1 * k1 * d,
        k2 - inv_det * k2 * k2 * a,
        inv_det * k1 * k2 * twice_ei,
        0.0,
    )


def component_update(
    basic: ComponentBasic,
    ea: Float64,
    twice_ei: Float64,
    q0: ComponentBasic,
    first_def: UniMaterialDef,
    second_def: UniMaterialDef,
    mut states: List[UniMaterialState],
    first_id: Int,
    second_id: Int,
    initial: Bool = False,
) -> ComponentUpdate:
    ref first = states[first_id]
    ref second = states[second_id]
    var rotation = first.component[0]
    var k1 = first.tangent_t
    var k2 = second.tangent_t
    var first_tangent = uni_mat_initial_tangent(first_def)
    var second_tangent = uni_mat_initial_tangent(second_def)
    if initial:
        k1 = first_tangent
        k2 = second_tangent
    var external_i = basic[1] - rotation[0]
    var external_j = basic[2] - rotation[3]
    var r1 = first.sig_t + twice_ei * (2.0 * rotation[1] + rotation[2]) + q0[1]
    var r2 = -second.sig_t + twice_ei * (rotation[1] + 2.0 * rotation[2]) + q0[2]
    var a = k1 + 2.0 * twice_ei
    var d = k2 + 2.0 * twice_ei
    var inv_det = 1.0 / (a * d - twice_ei * twice_ei)
    var di = inv_det * (d * (k1 * external_i - r1) - twice_ei * (k2 * external_j - r2))
    var dj = inv_det * (-twice_ei * (k1 * external_i - r1) + a * (k2 * external_j - r2))
    rotation += ComponentRotations(external_i, di, dj, external_j)
    for iteration in range(11):
        uniaxial_set_trial_strain(first_def, first, rotation[1] - rotation[0])
        uniaxial_set_trial_strain(second_def, second, rotation[3] - rotation[2])
        k1 = first.tangent_t
        k2 = second.tangent_t
        r1 = first.sig_t + twice_ei * (2.0 * rotation[1] + rotation[2]) + q0[1]
        r2 = -second.sig_t + twice_ei * (rotation[1] + 2.0 * rotation[2]) + q0[2]
        a = k1 + 2.0 * twice_ei
        d = k2 + 2.0 * twice_ei
        inv_det = 1.0 / (a * d - twice_ei * twice_ei)
        if r1 * r1 + r2 * r2 <= 1.0e-20 or di * di + dj * dj <= 1.0e-20 or iteration == 10:
            break
        di = inv_det * (d * r1 - twice_ei * r2)
        dj = inv_det * (-twice_ei * r1 + a * r2)
        rotation[1] -= di
        rotation[2] -= dj
    first.component[0] = rotation
    var result = ComponentUpdate(
        ComponentBasic(
            ea * basic[0] + q0[0],
            -first.sig_t + inv_det * k1 * (d * r1 - twice_ei * r2),
            second.sig_t + inv_det * k2 * (a * r2 - twice_ei * r1),
            0.0,
        ),
        component_tangent(
            first_tangent if initial else k1, second_tangent if initial else k2, twice_ei
        ),
    )
    first.component[2] = result.force
    return result^


@fieldwise_init
struct ComponentKinematics(Copyable, Movable):
    var length: Float64
    var current_length: Float64
    var c: Float64
    var s: Float64
    var basic: ComponentBasic
    var projection: ComponentTransform
    var transverse: ComponentRow

    def global_force(
        self, q: ComponentBasic, p0: ComponentBasic, offsets: ComponentBasic, pdelta: Bool
    ) -> List[Float64]:
        var shear = (self.basic[1] - self.basic[3]) * q[0] if pdelta else 0.0
        var vi = p0[1] + shear
        var vj = p0[2] - shear
        var fx = self.c * p0[0] - self.s * vi
        var fy = self.s * p0[0] + self.c * vi
        var gx = -self.s * vj
        var gy = self.c * vj
        var force: List[Float64] = [
            fx,
            fy,
            -offsets[1] * fx + offsets[0] * fy,
            gx,
            gy,
            -offsets[3] * gx + offsets[2] * gy,
        ]
        for row in range(6):
            for col in range(3):
                force[row] += self.projection[col][row] * q[col]
        return force^

    def geometric(self, q: ComponentBasic, row: Int, col: Int, corot: Bool) -> Float64:
        var v = self.transverse[row]
        var w = self.transverse[col]
        var result = v * w * q[0] / self.current_length
        if corot:
            var scale = (q[1] + q[2]) / (self.current_length * self.current_length)
            result += scale * (v * self.projection[0][col] + self.projection[0][row] * w)
        return result


def component_kinematics(
    dx: Float64,
    dy: Float64,
    nodal: ComponentRow,
    offsets: ComponentBasic,
    corot: Bool,
    initial: Bool = False,
) -> ComponentKinematics:
    var length = sqrt(dx * dx + dy * dy)
    var c = dx / length
    var s = dy / length
    var ux = nodal[3] - nodal[0] - nodal[5] * offsets[3] + nodal[2] * offsets[1]
    var uy = nodal[4] - nodal[1] + nodal[5] * offsets[2] - nodal[2] * offsets[0]
    var axial = c * ux + s * uy
    var transverse = -s * ux + c * uy
    var current_length = length
    var direction_c = c
    var direction_s = s
    var angle = transverse / length
    if corot:
        var x = length + axial
        current_length = sqrt(x * x + transverse * transverse)
        angle = atan2(transverse / current_length, x / current_length)
        axial = current_length - length
        if not initial:
            direction_c = (dx + ux) / current_length
            direction_s = (dy + uy) / current_length
    var projection_length = length if initial else current_length
    var projection = component_projection(direction_c, direction_s, projection_length)
    for row in range(3):
        projection[row][2] += -offsets[1] * projection[row][0] + offsets[0] * projection[row][1]
        projection[row][5] += -offsets[3] * projection[row][3] + offsets[2] * projection[row][4]
    var normal: ComponentRow = [
        direction_s,
        -direction_c,
        offsets[1] * -direction_s - offsets[0] * direction_c,
        -direction_s,
        direction_c,
        offsets[3] * direction_s + offsets[2] * direction_c,
    ]
    return ComponentKinematics(
        length,
        current_length,
        c,
        s,
        ComponentBasic(axial, nodal[2] - angle, nodal[5] - angle, nodal[2]),
        projection^,
        normal^,
    )


def component_corot_offset_tangent(mut matrix: List[Float64], offsets: ComponentBasic):
    # The pinned transformation uses the cross entry at (3,4) as k55,
    # and uses the J offset twice in the rotational cross term.
    var x1 = offsets[0]
    var y1 = offsets[1]
    var x2 = offsets[2]
    var y2 = offsets[3]
    var k13 = matrix[2]
    var k23 = matrix[8]
    var k16 = matrix[5]
    var k26 = matrix[11]
    var k46 = matrix[23]
    var k56 = matrix[29]
    var new13 = -matrix[0] * y1 + matrix[1] * x1 + k13
    var new23 = -matrix[1] * y1 + matrix[7] * x1 + k23
    var new16 = -matrix[3] * y2 + matrix[4] * x2 + k16
    var new26 = -matrix[9] * y2 + matrix[10] * x2 + k26
    var new46 = -matrix[21] * y2 + matrix[22] * x2 + k46
    var new56 = -matrix[22] * y2 + matrix[22] * x2 + k56
    var new34 = -matrix[3] * y1 + matrix[9] * x1 + matrix[15]
    var new35 = -matrix[4] * y1 + matrix[10] * x1 + matrix[16]
    matrix[2] = new13
    matrix[12] = new13
    matrix[8] = new23
    matrix[13] = new23
    matrix[14] += -y1 * new13 + x1 * new23 - y1 * k13 + x1 * k23
    matrix[5] = new16
    matrix[30] = new16
    matrix[11] = new26
    matrix[31] = new26
    matrix[17] += -y2 * new16 + x2 * new26 - y1 * k16 + x1 * k26
    matrix[32] = matrix[17]
    matrix[23] = new46
    matrix[33] = new46
    matrix[29] = new56
    matrix[34] = new56
    matrix[35] += -y2 * new46 + x2 * new56 - y2 * k46 + x2 * k56
    matrix[15] = new34
    matrix[20] = new34
    matrix[16] = new35
    matrix[26] = new35
