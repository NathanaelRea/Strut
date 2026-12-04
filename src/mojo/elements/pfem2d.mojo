from std.os import abort
from elements.utils import _zero_matrix


struct PFEMTriangleKind:
    comptime Fluid = 0
    comptime Bubble = 1
    comptime Mini = 2
    comptime Compressible = 3
    comptime SpatialBubble = 4


@fieldwise_init
struct PFEMTriangleProperties(Copyable, Movable):
    var kind: Int
    var density: Float64
    var viscosity: Float64
    var body_x: Float64
    var body_y: Float64
    var thickness: Float64
    var bulk: Float64
    var lumped: Bool
    var body_z: Float64


struct PFEMTriangle(Copyable, Movable):
    var properties: PFEMTriangleProperties
    var x: SIMD[DType.float64, 4]
    var y: SIMD[DType.float64, 4]
    var z: SIMD[DType.float64, 4]
    var u: List[Float64]
    var v: List[Float64]
    var trial_u: List[Float64]
    var trial_v: List[Float64]

    def __init__(
        out self,
        properties: PFEMTriangleProperties,
        x: SIMD[DType.float64, 4],
        y: SIMD[DType.float64, 4],
        dofs: Int,
        z: SIMD[DType.float64, 4] = SIMD[DType.float64, 4](0.0),
    ):
        self.properties = properties.copy()
        self.x = x
        self.y = y
        self.z = z
        self.u = List[Float64](length=dofs, fill=0.0)
        self.v = List[Float64](length=dofs, fill=0.0)
        self.trial_u = self.u.copy()
        self.trial_v = self.v.copy()

    def commit(mut self):
        self.u = self.trial_u.copy()
        self.v = self.trial_v.copy()

    def revert(mut self):
        self.trial_u = self.u.copy()
        self.trial_v = self.v.copy()

    def evaluate(
        mut self,
        u: List[Float64],
        dt: Float64,
        tangent: Bool,
        mut stiffness: List[Float64],
    ) -> List[Float64]:
        var dofs = len(self.u)
        var force = List[Float64](length=dofs, fill=0.0)
        if dt <= 0.0:
            if tangent:
                for i in range(dofs * dofs):
                    stiffness[i] = 0.0
            return force^
        var velocity = List[Float64](length=dofs, fill=0.0)
        var acceleration = List[Float64](length=dofs, fill=0.0)
        var inverse_dt = 1.0 / dt
        for i in range(dofs):
            velocity[i] = (u[i] - self.u[i]) * inverse_dt
            acceleration[i] = (velocity[i] - self.v[i]) * inverse_dt
        self.trial_u = u.copy()
        self.trial_v = velocity.copy()
        if self.properties.kind == PFEMTriangleKind.SpatialBubble:
            return self.evaluate_spatial(u, velocity, acceleration, dt, tangent, stiffness)

        var x = self.x
        var y = self.y
        for i in range(3):
            x[i] += u[3 * i]
            y[i] += u[3 * i + 1]
        var b = SIMD[DType.float64, 4](y[1] - y[2], y[2] - y[0], y[0] - y[1], 0.0)
        var c = SIMD[DType.float64, 4](x[2] - x[1], x[0] - x[2], x[1] - x[0], 0.0)
        var determinant = b[0] * c[1] - c[0] * b[1]
        if abs(determinant) < 1.0e-15:
            abort("PFEM triangular Jacobian is nearly zero")
        ref props = self.properties
        var kind = props.kind
        var mini = kind == PFEMTriangleKind.Mini
        var compressible = kind == PFEMTriangleKind.Compressible
        var condensed = kind == PFEMTriangleKind.Bubble or kind == PFEMTriangleKind.Fluid
        var mass = _zero_matrix(dofs, dofs)
        var damping = _zero_matrix(dofs, dofs)
        var viscous = _zero_matrix(dofs, dofs)
        var source = List[Float64](length=dofs, fill=0.0)
        var area_factor = determinant * props.thickness
        var nodal_mass = props.density * area_factor / 6.0
        var bubble_mass = 0.225 * props.density * area_factor
        var gradient_factor = props.thickness / 6.0
        var bubble_gradient = 0.225 * props.thickness
        var fluid_viscosity = props.viscosity * props.thickness / (6.0 * determinant)
        var bubble_viscosity = 0.675 * props.viscosity * props.thickness / determinant
        var bb = (b * b).reduce_add()
        var cc = (c * c).reduce_add()
        var bc = (b * c).reduce_add()
        var kxx = bubble_viscosity * (4.0 * bb + 3.0 * cc)
        var kxy = bubble_viscosity * bc
        var kyy = bubble_viscosity * (3.0 * bb + 4.0 * cc)
        for a in range(3):
            var ia = 3 * a
            mass[ia][ia] = nodal_mass
            mass[ia + 1][ia + 1] = nodal_mass
            source[ia] = nodal_mass * props.body_x
            source[ia + 1] = nodal_mass * props.body_y
            for q in range(3):
                var iq = 3 * q
                var div_x = b[a] * gradient_factor
                var div_y = c[a] * gradient_factor
                if mini:
                    div_x = b[q] * gradient_factor
                    div_y = c[q] * gradient_factor
                damping[ia][iq + 2] = div_x if mini else -div_x
                damping[ia + 1][iq + 2] = div_y if mini else -div_y
                damping[iq + 2][ia] = div_x
                damping[iq + 2][ia + 1] = div_y
                if not mini:
                    viscous[ia][iq] = fluid_viscosity * (4.0 * b[a] * b[q] + 3.0 * c[a] * c[q])
                    viscous[ia][iq + 1] = fluid_viscosity * (3.0 * c[a] * b[q] - 2.0 * b[a] * c[q])
                    viscous[ia + 1][iq] = fluid_viscosity * (3.0 * b[a] * c[q] - 2.0 * c[a] * b[q])
                    viscous[ia + 1][iq + 1] = fluid_viscosity * (
                        3.0 * b[a] * b[q] + 4.0 * c[a] * c[q]
                    )
                if condensed and props.bulk > 0.0:
                    var mp = area_factor / props.bulk / 24.0
                    mass[ia + 2][iq + 2] = mp * (2.0 if a == q else 1.0)
            if compressible:
                mass[ia + 2][ia + 2] = area_factor / (6.0 * props.bulk)
            if mini or compressible:
                var gx = b[a] * bubble_gradient
                var gy = c[a] * bubble_gradient
                damping[9][ia + 2] = gx
                damping[10][ia + 2] = gy
                damping[ia + 2][9] = gx if mini else -gx
                damping[ia + 2][10] = gy if mini else -gy
        if mini or compressible:
            mass[9][9] = bubble_mass
            mass[10][10] = bubble_mass
            source[9] = bubble_mass * props.body_x
            source[10] = bubble_mass * props.body_y
            if compressible:
                viscous[9][9] = kxx
                viscous[9][10] = kxy
                viscous[10][9] = kxy
                viscous[10][10] = kyy
        else:
            kxx += bubble_mass * inverse_dt
            kyy += bubble_mass * inverse_dt
            var inverse = 1.0 / (kxx * kyy - kxy * kxy)
            for a in range(3):
                var gx = -bubble_gradient * b[a]
                var gy = -bubble_gradient * c[a]
                var sx = (kyy * gx - kxy * gy) * inverse
                var sy = (kxx * gy - kxy * gx) * inverse
                source[3 * a + 2] = -bubble_mass * (sx * props.body_x + sy * props.body_y)
                for q in range(3):
                    damping[3 * a + 2][3 * q + 2] = -bubble_gradient * (sx * b[q] + sy * c[q])
        for i in range(dofs):
            force[i] = -source[i]
            for j in range(dofs):
                var viscous_velocity = self.v[j] if kind == PFEMTriangleKind.Bubble else velocity[j]
                force[i] += (
                    mass[i][j] * acceleration[j]
                    + damping[i][j] * velocity[j]
                    + viscous[i][j] * viscous_velocity
                )
                if tangent:
                    var c_tangent = damping[i][j]
                    if compressible or (kind == PFEMTriangleKind.Fluid and not props.lumped):
                        c_tangent += viscous[i][j]
                    if mini and i < 9 and j < 9 and i % 3 == 2 and j % 3 == 2:
                        c_tangent += (
                            dt
                            * props.thickness
                            * (b[i // 3] * b[j // 3] + c[i // 3] * c[j // 3])
                            / (2.0 * determinant * props.density)
                        )
                    stiffness[dofs * i + j] = inverse_dt * (c_tangent + mass[i][j] * inverse_dt)
        return force^

    def evaluate_spatial(
        self,
        u: List[Float64],
        velocity: List[Float64],
        acceleration: List[Float64],
        dt: Float64,
        tangent: Bool,
        mut stiffness: List[Float64],
    ) -> List[Float64]:
        var x0 = self.x[0] + u[0]
        var y0 = self.y[0] + u[1]
        var z0 = self.z[0] + u[2]
        var edges: List[SIMD[DType.float64, 4]] = []
        for i in range(1, 4):
            edges.append(
                SIMD[DType.float64, 4](
                    self.x[i] + u[4 * i] - x0,
                    self.y[i] + u[4 * i + 1] - y0,
                    self.z[i] + u[4 * i + 2] - z0,
                    0.0,
                )
            )
        var one = _cross(edges[1], edges[2])
        var two = _cross(edges[2], edges[0])
        var three = _cross(edges[0], edges[1])
        var determinant = (edges[0] * one).reduce_add()
        if determinant < 1.0e-15:
            abort("PFEM spatial bubble Jacobian is below 1e-15")
        var gradients = [
            -(one + two + three) / determinant,
            one / determinant,
            two / determinant,
            three / determinant,
        ]
        ref props = self.properties
        var body = SIMD[DType.float64, 4](props.body_x, props.body_y, props.body_z, 0.0)
        var mass = props.density * determinant / 24.0
        var pressure_mass = determinant / (24.0 * props.bulk) if props.bulk > 0.0 else 0.0
        var bubble = (256.0 / 5040.0) * dt * determinant
        var viscosity = props.viscosity * determinant / 18.0
        var result = List[Float64](length=16, fill=0.0)
        if tangent:
            for i in range(256):
                stiffness[i] = 0.0
        for a in range(4):
            var pressure_row = 4 * a + 3
            var grad_a = gradients[a]
            result[pressure_row] += pressure_mass * acceleration[pressure_row]
            result[pressure_row] -= bubble * (grad_a * body).reduce_add()
            if tangent:
                stiffness[16 * pressure_row + pressure_row] = pressure_mass / (dt * dt)
            for p in range(3):
                var row = 4 * a + p
                result[row] = mass * (acceleration[row] - body[p])
                if tangent:
                    stiffness[16 * row + row] = mass / (dt * dt)
                var coupling = determinant * grad_a[p] / 24.0
                for b in range(4):
                    var pressure_col = 4 * b + 3
                    result[row] -= coupling * velocity[pressure_col]
                    result[pressure_col] += coupling * velocity[row]
                    if tangent:
                        stiffness[16 * row + pressure_col] = -coupling / dt
                        stiffness[16 * pressure_col + row] = coupling / dt
                    var grad_b = gradients[b]
                    var dot = (grad_a * grad_b).reduce_add()
                    for q in range(3):
                        var coefficient = 3.0 * grad_a[q] * grad_b[p] - 2.0 * grad_a[p] * grad_b[q]
                        if p == q:
                            coefficient += 3.0 * dot
                        # The spatial element uses the committed viscous velocity.
                        result[row] += viscosity * coefficient * self.v[4 * b + q]
            for b in range(4):
                var pressure_col = 4 * b + 3
                var stabilization = bubble * (grad_a * gradients[b]).reduce_add() / props.density
                result[pressure_row] += stabilization * velocity[pressure_col]
                if tangent:
                    stiffness[16 * pressure_row + pressure_col] += stabilization / dt
        return result^


def _cross(a: SIMD[DType.float64, 4], b: SIMD[DType.float64, 4]) -> SIMD[DType.float64, 4]:
    return SIMD[DType.float64, 4](
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
        0.0,
    )
