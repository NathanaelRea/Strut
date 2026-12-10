"""ANDeS membrane and MITC3 shear formulation of OpenSees ASDShellT3."""

from sections.shell_layered import ShellNDLayerState

from std.collections import Array, List
from std.math import atan2, cos, sin, sqrt
from elements.shell4 import (
    SHELL4_DOFS,
    SHELL4_MATRIX_SIZE,
    _add_gauss_tangent,
    compact_shell_matrix,
    shell4_dot_row,
)
from elements.shell_asd_transform import (
    ASDFrame,
    ASDPoint,
    ASDPoints,
    ASDCorotational,
    _dot,
    _rotate,
    asd_corotational_transform,
    asd_linear_stiffness,
)
from materials import UniMaterialDef, UniMaterialState
from materials.concrete_s import ConcreteSState
from sections.shell_rebar_bank import (
    ShellRebarStates,
    generic_rebar_points,
    shell_rebar_states,
)
from sections import LayeredShellSectionDef, layered_shell_set_trial_from_offset
from sections.shell_layered_batch import layered_shell_set_trial_batch
from std.os import abort


comptime _DOFS = 18
comptime _Section = Array[Float64, 8]
comptime _Tangent = Array[Float64, 64]
comptime _Displacement = Array[Float64, SHELL4_DOFS]
comptime _Geometry = Array[Float64, 9 * SHELL4_DOFS]


def _membrane_higher_order(
    mut b: _Geometry,
    n: Array[Float64, 3],
    x: Array[Float64, 3],
    y: Array[Float64, 3],
    length_sq: Array[Float64, 3],
    area: Float64,
):
    # Each entry in x,y is the next directed edge (21,32,13).
    var coefficients: Array[Float64, 27] = [
        1.0,
        2.0,
        1.0,
        0.0,
        1.0,
        -1.0,
        -1.0,
        -1.0,
        -2.0,
        -2.0,
        -1.0,
        -1.0,
        1.0,
        1.0,
        2.0,
        -1.0,
        0.0,
        1.0,
        1.0,
        -1.0,
        0.0,
        -1.0,
        -2.0,
        -1.0,
        2.0,
        1.0,
        1.0,
    ]
    var a4 = 4.0 * area
    var te = Array[Float64, 9](fill=0.0)
    var q = Array[Float64, 9](fill=0.0)
    for edge in range(3):
        var next = (edge + 1) % 3
        var prev = (edge + 2) % 3
        var factor = length_sq[edge] / (a4 * area)
        te[edge] = -y[next] * y[prev] * factor
        te[3 + edge] = -x[next] * x[prev] * factor
        te[6 + edge] = (y[next] * x[prev] + x[next] * y[prev]) * factor
        for col in range(3):
            for gp in range(3):
                q[3 * edge + col] += n[gp] * coefficients[9 * gp + 3 * edge + col]
            q[3 * edge + col] *= (2.0 * area / 3.0) / length_sq[edge]
    for node in range(3):
        var opposite = (node + 1) % 3
        for row in range(3):
            var rx = 0.0
            var ry = 0.0
            var rz = 0.0
            for edge in range(3):
                var t = te[3 * row + edge]
                var sum = q[3 * edge] + q[3 * edge + 1] + q[3 * edge + 2]
                rx += t * sum * x[opposite] / a4
                ry += t * sum * y[opposite] / a4
                rz += t * q[3 * edge + node]
            var scale = sqrt(3.0) * sqrt(0.375)
            var offset = SHELL4_DOFS * row + 6 * node
            b[offset] += scale * rx
            b[offset + 1] += scale * ry
            b[offset + 5] += scale * rz


def _triangle_b(
    frame: ASDFrame, xi: Float64, eta: Float64, reduced: Bool, angle: Float64
) -> _Geometry:
    var x = Array[Float64, 3](fill=0.0)
    var y = Array[Float64, 3](fill=0.0)
    var length_sq = Array[Float64, 3](fill=0.0)
    for i in range(3):
        var edge = frame.points[(i + 1) % 3] - frame.points[i]
        x[i] = edge[0]
        y[i] = edge[1]
        length_sq[i] = x[i] * x[i] + y[i] * y[i]
    var a2 = x[0] * y[1] - y[0] * x[1]
    var b = _Geometry(fill=0.0)
    var n: Array[Float64, 3] = [1.0 - xi - eta, xi, eta]
    for i in range(3):
        var j = (i + 1) % 3
        var k = (i + 2) % 3
        var p = i * 6
        var dx = -y[j] / a2
        var dy = x[j] / a2
        b[p] = dx
        b[SHELL4_DOFS + p + 1] = dy
        b[2 * SHELL4_DOFS + p] = dy
        b[2 * SHELL4_DOFS + p + 1] = dx
        b[p + 5] = 0.25 * y[j] * (y[i] - y[k]) / a2
        b[SHELL4_DOFS + p + 5] = 0.25 * x[j] * (x[i] - x[k]) / a2
        b[2 * SHELL4_DOFS + p + 5] = 0.5 * (x[i] * y[i] - x[k] * y[k]) / a2
        b[3 * SHELL4_DOFS + p + 4] = -dx
        b[4 * SHELL4_DOFS + p + 3] = dy
        b[5 * SHELL4_DOFS + p + 3] = dx
        b[5 * SHELL4_DOFS + p + 4] = -dy
        if reduced:
            b[8 * SHELL4_DOFS + p] = -0.5 * dy
            b[8 * SHELL4_DOFS + p + 1] = 0.5 * dx
            b[8 * SHELL4_DOFS + p + 5] = -n[i]
    if not reduced:
        _membrane_higher_order(b, n, x, y, length_sq, a2 / 2.0)

    var phi1 = atan2(y[0], x[0])
    var phi2 = 1.5707963267948966 - atan2(-x[2], -y[2])
    var l13 = sqrt(length_sq[2]) / a2
    var l21 = sqrt(length_sq[0]) / a2
    var bs0: Array[Float64, 9] = [
        -1.0,
        -(y[0] + y[1] * xi) / 2.0,
        (x[0] + x[1] * xi) / 2.0,
        1.0,
        -(y[0] + y[2] * xi) / 2.0,
        (x[0] + x[2] * xi) / 2.0,
        0.0,
        -y[0] * xi / 2.0,
        x[0] * xi / 2.0,
    ]
    var bs1: Array[Float64, 9] = [
        -1.0,
        (y[2] + y[1] * eta) / 2.0,
        -(x[2] + x[1] * eta) / 2.0,
        0.0,
        y[2] * eta / 2.0,
        -x[2] * eta / 2.0,
        1.0,
        (y[2] + y[0] * eta) / 2.0,
        -(x[2] + x[0] * eta) / 2.0,
    ]
    for i in range(9):
        var col = 6 * (i // 3) + 2 + i % 3
        b[6 * SHELL4_DOFS + col] = sin(phi2) * l13 * bs0[i] - sin(phi1) * l21 * bs1[i]
        b[7 * SHELL4_DOFS + col] = -cos(phi2) * l13 * bs0[i] + cos(phi1) * l21 * bs1[i]

    # The transpose of the stress rotation equals the strain rotation.
    var c = cos(angle)
    var s = sin(angle)
    for col in range(_DOFS):
        for base in [0, 3]:
            var bx = b[base * SHELL4_DOFS + col]
            var by = b[(base + 1) * SHELL4_DOFS + col]
            var bxy = b[(base + 2) * SHELL4_DOFS + col]
            b[base * SHELL4_DOFS + col] = c * c * bx + s * s * by + s * c * bxy
            b[(base + 1) * SHELL4_DOFS + col] = s * s * bx + c * c * by - s * c * bxy
            b[(base + 2) * SHELL4_DOFS + col] = (
                -2 * s * c * bx + 2 * s * c * by + (c * c - s * s) * bxy
            )
        var sx = b[6 * SHELL4_DOFS + col]
        var sy = b[7 * SHELL4_DOFS + col]
        b[6 * SHELL4_DOFS + col] = c * sx + s * sy
        b[7 * SHELL4_DOFS + col] = -s * sx + c * sy
    return b^


struct ASDT3SecStif(Movable):
    var beta: Float64
    var activate: Float64
    var deactivate: Float64
    var factor_series: Int
    var current: Array[_Section, 3]
    var committed: Array[_Section, 3]
    var damping_force: Array[_Section, 3]
    var updating: Bool
    var static: Bool
    var stiffness_scale: Float64
    var force_scale: Float64

    def __init__(
        out self, beta: Float64, activate: Float64, deactivate: Float64, factor_series: Int
    ):
        self.beta = beta
        self.activate = activate
        self.deactivate = deactivate
        self.factor_series = factor_series
        self.current = Array[_Section, 3](fill=_Section(fill=0.0))
        self.committed = self.current.copy()
        self.damping_force = self.current.copy()
        self.updating = False
        self.static = True
        self.stiffness_scale = 1.0
        self.force_scale = 0.0

    def set_step(mut self, dt: Float64, time: Float64, factor: Float64, retain_force: Bool = False):
        self.updating = dt > 0.0
        self.static = not self.updating and not retain_force
        var rate = 0.0
        if self.updating and time > self.activate and time < self.deactivate:
            rate = self.beta / dt
        self.stiffness_scale = 1.0 + rate
        self.force_scale = rate * factor

    def apply(mut self, gp: Int, mut stress: _Section, mut tangent: _Tangent):
        if self.updating:
            self.current[gp] = stress.copy()
            for i in range(8):
                self.damping_force[gp][i] = self.force_scale * (stress[i] - self.committed[gp][i])
        elif self.static:
            self.damping_force[gp] = _Section(fill=0.0)
        for i in range(8):
            stress[i] += self.damping_force[gp][i]
        for i in range(64):
            tangent[i] *= self.stiffness_scale


struct ASDShellT3State(Movable):
    var transform: ASDCorotational
    var corotational: Bool
    var reduced: Bool
    var nonlinear_drill: Bool
    var points: List[_Geometry]
    var elastic: LayeredShellSectionDef
    var volume: Float64
    var mesh_size_sq: Float64
    var curvature_scale: Float64
    var drill: Float64
    var thickness_sq: Float64
    var thickness_c: Float64
    var section_strains: Array[_Section, 3]
    var section_stresses: Array[_Section, 3]
    var strain: _Section
    var strain_c: _Section
    var stress: _Section
    var stress_c: _Section
    var damage: Float64
    var damage_c: Float64
    var damping: List[ASDT3SecStif]
    var rayleigh_trial_tangent: List[Float64]
    var rayleigh_frozen_tangent: List[Float64]

    def __init__(
        out self,
        xyz: ASDPoints,
        local_x: ASDPoint,
        corotational: Bool,
        reduced: Bool,
        nonlinear_drill: Bool,
        initial: _Tangent,
    ):
        self.transform = ASDCorotational(xyz, 3)
        self.corotational = corotational
        self.reduced = reduced
        self.nonlinear_drill = reduced and nonlinear_drill
        self.elastic = LayeredShellSectionDef()
        self.elastic.elastic_tangent = initial.copy()
        self.drill = 0.233 * initial[18]
        self.thickness_sq = -12.0 * initial[27] / initial[0] if initial[0] != 0.0 else 0.0
        self.thickness_c = self.thickness_sq
        self.section_strains = Array[_Section, 3](fill=_Section(fill=0.0))
        self.section_stresses = self.section_strains.copy()
        self.strain = _Section(fill=0.0)
        self.strain_c = self.strain.copy()
        self.stress = self.strain.copy()
        self.stress_c = self.strain.copy()
        self.damage = 0.0
        self.damage_c = 0.0
        self.damping = []
        self.rayleigh_trial_tangent = []
        self.rayleigh_frozen_tangent = []

        ref frame = self.transform.reference
        var axis = _rotate(frame.axes, local_x)
        if _dot(local_x, local_x) > 0 and axis[0] == 0 and axis[1] == 0:
            abort("ASDShellT3 local axis is normal to the reference plane")
        var angle = atan2(axis[1], axis[0])
        var a = frame.points[1] - frame.points[0]
        var b = frame.points[2] - frame.points[0]
        var c = b - a
        self.mesh_size_sq = max(_dot(a, a), max(_dot(b, b), _dot(c, c)))
        self.curvature_scale = 0.1 * min(_dot(a, a), min(_dot(b, b), _dot(c, c)))
        self.volume = (a[0] * b[1] - a[1] * b[0]) * (0.5 if reduced else 1.0 / 6.0)
        self.points = []
        if reduced:
            self.points.append(_triangle_b(frame, 1.0 / 3.0, 1.0 / 3.0, True, angle))
        else:
            self.points.append(_triangle_b(frame, 0.5, 0.5, False, angle))
            self.points.append(_triangle_b(frame, 0.0, 0.5, False, angle))
            self.points.append(_triangle_b(frame, 0.5, 0.0, False, angle))

    def commit(mut self):
        self.transform.commit()
        self.thickness_c = self.thickness_sq
        self.strain_c = self.strain.copy()
        self.stress_c = self.stress.copy()
        self.damage_c = self.damage
        if len(self.damping) > 0:
            self.damping[0].committed = self.damping[0].current.copy()

    def revert(mut self):
        self.transform.revert()
        self.thickness_sq = self.thickness_c
        self.strain = self.strain_c.copy()
        self.stress = self.stress_c.copy()
        self.damage = self.damage_c
        if len(self.damping) > 0:
            self.damping[0].current = self.damping[0].committed.copy()

    def evaluate[
        tangent: Bool
    ](
        mut self,
        section: LayeredShellSectionDef,
        definitions: Pointer[UniMaterialDef, _],
        states: ShellRebarStates,
        concrete: MutPointer[ConcreteSState, _],
        j2_states: MutPointer[ShellNDLayerState, _],
        u: Pointer[Float64, _],
        matrix: MutPointer[Float64, _],
        force: MutPointer[Float64, _],
        dt: Float64 = 0.0,
    ):
        var local = _Displacement(fill=0.0)
        var up = Pointer(to=local[0])
        var frame = self.transform.reference.copy()
        if self.corotational:
            frame = self.transform.local_displacement(u, up)
        else:
            for i in range(0, _DOFS, 3):
                var v = ASDPoint(
                    u[unsafe_offset=i], u[unsafe_offset=i + 1], u[unsafe_offset=i + 2], 0.0
                )
                var r = _rotate(frame.axes, v)
                for axis in range(3):
                    local[i + axis] = r[axis]
        var local_force = _Displacement(fill=0.0)
        var local_matrix = Array[Float64, SHELL4_MATRIX_SIZE](fill=0.0)
        var update_scale = sqrt(self.thickness_sq / (self.thickness_sq + 0.1 * self.mesh_size_sq))
        var shear_scale = update_scale
        # Every point's section update comes before the per-point sums: each
        # update reads only its own strain and states, so the order gives the
        # same bits.
        var point_count = len(self.points)
        var strains = Array[Float64, 8 * 3](fill=0.0)
        var stresses = Array[Float64, 8 * 3](fill=0.0)
        var tangents = Array[Float64, 64 * 3](fill=0.0)
        for gp in range(point_count):
            ref geometry = self.points[gp]
            for row in range(8):
                strains[8 * gp + row] = shell4_dot_row(Pointer(to=geometry[row * SHELL4_DOFS]), up)
            strains[8 * gp + 6] *= update_scale
            strains[8 * gp + 7] *= update_scale
        if section.batch and point_count == 3:
            layered_shell_set_trial_batch[True, 3](
                section,
                definitions,
                states,
                concrete,
                Pointer(to=strains[0]),
                Pointer(to=stresses[0]),
                Pointer(to=tangents[0]),
            )
        elif section.batch and point_count == 1:
            layered_shell_set_trial_batch[True, 1](
                section,
                definitions,
                states,
                concrete,
                Pointer(to=strains[0]),
                Pointer(to=stresses[0]),
                Pointer(to=tangents[0]),
            )
        else:
            for gp in range(point_count):
                layered_shell_set_trial_from_offset[True](
                    section,
                    definitions,
                    states.unsafe_offset(gp * len(section.rebars)),
                    concrete.unsafe_offset(gp * len(section.concretes)),
                    j2_states.unsafe_offset(gp * len(section.j2_layers)),
                    Pointer(to=strains[8 * gp]),
                    Pointer(to=stresses[8 * gp]),
                    Pointer(to=tangents[64 * gp]),
                )
        for gp in range(point_count):
            var b = self.points[gp].copy()
            var strain = _Section(fill=0.0)
            var stress = _Section(fill=0.0)
            var d = _Tangent(fill=0.0)
            for row in range(8):
                strain[row] = strains[8 * gp + row]
                stress[row] = stresses[8 * gp + row]
            for i in range(64):
                d[i] = tangents[64 * gp + i]
            self.section_strains[gp] = strain.copy()
            self.section_stresses[gp] = stress.copy()
            if gp == 0:
                self.thickness_sq = -12.0 * d[27] / d[0] if d[0] != 0.0 else 0.0
                shear_scale = sqrt(
                    self.thickness_sq / (self.thickness_sq + 0.1 * self.mesh_size_sq)
                )
                if self.nonlinear_drill:
                    self.strain = strain.copy()
                    self.stress = stress.copy()
                    self.update_damage(d)
            if len(self.damping) > 0:
                self.damping[0].apply(gp, stress, d)
            for col in range(_DOFS):
                b[6 * SHELL4_DOFS + col] *= shear_scale
                b[7 * SHELL4_DOFS + col] *= shear_scale
                var f = 0.0
                for row in range(8):
                    var sign = -1.0 if 3 <= row and row < 6 else 1.0
                    f += sign * b[row * SHELL4_DOFS + col] * stress[row]
                local_force[col] += self.volume * f
            var drill = self.drill * (1.0 - self.damage_c)
            var drill_strain = shell4_dot_row(Pointer(to=b[8 * SHELL4_DOFS]), up)
            for col in range(_DOFS):
                local_force[col] += self.volume * drill * drill_strain * b[8 * SHELL4_DOFS + col]
            comptime if tangent:
                _add_gauss_tangent(
                    Pointer(to=b[0]),
                    Pointer(to=d[0]),
                    Pointer(to=local_matrix[0]),
                    drill,
                    self.volume,
                )
        if self.reduced:
            self.add_drilling_curvature[tangent](local, local_force, local_matrix)
        if self.corotational:
            asd_corotational_transform[tangent](
                frame, up, Pointer(to=local_matrix[0]), local_force^, matrix, force
            )
        else:
            for i in range(_DOFS):
                var f = 0.0
                for j in range(3):
                    f += frame.axes[j][i % 3] * local_force[3 * (i // 3) + j]
                force[unsafe_offset=i] = f
            comptime if tangent:
                asd_linear_stiffness(Pointer(to=local_matrix[0]), frame, matrix)

    def evaluate_for_assembly[
        tangent: Bool
    ](
        mut self,
        section: LayeredShellSectionDef,
        definitions: Pointer[UniMaterialDef, _],
        states: ShellRebarStates,
        concrete: MutPointer[ConcreteSState, _],
        j2_states: MutPointer[ShellNDLayerState, _],
        u: Pointer[Float64, _],
        matrix: MutPointer[Float64, _],
        force: MutPointer[Float64, _],
        dt: Float64 = 0.0,
    ):
        comptime if not tangent:
            if len(self.rayleigh_trial_tangent) == 0:
                self.evaluate[False](
                    section, definitions, states, concrete, j2_states, u, matrix, force, dt
                )
                return
        self.evaluate[True](section, definitions, states, concrete, j2_states, u, matrix, force, dt)
        compact_shell_matrix(matrix, _DOFS)
        for i in range(len(self.rayleigh_trial_tangent)):
            self.rayleigh_trial_tangent[i] = matrix[unsafe_offset=i]

    def update_damage(mut self, d: _Tangent):
        var de = _Section(fill=0.0)
        var norm_sq = 0.0
        for i in range(8):
            de[i] = self.strain[i] - self.strain_c[i]
            norm_sq += de[i] * de[i]
        if norm_sq <= 1.0e-20:
            return
        var damage = self.damage_c
        for i in range(8):
            if de[i] > 0.0:
                var ds = 0.0
                for j in range(8):
                    ds += d[8 * i + j] * de[j]
                damage = max(damage, 1.0 - (self.stress[i] - self.stress_c[i]) / ds)
        self.damage = max(0.0, min(0.999, damage))

    def add_drilling_curvature[
        tangent: Bool
    ](
        self,
        u: _Displacement,
        mut force: _Displacement,
        mut matrix: Array[Float64, SHELL4_MATRIX_SIZE],
    ):
        ref b = self.points[0]
        var factor = self.volume * self.drill * (1.0 - self.damage_c) * self.curvature_scale
        for axis in range(2):
            var row = SHELL4_DOFS * (0 if axis == 0 else 1)
            var curvature = 0.0
            for node in range(3):
                curvature += b[row + 6 * node + axis] * u[6 * node + 5]
            for i in range(3):
                var k_i = b[row + 6 * i + axis] * factor
                force[6 * i + 5] += k_i * curvature
                comptime if tangent:
                    for j in range(3):
                        matrix[(6 * i + 5) * SHELL4_DOFS + 6 * j + 5] += k_i * b[row + 6 * j + axis]


def asd_t3_initial_tangent(
    section: LayeredShellSectionDef, definitions: List[UniMaterialDef]
) -> _Tangent:
    var states: List[UniMaterialState] = []
    for layer in section.rebars:
        states.append(UniMaterialState(definitions[layer.definition]))
    var rebars = generic_rebar_points(len(states))
    var concretes: List[ConcreteSState] = []
    concretes.resize(len(section.concretes), ConcreteSState())
    var j2_states: List[ShellNDLayerState] = []
    for layer in section.j2_layers:
        j2_states.append(ShellNDLayerState(layer, 0.0))
    var strain = _Section(fill=0.0)
    var stress = _Section(fill=0.0)
    var tangent = _Tangent(fill=0.0)
    layered_shell_set_trial_from_offset[True](
        section,
        definitions.unsafe_ptr(),
        shell_rebar_states(rebars, states),
        concretes.unsafe_ptr(),
        j2_states.unsafe_ptr(),
        Pointer(to=strain[0]),
        Pointer(to=stress[0]),
        Pointer(to=tangent[0]),
    )
    return tangent^
