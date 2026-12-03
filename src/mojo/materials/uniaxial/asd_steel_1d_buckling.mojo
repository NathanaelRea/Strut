from std.collections import Array
from std.math import acos, asin, cos, sin, sqrt
from materials.uniaxial.asd_steel_1d import ASDSteel1DHistory, ASDSteel1DProperties
from materials.uniaxial.core import ParallelComponent, UniMaterialLeafState
from materials.uniaxial.ops import _asd_steel_slip_response, _revert_composite_children
from tag_types import UniMaterialTypeTag


comptime _Pair = SIMD[DType.float64, 2]
comptime _Vector6 = Array[Float64, 6]
comptime _Matrix6 = Array[Float64, 36]
comptime _VectorRVE = Array[Float64, 11]
comptime _MatrixRVE = Array[Float64, 121]
comptime _PI = 3.14159265358979323846


def _norm[N: Int](values: Array[Float64, N], count: Int) -> Float64:
    var square = 0.0
    for i in range(count):
        square += values[i] * values[i]
    return sqrt(square)


def _normalize(value: _Pair) -> _Pair:
    var length = sqrt(value[0] * value[0] + value[1] * value[1])
    return value / length if length > 0.0 else value


def _quaternion_product(a: _Pair, b: _Pair) -> _Pair:
    return _Pair(a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0])


def _quaternion_rotate(q: _Pair, vector: _Pair) -> _Pair:
    var z = q[1]
    var shift = _Pair(-2.0 * z * vector[1], 2.0 * z * vector[0])
    return vector + shift * q[0] + _Pair(-z * shift[1], z * shift[0])


def _quaternion_angle(q: _Pair) -> Float64:
    var w = q[0]
    var z = q[1]
    if w < 0.0:
        w = -w
        z = -z
    var norm = abs(z)
    if norm == 0.0:
        return 0.0
    var angle = asin(norm) if norm < w else acos(w)
    return z * (2.0 / norm * angle)


def _increment_rotation(old: _Pair, angle: Float64) -> _Pair:
    if angle == 0.0:
        return old
    var direction = 1.0 if angle > 0.0 else -1.0
    var half = 0.5 * abs(angle)
    var increment = _normalize(_Pair(cos(half), direction * sin(half)))
    return _quaternion_product(increment, old)


def _frame(first: _Pair, last: _Pair) -> Tuple[_Pair, _Pair, _Pair]:
    var direction = _normalize(last - first)
    var center = 0.5 * (first + last)
    var diagonal = direction[0]
    var trace = diagonal + diagonal + 1.0
    var q: _Pair
    if trace > diagonal and trace > 1.0:
        var scale = sqrt(trace + 1.0) * 2.0
        q = _Pair(0.25 * scale, -2.0 * direction[1] / scale)
    else:
        var scale = sqrt(2.0 - diagonal - diagonal) * 2.0
        q = _Pair(-2.0 * direction[1] / scale, 0.25 * scale)
    return (_normalize(q), center, direction)


def _transform(axis: _Pair, linear: Bool) -> _Matrix6:
    var m = _Matrix6(fill=0.0)
    var rows = Array[_Pair, 2](fill=axis)
    rows[1] = _Pair(-axis[1], axis[0])
    for i in range(2):
        for j in range(2):
            var value = rows[i][j] if linear else 0.5 * rows[i][j]
            m[i * 6 + j] = value
            m[(i + 3) * 6 + j + 3] = value
            if not linear:
                m[i * 6 + j + 3] = -value
                m[(i + 3) * 6 + j] = -value
    m[14] = 1.0
    m[35] = 1.0
    return m^


struct _RVEElement(ImplicitlyCopyable, Movable):
    var fibers: Array[ASDSteel1DHistory, 3]
    var rotations: _Pair
    var committed_rotations: _Pair
    var quaternions: Array[_Pair, 2]
    var committed_quaternions: Array[_Pair, 2]
    var committed_local: _Vector6

    def __init__(out self, *, copy: Self):
        self.fibers = copy.fibers.copy()
        self.rotations = copy.rotations
        self.committed_rotations = copy.committed_rotations
        self.quaternions = copy.quaternions.copy()
        self.committed_quaternions = copy.committed_quaternions.copy()
        self.committed_local = copy.committed_local.copy()

    def __init__(out self, modulus: Float64, values: List[Float64]):
        self.fibers = Array[ASDSteel1DHistory, 3](fill=ASDSteel1DHistory(modulus, values))
        self.rotations = _Pair(0.0, 0.0)
        self.committed_rotations = self.rotations
        self.quaternions = Array[_Pair, 2](fill=_Pair(1.0, 0.0))
        self.committed_quaternions = self.quaternions.copy()
        self.committed_local = _Vector6(fill=0.0)

    def commit(mut self):
        self.committed_rotations = self.rotations
        self.committed_quaternions = self.quaternions.copy()
        for i in range(3):
            self.fibers[i].commit_response()

    def revert(mut self):
        self.rotations = self.committed_rotations
        self.quaternions = self.committed_quaternions.copy()
        for i in range(3):
            self.fibers[i].revert()

    def evaluate(
        mut self,
        index: Int,
        first: _Pair,
        last: _Pair,
        u: _Vector6,
        previous: _Vector6,
        explicit: Bool,
        dt: Float64,
        p: ASDSteel1DProperties,
        definitions: List[ParallelComponent],
        mut children: List[UniMaterialLeafState],
        slip_start: Int,
        slip_scale: Float64,
    ) -> Optional[Tuple[_Vector6, _Matrix6]]:
        var linear = index == 0
        var reference = _frame(first, last)
        var chord = last - first
        var length = sqrt(chord[0] * chord[0] + chord[1] * chord[1])
        var local = _Vector6(fill=0.0)
        var transform: _Matrix6
        if linear:
            transform = _transform(reference[2], True)
            for i in range(6):
                for j in range(6):
                    local[i] += transform[i * 6 + j] * u[j]
        else:
            var configuration = previous.copy() if explicit else u.copy()
            var first_current = first + _Pair(configuration[0], configuration[1])
            var last_current = last + _Pair(configuration[3], configuration[4])
            var frame = _frame(first_current, last_current)
            transform = _transform(frame[2], False)
            if explicit:
                local = self.committed_local.copy()
                for i in range(6):
                    for j in range(6):
                        local[i] += transform[i * 6 + j] * (u[j] - previous[j])
            else:
                var rotation = _Pair(u[2], u[5])
                for i in range(2):
                    self.quaternions[i] = _increment_rotation(
                        self.quaternions[i], rotation[i] - self.rotations[i]
                    )
                self.rotations = rotation
                var first_deformation = _quaternion_rotate(frame[0], first_current - frame[1])
                first_deformation -= _quaternion_rotate(reference[0], first - reference[1])
                var last_deformation = _quaternion_rotate(frame[0], last_current - frame[1])
                last_deformation -= _quaternion_rotate(reference[0], last - reference[1])
                local[0] = first_deformation[0]
                local[1] = first_deformation[1]
                local[3] = last_deformation[0]
                local[4] = last_deformation[1]
                var conjugate = _Pair(reference[0][0], -reference[0][1])
                local[2] = _quaternion_angle(
                    _quaternion_product(
                        _quaternion_product(frame[0], self.quaternions[0]), conjugate
                    )
                )
                local[5] = _quaternion_angle(
                    _quaternion_product(
                        _quaternion_product(frame[0], self.quaternions[1]), conjugate
                    )
                )

        var B = Array[Float64, 18](fill=0.0)
        var reciprocal = 1.0 / length
        B[0] = -reciprocal
        B[3] = reciprocal
        B[8] = -reciprocal
        B[11] = reciprocal
        B[13] = -reciprocal
        B[14] = -0.5
        B[16] = reciprocal
        B[17] = -0.5
        var section_strain = Array[Float64, 3](fill=0.0)
        for i in range(3):
            for j in range(6):
                section_strain[i] += B[i * 6 + j] * local[j]

        var force = Array[Float64, 3](fill=0.0)
        var section_tangent = Array[Float64, 9](fill=0.0)
        var area = _PI * p.radius * p.radius
        var shear = p.modulus / 2.6 * area * 0.9
        force[2] = shear * section_strain[2]
        section_tangent[8] = shear
        if index == 0 or index == 2:
            var radius2 = p.radius * p.radius
            var bending = p.modulus * _PI * radius2 * radius2 / 4.0
            force[1] = bending * section_strain[1]
            section_tangent[4] = bending
            self.fibers[0].begin_trial(section_strain[0], dt)
            if index == 2 and slip_start >= 0:
                var answer = _asd_steel_slip_response(
                    self.fibers[0],
                    definitions,
                    children,
                    slip_start,
                    section_strain[0],
                    explicit,
                    slip_scale,
                )
                if not answer[2]:
                    return None
                force[0] = answer[0] * area
                section_tangent[0] = answer[1] * area
            else:
                var answer = self.fibers[0].steel(section_strain[0], explicit)
                if not self.fibers[0].steel_trial.converged:
                    return None
                force[0] = answer[0] * area
                section_tangent[0] = answer[1] * area
        else:
            for i in range(3):
                var position = Float64(i - 1) * 0.5 * p.radius
                var fiber_area = area * (0.5 if i == 1 else 0.25)
                var strain = section_strain[0] - section_strain[1] * position
                self.fibers[i].begin_trial(strain, dt)
                var answer = self.fibers[i].steel(strain, explicit)
                if not self.fibers[i].steel_trial.converged:
                    return None
                var axial = answer[0] * fiber_area
                var stiffness = answer[1] * fiber_area
                force[0] += axial
                force[1] -= axial * position
                section_tangent[0] += stiffness
                section_tangent[1] -= position * stiffness
                section_tangent[3] -= position * stiffness
                section_tangent[4] += position * position * stiffness

        var local_force = _Vector6(fill=0.0)
        var local_tangent = _Matrix6(fill=0.0)
        var force_global = _Vector6(fill=0.0)
        var left_product = _Matrix6(fill=0.0)
        var tangent_global = _Matrix6(fill=0.0)
        var b_transpose_c = Array[Float64, 18](fill=0.0)
        for i in range(6):
            for j in range(3):
                local_force[i] += B[j * 6 + i] * force[j]
                for k in range(3):
                    b_transpose_c[i * 3 + j] += B[k * 6 + i] * section_tangent[k * 3 + j]
            local_force[i] *= length
            for j in range(3):
                b_transpose_c[i * 3 + j] *= length
            for j in range(6):
                for k in range(3):
                    local_tangent[i * 6 + j] += b_transpose_c[i * 3 + k] * B[k * 6 + j]
        for i in range(6):
            for j in range(6):
                force_global[i] += transform[j * 6 + i] * local_force[j]
                for k in range(6):
                    left_product[i * 6 + j] += transform[k * 6 + i] * local_tangent[k * 6 + j]
        for i in range(6):
            for j in range(6):
                for k in range(6):
                    tangent_global[i * 6 + j] += left_product[i * 6 + k] * transform[k * 6 + j]
        if p.implex and not explicit:
            self.committed_local = local^
        return (force_global^, tangent_global^)


def _rve_solve(
    matrix: _MatrixRVE,
    rhs: _VectorRVE,
    count: Int,
) -> Optional[_VectorRVE]:
    var upper = matrix.copy()
    var result = rhs.copy()
    for i in range(count):
        var pivot = i
        var magnitude = abs(upper[i * 11 + i])
        for row in range(i + 1, count):
            var candidate = abs(upper[row * 11 + i])
            if candidate > magnitude:
                pivot = row
                magnitude = candidate
        if not (magnitude > 0.0):
            return None
        if pivot != i:
            for j in range(i, count):
                var saved = upper[i * 11 + j]
                upper[i * 11 + j] = upper[pivot * 11 + j]
                upper[pivot * 11 + j] = saved
            var saved = result[i]
            result[i] = result[pivot]
            result[pivot] = saved
        for j in range(i + 1, count):
            var multiplier = upper[j * 11 + i] / upper[i * 11 + i]
            for k in range(i + 1, count):
                upper[j * 11 + k] -= multiplier * upper[i * 11 + k]
            result[j] -= multiplier * result[i]
    for i in range(count - 1, -1, -1):
        for j in range(i + 1, count):
            result[i] -= upper[i * 11 + j] * result[j]
        result[i] /= upper[i * 11 + i]
    return result^


def _rve_dofs(element: Int) -> Array[Int, 6]:
    if element == 0:
        return [12, 13, 14, 8, 7, 9]
    if element == 1:
        return [8, 7, 9, 0, 1, 2]
    if element == 2:
        return [0, 1, 2, 3, 4, 5]
    return [3, 4, 5, 6, 10, 11]


struct ASDSteel1DBucklingHistory(ImplicitlyCopyable, Movable):
    var elements: Array[_RVEElement, 4]
    var displacement: _VectorRVE
    var committed_displacement: _VectorRVE
    var reference_length: Float64
    var max_iterations: Int
    var displacement_tolerance: Float64
    var residual_tolerance: Float64
    var stress: Float64
    var tangent: Float64

    def __init__(out self, *, copy: Self):
        self.elements = copy.elements.copy()
        self.displacement = copy.displacement.copy()
        self.committed_displacement = copy.committed_displacement.copy()
        self.reference_length = copy.reference_length
        self.max_iterations = copy.max_iterations
        self.displacement_tolerance = copy.displacement_tolerance
        self.residual_tolerance = copy.residual_tolerance
        self.stress = copy.stress
        self.tangent = copy.tangent

    def __init__(out self, modulus: Float64, values: List[Float64]):
        self.elements = Array[_RVEElement, 4](fill=_RVEElement(modulus, values))
        self.displacement = _VectorRVE(fill=0.0)
        self.committed_displacement = self.displacement.copy()
        self.reference_length = values[11] / 2.0
        self.max_iterations = Int(values[12])
        self.displacement_tolerance = values[13]
        self.residual_tolerance = values[14]
        self.stress = 0.0
        self.tangent = modulus

    def revert(mut self):
        self.displacement = self.committed_displacement.copy()
        for element in range(4):
            self.elements[element].revert()
        self.stress = 0.0

    def _revert_kinematics(mut self):
        self.displacement = self.committed_displacement.copy()
        for element in range(4):
            self.elements[element].revert()

    def _assemble(
        mut self,
        p: ASDSteel1DProperties,
        dt: Float64,
        half_length: Float64,
        explicit: Bool,
        correction: Bool,
        definitions: List[ParallelComponent],
        mut children: List[UniMaterialLeafState],
        slip_start: Int,
    ) -> Optional[Tuple[_VectorRVE, _MatrixRVE]]:
        var retained = 10 if correction else 7
        var elements = 4 if correction else 3
        var origin = half_length - self.reference_length if correction else 0.0
        var segment_length = self.reference_length / 3.0
        var slip_scale = segment_length / max(self.reference_length, half_length)
        var residual = _VectorRVE(fill=0.0)
        var stiffness = _MatrixRVE(fill=0.0)
        for step in range(elements):
            var index = 3 - step
            var dofs = _rve_dofs(index)
            var trial = _Vector6(fill=0.0)
            var committed = _Vector6(fill=0.0)
            for i in range(6):
                if correction:
                    if dofs[i] >= 10:
                        dofs[i] = 10 if dofs[i] == 13 else 15
                if dofs[i] <= retained:
                    trial[i] = self.displacement[dofs[i]]
                    committed[i] = self.committed_displacement[dofs[i]]
            var y_i = origin + segment_length * Float64(index - 1) if index != 0 else 0.0
            var y_j = origin + segment_length * Float64(index)
            var result = self.elements[index].evaluate(
                index,
                _Pair(0.001 * y_i, y_i),
                _Pair(0.001 * y_j, y_j),
                trial,
                committed,
                explicit,
                dt,
                p,
                definitions,
                children,
                slip_start,
                slip_scale,
            )
            if not result:
                return None
            ref local = result.value()
            for i in range(6):
                var row = dofs[i]
                if row > retained:
                    continue
                residual[row] += local[0][i]
                for j in range(6):
                    var col = dofs[j]
                    if col <= retained:
                        stiffness[row * 11 + col] += local[1][i * 6 + j]
        if p.regularize and not correction:
            var radius2 = p.radius * p.radius
            var bending = p.modulus * _PI * radius2 * radius2 / 4.0
            var factor = 0.04 * self.reference_length / (p.radius * 5.0)
            var length = 2.0 * self.reference_length
            var penalty = 12.0 * bending * factor / (length * length * length)
            var regularization = max(0.0, self.reference_length / half_length - 1.0) * penalty
            stiffness[72] += regularization
            residual[6] += regularization * self.displacement[6]
        return (residual^, stiffness^)

    def compute(
        mut self,
        macro: ASDSteel1DHistory,
        explicit: Bool,
        definitions: List[ParallelComponent],
        mut children: List[UniMaterialLeafState],
        slip_start: Int,
    ) -> Bool:
        var p = macro.properties
        if not (p.implex and not explicit):
            self._revert_kinematics()
            if slip_start >= 0:
                _revert_composite_children(
                    children,
                    slip_start,
                    slip_start + 1 + definitions[slip_start].descendants,
                    UniMaterialTypeTag.ASDSteel1D,
                )
        var half_length = macro.element_length / 2.0
        var correction = p.regularize and half_length > self.reference_length
        var length = half_length if correction else self.reference_length
        var retained = 10 if correction else 7
        var implicit_corrector = p.implex and not explicit
        self.displacement[retained] = -macro.strain * length
        var response = self._assemble(
            p, macro.dt, half_length, explicit, correction, definitions, children, slip_start
        )
        if not response:
            return False
        var converged = False
        var best_residual = Float64(1.0e300)
        var best = self.displacement.copy()
        for iteration in range(self.max_iterations):
            var increment = _rve_solve(response.value()[1], response.value()[0], retained)
            if not increment:
                break
            ref delta = increment.value()
            for i in range(retained):
                self.displacement[i] -= delta[i]
            response = self._assemble(
                p, macro.dt, half_length, explicit, correction, definitions, children, slip_start
            )
            if not response:
                return False
            var norm_r = _norm(response.value()[0], retained)
            var norm_u = _norm(delta, retained)
            if implicit_corrector:
                if norm_r < best_residual:
                    best_residual = norm_r
                    best = self.displacement.copy()
                if iteration == 9:
                    self.displacement = best^
                    response = self._assemble(
                        p,
                        macro.dt,
                        half_length,
                        explicit,
                        correction,
                        definitions,
                        children,
                        slip_start,
                    )
                    converged = Bool(response)
                    break
            if norm_r < self.residual_tolerance * p.yield_stress or (
                norm_u < self.displacement_tolerance * self.reference_length
            ):
                converged = True
                break
        if not converged:
            return False
        ref stiffness = response.value()[1]
        var coupling = _VectorRVE(fill=0.0)
        for i in range(retained):
            coupling[i] = stiffness[retained * 11 + i]
        var displacement = _rve_solve(stiffness, coupling, retained)
        if not displacement:
            return False
        var condensed = 0.0
        for i in range(retained):
            condensed += coupling[i] * displacement.value()[i]
        var area = _PI * p.radius * p.radius
        self.stress = -response.value()[0][retained] / area
        self.tangent = (stiffness[retained * 11 + retained] - condensed) * length / area
        return True

    def _implex_error(
        self,
        previous: _VectorRVE,
        previous_stress: Float64,
        macro: ASDSteel1DHistory,
    ) -> Float64:
        var squared = 0.0
        for i in range(11):
            var difference = self.displacement[i] - previous[i]
            squared += difference * difference
        var displacement_error = sqrt(squared) / macro.properties.radius
        var area = _PI * macro.properties.radius * macro.properties.radius
        var stress_error = (
            -area * (previous_stress - self.stress) / macro.stress
        ) / macro.properties.yield_stress
        return stress_error if displacement_error < stress_error else displacement_error

    def evaluate(mut self, mut macro: ASDSteel1DHistory, strain: Float64, dt: Float64):
        var children: List[UniMaterialLeafState] = []
        self.evaluate_with_slip(macro, strain, dt, [], children, -1)

    def evaluate_with_slip(
        mut self,
        mut macro: ASDSteel1DHistory,
        strain: Float64,
        dt: Float64,
        definitions: List[ParallelComponent],
        mut children: List[UniMaterialLeafState],
        slip_start: Int,
    ):
        macro.begin_trial(strain, dt)
        var explicit = macro.properties.implex
        if explicit and macro.properties.control:
            if not self.compute(macro, False, definitions, children, slip_start):
                macro.failed = True
                return
            var implicit_state = self.displacement.copy()
            var implicit_stress = self.stress
            if not self.compute(macro, True, definitions, children, slip_start):
                macro.failed = True
                return
            # Trial control compares explicit minus implicit reactions.
            var squared = 0.0
            for i in range(11):
                var difference = self.displacement[i] - implicit_state[i]
                squared += difference * difference
            var radius = macro.properties.radius
            var displacement_error = sqrt(squared) / radius
            var area = _PI * radius * radius
            var stress_error = (
                -area * (self.stress - implicit_stress) / macro.stress
            ) / macro.properties.yield_stress
            macro.error = stress_error if displacement_error < stress_error else displacement_error
        else:
            macro.failed = not self.compute(macro, explicit, definitions, children, slip_start)
        macro.steel_trial = self.elements[2].fibers[0].steel_trial
        macro.finish_trial(self.stress, self.tangent)

    def commit(mut self, mut macro: ASDSteel1DHistory):
        var children: List[UniMaterialLeafState] = []
        self.commit_with_slip(macro, [], children, -1)

    def commit_with_slip(
        mut self,
        mut macro: ASDSteel1DHistory,
        definitions: List[ParallelComponent],
        mut children: List[UniMaterialLeafState],
        slip_start: Int,
    ):
        if macro.properties.implex:
            var explicit = self.displacement.copy()
            var explicit_stress = self.stress
            if not self.compute(macro, False, definitions, children, slip_start):
                return
            macro.error = self._implex_error(explicit, explicit_stress, macro)
        self.committed_displacement = self.displacement.copy()
        for element in range(4):
            self.elements[element].commit()
        macro.commit_response()
