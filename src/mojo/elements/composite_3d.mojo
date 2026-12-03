from std.math import sqrt
from std.os import abort
from dense_linalg import invert_section_matrix
from elements.continuum import ContinuumElement, ContinuumTangent
from materials.j2_plasticity import J2Vector
from materials.composite_3d_input import OrthotropicNDParameters


def _identity(weight: Float64 = 1.0) -> ContinuumTangent:
    var matrix = ContinuumTangent(fill=0.0)
    for i in range(6):
        matrix[7 * i] = weight
    return matrix^


def _multiply(left: ContinuumTangent, right: ContinuumTangent) -> ContinuumTangent:
    var result = ContinuumTangent(fill=0.0)
    for i in range(6):
        for j in range(6):
            for k in range(6):
                result[6 * i + j] += left[6 * i + k] * right[6 * k + j]
    return result^


def _multiply_add(
    matrix: ContinuumTangent, vector: J2Vector, weight: Float64, mut result: J2Vector
):
    for i in range(6):
        var value = 0.0
        for j in range(6):
            value += matrix[6 * i + j] * vector[j]
        result[i] += weight * value


def _list_vector(value: J2Vector) -> List[Float64]:
    var result: List[Float64] = []
    for i in range(6):
        result.append(value[i])
    return result^


@fieldwise_init
struct OrthotropicNDMap(Copyable, Movable):
    var strain: ContinuumTangent
    var inverse_stress: J2Vector

    def tangent(self, child: ContinuumTangent) -> ContinuumTangent:
        var mapped = _multiply(child, self.strain)
        for i in range(6):
            for j in range(6):
                mapped[6 * i + j] *= self.inverse_stress[i]
        return mapped^


def make_orthotropic_map(
    data: OrthotropicNDParameters,
    child_initial: ContinuumTangent,
) -> OrthotropicNDMap:
    var ex = data[0]
    var ey = data[1]
    var ez = data[2]
    var vxy = data[6]
    var vyz = data[7]
    var vzx = data[8]
    var vyx = vxy * ey / ex
    var vzy = vyz * ez / ey
    var vxz = vzx * ex / ez
    var d = (1.0 - vxy * vyx - vyz * vzy - vzx * vxz - 2.0 * vxy * vyz * vzx) / (ex * ey * ez)
    var orthotropic = ContinuumTangent(fill=0.0)
    orthotropic[0] = (1.0 - vyz * vzy) / (ey * ez * d)
    orthotropic[7] = (1.0 - vzx * vxz) / (ez * ex * d)
    orthotropic[14] = (1.0 - vxy * vyx) / (ex * ey * d)
    orthotropic[1] = (vxy + vxz * vzy) / (ez * ex * d)
    orthotropic[6] = orthotropic[1]
    orthotropic[2] = (vxz + vxy * vyz) / (ex * ey * d)
    orthotropic[12] = orthotropic[2]
    orthotropic[8] = (vyz + vxz * vyx) / (ex * ey * d)
    orthotropic[13] = orthotropic[8]
    for i in range(3):
        orthotropic[7 * (i + 3)] = data[i + 3]
    var inverse_stress = J2Vector(fill=0.0)
    for i in range(6):
        var factor = data[9 + i]
        if factor <= 0.0:
            abort("Orthotropic requires positive stress factors")
        inverse_stress[i] = 1.0 / factor
        for j in range(6):
            orthotropic[6 * i + j] *= factor
    var compliance = ContinuumTangent(fill=0.0)
    if not invert_section_matrix(child_initial, 6, compliance):
        abort("Orthotropic constituent initial tangent is singular")
    return OrthotropicNDMap(_multiply(compliance, orthotropic), inverse_stress^)


struct Composite3DNode(Copyable, Movable):
    var children: List[Int]
    var weights: List[Float64]
    var leaf: Int
    var series: Bool
    var max_iterations: Int
    var relative_tolerance: Float64
    var absolute_tolerance: Float64
    var verbose: Bool
    var strain_limits: Optional[Tuple[Float64, Float64]]
    var orthotropic: Optional[OrthotropicNDMap]
    var strain_offset: Optional[J2Vector]
    var failed: Bool
    var committed_failure: Bool
    var initial: ContinuumTangent
    var tangent: ContinuumTangent
    var strain: J2Vector
    var stress: J2Vector
    var committed_strain: J2Vector
    var committed_stress: J2Vector
    var multiplier: J2Vector
    var committed_multiplier: J2Vector
    var density: Float64

    def __init__(out self):
        self.children = []
        self.weights = []
        self.leaf = -1
        self.series = False
        self.max_iterations = 10
        self.relative_tolerance = 1.0e-4
        self.absolute_tolerance = 1.0e-8
        self.verbose = False
        self.strain_limits = None
        self.orthotropic = None
        self.strain_offset = None
        self.failed = False
        self.committed_failure = False
        self.initial = ContinuumTangent(fill=0.0)
        self.tangent = ContinuumTangent(fill=0.0)
        self.strain = J2Vector(fill=0.0)
        self.stress = J2Vector(fill=0.0)
        self.committed_strain = J2Vector(fill=0.0)
        self.committed_stress = J2Vector(fill=0.0)
        self.multiplier = J2Vector(fill=0.0)
        self.committed_multiplier = J2Vector(fill=0.0)
        self.density = 0.0


struct Composite3DPoint(Copyable, Movable):
    var leaves: List[ContinuumElement]
    var nodes: List[Composite3DNode]
    var strain_corrections: List[J2Vector]

    def __init__(out self):
        self.leaves = []
        self.nodes = []
        self.strain_corrections = []

    def record_index(self) -> Int:
        var index = len(self.nodes) - 1
        while self.nodes[index].strain_limits:
            index = self.nodes[index].children[0]
        return index

    def _weighted_response(mut self, index: Int, include_tangent: Bool):
        var stress = J2Vector(fill=0.0)
        var tangent = ContinuumTangent(fill=0.0)
        var weight_sum = 0.0
        for i in range(len(self.nodes[index].children)):
            ref child = self.nodes[self.nodes[index].children[i]]
            var weight = self.nodes[index].weights[i]
            weight_sum += weight
            for j in range(6):
                stress[j] += weight * child.stress[j]
            if include_tangent:
                for j in range(36):
                    tangent[j] += weight * child.tangent[j]
        if self.nodes[index].series and weight_sum > 0.0:
            for j in range(6):
                stress[j] /= weight_sum
        self.nodes[index].stress = stress^
        if include_tangent:
            self.nodes[index].tangent = tangent^

    def _tangent(self, index: Int, mode: Int) -> ContinuumTangent:
        ref node = self.nodes[index]
        if mode == 0:
            return node.tangent.copy()
        if mode == 2:
            return node.initial.copy()
        var mixed = ContinuumTangent(fill=0.0)
        for i in range(36):
            mixed[i] = 0.01 * node.initial[i] + 0.99 * node.tangent[i]
        return mixed^

    def _series_tangent(self, index: Int, mode: Int, mut tangent: ContinuumTangent) -> Bool:
        ref node = self.nodes[index]
        var compliance = ContinuumTangent(fill=0.0)
        var inverse = ContinuumTangent(fill=0.0)
        for i in range(len(node.children)):
            if not invert_section_matrix(self._tangent(node.children[i], mode), 6, inverse):
                return False
            for j in range(36):
                compliance[j] += node.weights[i] * inverse[j]
        return invert_section_matrix(compliance, 6, tangent)

    def initialize(mut self, index: Int):
        ref node = self.nodes[index]
        if node.leaf >= 0:
            return
        if node.orthotropic:
            var child = node.children[0]
            self.nodes[index].initial = node.orthotropic.value().tangent(self.nodes[child].initial)
        elif node.series:
            var tangent = ContinuumTangent(fill=0.0)
            if not self._series_tangent(index, 2, tangent):
                abort("Series3D material initial tangent is singular")
            self.nodes[index].initial = tangent^
        else:
            var tangent = ContinuumTangent(fill=0.0)
            for i in range(len(node.children)):
                ref child = self.nodes[node.children[i]]
                for j in range(36):
                    tangent[j] += node.weights[i] * child.initial[j]
            self.nodes[index].initial = tangent^
        var density = 0.0
        for i in range(len(self.nodes[index].children)):
            density += (
                self.nodes[index].weights[i] * self.nodes[self.nodes[index].children[i]].density
            )
        self.nodes[index].density = density
        self.nodes[index].tangent = self.nodes[index].initial.copy()

    def _strain_residual(self, index: Int) -> J2Vector:
        ref node = self.nodes[index]
        var residual = J2Vector(fill=0.0)
        for j in range(6):
            residual[j] = -node.strain[j]
        for i in range(len(node.children)):
            ref child = self.nodes[node.children[i]]
            for j in range(6):
                residual[j] += node.weights[i] * child.strain[j]
        return residual^

    def _residual_norm(self, index: Int) -> Float64:
        ref node = self.nodes[index]
        var strain_residual = self._strain_residual(index)
        var squared = 0.0
        for j in range(6):
            squared += strain_residual[j] * strain_residual[j]
        for i in range(len(node.children)):
            ref child = self.nodes[node.children[i]]
            for j in range(6):
                var residual = node.weights[i] * (node.multiplier[j] + child.stress[j])
                squared += residual * residual
        return sqrt(squared)

    def _tangent_product(
        self, index: Int, skip_first: Int, skip_second: Int, mode: Int
    ) -> ContinuumTangent:
        var result = _identity()
        ref node = self.nodes[index]
        for i in range(len(node.children)):
            if i != skip_first and i != skip_second:
                result = _multiply(result, self._tangent(node.children[i], mode))
        return result^

    def _series_step(mut self, index: Int, mode: Int, dt: Float64) -> Bool:
        var children = self.nodes[index].children.copy()
        var weights = self.nodes[index].weights.copy()
        var multiplier = self.nodes[index].multiplier.copy()
        var ewg = self._strain_residual(index)
        var denominator = ContinuumTangent(fill=0.0)
        var multiplier_rhs = J2Vector(fill=0.0)
        _multiply_add(self._tangent_product(index, -1, -1, mode), ewg, 1.0, multiplier_rhs)
        var products: List[ContinuumTangent] = []
        var residuals: List[J2Vector] = []
        for i in range(len(children)):
            var product = self._tangent_product(index, i, -1, mode)
            for j in range(36):
                denominator[j] += weights[i] * product[j]
            var residual = J2Vector(fill=0.0)
            for j in range(6):
                residual[j] = multiplier[j] + self.nodes[children[i]].stress[j]
            _multiply_add(product, residual, -weights[i], multiplier_rhs)
            products.append(product^)
            residuals.append(residual^)
        var inverse = ContinuumTangent(fill=0.0)
        if not invert_section_matrix(denominator, 6, inverse):
            return False
        # OpenSees reuses one correction buffer within nested Series3D updates.
        if len(self.strain_corrections) < len(children):
            self.strain_corrections.resize(len(children), J2Vector(fill=0.0))
        for i in range(len(children)):
            var rhs = J2Vector(fill=0.0)
            var correction = ContinuumTangent(fill=0.0)
            for j in range(len(children)):
                if j != i:
                    var product = self._tangent_product(index, i, j, mode)
                    _multiply_add(product, residuals[j], weights[j], rhs)
                    for a in range(36):
                        correction[a] += weights[j] * product[a]
            _multiply_add(products[i], ewg, -1.0, rhs)
            _multiply_add(correction, residuals[i], -1.0, rhs)
            var strain_correction = J2Vector(fill=0.0)
            _multiply_add(inverse, rhs, 1.0, strain_correction)
            self.strain_corrections[i] = strain_correction^
        _multiply_add(inverse, multiplier_rhs, 1.0, multiplier)
        self.nodes[index].multiplier = multiplier^
        for i in range(len(children)):
            var strain = self.nodes[children[i]].strain.copy()
            for a in range(6):
                strain[a] += self.strain_corrections[i][a]
            if not self.evaluate(children[i], strain, dt):
                return False
        return True

    def _iso_stress(mut self, index: Int, mode: Int, dt: Float64) -> Bool:
        self.nodes[index].multiplier = self.nodes[index].committed_multiplier.copy()
        var children = self.nodes[index].children.copy()
        for child in children:
            var strain = self.nodes[child].committed_strain.copy()
            _ = self.evaluate(child, strain, dt)
        var initial_norm = self._residual_norm(index)
        var max_iterations = self.nodes[index].max_iterations * (10 if mode == 2 else 1)
        if self.nodes[index].verbose:
            print("Series3D impose iso-stress condition")
        for _ in range(max_iterations):
            if not self._series_step(index, mode, dt):
                break
            var norm = self._residual_norm(index)
            var ratio = norm / initial_norm if initial_norm > 0.0 else 1.0
            if self.nodes[index].verbose:
                print("Series3D ratio", ratio, "norm", norm)
            if (
                ratio < self.nodes[index].relative_tolerance
                or norm < self.nodes[index].absolute_tolerance
            ):
                return True
        return False

    def evaluate(mut self, index: Int, value: J2Vector, dt: Float64) -> Bool:
        var strain = value.copy()
        if self.nodes[index].strain_offset:
            for i in range(6):
                strain[i] += self.nodes[index].strain_offset.value()[i]
        if self.nodes[index].strain_limits:
            return self._evaluate_strain_limits(index, strain, dt)
        self.nodes[index].strain = strain.copy()
        var leaf = self.nodes[index].leaf
        if leaf >= 0:
            ref probe = self.leaves[leaf]
            var count = probe.components
            var local = [strain[0], strain[1], strain[3]] if count == 3 else _list_vector(strain)
            var result = probe.evaluate(local, True, dt)
            var actual_strain = (
                probe.response(local, 0, False) if len(probe.initial_nd_offsets)
                > 0 else local.copy()
            )
            for i in range(count):
                var row = 3 if count == 3 and i == 2 else i
                self.nodes[index].strain[row] = actual_strain[i]
                self.nodes[index].stress[row] = result[i]
                for j in range(count):
                    var col = 3 if count == 3 and j == 2 else j
                    self.nodes[index].tangent[6 * row + col] = probe.stiffness[count * i + j]
            return not probe.asd_update_failed()
        if self.nodes[index].orthotropic:
            var child_strain = J2Vector(fill=0.0)
            _multiply_add(self.nodes[index].orthotropic.value().strain, strain, 1.0, child_strain)
            var converged = self.evaluate(self.nodes[index].children[0], child_strain, dt)
            self._orthotropic_response(index)
            return converged
        if self.nodes[index].series:
            var converged = self._iso_stress(index, 0, dt)
            if not converged:
                converged = self._iso_stress(index, 1, dt)
            if not converged:
                converged = self._iso_stress(index, 2, dt)
            self._weighted_response(index, False)
            var tangent = ContinuumTangent(fill=0.0)
            if not self._series_tangent(index, 0, tangent):
                if not self._series_tangent(index, 1, tangent):
                    tangent = self.nodes[index].initial.copy()
            self.nodes[index].tangent = tangent^
            return converged
        var converged = True
        var children = self.nodes[index].children.copy()
        for child in children:
            if not self.evaluate(child, strain, dt):
                converged = False
        self._weighted_response(index, True)
        return converged

    def _orthotropic_response(mut self, index: Int):
        var child = self.nodes[index].children[0]
        ref mapping = self.nodes[index].orthotropic.value()
        for i in range(6):
            self.nodes[index].stress[i] = mapping.inverse_stress[i] * self.nodes[child].stress[i]
        self.nodes[index].tangent = mapping.tangent(self.nodes[child].tangent)

    def _copy_limited_response(mut self, index: Int):
        var child = self.nodes[index].children[0]
        self.nodes[index].strain = self.nodes[child].strain.copy()
        if self.nodes[index].failed:
            self.nodes[index].stress = J2Vector(fill=0.0)
            for i in range(36):
                self.nodes[index].tangent[i] = 1.0e-8 * self.nodes[child].initial[i]
        else:
            self.nodes[index].stress = self.nodes[child].stress.copy()
            self.nodes[index].tangent = self.nodes[child].tangent.copy()

    def _evaluate_strain_limits(mut self, index: Int, strain: J2Vector, dt: Float64) -> Bool:
        if self.nodes[index].committed_failure:
            return True
        ref limits = self.nodes[index].strain_limits.value()
        var average = 0.5 * (strain[0] + strain[1])
        var difference = 0.5 * (strain[0] - strain[1])
        var shear = 0.5 * strain[3]
        var radius = sqrt(difference * difference + shear * shear)
        var failed = average + radius >= limits[1] or average - radius <= limits[0]
        self.nodes[index].failed = failed
        var converged = True
        if not failed:
            converged = self.evaluate(self.nodes[index].children[0], strain, dt)
        self._copy_limited_response(index)
        return converged

    def _commit_node(mut self, index: Int):
        var leaf = self.nodes[index].leaf
        if leaf >= 0:
            ref probe = self.leaves[leaf]
            probe.commit()
            var strain = self.nodes[index].strain.copy()
            var local = [
                strain[0],
                strain[1],
                strain[3],
            ] if probe.components == 3 else _list_vector(strain)
            if len(probe.initial_nd_offsets) > 0:
                for i in range(probe.components):
                    local[i] -= probe.initial_nd_offsets[0].strain[i]
            var stress = probe.response(local, 0, True, components=probe.components)
            for i in range(probe.components):
                var row = 3 if probe.components == 3 and i == 2 else i
                self.nodes[index].stress[row] = stress[i]
        elif self.nodes[index].orthotropic:
            self._commit_node(self.nodes[index].children[0])
            self._orthotropic_response(index)
        elif self.nodes[index].strain_limits:
            self.nodes[index].committed_failure = self.nodes[index].failed
            if not self.nodes[index].failed:
                self._commit_node(self.nodes[index].children[0])
                self._copy_limited_response(index)
        else:
            var children = self.nodes[index].children.copy()
            for child in children:
                self._commit_node(child)
            self._weighted_response(index, not self.nodes[index].series)
        self.nodes[index].committed_strain = self.nodes[index].strain.copy()
        self.nodes[index].committed_stress = self.nodes[index].stress.copy()
        self.nodes[index].committed_multiplier = self.nodes[index].multiplier.copy()

    def commit(mut self):
        self._commit_node(len(self.nodes) - 1)

    def _revert_node(mut self, index: Int):
        var leaf = self.nodes[index].leaf
        if leaf >= 0:
            self.leaves[leaf].revert_trial()
        else:
            self.nodes[index].failed = self.nodes[index].committed_failure
            if not self.nodes[index].failed:
                var children = self.nodes[index].children.copy()
                for child in children:
                    self._revert_node(child)
        self.nodes[index].strain = self.nodes[index].committed_strain.copy()
        self.nodes[index].stress = self.nodes[index].committed_stress.copy()
        self.nodes[index].multiplier = self.nodes[index].committed_multiplier.copy()

    def revert(mut self):
        self._revert_node(len(self.nodes) - 1)
