from dense_linalg import lu_factorize_into, lu_solve_into
from elements.utils import _zero_matrix


def _zeros(count: Int) -> List[Float64]:
    var result: List[Float64] = []
    result.resize(count, 0.0)
    return result^


def _inverse(var matrix: List[List[Float64]]) -> List[List[Float64]]:
    var count = len(matrix)
    var inverse = _zero_matrix(count, count)
    var pivots: List[Int] = []
    var rhs = _zeros(count)
    var work: List[Float64] = []
    var column: List[Float64] = []
    lu_factorize_into(matrix, pivots)
    for j in range(count):
        rhs[j] = 1.0
        lu_solve_into(matrix, pivots, rhs, work, column)
        rhs[j] = 0.0
        for i in range(count):
            inverse[i][j] = column[i]
    return inverse^


@fieldwise_init
struct MixedSectionShape(Movable):
    var equilibrium: List[List[Float64]]
    var equilibrium_derivative: List[List[Float64]]
    var kinematic_derivative: List[List[Float64]]
    var strain: List[Float64]
    var lever_i: Float64
    var lever_j: Float64
    var slope_i: Float64
    var slope_j: Float64


def mixed_section_shape(
    xi: Float64,
    length: Float64,
    basic: List[Float64],
    axial_force: Float64,
    nonlinear_geometry: Bool,
) -> MixedSectionShape:
    var count = len(basic)
    var order = (count + 1) // 2
    var equilibrium = _zero_matrix(order, count)
    var equilibrium_derivative = _zero_matrix(order, count)
    var kinematic_derivative = _zero_matrix(order, count)
    var strain = _zeros(order)
    var inv_length = 1.0 / length
    var xi2 = xi * xi
    var slope_i = 1.0 - 4.0 * xi + 3.0 * xi2
    var slope_j = -2.0 * xi + 3.0 * xi2
    var lever_i = length * (xi - 2.0 * xi2 + xi2 * xi)
    var lever_j = length * (-xi2 + xi2 * xi)
    equilibrium[0][0] = 1.0
    kinematic_derivative[0][0] = inv_length
    strain[0] = inv_length * basic[0]
    if nonlinear_geometry:
        kinematic_derivative[0][0] += inv_length * inv_length * basic[0]
        # The two-dimensional OpenSees strain omits this term, while
        # its derivative and geometric tangent still include it.
        if order == 3:
            strain[0] += 0.5 * inv_length * inv_length * basic[0] * basic[0]
    for component in range(1, order):
        var i = 2 * component - 1
        var j = i + 1
        equilibrium[component][i] = 1.0 - xi
        equilibrium[component][j] = xi
        kinematic_derivative[component][i] = (-4.0 + 6.0 * xi) * inv_length
        kinematic_derivative[component][j] = (-2.0 + 6.0 * xi) * inv_length
        strain[component] = (
            kinematic_derivative[component][i] * basic[i]
            + kinematic_derivative[component][j] * basic[j]
        )
        if nonlinear_geometry:
            equilibrium[component][0] = lever_i * basic[i] + lever_j * basic[j]
            equilibrium_derivative[component][i] = axial_force * lever_i
            equilibrium_derivative[component][j] = axial_force * lever_j
            var slope = slope_i * basic[i] + slope_j * basic[j]
            kinematic_derivative[0][i] = slope_i * slope
            kinematic_derivative[0][j] = slope_j * slope
            strain[0] += 0.5 * slope * slope
    return MixedSectionShape(
        equilibrium^,
        equilibrium_derivative^,
        kinematic_derivative^,
        strain^,
        lever_i,
        lever_j,
        slope_i,
        slope_j,
    )


struct MixedSectionState(ImplicitlyCopyable, Movable):
    var deformation: List[Float64]
    var stress: List[Float64]
    var flexibility: List[List[Float64]]
    var equilibrium_stress: List[Float64]

    def __init__(out self, order: Int, var flexibility: List[List[Float64]]):
        self.deformation = _zeros(order)
        self.stress = _zeros(order)
        self.flexibility = flexibility^
        self.equilibrium_stress = _zeros(order)

    def __init__(out self, *, copy: Self):
        self.deformation = copy.deformation.copy()
        self.stress = copy.stress.copy()
        self.flexibility = copy.flexibility.copy()
        self.equilibrium_stress = copy.equilibrium_stress.copy()

    def predict(mut self, shape: MixedSectionShape, natural: List[Float64], load: List[Float64]):
        for a in range(len(self.stress)):
            self.equilibrium_stress[a] = load[a]
            for i in range(len(natural)):
                self.equilibrium_stress[a] += shape.equilibrium[a][i] * natural[i]
        for a in range(len(self.stress)):
            for b in range(len(self.stress)):
                self.deformation[a] += self.flexibility[a][b] * (
                    self.equilibrium_stress[b] - self.stress[b]
                )

    def set_response(mut self, var stress: List[Float64], var tangent: List[List[Float64]]):
        self.stress = stress^
        self.flexibility = _inverse(tangent^)


struct MixedBeamState(ImplicitlyCopyable, Movable):
    var natural: List[Float64]
    var basic: List[Float64]
    var residual: List[Float64]
    var inverse: List[List[Float64]]
    var coupling: List[List[Float64]]
    var force: List[Float64]
    var tangent: List[List[Float64]]
    var sections: List[MixedSectionState]

    def __init__(out self, count: Int, basic_count: Int = -1):
        var dofs = count if basic_count < 0 else basic_count
        self.natural = _zeros(count)
        self.basic = _zeros(dofs)
        self.residual = _zeros(count)
        self.inverse = _zero_matrix(count, count)
        self.coupling = _zero_matrix(count, dofs)
        self.force = _zeros(dofs)
        self.tangent = _zero_matrix(dofs, dofs)
        self.sections = []

    def __init__(out self, *, copy: Self):
        self.natural = copy.natural.copy()
        self.basic = copy.basic.copy()
        self.residual = copy.residual.copy()
        self.inverse = copy.inverse.copy()
        self.coupling = copy.coupling.copy()
        self.force = copy.force.copy()
        self.tangent = copy.tangent.copy()
        self.sections = copy.sections.copy()

    def predict(mut self, basic: List[Float64]):
        var rhs = self.residual.copy()
        for i in range(len(self.natural)):
            for j in range(len(basic)):
                rhs[i] += self.coupling[i][j] * (basic[j] - self.basic[j])
        for i in range(len(self.natural)):
            for j in range(len(self.natural)):
                self.natural[i] += self.inverse[i][j] * rhs[j]
        self.basic = basic.copy()


struct MixedBeamLinearization(Movable):
    var flexibility: List[List[Float64]]
    var coupling: List[List[Float64]]
    var projection: List[List[Float64]]
    var geometric: List[List[Float64]]
    var residual: List[Float64]
    var force_residual: List[Float64]

    def __init__(out self, count: Int, basic_count: Int = -1):
        var dofs = count if basic_count < 0 else basic_count
        self.flexibility = _zero_matrix(count, count)
        self.coupling = _zero_matrix(count, dofs)
        self.projection = _zero_matrix(count, dofs)
        self.geometric = _zero_matrix(dofs, dofs)
        self.residual = _zeros(count)
        self.force_residual = _zeros(dofs)

    def add_section(
        mut self,
        shape: MixedSectionShape,
        section: MixedSectionState,
        weight: Float64,
        length: Float64,
        nonlinear_geometry: Bool,
    ):
        var order = len(section.stress)
        var count = len(self.residual)
        var dofs = len(self.force_residual)
        for a in range(order):
            var mismatch = shape.strain[a] - section.deformation[a]
            var corrected_mismatch = mismatch
            for b in range(order):
                corrected_mismatch -= section.flexibility[a][b] * (
                    section.equilibrium_stress[b] - section.stress[b]
                )

            for j in range(count):
                var direction = 0.0
                for b in range(order):
                    direction += section.flexibility[a][b] * shape.equilibrium[b][j]
                for i in range(count):
                    self.flexibility[i][j] += weight * shape.equilibrium[a][i] * direction
            for i in range(count):
                self.residual[i] += weight * shape.equilibrium[a][i] * corrected_mismatch
            for i in range(dofs):
                self.force_residual[i] += weight * shape.equilibrium_derivative[a][i] * mismatch
            for j in range(dofs):
                var direction = 0.0
                for b in range(order):
                    direction += section.flexibility[a][b] * shape.equilibrium_derivative[b][j]
                var kinematic = shape.kinematic_derivative[a][j]
                for i in range(count):
                    var equilibrium = shape.equilibrium[a][i]
                    self.projection[i][j] += weight * equilibrium * kinematic
                    self.coupling[i][j] += weight * equilibrium * (kinematic - direction)
                for i in range(dofs):
                    var derivative = shape.equilibrium_derivative[a][i]
                    self.geometric[i][j] += weight * (
                        derivative * (kinematic - direction)
                        + shape.kinematic_derivative[a][i] * shape.equilibrium_derivative[a][j]
                    )

            if nonlinear_geometry and a > 0:
                var i = 2 * a - 1
                var j = i + 1
                self.coupling[0][i] += weight * shape.lever_i * mismatch
                self.coupling[0][j] += weight * shape.lever_j * mismatch
                var axial = weight * section.stress[0]
                self.geometric[i][i] += axial * shape.slope_i * shape.slope_i
                self.geometric[i][j] += axial * shape.slope_i * shape.slope_j
                self.geometric[j][i] += axial * shape.slope_j * shape.slope_i
                self.geometric[j][j] += axial * shape.slope_j * shape.slope_j
        if nonlinear_geometry:
            self.geometric[0][0] += weight * section.stress[0] / (length * length)

    def finish(mut self, mut state: MixedBeamState):
        var count = len(self.residual)
        var dofs = len(self.force_residual)
        state.inverse = _inverse(self.flexibility.copy())
        var corrected_residual = _zeros(count)
        var flexibility_coupling = _zero_matrix(count, dofs)
        for i in range(count):
            for k in range(count):
                corrected_residual[i] += state.inverse[i][k] * self.residual[k]
                for j in range(dofs):
                    flexibility_coupling[i][j] += state.inverse[i][k] * self.coupling[k][j]
        swap(state.force, self.force_residual)
        swap(state.tangent, self.geometric)
        for i in range(dofs):
            for k in range(count):
                state.force[i] += (
                    self.projection[k][i] * state.natural[k]
                    + self.coupling[k][i] * corrected_residual[k]
                )
                for j in range(dofs):
                    state.tangent[i][j] += self.coupling[k][i] * flexibility_coupling[k][j]
        swap(state.residual, self.residual)
        swap(state.coupling, self.coupling)


def mixed_beam_history_size(count: Int, points: Int) -> Int:
    var order = (count + 1) // 2
    return 1 + 4 * count + 3 * count * count + points * (2 * order + order * order)


def _read_vector(source: List[Float64], mut offset: Int, mut value: List[Float64]):
    for i in range(len(value)):
        value[i] = source[offset]
        offset += 1


def _write_vector(mut target: List[Float64], mut offset: Int, value: List[Float64]):
    for x in value:
        target[offset] = x
        offset += 1


def read_mixed_beam_history(
    source: List[Float64], offset: Int, count: Int, points: Int
) -> MixedBeamState:
    var state = MixedBeamState(count)
    var order = (count + 1) // 2
    for _ in range(points):
        state.sections.append(MixedSectionState(order, _zero_matrix(order, order)))
    if source[offset] == 0.0:
        return state^
    var cursor = offset + 1
    _read_vector(source, cursor, state.natural)
    _read_vector(source, cursor, state.basic)
    _read_vector(source, cursor, state.residual)
    _read_vector(source, cursor, state.force)
    for row in range(count):
        _read_vector(source, cursor, state.inverse[row])
        _read_vector(source, cursor, state.coupling[row])
        _read_vector(source, cursor, state.tangent[row])
    for point in range(points):
        ref section = state.sections[point]
        _read_vector(source, cursor, section.deformation)
        _read_vector(source, cursor, section.stress)
        for row in range(order):
            _read_vector(source, cursor, section.flexibility[row])
    return state^


def write_mixed_beam_history(mut target: List[Float64], offset: Int, state: MixedBeamState):
    target[offset] = 1.0
    var cursor = offset + 1
    _write_vector(target, cursor, state.natural)
    _write_vector(target, cursor, state.basic)
    _write_vector(target, cursor, state.residual)
    _write_vector(target, cursor, state.force)
    for row in range(len(state.natural)):
        _write_vector(target, cursor, state.inverse[row])
        _write_vector(target, cursor, state.coupling[row])
        _write_vector(target, cursor, state.tangent[row])
    for point in range(len(state.sections)):
        ref section = state.sections[point]
        _write_vector(target, cursor, section.deformation)
        _write_vector(target, cursor, section.stress)
        for row in range(len(section.stress)):
            _write_vector(target, cursor, section.flexibility[row])
