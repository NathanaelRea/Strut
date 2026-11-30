from elements.beam_integration import BeamIntegrationCache
from elements.mixed_beam_column import MixedBeamState, MixedSectionState
from elements.mixed_beam_section import MixedPointSection
from elements.utils import _zero_matrix
from dense_linalg import lu_factorize_into, lu_solve_into


def _force_interpolation(order: Int, count: Int, xi: Float64) -> List[List[Float64]]:
    var interpolation = _zero_matrix(order, count)
    interpolation[0][0] = 1.0
    for component in range(1, order):
        var i = 2 * component - 1
        interpolation[component][i] = xi - 1.0
        interpolation[component][i + 1] = xi
    return interpolation^


def elastic_force_section_flexibilities(
    points: List[MixedPointSection],
    quadrature: BeamIntegrationCache,
    length: Float64,
    mut state: MixedBeamState,
):
    var count = len(state.force)
    var order = (count + 1) // 2
    var flexibility = _zero_matrix(count, count)
    for point_index in range(len(points)):
        ref point = points[point_index]
        ref section = state.sections[point_index]
        section.set_response(section.stress.copy(), point.initial_tangent.copy())
        var weight = length * quadrature.weights[point_index]
        var interpolation = _force_interpolation(order, count, quadrature.xis[point_index])
        for i in range(count):
            for j in range(count):
                for a in range(order):
                    for b in range(order):
                        flexibility[i][j] += (
                            weight
                            * interpolation[a][i]
                            * section.flexibility[a][b]
                            * interpolation[b][j]
                        )
        if point.shear_y > 0.0:
            var shear = quadrature.weights[point_index] / (length * point.shear_y)
            for i in range(1, 3):
                for j in range(1, 3):
                    flexibility[i][j] += shear
        if order == 3 and point.shear_z > 0.0:
            var shear = quadrature.weights[point_index] / (length * point.shear_z)
            for i in range(3, 5):
                for j in range(3, 5):
                    flexibility[i][j] += shear

    var pivots: List[Int] = []
    lu_factorize_into(flexibility, pivots)
    var unit: List[Float64] = []
    unit.resize(count, 0.0)
    var work: List[Float64] = []
    var column: List[Float64] = []
    for j in range(count):
        unit[j] = 1.0
        lu_solve_into(flexibility, pivots, unit, work, column)
        unit[j] = 0.0
        for i in range(count):
            state.tangent[i][j] = column[i]


def elastic_force_update_basic(displacement: List[Float64], mut state: MixedBeamState):
    var count = len(displacement)
    state.basic = displacement.copy()
    for i in range(count):
        state.force[i] = 0.0
        for j in range(count):
            state.force[i] += state.tangent[i][j] * displacement[j]


def elastic_force_point_deformation(
    q: List[Float64], xi: Float64, load: List[Float64], mut section: MixedSectionState
):
    var order = len(section.deformation)
    var interpolation = _force_interpolation(order, len(q), xi)
    for i in range(order):
        section.equilibrium_stress[i] = load[i]
        for j in range(len(q)):
            section.equilibrium_stress[i] += interpolation[i][j] * q[j]
    for i in range(order):
        section.deformation[i] = 0.0
        for j in range(order):
            section.deformation[i] += section.flexibility[i][j] * section.equilibrium_stress[j]


def elastic_force_torsional_stiffness(
    points: List[MixedPointSection], quadrature: BeamIntegrationCache, length: Float64
) -> Float64:
    var flexibility = 0.0
    for i in range(len(points)):
        var rigidity = points[i].torsional_rigidity
        if rigidity > 0.0:
            flexibility += length * quadrature.weights[i] / rigidity
    if flexibility == 0.0:
        return 0.0
    return 1.0 / flexibility
