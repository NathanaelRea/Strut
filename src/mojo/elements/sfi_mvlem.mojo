# Shear–flexure interaction wall from OpenSees 3.7.1 SFI_MVLEM.cpp.
from elements.mvlem import MVLEMGeometry
from materials.fsam import FSAMState, PanelVector
from std.os import abort
from std.math import pow
from materials.uniaxial.core import UniMaterialState
from materials.uniaxial.ops import fsam_set_trial_strain


struct SFIMVLEMResponse(Movable):
    var force: List[Float64]
    var tangent: List[List[Float64]]

    def __init__(out self, size: Int):
        self.force = List[Float64]()
        self.force.resize(size, 0.0)
        self.tangent = List[List[Float64]](capacity=size)
        for _ in range(size):
            var row: List[Float64] = []
            row.resize(size, 0.0)
            self.tangent.append(row^)


def sfi_mvlem_shear_deformation(wall: MVLEMGeometry, u: List[Float64]) -> Float64:
    return u[3] - u[0] + wall.c * wall.height * u[2] + (1.0 - wall.c) * wall.height * u[5]


def sfi_mvlem_response(
    wall: MVLEMGeometry,
    u: List[Float64],
    offset: Int,
    state_ids: List[Int],
    mut states: List[UniMaterialState],
    initial_tangent: Bool = False,
    update_materials: Bool = True,
    converged_tangent: Bool = False,
    closed_form: Bool = False,
    use_horizontal_ratio: Bool = True,
) -> SFIMVLEMResponse:
    var result = SFIMVLEMResponse(6 if closed_form else 6 + len(wall.fibers))
    var h = wall.height
    var shear_row: List[_] = [1.0, 0.0, -wall.c * h, -1.0, 0.0, -(1.0 - wall.c) * h]
    var gamma = sfi_mvlem_shear_deformation(wall, u) / h
    var shear_force = 0.0
    var shear_stiffness = 0.0
    for i in range(len(wall.fibers)):
        ref fiber = wall.fibers[i]
        var x = fiber.center
        var area = fiber.concrete_area
        var horizontal_area = h * area / fiber.width
        var axial_row: List[_] = [0.0, -1.0, -x, 0.0, 1.0, x]
        var eps_y = (-u[1] - x * u[2] + u[4] + x * u[5]) / h
        ref state = states[state_ids[offset + i]]
        if update_materials:
            var eps_x: Float64
            if closed_form:
                var ratio = state.fsam[0].params.steel_x_ratio if use_horizontal_ratio else 0.0
                var shear = abs(gamma)
                eps_x = 0.55 * pow(1.0 + ratio, -60.0) * (1.0 - pow(3.0, -800.0 * shear)) * shear
            else:
                eps_x = u[6 + i] / fiber.width
            fsam_set_trial_strain(state, PanelVector(eps_x, eps_y, gamma, 0.0))
        ref panel = state.fsam[0]
        var stress = panel.trial.stress
        var tangent = (
            panel.params.initial_tangent() if initial_tangent else panel.trial.tangent.copy()
        )

        var moduli = panel.converged_tangent
        if not converged_tangent or initial_tangent:
            for j in range(3):
                moduli[j] = tangent[j][j]

        # OpenSees uses the three diagonal material moduli for the element
        # tangent. The force still depends on the coupled panel stresses.
        if not closed_form:
            result.force[6 + i] = stress[0] * horizontal_area
            result.tangent[6 + i][6 + i] = moduli[0] * horizontal_area / fiber.width
        shear_force -= stress[2] * area
        shear_stiffness += moduli[2] * area / h
        var axial_force = stress[1] * area
        var axial_stiffness = moduli[1] * area / h
        for j in range(6):
            result.force[j] += axial_row[j] * axial_force
            for k in range(6):
                result.tangent[j][k] += axial_row[j] * axial_stiffness * axial_row[k]

    for j in range(6):
        result.force[j] += shear_row[j] * shear_force
        for k in range(6):
            result.tangent[j][k] += shear_row[j] * shear_stiffness * shear_row[k]
    return result^


def sfi_mvlem_2d_force(
    wall: MVLEMGeometry,
    u: List[Float64],
    offset: Int,
    state_ids: List[Int],
    mut states: List[UniMaterialState],
    update_materials: Bool,
) -> List[Float64]:
    var h = wall.height
    var gamma = sfi_mvlem_shear_deformation(wall, u) / h
    var force = List[Float64](length=6 + len(wall.fibers), fill=0.0)
    var horizontal = 0.0
    var vertical = 0.0
    var axial = List[Float64](length=len(wall.fibers), fill=0.0)
    for i in range(len(wall.fibers)):
        ref fiber = wall.fibers[i]
        ref state = states[state_ids[offset + i]]
        if update_materials:
            var x = fiber.center
            var eps_y = (-u[1] - x * u[2] + u[4] + x * u[5]) / h
            fsam_set_trial_strain(state, PanelVector(u[6 + i] / fiber.width, eps_y, gamma, 0.0))
        var stress = state.fsam[0].trial.stress
        force[6 + i] = stress[0] * (h * (fiber.concrete_area / fiber.width))
        horizontal -= stress[2] * fiber.concrete_area
        axial[i] = stress[1] * fiber.concrete_area
        vertical += axial[i]
    force[0] = horizontal
    force[1] = -vertical
    force[2] = -horizontal * wall.c * h
    force[3] = -horizontal
    force[4] = vertical
    force[5] = -horizontal * (1.0 - wall.c) * h
    for i in range(len(wall.fibers)):
        var moment = axial[i] * wall.fibers[i].center
        force[2] -= moment
        force[5] += moment
    return force^


def sfi_mvlem_2d_form_tangent(
    wall: MVLEMGeometry,
    offset: Int,
    state_ids: List[Int],
    mut states: List[UniMaterialState],
    initial: Bool,
    mut matrix: List[List[Float64]],
    update_trial_tangent: Bool = True,
):
    if initial or len(matrix) == 0:
        matrix.clear()
        var size = 6 + len(wall.fibers)
        for _ in range(size):
            matrix.append(List[Float64](length=size, fill=0.0))
    var h = wall.height
    var c = wall.c
    var shear = 0.0
    var vertical = 0.0
    var moment = 0.0
    var eccentricity = 0.0
    for i in range(len(wall.fibers)):
        ref fiber = wall.fibers[i]
        ref panel = states[state_ids[offset + i]].fsam[0]
        var tangent = panel.params.initial_tangent() if initial else panel.trial.tangent.copy()
        if initial and update_trial_tangent:
            panel.trial.tangent = tangent.copy()
        var thickness = fiber.concrete_area / fiber.width
        var axial = tangent[1][1] * fiber.width * thickness / h
        matrix[6 + i][6 + i] += tangent[0][0] * h * thickness / fiber.width
        shear += tangent[2][2] * fiber.width * thickness / h
        vertical += axial
        moment += axial * fiber.center * fiber.center
        eccentricity += axial * fiber.center
    matrix[0][0] += shear
    matrix[0][2] += -shear * c * h
    matrix[0][3] -= shear
    matrix[0][5] += -shear * (1.0 - c) * h
    matrix[1][1] += vertical
    matrix[1][2] += eccentricity
    matrix[1][4] -= vertical
    matrix[1][5] -= eccentricity
    matrix[2][2] += h * h * c * c * shear + moment
    matrix[2][3] += h * c * shear
    matrix[2][4] -= eccentricity
    matrix[2][5] += (1.0 - c) * c * h * h * shear - moment
    matrix[3][3] += shear
    matrix[3][5] += shear * (1.0 - c) * h
    matrix[4][4] += vertical
    matrix[4][5] += eccentricity
    matrix[5][5] += (1.0 - c) * (1.0 - c) * h * h * shear + moment
    for row in range(1, 6):
        for col in range(row):
            matrix[row][col] = matrix[col][row]


def sfi_mvlem_recorded_force(
    wall: MVLEMGeometry,
    offset: Int,
    state_ids: List[Int],
    mut states: List[UniMaterialState],
    refresh_for_reaction: Bool = False,
    assembled_after_commit: Bool = False,
    include_panel_force: Bool = True,
) -> List[Float64]:
    # A reaction read refreshes the element's cached resisting force. Return
    # the change from the converged assembly for adding to the reaction vector.
    var force: List[Float64] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    var axial_moments = List[Float64](capacity=len(wall.fibers))
    for i in range(len(wall.fibers)):
        ref fiber = wall.fibers[i]
        ref panel = states[state_ids[offset + i]].fsam[0]
        var stress = panel.converged_stress
        if refresh_for_reaction:
            if assembled_after_commit:
                stress = panel.trial.stress
            stress = panel.committed.stress - stress
            panel.converged_stress = panel.committed.stress
            if include_panel_force:
                force.append(stress[0] * (wall.height * fiber.concrete_area / fiber.width))
        var axial = stress[1] * fiber.concrete_area
        force[0] -= stress[2] * fiber.concrete_area
        force[4] += axial
        axial_moments.append(axial * fiber.center)
    force[1] = -force[4]
    force[2] = -force[0] * wall.c * wall.height
    force[3] = -force[0]
    force[5] = -force[0] * (1.0 - wall.c) * wall.height
    for moment in axial_moments:
        force[2] -= moment
        force[5] += moment
    return force^


def sfi_mvlem_panel_response(panel: FSAMState, response: String) -> List[Float64]:
    ref result = panel.committed
    if response == "cracking_angles":
        return [panel.cracks[1].angle, panel.cracks[2].angle]
    if response == "strain_stress_steelx" or response == "strain_stress_steely":
        var i = 0 if response == "strain_stress_steelx" else 1
        return [result.material_strain[i], result.material_stress[i]]
    if response == "strain_stress_concrete1" or response == "strain_stress_concrete2":
        var i = 2 if panel.crack_count == 0 else 4
        if response == "strain_stress_concrete2":
            i += 1
        return [result.material_strain[i], result.material_stress[i]]
    if response == "strain_stress_interlock1" or response == "strain_stress_interlock2":
        var i = 1 if response == "strain_stress_interlock1" else 2
        if i > panel.crack_count:
            return [0.0, 0.0]
        return [panel.cracks[i].slip, panel.cracks[i].interlock]
    var vector: PanelVector
    if response == "panel_strain":
        vector = result.strain
    elif response == "panel_stress":
        vector = result.stress
    elif response == "panel_stress_concrete":
        vector = result.concrete_stress
    elif response == "panel_stress_steel":
        vector = result.steel_stress
    else:
        abort("unsupported SFI_MVLEM panel response: " + response)
    return [vector[0], vector[1], vector[2]]
