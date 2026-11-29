from std.collections import Array, List
from std.math import sqrt
from std.os import abort

from materials.j2_plasticity import J2Definition, J2History, J2Tangent, J2Vector, j2_trial

comptime SectionVector = Array[Float64, 6]
comptime SectionMatrix = Array[Float64, 36]


def invert_section_matrix(matrix: SectionMatrix, order: Int, mut inverse: SectionMatrix) -> Bool:
    var work = matrix.copy()
    inverse = SectionMatrix(fill=0.0)
    for col in range(order):
        inverse[7 * col] = 1.0
    for col in range(order):
        var pivot = col
        for row in range(col + 1, order):
            if abs(work[6 * row + col]) > abs(work[6 * pivot + col]):
                pivot = row
        var diagonal = work[6 * pivot + col]
        if diagonal == 0.0:
            return False
        for i in range(order):
            var entry = work[6 * col + i]
            work[6 * col + i] = work[6 * pivot + i] / diagonal
            if pivot != col:
                work[6 * pivot + i] = entry
            entry = inverse[6 * col + i]
            inverse[6 * col + i] = inverse[6 * pivot + i] / diagonal
            if pivot != col:
                inverse[6 * pivot + i] = entry
        for row in range(order):
            if row == col:
                continue
            var scale = work[6 * row + col]
            for i in range(order):
                work[6 * row + i] -= scale * work[6 * col + i]
                inverse[6 * row + i] -= scale * inverse[6 * col + i]
    return True


@fieldwise_init
struct NDFiberCell(ImplicitlyCopyable, Movable):
    var y: Float64
    var z: Float64
    var area: Float64
    var elastic_modulus: Float64
    var shear_modulus: Float64
    var out_of_plane_shear_modulus: Float64
    var j2: Optional[J2Definition]


struct NDFiberMaterialState(ImplicitlyCopyable, Movable):
    var history: J2History
    var condensed_strain: J2Vector

    def __init__(out self):
        self.history = J2History()
        self.condensed_strain = J2Vector(fill=0.0)

    def __init__(out self, *, copy: Self):
        self.history = copy.history
        self.condensed_strain = copy.condensed_strain.copy()


@fieldwise_init
struct NDSectionResponse(ImplicitlyCopyable, Movable):
    var force: SectionVector
    var tangent: SectionMatrix

    def __init__(out self):
        self.force = SectionVector(fill=0.0)
        self.tangent = SectionMatrix(fill=0.0)

    def __init__(out self, *, copy: Self):
        self.force = copy.force.copy()
        self.tangent = copy.tangent.copy()


def _beam_fiber_elastic(
    cell: NDFiberCell, strain: SectionVector, dimensions: Int
) -> NDSectionResponse:
    var response = NDSectionResponse()
    response.tangent[0] = cell.elastic_modulus
    response.force[0] = cell.elastic_modulus * strain[0]
    response.tangent[7] = cell.shear_modulus
    response.force[1] = cell.shear_modulus * strain[1]
    if dimensions == 3:
        response.tangent[14] = cell.out_of_plane_shear_modulus
        response.force[2] = cell.out_of_plane_shear_modulus * strain[2]
    return response^


def _beam_fiber_j2(
    material: J2Definition,
    strain: SectionVector,
    dimensions: Int,
    committed: NDFiberMaterialState,
    mut state: NDFiberMaterialState,
    dt: Float64,
) -> NDSectionResponse:
    var active = [0, 3, 5]
    var inactive = [1, 2, 4, 5]
    var constrained_count = 6 - dimensions
    var full_strain = state.condensed_strain.copy()
    for i in range(dimensions):
        full_strain[active[i]] = strain[i]
    var trial = j2_trial(material, committed.history, full_strain, dt)
    var inverse = SectionMatrix(fill=0.0)
    var reference_norm = 0.0
    for iteration in range(21):
        if iteration > 0:
            trial = j2_trial(material, committed.history, full_strain, dt)
        var constrained = SectionMatrix(fill=0.0)
        var norm = 0.0
        for i in range(constrained_count):
            var component = inactive[i]
            norm += trial.stress[component] * trial.stress[component]
            for j in range(constrained_count):
                constrained[6 * i + j] = trial.tangent[6 * component + inactive[j]]
        norm = sqrt(norm)
        if iteration == 0:
            reference_norm = norm
        if not invert_section_matrix(constrained, constrained_count, inverse):
            abort("singular tangent in J2 beam-fiber condensation")
        for i in range(constrained_count):
            var increment = 0.0
            for j in range(constrained_count):
                increment += inverse[6 * i + j] * trial.stress[inactive[j]]
            full_strain[inactive[i]] -= increment
        var tolerance = 1.0e-12 * reference_norm if dimensions == 2 else 1.0e-8
        if norm <= tolerance:
            break

    state.history = trial.history
    state.condensed_strain = full_strain^
    var response = NDSectionResponse()
    for i in range(dimensions):
        response.force[i] = trial.stress[active[i]]
        if dimensions == 2:
            for a in range(constrained_count):
                var residual = 0.0
                for b in range(constrained_count):
                    residual += inverse[6 * a + b] * trial.stress[inactive[b]]
                response.force[i] -= trial.tangent[6 * active[i] + inactive[a]] * residual
        for j in range(dimensions):
            var correction = 0.0
            for a in range(constrained_count):
                var weighted = 0.0
                for b in range(constrained_count):
                    weighted += inverse[6 * a + b] * trial.tangent[6 * inactive[b] + active[j]]
                correction += trial.tangent[6 * active[i] + inactive[a]] * weighted
            response.tangent[6 * i + j] = trial.tangent[6 * active[i] + active[j]] - correction
    return response^


@fieldwise_init
struct NDFiberBeamState(ImplicitlyCopyable, Movable):
    var basic: SectionVector
    var response: NDSectionResponse

    def __init__(out self, *, copy: Self):
        self.basic = copy.basic.copy()
        self.response = copy.response


struct NDFiberSection(ImplicitlyCopyable, Movable):
    var dimensions: Int
    var nonlinear: Bool
    var shear_scale: Float64
    var dt: Float64
    var cells: List[NDFiberCell]
    var committed: List[NDFiberMaterialState]
    var trial: List[NDFiberMaterialState]
    var responses: List[NDSectionResponse]
    var deformations: List[SectionVector]
    var committed_responses: List[NDSectionResponse]
    var committed_deformations: List[SectionVector]
    var beam_trial: List[Optional[NDFiberBeamState]]
    var beam_committed: List[Optional[NDFiberBeamState]]
    var initial_tangent: SectionMatrix

    def __init__(out self, dimensions: Int, alpha: Float64, var cells: List[NDFiberCell]):
        self.dimensions = dimensions
        self.shear_scale = sqrt(alpha)
        self.dt = 0.0
        self.cells = cells^
        self.nonlinear = False
        for cell in self.cells:
            self.nonlinear = self.nonlinear or Bool(cell.j2)
        self.committed = []
        self.trial = []
        self.responses = []
        self.deformations = []
        self.committed_responses = []
        self.committed_deformations = []
        self.beam_trial = []
        self.beam_committed = []
        self.initial_tangent = SectionMatrix(fill=0.0)
        _ = self.allocate(1)
        self.initial_tangent = self.evaluate(0, SectionVector(fill=0.0)).tangent.copy()
        self.committed.clear()
        self.trial.clear()
        self.responses.clear()
        self.deformations.clear()
        self.committed_responses.clear()
        self.committed_deformations.clear()
        self.beam_trial.clear()
        self.beam_committed.clear()

    def __init__(out self, *, copy: Self):
        self.dimensions = copy.dimensions
        self.nonlinear = copy.nonlinear
        self.shear_scale = copy.shear_scale
        self.dt = copy.dt
        self.cells = copy.cells.copy()
        self.committed = copy.committed.copy()
        self.trial = copy.trial.copy()
        self.responses = copy.responses.copy()
        self.deformations = copy.deformations.copy()
        self.committed_responses = copy.committed_responses.copy()
        self.committed_deformations = copy.committed_deformations.copy()
        self.beam_trial = copy.beam_trial.copy()
        self.beam_committed = copy.beam_committed.copy()
        self.initial_tangent = copy.initial_tangent.copy()

    def allocate(mut self, count: Int) -> Int:
        var offset = len(self.trial)
        for _ in range(count):
            self.responses.append(NDSectionResponse())
            self.deformations.append(SectionVector(fill=0.0))
            self.committed_responses.append(NDSectionResponse())
            self.committed_deformations.append(SectionVector(fill=0.0))
            self.beam_trial.append(None)
            self.beam_committed.append(None)
            for _ in range(len(self.cells)):
                self.committed.append(NDFiberMaterialState())
                self.trial.append(NDFiberMaterialState())
        return offset

    def commit(mut self):
        self.committed_responses = self.responses.copy()
        self.committed_deformations = self.deformations.copy()
        self.beam_committed = self.beam_trial.copy()
        for i in range(len(self.trial)):
            self.committed[i] = self.trial[i]

    def revert(mut self):
        self.responses = self.committed_responses.copy()
        self.deformations = self.committed_deformations.copy()
        self.beam_trial = self.beam_committed.copy()
        for i in range(len(self.trial)):
            self.trial[i] = self.committed[i]

    def order(self) -> Int:
        return 3 if self.dimensions == 2 else 6

    def evaluate(mut self, offset: Int, deformation: SectionVector) -> NDSectionResponse:
        var result = NDSectionResponse()
        var section_order = self.order()
        var material_order = self.dimensions
        for i in range(len(self.cells)):
            ref cell = self.cells[i]
            var b = SectionMatrix(fill=0.0)
            b[0] = 1.0
            b[1] = -cell.y
            if self.dimensions == 2:
                b[8] = self.shear_scale
            else:
                b[2] = cell.z
                b[9] = self.shear_scale
                b[11] = -cell.z
                b[16] = self.shear_scale
                b[17] = cell.y
            var strain = SectionVector(fill=0.0)
            for row in range(material_order):
                for col in range(section_order):
                    strain[row] += b[6 * row + col] * deformation[col]
            var response = _beam_fiber_j2(
                cell.j2.value(),
                strain,
                self.dimensions,
                self.committed[offset + i],
                self.trial[offset + i],
                self.dt,
            ) if cell.j2 else _beam_fiber_elastic(cell, strain, material_order)
            for row in range(section_order):
                for a in range(material_order):
                    result.force[row] += b[6 * a + row] * (cell.area * response.force[a])
                for col in range(section_order):
                    for a in range(material_order):
                        for c in range(material_order):
                            result.tangent[6 * row + col] += (
                                b[6 * a + row]
                                * (cell.area * response.tangent[6 * a + c])
                                * b[6 * c + col]
                            )
        var instance = offset // len(self.cells)
        self.responses[instance] = result
        self.deformations[instance] = deformation.copy()
        return result^
