from elements.mixed_beam_column import MixedBeamState
from materials.concrete_mcft import ConcreteMcftDefinition, ConcreteMcftPoint
from dense_linalg import invert_section_matrix
from std.collections import Array, List
from std.math import sqrt
from std.os import abort

from materials.uniaxial.core import (
    UniMaterialDef,
    UniMaterialState,
    uni_mat_initial_tangent,
    uni_mat_is_elastic,
)
from materials.uniaxial.ops import (
    uniaxial_commit,
    uniaxial_revert_trial,
    uniaxial_set_trial_strain,
)
from materials.j2_fiber import J2FiberDefinition, j2_fiber_trial
from materials.j2_plasticity import (
    J2Definition,
    J2History,
    J2Tangent,
    J2Vector,
    j2_plane_stress_trial,
    j2_trial,
)

comptime SectionVector = Array[Float64, 6]
comptime SectionMatrix = Array[Float64, 36]


struct NDFiberBar(ImplicitlyCopyable, Movable):
    var y: Float64
    var area: Float64
    var material: UniMaterialDef
    var z: Float64
    var polar: Float64

    def __init__(
        out self,
        y: Float64,
        area: Float64,
        var material: UniMaterialDef,
        z: Float64 = 0.0,
        polar: Float64 = 0.0,
    ):
        self.y = y
        self.area = area
        self.material = material^
        self.z = z
        self.polar = polar

    def basis(self) -> SIMD[DType.float64, 4]:
        return SIMD[DType.float64, 4](1.0, -self.y, self.z, self.polar)


@fieldwise_init
struct SectionResultantMaterial(ImplicitlyCopyable, Movable):
    var response: Int
    var material: UniMaterialDef


@fieldwise_init
struct NDFiberCell(ImplicitlyCopyable, Movable):
    var y: Float64
    var z: Float64
    var area: Float64
    var elastic_modulus: Float64
    var shear_modulus: Float64
    var out_of_plane_shear_modulus: Float64
    var j2: Optional[J2Definition]
    var plane_stress: Bool
    var wrapped_plane_stress: Bool
    var j2_fiber: Optional[J2FiberDefinition]
    var concrete_mcft: Optional[ConcreteMcftDefinition]


struct NDFiberMaterialState(ImplicitlyCopyable, Movable):
    var history: J2History
    var condensed_strain: J2Vector
    var concrete_mcft: ConcreteMcftPoint

    def __init__(out self):
        self.history = J2History()
        self.condensed_strain = J2Vector(fill=0.0)
        self.concrete_mcft = ConcreteMcftPoint()

    def __init__(out self, *, copy: Self):
        self.history = copy.history
        self.condensed_strain = copy.condensed_strain.copy()
        self.concrete_mcft = copy.concrete_mcft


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


def _beam_fiber_plane_stress_j2(
    cell: NDFiberCell,
    strain: SectionVector,
    committed: NDFiberMaterialState,
    mut state: NDFiberMaterialState,
    dt: Float64,
) -> NDSectionResponse:
    ref material = cell.j2.value()
    var full_strain = state.condensed_strain.copy()
    full_strain[0] = strain[0]
    full_strain[3] = strain[1]
    var trial = j2_plane_stress_trial(
        material, committed.history, full_strain, wrapped=cell.wrapped_plane_stress, dt=dt
    )
    var reference = abs(trial.stress[1])
    for iteration in range(21):
        if iteration > 0:
            trial = j2_plane_stress_trial(
                material, committed.history, full_strain, wrapped=cell.wrapped_plane_stress, dt=dt
            )
        var residual = trial.stress[1]
        full_strain[1] -= residual / trial.tangent[7]
        full_strain[2] = trial.strain[2]
        if abs(residual) <= 1.0e-12 * reference:
            break
    state.history = trial.history
    state.condensed_strain = full_strain^
    var response = NDSectionResponse()
    var active = [0, 3]
    for i in range(2):
        var row = active[i]
        response.force[i] = trial.stress[row]
        for j in range(2):
            var col = active[j]
            response.tangent[6 * i + j] = (
                trial.tangent[6 * row + col]
                - trial.tangent[6 * row + 1] * trial.tangent[6 + col] / trial.tangent[7]
            )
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
    var asymmetric_torsion: Optional[Float64]
    var warping_height: Optional[Float64]
    var dt: Float64
    var cells: List[NDFiberCell]
    var bars: List[NDFiberBar]
    var bar_states: List[UniMaterialState]
    var resultant_materials: List[SectionResultantMaterial]
    var resultant_states: List[UniMaterialState]
    var resultant_start: Int
    var resultant_group_orders: List[Int]
    var committed: List[NDFiberMaterialState]
    var trial: List[NDFiberMaterialState]
    var responses: List[NDSectionResponse]
    var deformations: List[SectionVector]
    var committed_responses: List[NDSectionResponse]
    var committed_deformations: List[SectionVector]
    var beam_trial: List[Optional[NDFiberBeamState]]
    var beam_committed: List[Optional[NDFiberBeamState]]
    var mixed_asym_indices: Dict[Int, Int]
    var mixed_asym_trial: List[Optional[MixedBeamState]]
    var mixed_asym_committed: List[Optional[MixedBeamState]]
    var initial_tangent: SectionMatrix
    var parallel_deformation: Optional[SectionVector]

    def __init__(
        out self,
        dimensions: Int,
        alpha: Float64,
        var cells: List[NDFiberCell],
        var bars: List[NDFiberBar],
        parallel: Bool,
        warping: Bool = False,
        asymmetric_torsion: Optional[Float64] = None,
        var resultant_materials: List[SectionResultantMaterial] = [],
        var resultant_group_orders: List[Int] = [],
    ):
        self.dimensions = dimensions
        self.shear_scale = sqrt(alpha)
        self.dt = 0.0
        self.asymmetric_torsion = asymmetric_torsion
        self.cells = cells^
        self.warping_height = None
        if warping:
            var height = 0.0
            for cell in self.cells:
                height = max(height, cell.y)
            self.warping_height = height
        self.bars = []
        self.bar_states = []
        self.resultant_materials = resultant_materials^
        self.resultant_states = []
        self.resultant_start = 2 if len(bars) and len(self.resultant_materials) else 0
        self.resultant_group_orders = resultant_group_orders^
        self.nonlinear = False
        for cell in self.cells:
            self.nonlinear = (
                self.nonlinear or Bool(cell.j2) or Bool(cell.j2_fiber) or Bool(cell.concrete_mcft)
            )
        self.committed = []
        self.trial = []
        self.responses = []
        self.deformations = []
        self.committed_responses = []
        self.committed_deformations = []
        self.beam_trial = []
        self.beam_committed = []
        self.mixed_asym_indices = Dict[Int, Int]()
        self.mixed_asym_trial = []
        self.mixed_asym_committed = []
        self.initial_tangent = SectionMatrix(fill=0.0)
        self.parallel_deformation = SectionVector(fill=0.0) if parallel else None
        if len(self.cells):
            _ = self.allocate(1)
            self.initial_tangent = self.evaluate(
                0, SectionVector(fill=0.0), initial=True
            ).tangent.copy()
        self.committed.clear()
        self.trial.clear()
        self.responses.clear()
        self.deformations.clear()
        self.committed_responses.clear()
        self.committed_deformations.clear()
        self.beam_trial.clear()
        self.beam_committed.clear()
        self.bars = bars^
        for bar in self.bars:
            self.nonlinear = self.nonlinear or not uni_mat_is_elastic(bar.material)
            var basis = bar.basis()
            var modes = 4 if self.asymmetric_torsion else 2
            var stiffness = bar.area * uni_mat_initial_tangent(bar.material)
            for row in range(modes):
                for col in range(modes):
                    self.initial_tangent[6 * row + col] += basis[row] * stiffness * basis[col]
        if self.asymmetric_torsion:
            self.initial_tangent[28] = self.asymmetric_torsion.value()
        for i in range(len(self.resultant_materials)):
            ref mode = self.resultant_materials[i]
            self.initial_tangent[7 * (self.resultant_start + i)] = uni_mat_initial_tangent(
                mode.material
            )
            self.nonlinear = self.nonlinear or not uni_mat_is_elastic(mode.material)

    def __init__(out self, *, copy: Self):
        self.dimensions = copy.dimensions
        self.nonlinear = copy.nonlinear
        self.shear_scale = copy.shear_scale
        self.asymmetric_torsion = copy.asymmetric_torsion
        self.warping_height = copy.warping_height
        self.dt = copy.dt
        self.cells = copy.cells.copy()
        self.bars = copy.bars.copy()
        self.bar_states = copy.bar_states.copy()
        self.resultant_materials = copy.resultant_materials.copy()
        self.resultant_states = copy.resultant_states.copy()
        self.resultant_start = copy.resultant_start
        self.resultant_group_orders = copy.resultant_group_orders.copy()
        self.committed = copy.committed.copy()
        self.trial = copy.trial.copy()
        self.responses = copy.responses.copy()
        self.deformations = copy.deformations.copy()
        self.committed_responses = copy.committed_responses.copy()
        self.committed_deformations = copy.committed_deformations.copy()
        self.beam_trial = copy.beam_trial.copy()
        self.beam_committed = copy.beam_committed.copy()
        self.mixed_asym_indices = copy.mixed_asym_indices.copy()
        self.mixed_asym_trial = copy.mixed_asym_trial.copy()
        self.mixed_asym_committed = copy.mixed_asym_committed.copy()
        self.initial_tangent = copy.initial_tangent.copy()
        self.parallel_deformation = copy.parallel_deformation.copy()

    def register_mixed_asym(mut self, offset: Int):
        self.mixed_asym_indices[offset // self.stride()] = len(self.mixed_asym_trial)
        self.mixed_asym_trial.append(None)
        self.mixed_asym_committed.append(None)

    def allocate(mut self, count: Int) -> Int:
        var offset = len(self.responses) * self.stride()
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
            for bar in self.bars:
                self.bar_states.append(UniMaterialState(bar.material))
            for mode in self.resultant_materials:
                self.resultant_states.append(UniMaterialState(mode.material))
        return offset

    def commit(mut self):
        self.committed_responses = self.responses.copy()
        self.committed_deformations = self.deformations.copy()
        self.beam_committed = self.beam_trial.copy()
        if len(self.mixed_asym_trial):
            self.mixed_asym_committed = self.mixed_asym_trial.copy()
        for i in range(len(self.trial)):
            self.committed[i] = self.trial[i]
        for i in range(len(self.bar_states)):
            uniaxial_commit(self.bar_states[i])
        for i in range(len(self.resultant_states)):
            uniaxial_commit(self.resultant_states[i])

    def revert(mut self):
        self.responses = self.committed_responses.copy()
        self.deformations = self.committed_deformations.copy()
        self.beam_trial = self.beam_committed.copy()
        if len(self.mixed_asym_trial):
            self.mixed_asym_trial = self.mixed_asym_committed.copy()
        for i in range(len(self.trial)):
            self.trial[i] = self.committed[i]
        for i in range(len(self.bar_states)):
            uniaxial_revert_trial(self.bar_states[i])
        for i in range(len(self.resultant_states)):
            uniaxial_revert_trial(self.resultant_states[i])

    def stride(self) -> Int:
        if len(self.resultant_materials):
            return self.order()
        return len(self.bars) if self.asymmetric_torsion else len(self.cells)

    def order(self) -> Int:
        if len(self.resultant_materials):
            return self.resultant_start + len(self.resultant_materials)
        return (
            5 if self.asymmetric_torsion
            or self.warping_height else 3 if self.dimensions == 2 else 6
        )

    def flexibility(
        self, tangent: SectionMatrix, mut flexibility: SectionMatrix, initial: Bool = False
    ) -> Bool:
        if len(self.resultant_materials) == 0:
            return invert_section_matrix(tangent, self.order(), flexibility)
        # Aggregator additions have uncoupled tangents. OpenSees assigns a
        # flexibility of 1e14 to an addition with zero trial stiffness.
        var regularized = tangent.copy()
        if not initial:
            for i in range(self.resultant_start, self.order()):
                if regularized[7 * i] == 0.0:
                    regularized[7 * i] = 1.0e-14
        if not invert_section_matrix(regularized, self.order(), flexibility):
            return False
        if len(self.resultant_group_orders) > 1:
            self.apply_nested_aggregator_workspace(flexibility)
        return True

    def apply_nested_aggregator_workspace(self, mut matrix: SectionMatrix):
        # Nested OpenSees Aggregators copy the base block in place between
        # column-major views of the same workspace with different strides.
        var storage = SectionMatrix(fill=0.0)
        var base_order = self.resultant_group_orders[0]
        for row in range(base_order):
            for col in range(base_order):
                storage[base_order * col + row] = matrix[6 * row + col]
        for group in range(1, len(self.resultant_group_orders)):
            var order = self.resultant_group_orders[group]
            for row in range(base_order):
                for col in range(base_order):
                    storage[order * col + row] = storage[base_order * col + row]
            for i in range(base_order, order):
                storage[(order + 1) * i] = matrix[7 * i]
            base_order = order
        for row in range(base_order):
            for col in range(base_order):
                matrix[6 * row + col] = storage[base_order * col + row]

    def evaluate(
        mut self, offset: Int, deformation: SectionVector, initial: Bool = False
    ) -> NDSectionResponse:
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
                if self.warping_height:
                    var h = self.warping_height.value()
                    var ratio = cell.y / h
                    b[4] = ratio * (ratio * ratio - 0.6)
                    b[9] = self.shear_scale * (3.0 * ratio * ratio - 0.6) / h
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
            var response: NDSectionResponse
            if cell.concrete_mcft:
                ref mat = cell.concrete_mcft.value()
                ref state = self.trial[offset + i].concrete_mcft
                var tangent = mat.initial_tangent()
                response = NDSectionResponse()
                if not initial:
                    state.evaluate(
                        mat, self.committed[offset + i].concrete_mcft, strain[0], strain[1]
                    )
                    tangent = state.tangent
                    response.force[0] = state.stress[0]
                    response.force[1] = state.stress[1]
                response.tangent[0] = tangent[0]
                response.tangent[1] = tangent[1]
                response.tangent[6] = tangent[2]
                response.tangent[7] = tangent[3]
            elif cell.j2_fiber:
                var trial = j2_fiber_trial(
                    cell.j2_fiber.value(),
                    self.committed[offset + i].history,
                    self.trial[offset + i].history,
                    strain,
                )
                self.trial[offset + i].history = trial.history
                response = NDSectionResponse(trial.stress.copy(), trial.tangent.copy())
            elif cell.plane_stress:
                response = _beam_fiber_plane_stress_j2(
                    cell, strain, self.committed[offset + i], self.trial[offset + i], self.dt
                )
            elif cell.j2:
                response = _beam_fiber_j2(
                    cell.j2.value(),
                    strain,
                    self.dimensions,
                    self.committed[offset + i],
                    self.trial[offset + i],
                    self.dt,
                )
            else:
                response = _beam_fiber_elastic(cell, strain, material_order)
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
        var instance = offset // self.stride()
        var first_bar = instance * len(self.bars)
        for i in range(len(self.bars)):
            ref bar = self.bars[i]
            ref state = self.bar_states[first_bar + i]
            var basis = bar.basis()
            var modes = 4 if self.asymmetric_torsion else 2
            var strain = 0.0
            for mode in range(modes):
                strain += deformation[mode] * basis[mode]
            uniaxial_set_trial_strain[combined_response=True](bar.material, state, strain)
            var force = bar.area * state.sig_t
            var stiffness = bar.area * state.tangent_t
            for row in range(modes):
                result.force[row] += basis[row] * force
                for col in range(modes):
                    result.tangent[6 * row + col] += basis[row] * stiffness * basis[col]
        if self.asymmetric_torsion:
            result.force[4] = self.asymmetric_torsion.value() * deformation[4]
            result.tangent[28] = self.asymmetric_torsion.value()
        var first_resultant = instance * len(self.resultant_materials)
        for i in range(len(self.resultant_materials)):
            var slot = self.resultant_start + i
            ref state = self.resultant_states[first_resultant + i]
            uniaxial_set_trial_strain[combined_response=True](
                self.resultant_materials[i].material, state, deformation[slot]
            )
            result.force[slot] = state.sig_t
            result.tangent[7 * slot] = state.tangent_t
        self.responses[instance] = result
        self.deformations[instance] = deformation.copy()
        if self.parallel_deformation:
            self.parallel_deformation = deformation.copy()
        return result^
