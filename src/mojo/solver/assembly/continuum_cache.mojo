from std.collections import List
from materials.manzari_dafalias import ManzariState
from elements.manzari_response import manzari_parameter
from materials.pm4sand import PM4SandState, pm4sand_parameter
from elements.continuum import (
    pm4sand_continuum_tangent,
    ContinuumElement,
    ContinuumSoil,
    continuum_soil_tangent,
    ContinuumVector,
    isotropic_continuum_tangent,
    prepare_continuum,
)
from materials.elastic_cross_anisotropic import cross_anisotropic_tangent
from materials.pressure_depend_multi_yield import (
    PressureDependMultiYieldDef,
    PressureDependMultiYieldState,
)
from materials.pressure_independ_multi_yield import (
    PressureIndependMultiYieldDef,
    PressureIndependMultiYieldState,
)
from solver.parallel import unsafe_untrack
from solver.assembly.parallel_elements import ParallelElementWork
from solver.run_case.input_types import ElementInput, MaterialInput, NodeInput
from solver.sparse_pattern import ElementMatrixSink, SparseAssembler
from std.os import abort


@fieldwise_init
struct ContinuumAssemblyEntry(Copyable, Movable):
    var index: Int
    var dofs: List[Int]
    var element: ContinuumElement

    def gather(self, u: List[Float64]) -> List[Float64]:
        var local: List[Float64] = []
        for d in self.dofs:
            local.append(u[d])
        return local^

    def add_force(mut self, u: List[Float64], tangent: Bool, mut force: List[Float64]):
        var local = self.element.evaluate(self.gather(u), tangent)
        for a in range(len(self.dofs)):
            force[self.dofs[a]] += local[a]


@fieldwise_init
struct _ContinuumComputeContext(ImplicitlyCopyable):
    var entries: Pointer[ContinuumAssemblyEntry, MutUntrackedOrigin]
    var u: Pointer[List[Float64], ImmUntrackedOrigin]
    var tangent: Bool


def _compute_continuum(
    ctx: _ContinuumComputeContext,
    i: Int,
    _worker: Int,
    _matrix: Pointer[Float64, MutUntrackedOrigin],
    force: Pointer[Float64, MutUntrackedOrigin],
    _scratch: Pointer[Float64, MutUntrackedOrigin],
):
    ref entry = ctx.entries[unsafe_offset=i]
    var local = entry.element.evaluate(entry.gather(ctx.u[]), ctx.tangent)
    var values = local.unsafe_ptr()
    for a in range(entry.element.dofs):
        force[unsafe_offset=a] = values[unsafe_offset=a]


struct ContinuumAssemblyCache(Movable):
    var nonlinear: List[Int]
    var index_by_element: List[Int]
    var entries: List[ContinuumAssemblyEntry]
    var work: ParallelElementWork

    def __init__(out self):
        self.nonlinear = []
        self.index_by_element = []
        self.entries = []
        self.work = ParallelElementWork()

    def prepare(
        mut self,
        indices: List[Int],
        elements: List[ElementInput],
        nodes: List[NodeInput],
        materials: List[MaterialInput],
        node_offsets: List[Int],
        node_pool: List[Int],
        dof_offsets: List[Int],
        dof_pool: List[Int],
        pimy: List[PressureIndependMultiYieldDef],
        pdmy: List[PressureDependMultiYieldDef],
    ):
        if len(indices) == 0:
            return
        self.index_by_element.resize(len(elements), -1)
        var max_dofs = 0
        for i in indices:
            ref elem = elements[i]
            ref mat = materials[elem.material]
            var coords: List[ContinuumVector] = []
            for a in range(node_offsets[i], node_offsets[i + 1]):
                ref node = nodes[node_pool[a]]
                coords.append(ContinuumVector(node.x, node.y, node.z, 0.0))
            var dofs: List[Int] = []
            for a in range(dof_offsets[i], dof_offsets[i + 1]):
                dofs.append(dof_pool[a])
            var components = (
                3 if elem.dof_count == 2 * elem.node_count or elem.type == "quad3d" else 6
            )
            if elem.type == "bbarQuad":
                components = 6
            var tangent = isotropic_continuum_tangent(
                mat.E, mat.nu, components, elem.formulation == "PlaneStrain"
            )
            if mat.type == "ElasticCrossAnisotropic":
                var p = mat.cross_anisotropic.copy()
                if p[0] <= 0.0 or p[1] <= 0.0 or p[4] <= 0.0:
                    abort("ElasticCrossAnisotropic requires positive moduli")
                tangent = cross_anisotropic_tangent(p[0], p[1], p[2], p[3], p[4])
            if mat.drucker_prager:
                tangent = mat.drucker_prager.value().elastic_tangent()
            var soil: Optional[ContinuumSoil] = None
            if mat.manzari:
                var initial = ManzariState(mat.manzari.value())
                tangent = continuum_soil_tangent(initial.tangent(initial=True), components)
                soil = ContinuumSoil(
                    elem.material, 1, None, None, [], [], None, [], mat.manzari, []
                )
            elif mat.pm4sand:
                var initial = PM4SandState(mat.pm4sand.value())
                tangent = continuum_soil_tangent(pm4sand_continuum_tangent(initial), components)
                soil = ContinuumSoil(
                    elem.material, 0, None, None, [], [], mat.pm4sand, [], None, []
                )
            elif mat.pimy_index >= 0:
                ref definition = pimy[mat.pimy_index]
                var initial = PressureIndependMultiYieldState(definition).initial_tangent()
                tangent = continuum_soil_tangent(initial, components)
                soil = ContinuumSoil(
                    elem.material, 0, definition.copy(), None, [], [], None, [], None, []
                )
            elif mat.pdmy_index >= 0:
                ref definition = pdmy[mat.pdmy_index]
                var initial = PressureDependMultiYieldState(definition)
                tangent = continuum_soil_tangent(
                    initial.tangent(definition, 0, 3, initial=True), components
                )
                soil = ContinuumSoil(
                    elem.material, 0, None, definition.copy(), [], [], None, [], None, []
                )
            var density = elem.quad_density if elem.quad_density != 0.0 else mat.rho
            var body = ContinuumVector(
                elem.quad_body_x, elem.quad_body_y, elem.continuum_body_z, 0.0
            )
            if elem.type == "Brick8N" or elem.type == "Brick27N":
                body *= density
            self.index_by_element[i] = len(self.entries)
            var solid = prepare_continuum(
                elem.type, coords, elem.thickness, density, body, elem.quad_pressure, tangent, soil^
            )
            if mat.drucker_prager:
                solid.set_drucker_prager(mat.drucker_prager.value())
            if solid.is_nonlinear():
                self.nonlinear.append(len(self.entries))
            max_dofs = max(max_dofs, solid.dofs)
            self.entries.append(ContinuumAssemblyEntry(i, dofs^, solid^))

        self.work = ParallelElementWork(min(512, len(indices)), 0, max_dofs, 0, 4096)
        self.work.plan.cumulative.reserve(len(indices) + 1)
        for i in range(len(self.entries)):
            ref solid = self.entries[i].element
            var matrix_entries = solid.dofs * solid.dofs
            var work = matrix_entries
            if solid.is_nonlinear():
                work += 6 * len(solid.strains) * matrix_entries
            self.work.plan.append(work)

    def commit(mut self):
        for i in self.nonlinear:
            self.entries[i].element.commit()

    def replace_pdmy03_definition(mut self, material: Int, definition: PressureDependMultiYieldDef):
        for i in self.nonlinear:
            ref soil = self.entries[i].element.soil
            if soil and soil.value().material == material and soil.value().pdmy:
                soil.value().pdmy = definition.copy()

    def rebuild_pdmy03_points(mut self, element: Int, material: Int, point: Int):
        if self.contains(element):
            ref candidate = self.entries[self.index_by_element[element]].element.soil
            if candidate and candidate.value().material == material and candidate.value().pdmy:
                ref soil = candidate.value()
                ref definition = soil.pdmy.value()
                for i in range(len(soil.dependent)):
                    if point < 0 or point == i:
                        soil.dependent[i].rebuild_03_surfaces(definition)

    def matching_manzari(self, element: Int, material: Int) -> Bool:
        if self.contains(element):
            ref soil = self.entries[self.index_by_element[element]].element.soil
            return soil and soil.value().manzari_definition and soil.value().material == material
        return False

    def broadcast_manzari_stage(mut self, stage: Int, memory: Bool):
        for i in self.nonlinear:
            ref soil = self.entries[i].element.soil
            if (
                soil
                and soil.value().manzari_definition
                and (Bool(soil.value().manzari_definition.value().memory) == memory)
            ):
                soil.value().stage = stage

    def apply_manzari_parameter(
        mut self, element: Int, material: Int, point: Int, name: String, value: Float64
    ):
        if not self.matching_manzari(element, material):
            return
        ref soil = self.entries[self.index_by_element[element]].element.soil.value()
        for i in range(len(soil.manzari)):
            if point < 0 or point == i:
                if name == "stage":
                    soil.manzari[i].elastic_to_plastic()
                else:
                    manzari_parameter(soil.manzari[i], name, value)

    def has_pm4sand_material(self, material: Int) -> Bool:
        for i in self.nonlinear:
            ref soil = self.entries[i].element.soil
            if soil and soil.value().pm4sand_definition and soil.value().material == material:
                return True
        return False

    def stress_density_material(self, element: Int) -> Int:
        if self.contains(element):
            ref soil = self.entries[self.index_by_element[element]].element.soil
            if (
                soil
                and soil.value().pm4sand_definition
                and (soil.value().pm4sand_definition.value().density_model)
            ):
                return soil.value().material
        return -1

    def update_pm4sand_stage(mut self, stage: Int, silt: Bool):
        for i in self.nonlinear:
            ref soil = self.entries[i].element.soil
            if (
                soil
                and soil.value().pm4sand_definition
                and (Bool(soil.value().pm4sand_definition.value().silt) == silt)
            ):
                soil.value().stage = stage

    def apply_pm4sand_parameter(
        mut self, element: Int, material: Int, point: Int, name: String, value: Float64
    ):
        if self.contains(element):
            ref maybe_soil = self.entries[self.index_by_element[element]].element.soil
            if maybe_soil:
                ref soil = maybe_soil.value()
                if soil.material == material:
                    for i in range(len(soil.pm4sand)):
                        if point < 0 or point == i:
                            pm4sand_parameter(soil.pm4sand[i], name, value, soil.stage == 0)

    def update_material_stage(mut self, material: Int, stage: Int):
        for i in self.nonlinear:
            ref soil = self.entries[i].element.soil
            if soil and soil.value().material == material:
                soil.value().stage = stage

    def contains(self, index: Int) -> Bool:
        return (
            index >= 0 and index < len(self.index_by_element) and self.index_by_element[index] >= 0
        )

    def assemble_native[
        S: ElementMatrixSink
    ](
        mut self,
        free_offsets: List[Int],
        free_pool: List[Int],
        u: List[Float64],
        mut sink: S,
        mut force: List[Float64],
    ):
        var tangent = sink.accepts_element_matrices()
        var length = len(self.entries)
        if self.work.plan.worker_count(0, length) == 1:
            for i in range(len(self.entries)):
                ref entry = self.entries[i]
                entry.add_force(u, tangent, force)
                if tangent:
                    sink.add_element_matrix_flat(
                        entry.index,
                        free_pool,
                        free_offsets[entry.index],
                        entry.element.dofs,
                        entry.element.stiffness,
                    )
            return
        var ctx = _ContinuumComputeContext(
            unsafe_untrack(self.entries.unsafe_ptr()), unsafe_untrack(Pointer(to=u)), tangent
        )
        for start in range(0, length, self.work.capacity):
            var count = min(length - start, self.work.capacity)
            self.work.compute[_ContinuumComputeContext, _compute_continuum](ctx, start, count)
            for i in range(count):
                ref entry = self.entries[start + i]
                var local_force = self.work.forces.unsafe_ptr().unsafe_offset(
                    i * self.work.force_size
                )
                for a in range(entry.element.dofs):
                    force[entry.dofs[a]] += local_force[unsafe_offset=a]
                if tangent:
                    sink.add_element_matrix_flat(
                        entry.index,
                        free_pool,
                        free_offsets[entry.index],
                        entry.element.dofs,
                        entry.element.stiffness,
                    )

    def assemble_dense_element(
        mut self,
        index: Int,
        u: List[Float64],
        mut K: List[List[Float64]],
        mut force: List[Float64],
    ):
        ref entry = self.entries[self.index_by_element[index]]
        entry.add_force(u, True, force)
        var count = len(entry.dofs)
        for a in range(count):
            for b in range(count):
                K[entry.dofs[a]][entry.dofs[b]] += entry.element.stiffness[a * count + b]

    def assemble_dense(
        mut self, u: List[Float64], mut K: List[List[Float64]], mut force: List[Float64]
    ):
        var length = len(self.entries)
        if self.work.plan.worker_count(0, length) == 1:
            for i in range(length):
                self.assemble_dense_element(self.entries[i].index, u, K, force)
            return
        var ctx = _ContinuumComputeContext(
            unsafe_untrack(self.entries.unsafe_ptr()), unsafe_untrack(Pointer(to=u)), True
        )
        for start in range(0, length, self.work.capacity):
            var count = min(length - start, self.work.capacity)
            self.work.compute[_ContinuumComputeContext, _compute_continuum](ctx, start, count)
            for i in range(count):
                ref entry = self.entries[start + i]
                var dofs = entry.element.dofs
                var local_force = self.work.forces.unsafe_ptr().unsafe_offset(
                    i * self.work.force_size
                )
                for a in range(dofs):
                    force[entry.dofs[a]] += local_force[unsafe_offset=a]
                for a in range(dofs):
                    for b in range(dofs):
                        K[entry.dofs[a]][entry.dofs[b]] += entry.element.stiffness[a * dofs + b]

    def accumulate_lumped_mass(self, mut mass: List[Float64], mut rayleigh: List[Float64]):
        for i in range(len(self.entries)):
            ref entry = self.entries[i]
            for a in range(len(entry.dofs)):
                var d = entry.dofs[a]
                var value = entry.element.lumped_mass[a]
                mass[d] += value
                rayleigh[d] += value

    def add_consistent_mass(
        self,
        mut assembler: SparseAssembler,
        mut mass: List[Float64],
        free_offsets: List[Int],
        free_pool: List[Int],
    ):
        if len(self.entries) == 0:
            return
        swap(assembler.values, mass)
        for i in range(len(self.entries)):
            ref entry = self.entries[i]
            if len(entry.element.mass) > 0:
                assembler.add_element_matrix_flat(
                    entry.index,
                    free_pool,
                    free_offsets[entry.index],
                    entry.element.dofs,
                    entry.element.mass,
                )
        swap(assembler.values, mass)

    def resisting_force(self, index: Int, u: List[Float64]) -> List[Float64]:
        ref entry = self.entries[self.index_by_element[index]]
        if entry.element.is_nonlinear():
            return entry.element.trial_force.copy()
        return entry.element.resisting_force(entry.gather(u))

    def add_modal_mass(
        self,
        free_index: List[Int],
        row_offsets: List[Int],
        dof_pool: List[Int],
        coeff_pool: List[Float64],
        mut mass: List[List[Float64]],
    ):
        for i in range(len(self.entries)):
            ref entry = self.entries[i]
            if len(entry.element.mass) == 0:
                continue
            var count = len(entry.dofs)
            for a in range(count):
                var row = entry.dofs[a]
                for b in range(count):
                    var value = entry.element.mass[a * count + b]
                    if value == 0.0:
                        continue
                    var col = entry.dofs[b]
                    for ia in range(row_offsets[row], row_offsets[row + 1]):
                        var r = free_index[dof_pool[ia]]
                        if r < 0:
                            continue
                        for ib in range(row_offsets[col], row_offsets[col + 1]):
                            var c = free_index[dof_pool[ib]]
                            if c >= 0:
                                mass[r][c] += value * coeff_pool[ia] * coeff_pool[ib]

    def response(
        self,
        index: Int,
        point: Int,
        stress: Bool,
        components: Int,
        u: List[Float64],
        state: Bool = False,
    ) -> List[Float64]:
        ref entry = self.entries[self.index_by_element[index]]
        var values = entry.element.response(entry.gather(u), point, stress, state, components)
        if components > 0 and components < len(values):
            values.resize(components, 0.0)
        return values^
