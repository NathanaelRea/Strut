from sections.plate_fiber import elastic_plate_fiber_base
from std.collections import Array, List
from elements.utils import _zero_matrix
from std.math import cos, sin, sqrt
from materials import (
    UniMaterialDef,
    UniMaterialState,
    uni_mat_is_elastic,
    uniaxial_set_trial_strain,
)
from materials.elastic_orthotropic import orthotropic_plate_tangent, OrthotropicProperties
from materials.j2_plasticity import (
    J2Definition,
    J2History,
    J2PlateState,
    J2Tangent,
    J2Vector,
    j2_plane_stress_trial,
)
from materials.asd_concrete_3d import (
    ASDConcrete3D,
    ASDConcreteHistory,
    ASDConcreteTrial,
    asd_concrete_wrapped_trial,
    asd_concrete_commit,
)
from materials.plastic_damage_concrete import (
    ConcreteDamageHistory,
    PlasticDamageConcrete,
    concrete_damage_wrapped_trial,
)
from materials.plastic_damage_plane_stress import (
    plane_damage_initial_history,
    plane_damage_trial,
    plane_damage_initial_tangent,
)
from materials.plane_stress_condensation import plane_stress_inverse, condense_plane_stress_tangent
from materials.concrete_s import (
    ConcreteSDef,
    ConcreteSState,
    PlaneStressTangent,
    PlaneStressVector,
    concrete_s_set_trial_strain,
)
from std.os import abort
from solver.eigen import jacobi_symmetric_eigen
from solver.run_case.input_types import MaterialInput, SectionInput, ShellLayerInput


struct ShellRebarLayer(ImplicitlyCopyable, Movable):
    var definition: Int
    var axis: Int
    var z: Float64
    var weight: Float64
    var moment_weight: Float64
    var bending_weight: Float64
    var direction: Array[Float64, 3]
    var resultant: Array[Float64, 8]
    var tangent: Array[Float64, 64]

    def __init__(out self, *, copy: Self):
        self.definition = copy.definition
        self.axis = copy.axis
        self.z = copy.z
        self.weight = copy.weight
        self.moment_weight = copy.moment_weight
        self.bending_weight = copy.bending_weight
        self.direction = copy.direction.copy()
        self.resultant = copy.resultant.copy()
        self.tangent = copy.tangent.copy()

    def __init__(out self, definition: Int, angle: Float64, weight: Float64, z: Float64):
        self.definition = definition
        self.z = z
        self.weight = weight
        self.moment_weight = z * weight
        self.bending_weight = z * z * weight
        self.direction = Array[Float64, 3](fill=0.0)
        self.resultant = Array[Float64, 8](fill=0.0)
        self.tangent = Array[Float64, 64](fill=0.0)
        if angle == 0.0 or angle == 90.0:
            self.axis = 0 if angle == 0.0 else 1
        else:
            self.axis = -1
            var radians = angle * 3.141592653589793 / 180.0
            var c = cos(radians)
            var s = sin(radians)
            self.direction[0] = c * c
            self.direction[1] = s * s
            self.direction[2] = c * s
            for i in range(3):
                self.resultant[i] = self.direction[i] * weight
                self.resultant[i + 3] = self.direction[i] * self.moment_weight
                for j in range(3):
                    var c_ij = self.direction[i] * self.direction[j]
                    self.tangent[i * 8 + j] = c_ij * weight
                    self.tangent[i * 8 + j + 3] = -c_ij * self.moment_weight
                    self.tangent[(i + 3) * 8 + j] = c_ij * self.moment_weight
                    self.tangent[(i + 3) * 8 + j + 3] = -c_ij * self.bending_weight


@fieldwise_init
struct ShellConcreteLayer(ImplicitlyCopyable, Movable):
    """One ConcreteS layer. Its elastic transverse shear is in `elastic_tangent`."""

    var definition: ConcreteSDef
    var z: Float64
    var weight: Float64


struct ShellNDLayer(ImplicitlyCopyable, Movable):
    var definition: Optional[J2Definition]
    var z: Float64
    var weight: Float64
    var wrapped: Bool
    var membrane_only: Bool
    var damage: Optional[PlasticDamageConcrete]
    var damage_plane_stress: Bool
    var asd: Optional[ASDConcrete3D]

    def __init__(
        out self,
        definition: Optional[J2Definition],
        z: Float64,
        weight: Float64,
        wrapped: Bool,
        membrane_only: Bool,
        damage: Optional[PlasticDamageConcrete] = None,
        damage_plane_stress: Bool = False,
        asd: Optional[ASDConcrete3D] = None,
    ):
        self.definition = definition
        self.z = z
        self.weight = weight
        self.wrapped = wrapped
        self.membrane_only = membrane_only
        self.damage = damage
        self.damage_plane_stress = damage_plane_stress
        self.asd = asd


struct ShellNDLayerState(ImplicitlyCopyable, Movable):
    var j2: J2PlateState
    var damage_committed: Optional[ConcreteDamageHistory]
    var damage_trial: Optional[ConcreteDamageHistory]
    var out_of_plane_strain: J2Vector
    var committed_out_of_plane_strain: J2Vector
    var committed_j2_thickness: Float64
    var asd: Optional[ASDConcrete3D]
    var asd_committed: Optional[ASDConcreteHistory]
    var asd_trial: Optional[ASDConcreteTrial]

    def __init__(out self, layer: ShellNDLayer, length: Float64):
        self.j2 = J2PlateState()
        self.damage_committed = None
        self.damage_trial = None
        self.out_of_plane_strain = J2Vector(fill=0.0)
        self.committed_out_of_plane_strain = J2Vector(fill=0.0)
        self.committed_j2_thickness = 0.0
        self.asd = layer.asd
        self.asd_committed = None
        self.asd_trial = None
        if self.asd:
            ref definition = self.asd.value()
            definition.regularize_for_length(length)
            self.asd_committed = ASDConcreteHistory(definition)
        if layer.damage:
            ref definition = layer.damage.value()
            self.damage_committed = plane_damage_initial_history(
                definition
            ) if layer.damage_plane_stress else ConcreteDamageHistory(definition)
            self.damage_trial = self.damage_committed

    def __init__(out self, *, copy: Self):
        self.j2 = copy.j2
        self.damage_committed = copy.damage_committed
        self.damage_trial = copy.damage_trial
        self.out_of_plane_strain = copy.out_of_plane_strain.copy()
        self.committed_out_of_plane_strain = copy.committed_out_of_plane_strain.copy()
        self.committed_j2_thickness = copy.committed_j2_thickness
        self.asd = copy.asd
        self.asd_committed = copy.asd_committed
        self.asd_trial = copy.asd_trial

    def commit(mut self):
        self.j2.commit()
        self.committed_j2_thickness = self.j2.thickness_strain
        self.committed_out_of_plane_strain = self.out_of_plane_strain.copy()
        self.damage_committed = self.damage_trial
        if self.asd_trial:
            ref trial = self.asd_trial.value()
            asd_concrete_commit(self.asd.value(), self.asd_committed.value(), trial)
            self.asd_committed = trial.history

    def revert_trial(mut self):
        self.j2.thickness_strain = self.committed_j2_thickness
        self.out_of_plane_strain = self.committed_out_of_plane_strain.copy()


struct LayeredShellSectionDef(Defaultable, ImplicitlyCopyable, Movable):
    """Layer data shared by every Gauss point that uses the section.

    Elastic layers are summed into `elastic_tangent` at setup. Rebar and
    ConcreteS layers keep one state per Gauss point: rebar states in the global
    uniaxial state list, ConcreteS states in the shell assembly cache.
    """

    var rho_area: Float64
    var elastic_tangent: Array[Float64, 64]
    var rebars: List[ShellRebarLayer]
    var rebar_slot_by_layer: List[Int]
    var concretes: List[ShellConcreteLayer]
    var j2_layers: List[ShellNDLayer]
    var shear_scale: Float64
    # ShellMITC4 drilling modulus, fixed from the initial membrane tangent.
    var drill_stiffness: Float64

    def __init__(out self):
        self.rho_area = 0.0
        self.elastic_tangent = Array[Float64, 64](fill=0.0)
        self.rebars = []
        self.rebar_slot_by_layer = []
        self.concretes = []
        self.j2_layers = []
        self.shear_scale = 1.0
        self.drill_stiffness = 0.0

    def __init__(out self, *, copy: Self):
        self.rho_area = copy.rho_area
        self.elastic_tangent = copy.elastic_tangent.copy()
        self.rebars = copy.rebars.copy()
        self.rebar_slot_by_layer = copy.rebar_slot_by_layer.copy()
        self.concretes = copy.concretes.copy()
        self.j2_layers = copy.j2_layers.copy()
        self.shear_scale = copy.shear_scale
        self.drill_stiffness = copy.drill_stiffness


def _add_elastic_plate(
    mut tangent: Array[Float64, 64],
    E: Float64,
    nu: Float64,
    gmod: Float64,
    weight: Float64,
    z: Float64,
):
    var factor = E / (1.0 - nu * nu)
    var plane = Array[Float64, 9](fill=0.0)
    plane[0] = factor
    plane[1] = factor * nu
    plane[3] = plane[1]
    plane[4] = factor
    plane[8] = factor * (1.0 - nu) * 0.5
    # OpenSees LayeredShellFiberSection uses strain e - z * kappa and
    # moment +z * stress. The section tangent is intentionally unsymmetric.
    for i in range(3):
        for j in range(3):
            var c_ij = plane[i * 3 + j]
            tangent[i * 8 + j] += c_ij * weight
            tangent[i * 8 + j + 3] -= z * c_ij * weight
            tangent[(i + 3) * 8 + j] += z * c_ij * weight
            tangent[(i + 3) * 8 + j + 3] -= z * z * c_ij * weight
    tangent[54] += gmod * weight
    tangent[63] += gmod * weight


def _add_orthotropic_plate(
    mut tangent: Array[Float64, 64],
    properties: OrthotropicProperties,
    weight: Float64,
    z: Float64,
    gzx: Float64,
    gyz: Float64,
):
    var plate = orthotropic_plate_tangent(properties)
    var components = [0, 1, 3]
    for i in range(3):
        for j in range(3):
            var weighted = plate[6 * components[i] + components[j]] * weight
            tangent[8 * i + j] += weighted
            tangent[8 * i + j + 3] -= z * weighted
            tangent[8 * (i + 3) + j] += z * weighted
            tangent[8 * (i + 3) + j + 3] -= z * z * weighted
    tangent[54] += gzx * weight
    tangent[63] += gyz * weight


def plate_fiber_section_definition(
    sec: SectionInput, material: MaterialInput, wrapped: Bool
) -> LayeredShellSectionDef:
    if sec.h <= 0.0:
        abort("PlateFiber section requires positive thickness")
    var definition = LayeredShellSectionDef()
    definition.shear_scale = sqrt(5.0 / 6.0)
    definition.rho_area = material.rho * sec.h
    var locations = [-1.0, -0.65465367, 0.0, 0.65465367, 1.0]
    var weights = [0.1, 0.5444444444, 0.7111111111, 0.5444444444, 0.1]
    if sec.plate_fiber_gauss:
        locations = [
            -0.906179845938664,
            -0.538469310105683,
            0.0,
            0.538469310105683,
            0.906179845938664,
        ]
        weights = [
            0.236926885056189,
            0.478628670499366,
            0.568888888888889,
            0.478628670499366,
            0.236926885056189,
        ]
    if material.j2:
        ref j2 = material.j2.value()
        if j2.bulk <= 0.0 or j2.shear <= 0.0:
            abort("J2Plasticity requires positive elastic moduli")
        for i in range(5):
            definition.j2_layers.append(
                ShellNDLayer(
                    j2, 0.5 * sec.h * locations[i], 0.5 * sec.h * weights[i], wrapped, False
                )
            )
    elif material.asd_concrete:
        for i in range(5):
            definition.j2_layers.append(
                ShellNDLayer(
                    None,
                    0.5 * sec.h * locations[i],
                    0.5 * sec.h * weights[i],
                    True,
                    False,
                    asd=material.asd_concrete,
                )
            )
    elif material.concrete_damage:
        for i in range(5):
            definition.j2_layers.append(
                ShellNDLayer(
                    None,
                    0.5 * sec.h * locations[i],
                    0.5 * sec.h * weights[i],
                    True,
                    False,
                    material.concrete_damage,
                )
            )
    else:
        for i in range(5):
            _add_orthotropic_plate(
                definition.elastic_tangent,
                material.orthotropic,
                0.5 * sec.h * weights[i],
                0.5 * sec.h * locations[i],
                (5.0 / 6.0) * material.orthotropic[8],
                (5.0 / 6.0) * material.orthotropic[7],
            )
    return definition^


def append_layered_shell_section_from_input(
    mut defs: List[LayeredShellSectionDef],
    sec: SectionInput,
    shell_layers: List[ShellLayerInput],
    materials_by_id: List[MaterialInput],
    uniaxial_def_by_id: List[Int],
):
    if sec.type != "LayeredShellSection":
        abort("append_layered_shell_section_from_input requires LayeredShellSection")
    if sec.shell_layer_count <= 0:
        abort("LayeredShellSection requires at least one layer")

    var sec_def = LayeredShellSectionDef()
    var total_thickness = 0.0
    for i in range(sec.shell_layer_count):
        var layer = shell_layers[sec.shell_layer_offset + i]
        if layer.thickness <= 0.0:
            abort("LayeredShellSection layer thickness must be > 0")
        total_thickness += layer.thickness

    sec_def.rebar_slot_by_layer.resize(sec.shell_layer_count, -1)
    var curr_loc = 0.0
    var inverse_thickness = 1.0 / total_thickness
    for i in range(sec.shell_layer_count):
        var layer = shell_layers[sec.shell_layer_offset + i]
        if layer.material < 0 or layer.material >= len(materials_by_id):
            abort("LayeredShellSection layer material not found")
        ref mat = materials_by_id[layer.material]
        var weight = layer.thickness
        curr_loc += weight
        # Same operation order as OpenSees LayeredShellFiberSection.
        var z = 0.5 * total_thickness * (curr_loc * inverse_thickness - 1.0)
        curr_loc += weight

        if mat.type == "PlateFromPlaneStress":
            if mat.base_material < 0 or mat.base_material >= len(materials_by_id):
                abort("PlateFromPlaneStress base material not found")
            var base_mat = materials_by_id[mat.base_material]
            if base_mat.type == "ConcreteS":
                sec_def.concretes.append(
                    ShellConcreteLayer(
                        ConcreteSDef(
                            base_mat.E, base_mat.nu, base_mat.fc, base_mat.ft, base_mat.Es
                        ),
                        z,
                        weight,
                    )
                )
                # The plate wrapper supplies the two elastic transverse shear terms.
                sec_def.elastic_tangent[54] += mat.gmod * weight
                sec_def.elastic_tangent[63] += mat.gmod * weight
                continue
            if base_mat.type == "PlasticDamageConcretePlaneStress":
                sec_def.j2_layers.append(
                    ShellNDLayer(None, z, weight, False, True, base_mat.concrete_damage, True)
                )
                sec_def.elastic_tangent[54] += mat.gmod * weight
                sec_def.elastic_tangent[63] += mat.gmod * weight
                continue
            if base_mat.type == "PlaneStress":
                var solid_index = base_mat.base_material
                if solid_index < 0 or solid_index >= len(materials_by_id):
                    abort("PlaneStress base material not found")
                ref solid = materials_by_id[solid_index]
                if solid.type == "ElasticOrthotropic":
                    _add_orthotropic_plate(
                        sec_def.elastic_tangent, solid.orthotropic, weight, z, mat.gmod, mat.gmod
                    )
                    sec_def.rho_area += solid.rho * weight
                    continue
                if solid.asd_concrete:
                    sec_def.j2_layers.append(
                        ShellNDLayer(None, z, weight, True, True, asd=solid.asd_concrete)
                    )
                    sec_def.elastic_tangent[54] += mat.gmod * weight
                    sec_def.elastic_tangent[63] += mat.gmod * weight
                    sec_def.rho_area += solid.rho * weight
                    continue
                if solid.type == "PlasticDamageConcrete3d":
                    sec_def.j2_layers.append(
                        ShellNDLayer(None, z, weight, True, True, solid.concrete_damage)
                    )
                    sec_def.elastic_tangent[54] += mat.gmod * weight
                    sec_def.elastic_tangent[63] += mat.gmod * weight
                    continue
                if not solid.j2:
                    abort(
                        "LayeredShell PlaneStress wrapper requires J2Plasticity or"
                        " ElasticOrthotropic"
                    )
                ref definition = solid.j2.value()
                if definition.bulk <= 0.0 or definition.shear <= 0.0:
                    abort(
                        "J2Plasticity shell layers require positive elastic moduli and zero"
                        " viscosity"
                    )
                sec_def.j2_layers.append(ShellNDLayer(definition, z, weight, True, True))
                sec_def.elastic_tangent[54] += mat.gmod * weight
                sec_def.elastic_tangent[63] += mat.gmod * weight
                continue
            if base_mat.type != "ElasticIsotropic":
                abort("PlateFromPlaneStress requires ElasticIsotropic or ConcreteS")
            _add_elastic_plate(
                sec_def.elastic_tangent, base_mat.E, base_mat.nu, mat.gmod, weight, z
            )
            sec_def.rho_area += base_mat.rho * weight
            continue

        if mat.j2:
            ref definition = mat.j2.value()
            if definition.bulk <= 0.0 or definition.shear <= 0.0:
                abort("J2Plasticity shell layers require positive elastic moduli")
            sec_def.j2_layers.append(ShellNDLayer(definition, z, weight, False, False))
            continue

        if mat.type == "ElasticIsotropic" or mat.type == "PlateFiber":
            var base_id = mat.base_material if mat.type == "PlateFiber" else layer.material
            if base_id >= 0 and base_id < len(materials_by_id):
                ref base = materials_by_id[base_id]
                if base.type == "ElasticOrthotropic":
                    _add_orthotropic_plate(
                        sec_def.elastic_tangent,
                        base.orthotropic,
                        weight,
                        z,
                        base.orthotropic[8],
                        base.orthotropic[7],
                    )
                    sec_def.rho_area += base.rho * weight
                    continue
                if base.asd_concrete and mat.type == "PlateFiber":
                    sec_def.j2_layers.append(
                        ShellNDLayer(None, z, weight, True, False, asd=base.asd_concrete)
                    )
                    sec_def.rho_area += base.rho * weight
                    continue
                if base.type == "PlasticDamageConcrete3d" and mat.type == "PlateFiber":
                    sec_def.j2_layers.append(
                        ShellNDLayer(None, z, weight, True, False, base.concrete_damage)
                    )
                    continue
                if base.j2:
                    ref definition = base.j2.value()
                    if definition.bulk <= 0.0 or definition.shear <= 0.0:
                        abort(
                            "J2Plasticity shell layers require positive elastic moduli and zero"
                            " viscosity"
                        )
                    sec_def.j2_layers.append(ShellNDLayer(definition, z, weight, True, False))
                    continue
            var base_mat = elastic_plate_fiber_base(layer.material, materials_by_id)
            _add_elastic_plate(
                sec_def.elastic_tangent,
                base_mat.E,
                base_mat.nu,
                base_mat.E / (2.0 * (1.0 + base_mat.nu)),
                weight,
                z,
            )
            sec_def.rho_area += base_mat.rho * weight
            continue

        if mat.type == "PlateRebar":
            if mat.base_material < 0 or mat.base_material >= len(materials_by_id):
                abort("PlateRebar base material not found")
            var base_mat = materials_by_id[mat.base_material]
            if (
                mat.base_material >= len(uniaxial_def_by_id)
                or uniaxial_def_by_id[mat.base_material] < 0
            ):
                abort("PlateRebar base material must be a supported uniaxial material")
            sec_def.rebar_slot_by_layer[i] = len(sec_def.rebars)
            sec_def.rebars.append(
                ShellRebarLayer(uniaxial_def_by_id[mat.base_material], mat.angle, weight, z)
            )
            sec_def.rho_area += base_mat.rho * weight
            continue

        abort("unsupported LayeredShellSection material: " + mat.type)

    defs.append(sec_def^)


def _initial_drill_stiffness(
    sec_def: LayeredShellSectionDef, uniaxial_defs: List[UniMaterialDef]
) -> Float64:
    # ShellMITC4 fixes the drilling modulus at the smallest eigenvalue of
    # the initial membrane tangent.
    var membrane = _zero_matrix(3, 3)
    for p in range(3):
        for q in range(3):
            membrane[p][q] = sec_def.elastic_tangent[p * 8 + q]
    for i in range(len(sec_def.concretes)):
        ref layer = sec_def.concretes[i]
        for p in range(3):
            for q in range(3):
                membrane[p][q] += layer.definition.initial_tangent[3 * p + q] * layer.weight
    for layer in sec_def.j2_layers:
        var initial: J2Tangent
        if layer.asd:
            initial = layer.asd.value().initial_tangent()
            var inverse = plane_stress_inverse(initial, layer.membrane_only)
            condense_plane_stress_tangent(initial, inverse, layer.membrane_only)
        elif layer.damage:
            ref definition = layer.damage.value()
            if layer.damage_plane_stress:
                initial = plane_damage_initial_tangent(definition)
            else:
                initial = definition.initial_tangent()
                var inverse = plane_stress_inverse(initial, layer.membrane_only)
                condense_plane_stress_tangent(initial, inverse, layer.membrane_only)
        else:
            initial = j2_plane_stress_trial(
                layer.definition.value(), J2History(), J2Vector(fill=0.0), True, layer.wrapped
            ).tangent.copy()
        var active = [0, 1, 3]
        for p in range(3):
            for q in range(3):
                membrane[p][q] += initial[6 * active[p] + active[q]] * layer.weight
    for i in range(len(sec_def.rebars)):
        ref layer = sec_def.rebars[i]
        # OpenSees LayeredShell's initial tangent reads each fresh layer's
        # current tangent.
        var weighted = UniMaterialState(uniaxial_defs[layer.definition]).tangent_t * layer.weight
        if layer.axis >= 0:
            membrane[layer.axis][layer.axis] += weighted
        else:
            for p in range(3):
                for q in range(3):
                    membrane[p][q] += weighted * layer.direction[p] * layer.direction[q]

    var eigenvalues: List[Float64] = []
    var eigenvectors: List[List[Float64]] = []
    jacobi_symmetric_eigen(membrane, eigenvalues, eigenvectors)
    return min(eigenvalues[0], min(eigenvalues[1], eigenvalues[2]))


def layered_shell_runtime_alloc_instances(
    mut defs: List[LayeredShellSectionDef],
    instance_counts: List[Int],
    uniaxial_defs: List[UniMaterialDef],
    mut uniaxial_states: List[UniMaterialState],
    mut uniaxial_state_defs: List[Int],
    mut section_uniaxial_offsets: List[Int],
) -> Bool:
    if len(instance_counts) != len(defs):
        abort("LayeredShellSection instance count mapping mismatch")

    section_uniaxial_offsets.resize(len(defs), 0)
    var used_nonelastic = False

    for s in range(len(defs)):
        ref sec_def = defs[s]
        section_uniaxial_offsets[s] = len(uniaxial_states)
        for slot in range(len(sec_def.rebars)):
            var def_index = sec_def.rebars[slot].definition
            if def_index < 0 or def_index >= len(uniaxial_defs):
                abort("LayeredShellSection rebar material definition out of range")
        if instance_counts[s] > 0:
            sec_def.drill_stiffness = _initial_drill_stiffness(sec_def, uniaxial_defs)
            if len(sec_def.concretes) > 0 or len(sec_def.j2_layers) > 0:
                used_nonelastic = True

        for _ in range(instance_counts[s]):
            for slot in range(len(sec_def.rebars)):
                var def_index = sec_def.rebars[slot].definition
                var mat_def = uniaxial_defs[def_index]
                uniaxial_states.append(UniMaterialState(mat_def))
                uniaxial_state_defs.append(def_index)
                if not uni_mat_is_elastic(mat_def):
                    used_nonelastic = True
    return used_nonelastic


def layered_shell_set_trial_from_offset[
    tangent: Bool
](
    sec_def: LayeredShellSectionDef,
    definitions: Pointer[UniMaterialDef, _],
    states: MutPointer[UniMaterialState, _],
    concrete_states: MutPointer[ConcreteSState, _],
    j2_states: MutPointer[ShellNDLayerState, _],
    strain: Pointer[Float64, _],
    stress: MutPointer[Float64, _],
    d: MutPointer[Float64, _],
    dt: Float64 = 0.0,
    use_trial_stress: Bool = False,
):
    """Update one Gauss point with caller-owned 8, 8, and 64-entry buffers.

    The state pointers address this point's first rebar state and first
    ConcreteS state. Model setup validates and assigns disjoint slots.
    Residual-only calls leave d untouched.
    """
    var elastic = Pointer(to=sec_def.elastic_tangent[0])
    var eps = strain.unsafe_load[width=8]()

    comptime for i in range(8):
        var row = elastic.unsafe_load[width=8](i * 8)
        stress[unsafe_offset=i] = (row * eps).reduce_add()

        comptime if tangent:
            d.unsafe_store(i * 8, row)

    for slot in range(len(sec_def.j2_layers)):
        ref layer = sec_def.j2_layers.unsafe_ptr()[unsafe_offset=slot]
        ref state = j2_states[unsafe_offset=slot]
        var z = layer.z
        var material_tangent = J2Tangent(fill=0.0)
        var material_stress: J2Vector
        if layer.asd or layer.damage:
            var strain_3d = state.out_of_plane_strain.copy()
            strain_3d[0] = eps[0] - z * eps[3]
            strain_3d[1] = eps[1] - z * eps[4]
            strain_3d[3] = eps[2] - z * eps[5]
            if not layer.membrane_only:
                strain_3d[4] = sec_def.shear_scale * eps[7]
                strain_3d[5] = sec_def.shear_scale * eps[6]
            if layer.asd:
                if not use_trial_stress or not state.asd_trial:
                    state.asd_trial = asd_concrete_wrapped_trial(
                        state.asd.value(),
                        state.asd_committed.value(),
                        strain_3d,
                        layer.membrane_only,
                        dt,
                    )
                ref asd = state.asd_trial.value()
                material_stress = asd.stress.copy()
                material_tangent = asd.tangent.copy()
            else:
                ref definition = layer.damage.value()
                var damage = plane_damage_trial(
                    definition, state.damage_committed.value(), strain_3d
                ) if layer.damage_plane_stress else concrete_damage_wrapped_trial(
                    definition, state.damage_committed.value(), strain_3d, layer.membrane_only
                )
                state.damage_trial = damage.history
                material_stress = damage.stress.copy()
                material_tangent = damage.tangent.copy()
            state.out_of_plane_strain = strain_3d^
        else:
            ref j2 = state.j2
            ref definition = layer.definition.value()
            if not use_trial_stress or definition.eta <= 0.0:
                var material_strain: J2Vector = [
                    eps[0] - z * eps[3],
                    eps[1] - z * eps[4],
                    j2.thickness_strain,
                    eps[2] - z * eps[5],
                    0.0 if layer.membrane_only else sec_def.shear_scale * eps[7],
                    0.0 if layer.membrane_only else sec_def.shear_scale * eps[6],
                ]
                var trial = j2_plane_stress_trial(
                    definition, j2.committed, material_strain, True, layer.wrapped, dt
                )
                j2.trial = trial.history
                j2.thickness_strain = trial.strain[2]
                j2.trial_stress = trial.stress.copy()
                material_tangent = trial.tangent.copy()
            material_stress = j2.trial_stress.copy()
        var components = [0, 1, 3, 0, 1, 3, 5, 4]
        var count = 6 if layer.membrane_only else 8
        for row in range(count):
            var p = components[row]
            var force_weight = layer.weight
            if 3 <= row and row < 6:
                force_weight *= z
            if row >= 6:
                force_weight *= sec_def.shear_scale
            stress[unsafe_offset=row] += material_stress[p] * force_weight

            comptime if tangent:
                for col in range(count):
                    var scale = -z if 3 <= col and col < 6 else 1.0
                    if col >= 6:
                        scale = sec_def.shear_scale
                    d[unsafe_offset=8 * row + col] += (
                        force_weight * material_tangent[6 * p + components[col]] * scale
                    )

    for slot in range(len(sec_def.concretes)):
        ref layer = sec_def.concretes.unsafe_ptr()[unsafe_offset=slot]
        var z = layer.z
        var layer_stress = PlaneStressVector(fill=0.0)
        var layer_tangent = PlaneStressTangent(fill=0.0)
        concrete_s_set_trial_strain(
            layer.definition,
            concrete_states[unsafe_offset=slot],
            strain[unsafe_offset=0] - z * strain[unsafe_offset=3],
            strain[unsafe_offset=1] - z * strain[unsafe_offset=4],
            strain[unsafe_offset=2] - z * strain[unsafe_offset=5],
            layer_stress,
            layer_tangent,
        )

        comptime for p in range(3):
            stress[unsafe_offset=p] += layer_stress[p] * layer.weight
            stress[unsafe_offset=p + 3] += (z * layer_stress[p]) * layer.weight

            comptime if tangent:
                comptime for q in range(3):
                    var weighted = layer_tangent[3 * p + q] * layer.weight
                    d[unsafe_offset=p * 8 + q] += weighted
                    d[unsafe_offset=p * 8 + q + 3] -= z * weighted
                    d[unsafe_offset=(p + 3) * 8 + q] += z * weighted
                    d[unsafe_offset=(p + 3) * 8 + q + 3] -= z * z * weighted

    for slot in range(len(sec_def.rebars)):
        ref layer = sec_def.rebars.unsafe_ptr()[unsafe_offset=slot]
        ref state = states[unsafe_offset=slot]
        ref definition = definitions[unsafe_offset=layer.definition]
        var axis = layer.axis
        if axis >= 0:
            var moment = axis + 3
            var axial_strain = strain[unsafe_offset=axis] - layer.z * strain[unsafe_offset=moment]
            uniaxial_set_trial_strain(definition, state, axial_strain)
            stress[unsafe_offset=axis] += state.sig_t * layer.weight
            stress[unsafe_offset=moment] += state.sig_t * layer.moment_weight

            comptime if tangent:
                var axial_tangent = state.tangent_t
                d[unsafe_offset=axis * 8 + axis] += axial_tangent * layer.weight
                d[unsafe_offset=axis * 8 + moment] -= axial_tangent * layer.moment_weight
                d[unsafe_offset=moment * 8 + axis] += axial_tangent * layer.moment_weight
                d[unsafe_offset=moment * 8 + moment] -= axial_tangent * layer.bending_weight
        else:
            var axial_strain = (
                (strain[unsafe_offset=0] - layer.z * strain[unsafe_offset=3]) * layer.direction[0]
                + (strain[unsafe_offset=1] - layer.z * strain[unsafe_offset=4]) * layer.direction[1]
                + (strain[unsafe_offset=2] - layer.z * strain[unsafe_offset=5]) * layer.direction[2]
            )
            uniaxial_set_trial_strain(definition, state, axial_strain)
            var resultant = Pointer(to=layer.resultant[0]).unsafe_load[width=8]()
            stress.unsafe_store(0, stress.unsafe_load[width=8]() + state.sig_t * resultant)

            comptime if tangent:
                var contribution = Pointer(to=layer.tangent[0])

                comptime for i in range(6):
                    var row = d.unsafe_load[width=8](i * 8)
                    d.unsafe_store(
                        i * 8, row + state.tangent_t * contribution.unsafe_load[width=8](i * 8)
                    )
