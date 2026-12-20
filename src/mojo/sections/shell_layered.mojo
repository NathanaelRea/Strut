from materials.von_papa_damage import VonPapaDamageDefinition, VonPapaPoint, VonPapaDamageState
from sections.plate_fiber import elastic_plate_fiber_base
from sections.thermal_profile2d import ThermalProfile2d
from materials.thermal_j2 import thermal_j2_plate_trial, thermal_j2_properties
from materials.thermal_isotropic import ThermalIsotropicDefinition, thermoelastic_elongation
from solver.huge_pages import reserve_huge
from std.collections import Array, List
from elements.utils import _zero_matrix
from std.math import cos, sin, sqrt
from materials import (
    UniMaterialDef,
    UniMaterialState,
    uni_mat_is_elastic,
    uniaxial_set_trial_strain,
)
from materials.uniaxial.ops import elastic_thermal_set_trial
from sections.shell_rebar_bank import (
    ShellRebarBank,
    ShellRebarKind,
    ShellRebarPoint,
    ShellRebarStates,
    shell_rebar_kind,
)
from materials.uniaxial.steel01_thermal import steel01_thermal_properties, steel01_thermal_set_trial
from tag_types import UniMaterialTypeTag
from materials.elastic_orthotropic import orthotropic_plate_tangent, OrthotropicProperties
from materials.j2_fiber import J2FiberDefinition, j2_fiber_trial
from materials.j2_plasticity import (
    J2Definition,
    J2History,
    J2PlateState,
    J2Tangent,
    J2Vector,
    condense_j2_tangent,
    j2_plane_stress_trial,
    j2_trial,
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
from std.memory import bitcast
from std.os import abort
from solver.eigen import jacobi_symmetric_eigen
from solver.run_case.input_types import MaterialInput, SectionInput, ShellLayerInput


struct ShellRebarLayer(ImplicitlyCopyable, Movable):
    var definition: Int
    var axis: Int
    var thermal: Bool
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
        self.thermal = copy.thermal
        self.z = copy.z
        self.weight = copy.weight
        self.moment_weight = copy.moment_weight
        self.bending_weight = copy.bending_weight
        self.direction = copy.direction.copy()
        self.resultant = copy.resultant.copy()
        self.tangent = copy.tangent.copy()

    def __init__(
        out self,
        definition: Int,
        angle: Float64,
        weight: Float64,
        z: Float64,
        thermal: Bool = False,
    ):
        self.definition = definition
        self.thermal = thermal
        self.z = z
        self.weight = weight
        self.moment_weight = z * weight
        self.bending_weight = z * z * weight
        self.direction = Array[Float64, 3](fill=0.0)
        self.resultant = Array[Float64, 8](fill=0.0)
        self.tangent = Array[Float64, 64](fill=0.0)
        if not thermal and (angle == 0.0 or angle == 90.0):
            self.axis = 0 if angle == 0.0 else 1
        else:
            self.axis = -1
            var radians = angle * 0.0174532925 if thermal else angle * 3.141592653589793 / 180.0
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

    def thermal_membrane_tangent(self) -> PlaneStressTangent:
        # The released thermal wrapper uses a different tangent from d(stress)/d(strain).
        var xx = self.direction[0]
        var yy = self.direction[1]
        var xy = self.direction[2]
        var cross = xx * yy
        return PlaneStressTangent(
            xx * xx, xx * xy, cross, xx * xy, cross, yy * xy, cross, yy * xy, yy * yy
        )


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
    var j2_fiber: Optional[J2FiberDefinition]
    var asd: Optional[ASDConcrete3D]
    var thermal: Optional[ThermalIsotropicDefinition]
    var thermal_rebar_slot: Int
    var thermal_plane_shear: Optional[Float64]
    var von_papa: Optional[VonPapaDamageDefinition]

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
        j2_fiber: Optional[J2FiberDefinition] = None,
        thermal: Optional[ThermalIsotropicDefinition] = None,
        thermal_rebar_slot: Int = -1,
        thermal_plane_shear: Optional[Float64] = None,
        von_papa: Optional[VonPapaDamageDefinition] = None,
    ):
        self.definition = definition
        self.z = z
        self.weight = weight
        self.wrapped = wrapped
        self.membrane_only = membrane_only
        self.damage = damage
        self.damage_plane_stress = damage_plane_stress
        self.asd = asd
        self.j2_fiber = j2_fiber
        self.thermal = thermal
        self.thermal_rebar_slot = thermal_rebar_slot
        self.thermal_plane_shear = thermal_plane_shear
        self.von_papa = von_papa


@fieldwise_init
struct ThermalShellLayerState(ImplicitlyCopyable, Movable):
    var modulus: Float64
    var elongation: Float64
    var temperature: Float64


@fieldwise_init
struct ThermalShellPointState(ImplicitlyCopyable, Movable):
    var force: Float64
    var moment: Float64
    var force_increment: Float64
    var moment_increment: Float64
    var corrections_remaining: Int
    var strain: SIMD[DType.float64, 8]


struct ShellNDLayerState(ImplicitlyCopyable, Movable):
    var thermal: Optional[ThermalShellLayerState]
    var thermal_point: Optional[ThermalShellPointState]
    var thermal_j2: Optional[J2Definition]
    var thermal_j2_tangent: Optional[J2Tangent]
    var von_papa: List[VonPapaPoint]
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
        self.thermal = None
        self.thermal_point = None
        self.thermal_j2 = layer.definition if layer.thermal else None
        self.thermal_j2_tangent = None
        self.von_papa = []
        if layer.von_papa:
            self.von_papa.append(VonPapaPoint(layer.von_papa.value(), VonPapaDamageState()))
        if self.thermal_j2:
            self.thermal_j2_tangent = j2_plane_stress_trial(
                self.thermal_j2.value(), J2History(), J2Vector(fill=0.0), True, True
            ).tangent.copy()
        if layer.thermal:
            self.thermal = ThermalShellLayerState(layer.thermal.value().modulus, 0.0, 0.0)
        elif layer.thermal_rebar_slot >= 0:
            self.thermal = ThermalShellLayerState(0.0, 0.0, 0.0)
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
        self.thermal = copy.thermal
        self.thermal_point = copy.thermal_point
        self.thermal_j2 = copy.thermal_j2
        self.thermal_j2_tangent = copy.thermal_j2_tangent.copy()
        self.von_papa = copy.von_papa.copy()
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
        if len(self.von_papa) > 0:
            ref point = self.von_papa[0]
            point.state.commit(point.definition)
        self.j2.commit()
        self.committed_j2_thickness = self.j2.thickness_strain
        self.committed_out_of_plane_strain = self.out_of_plane_strain.copy()
        self.damage_committed = self.damage_trial
        if self.asd_trial:
            ref trial = self.asd_trial.value()
            asd_concrete_commit(self.asd.value(), self.asd_committed.value(), trial)
            self.asd_committed = trial.history

    def revert_trial(mut self):
        self.j2.trial = self.j2.committed
        self.j2.thickness_strain = self.committed_j2_thickness
        self.out_of_plane_strain = self.committed_out_of_plane_strain.copy()


@fieldwise_init
struct ShellElasticIsotropicLayer(ImplicitlyCopyable, Movable):
    var z: Float64
    var E: Float64
    var nu: Float64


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
    var isotropic_by_layer: List[Optional[ShellElasticIsotropicLayer]]
    var concretes: List[ShellConcreteLayer]
    var j2_layers: List[ShellNDLayer]
    var shear_scale: Float64
    var thermal_shell: Bool
    var thermal_plate_thickness: Float64
    # ShellMITC4 drilling modulus, fixed from the initial membrane tangent.
    var drill_stiffness: Float64
    # Set at model build when the section has only elastic, ConcreteS and
    # non-thermal rebar layers: the shell kernels then update all Gauss points
    # of an element at once with `layered_shell_set_trial_batch`.
    var batch: Bool
    # Every ConcreteS layer has bit-identical material constants.
    var uniform_concrete: Bool

    def __init__(out self):
        self.rho_area = 0.0
        self.elastic_tangent = Array[Float64, 64](fill=0.0)
        self.rebars = []
        self.rebar_slot_by_layer = []
        self.isotropic_by_layer = []
        self.concretes = []
        self.j2_layers = []
        self.shear_scale = 1.0
        self.thermal_shell = False
        self.thermal_plate_thickness = 0.0
        self.drill_stiffness = 0.0
        self.batch = False
        self.uniform_concrete = False

    def __init__(out self, *, copy: Self):
        self.rho_area = copy.rho_area
        self.elastic_tangent = copy.elastic_tangent.copy()
        self.rebars = copy.rebars.copy()
        self.rebar_slot_by_layer = copy.rebar_slot_by_layer.copy()
        self.isotropic_by_layer = copy.isotropic_by_layer.copy()
        self.concretes = copy.concretes.copy()
        self.j2_layers = copy.j2_layers.copy()
        self.shear_scale = copy.shear_scale
        self.thermal_shell = copy.thermal_shell
        self.thermal_plate_thickness = copy.thermal_plate_thickness
        self.drill_stiffness = copy.drill_stiffness
        self.batch = copy.batch
        self.uniform_concrete = copy.uniform_concrete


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
    var locations: List[Float64] = [-1.0, -0.65465367, 0.0, 0.65465367, 1.0]
    var weights: List[Float64] = [0.1, 0.5444444444, 0.7111111111, 0.5444444444, 0.1]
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
    for i in range(len(locations)):
        locations[i] *= 0.5 * sec.h
        weights[i] *= 0.5 * sec.h
    if sec.plate_fiber_gap:
        var offset = 0.5 * (sec.plate_fiber_gap.value() + sec.h)
        for i in range(5):
            locations[i] += offset
            var mirrored = -locations[i]
            var weight = weights[i]
            locations.append(mirrored)
            weights.append(weight)
        definition.rho_area = 0.0
        for weight in weights:
            definition.rho_area += weight * material.rho
    if sec.thermal_shell:
        if not material.thermal_isotropic:
            abort("PlateFiberThermal requires a thermal 3D base material")
        definition.thermal_shell = True
        definition.thermal_plate_thickness = sec.h
        for i in range(len(locations)):
            definition.j2_layers.append(
                ShellNDLayer(
                    material.j2,
                    locations[i],
                    weights[i],
                    True,
                    False,
                    thermal=material.thermal_isotropic,
                )
            )
    elif material.type == "PlateFromPlaneStress" and material.von_papa:
        for i in range(len(locations)):
            definition.j2_layers.append(
                ShellNDLayer(
                    None, locations[i], weights[i], False, True, von_papa=material.von_papa
                )
            )
            definition.elastic_tangent[54] += (5.0 / 6.0) * material.gmod * weights[i]
            definition.elastic_tangent[63] += (5.0 / 6.0) * material.gmod * weights[i]
    elif material.j2:
        ref j2 = material.j2.value()
        if j2.bulk <= 0.0 or j2.shear <= 0.0:
            abort("J2Plasticity requires positive elastic moduli")
        for i in range(len(locations)):
            definition.j2_layers.append(ShellNDLayer(j2, locations[i], weights[i], wrapped, False))
    elif material.type == "J2PlateFibre":
        for i in range(len(locations)):
            definition.j2_layers.append(
                ShellNDLayer(
                    None,
                    locations[i],
                    weights[i],
                    False,
                    False,
                    j2_fiber=material.j2_fiber,
                )
            )
    elif material.asd_concrete:
        for i in range(len(locations)):
            definition.j2_layers.append(
                ShellNDLayer(
                    None,
                    locations[i],
                    weights[i],
                    True,
                    False,
                    asd=material.asd_concrete,
                )
            )
    elif material.concrete_damage:
        for i in range(len(locations)):
            definition.j2_layers.append(
                ShellNDLayer(
                    None,
                    locations[i],
                    weights[i],
                    True,
                    False,
                    material.concrete_damage,
                )
            )
    elif material.type == "ElasticIsotropic":
        var shear = (5.0 / 6.0) * material.E / (2.0 * (1.0 + material.nu))
        for i in range(len(locations)):
            _add_elastic_plate(
                definition.elastic_tangent, material.E, material.nu, shear, weights[i], locations[i]
            )
    else:
        for i in range(len(locations)):
            _add_orthotropic_plate(
                definition.elastic_tangent,
                material.orthotropic,
                weights[i],
                locations[i],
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
    sec_def.thermal_shell = sec.thermal_shell
    var total_thickness = 0.0
    for i in range(sec.shell_layer_count):
        var layer = shell_layers[sec.shell_layer_offset + i]
        if layer.thickness < 0.0 or (layer.thickness == 0.0 and not sec.thermal_shell):
            abort("invalid LayeredShellSection layer thickness")
        total_thickness += layer.thickness

    sec_def.rebar_slot_by_layer.resize(sec.shell_layer_count, -1)
    sec_def.isotropic_by_layer.resize(sec.shell_layer_count, None)
    var curr_loc = 0.0
    if total_thickness <= 0.0:
        abort("LayeredShellSection total thickness must be positive")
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

        if sec.thermal_shell:
            if mat.type == "PlateRebarThermal":
                var base_index = mat.base_material
                if (
                    base_index < 0
                    or base_index >= len(uniaxial_def_by_id)
                    or uniaxial_def_by_id[base_index] < 0
                ):
                    abort("PlateRebarThermal requires a supported uniaxial constituent")
                var slot = len(sec_def.rebars)
                sec_def.rebar_slot_by_layer[i] = slot
                sec_def.rebars.append(
                    ShellRebarLayer(
                        uniaxial_def_by_id[base_index], mat.angle, weight, z, thermal=True
                    )
                )
                sec_def.j2_layers.append(
                    ShellNDLayer(None, z, weight, False, True, thermal_rebar_slot=slot)
                )
                sec_def.rho_area += materials_by_id[base_index].rho * weight
            elif mat.type == "PlateFromPlaneStressThermal":
                if mat.base_material < 0 or mat.base_material >= len(materials_by_id):
                    abort("PlateFromPlaneStressThermal base material not found")
                ref base = materials_by_id[mat.base_material]
                if base.type != "ElasticIsotropic":
                    abort(
                        "PlateFromPlaneStressThermal requires an elastic plane stress constituent"
                    )
                sec_def.j2_layers.append(
                    ShellNDLayer(
                        None,
                        z,
                        weight,
                        False,
                        False,
                        thermal=ThermalIsotropicDefinition(base.E, base.nu, base.rho, 0.0, 0),
                        thermal_plane_shear=mat.gmod,
                    )
                )
                sec_def.rho_area += base.rho * weight
            elif mat.type == "PlateFiberMaterialThermal":
                var base = elastic_plate_fiber_base(layer.material, materials_by_id)
                sec_def.j2_layers.append(
                    ShellNDLayer(base.j2, z, weight, True, False, thermal=base.thermal_isotropic)
                )
                sec_def.rho_area += base.rho * weight
            else:
                abort("unsupported LayeredShellThermal material " + mat.type)
            continue

        if mat.type == "PlateFromPlaneStress":
            if mat.base_material < 0 or mat.base_material >= len(materials_by_id):
                abort("PlateFromPlaneStress base material not found")
            var base_mat = materials_by_id[mat.base_material]
            if mat.von_papa:
                sec_def.j2_layers.append(
                    ShellNDLayer(None, z, weight, False, True, von_papa=mat.von_papa)
                )
                sec_def.elastic_tangent[54] += mat.gmod * weight
                sec_def.elastic_tangent[63] += mat.gmod * weight
                sec_def.rho_area += mat.rho * weight
                continue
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

        if mat.type == "J2PlateFibre":
            sec_def.j2_layers.append(
                ShellNDLayer(None, z, weight, False, False, j2_fiber=mat.j2_fiber)
            )
            sec_def.rho_area += mat.rho * weight
            continue

        if mat.j2:
            ref definition = mat.j2.value()
            if definition.bulk <= 0.0 or definition.shear <= 0.0:
                abort("J2Plasticity shell layers require positive elastic moduli")
            sec_def.j2_layers.append(ShellNDLayer(definition, z, weight, False, False))
            continue

        if mat.type in ["ElasticIsotropic", "PlateFiber", "PlateFiberMaterialThermal"]:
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
            if mat.type == "ElasticIsotropic" and not mat.isotropic_3d:
                sec_def.isotropic_by_layer[i] = ShellElasticIsotropicLayer(z, mat.E, mat.nu)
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
        if layer.thermal_rebar_slot >= 0:
            continue
        if layer.thermal:
            ref thermal = layer.thermal.value()
            var plane = thermal.modulus * layer.weight / (1.0 - thermal.poisson * thermal.poisson)
            membrane[0][0] += plane
            membrane[1][1] += plane
            membrane[1][0] += thermal.poisson * plane
            membrane[0][1] += thermal.poisson * plane
            membrane[2][2] += 0.5 * (1.0 - thermal.poisson) * plane
            continue
        if layer.von_papa:
            var reduced = layer.von_papa.value().tangent(SIMD[DType.float64, 4](0.0))
            for p in range(3):
                for q in range(3):
                    membrane[p][q] += reduced[3 * p + q] * layer.weight
            continue
        if layer.j2_fiber:
            var reduced = layer.j2_fiber.value().elastic_tangent()
            for p in range(3):
                for q in range(3):
                    membrane[p][q] += reduced[6 * p + q] * layer.weight
            continue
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
        if layer.thermal:
            var values = layer.thermal_membrane_tangent()
            for p in range(3):
                for q in range(3):
                    membrane[p][q] += weighted * values[3 * p + q]
        elif layer.axis >= 0:
            membrane[layer.axis][layer.axis] += weighted
        else:
            for p in range(3):
                for q in range(3):
                    membrane[p][q] += weighted * layer.direction[p] * layer.direction[q]

    var eigenvalues: List[Float64] = []
    var eigenvectors: List[List[Float64]] = []
    jacobi_symmetric_eigen(membrane, eigenvalues, eigenvectors)
    return min(eigenvalues[0], min(eigenvalues[1], eigenvalues[2]))


@always_inline
def _same_bits(a: Float64, b: Float64) -> Bool:
    return bitcast[DType.uint64](a) == bitcast[DType.uint64](b)


def _same_concrete(a: ConcreteSDef, b: ConcreteSDef) -> Bool:
    if not (
        _same_bits(a.E, b.E)
        and _same_bits(a.fc, b.fc)
        and _same_bits(a.ft, b.ft)
        and _same_bits(a.Ep, b.Ep)
        and _same_bits(a.inverse_modulus, b.inverse_modulus)
        and _same_bits(a.beta, b.beta)
    ):
        return False
    for k in range(9):
        if not _same_bits(a.initial_tangent[k], b.initial_tangent[k]):
            return False
    return True


def _set_batch_mode(mut sec_def: LayeredShellSectionDef):
    """Let the shell kernels update this section's layers for all Gauss points at once.

    `layered_shell_set_trial_batch` evaluates elastic, ConcreteS and rebar
    layers. ND layers and thermal sections keep the per-point path.
    """
    sec_def.batch = False
    sec_def.uniform_concrete = False
    if sec_def.thermal_shell or len(sec_def.j2_layers) > 0:
        return
    if len(sec_def.concretes) == 0 and len(sec_def.rebars) == 0:
        return
    for layer in sec_def.rebars:
        if layer.thermal:
            return
    var uniform = True
    for layer in sec_def.concretes:
        if not _same_concrete(layer.definition, sec_def.concretes[0].definition):
            uniform = False
    sec_def.batch = True
    sec_def.uniform_concrete = uniform


def layered_shell_runtime_alloc_instances(
    mut defs: List[LayeredShellSectionDef],
    instance_counts: List[Int],
    uniaxial_defs: List[UniMaterialDef],
    mut uniaxial_states: List[UniMaterialState],
    mut uniaxial_state_defs: List[Int],
    mut section_uniaxial_offsets: List[Int],
    mut rebars: ShellRebarBank,
) -> Bool:
    """Allocate every rebar point; `section_uniaxial_offsets` index `rebars`."""
    if len(instance_counts) != len(defs):
        abort("LayeredShellSection instance count mapping mismatch")

    section_uniaxial_offsets.resize(len(defs), 0)
    var used_nonelastic = False

    # Reserve up front: the lists would otherwise double past the model size.
    var point_count = 0
    var generic_count = 0
    for s in range(len(defs)):
        for layer in defs[s].rebars:
            point_count += instance_counts[s]
            if (
                0 <= layer.definition < len(uniaxial_defs)
                and shell_rebar_kind(uniaxial_defs[layer.definition], layer.thermal)
                == ShellRebarKind.Generic
            ):
                generic_count += instance_counts[s]
    reserve_huge(rebars.points, len(rebars.points) + point_count)
    reserve_huge(uniaxial_states, len(uniaxial_states) + generic_count)
    reserve_huge(uniaxial_state_defs, len(uniaxial_state_defs) + generic_count)

    for s in range(len(defs)):
        ref sec_def = defs[s]
        section_uniaxial_offsets[s] = len(rebars.points)
        _set_batch_mode(sec_def)
        for slot in range(len(sec_def.rebars)):
            var def_index = sec_def.rebars[slot].definition
            if def_index < 0 or def_index >= len(uniaxial_defs):
                abort("LayeredShellSection rebar material definition out of range")
        if instance_counts[s] > 0:
            sec_def.drill_stiffness = _initial_drill_stiffness(sec_def, uniaxial_defs)
            if len(sec_def.concretes) > 0 or len(sec_def.j2_layers) > 0:
                used_nonelastic = True

        var kinds: List[Int] = []
        var initial: List[ShellRebarPoint] = []
        for slot in range(len(sec_def.rebars)):
            ref layer = sec_def.rebars[slot]
            ref mat_def = uniaxial_defs[layer.definition]
            var kind = shell_rebar_kind(mat_def, layer.thermal)
            kinds.append(kind)
            initial.append(
                ShellRebarPoint(kind, UniMaterialState(mat_def)) if kind
                != ShellRebarKind.Generic else ShellRebarPoint(-1)
            )
            if instance_counts[s] > 0 and not uni_mat_is_elastic(mat_def):
                used_nonelastic = True
        for _ in range(instance_counts[s]):
            for slot in range(len(sec_def.rebars)):
                if kinds[slot] != ShellRebarKind.Generic:
                    rebars.points.append(initial[slot])
                    rebars.compact_count += 1
                    continue
                var def_index = sec_def.rebars[slot].definition
                rebars.points.append(ShellRebarPoint(len(uniaxial_states)))
                uniaxial_states.append(UniMaterialState(uniaxial_defs[def_index]))
                uniaxial_state_defs.append(def_index)
    return used_nonelastic


def apply_layered_shell_temperature(
    definition: LayeredShellSectionDef,
    mut states: List[ShellNDLayerState],
    offset: Int,
    profile: ThermalProfile2d,
    uniaxial_defs: List[UniMaterialDef],
    mut tangent: Float64,
    mut elongation: Float64,
    dt: Float64,
):
    var plate = definition.thermal_plate_thickness
    var force = 0.0
    var moment = 0.0
    var temperature = 0.0
    var bottom_modulus = 0.0
    for i in range(len(definition.j2_layers)):
        ref layer = definition.j2_layers[i]
        ref state = states[offset + i].thermal.value()
        if plate > 0.0:
            if abs(profile.locations[0]) <= 1e-10 and abs(profile.locations[8]) <= 1e-10:
                temperature = 0.0
            elif layer.z == profile.locations[0]:
                temperature = profile.temperatures[0]
            elif profile.locations[0] < layer.z <= profile.locations[8]:
                temperature = profile.temperature_at(layer.z)
        else:
            temperature = profile.temperature_at(layer.z)
        state.temperature = temperature
        if layer.thermal_rebar_slot >= 0:
            ref rebar = definition.rebars[layer.thermal_rebar_slot]
            ref material = uniaxial_defs[rebar.definition]
            tangent = 0.0
            elongation = 0.0
            if material.mat_type == UniMaterialTypeTag.Steel01Thermal:
                var properties = steel01_thermal_properties(material, temperature)
                tangent = properties.modulus
                elongation = properties.elongation
            elif material.mat_type == UniMaterialTypeTag.ElasticThermal:
                var factor = 1.0
                elongation = thermoelastic_elongation(
                    temperature, material.p1, Int(material.p4), factor
                )
                if material.p4 == 0.0:
                    tangent = material.p0
            state.modulus = tangent
        elif states[offset + i].thermal_j2:
            ref layer_state = states[offset + i]
            ref material = layer_state.thermal_j2.value()
            var response = thermal_j2_properties(
                layer.definition.value(), material, temperature, state.elongation
            )
            tangent = response[0]
            elongation = response[1]
            state.modulus = tangent
            var trial = j2_trial[True](
                material, layer_state.j2.committed, layer_state.out_of_plane_strain, dt
            )
            condense_j2_tangent(trial.tangent, True)
            layer_state.thermal_j2_tangent = trial.tangent.copy()
            layer_state.j2.trial = trial.history
            layer_state.j2.trial_stress = trial.stress.copy()
        elif not layer.thermal_plane_shear:
            var response = layer.thermal.value().properties(
                temperature, state.modulus, state.elongation
            )
            tangent = response[0]
            elongation = response[1]
            state.modulus = tangent
        state.elongation = elongation
        if i == 0:
            bottom_modulus = tangent
        force += elongation * layer.weight * tangent
        moment += layer.z * layer.weight * elongation * tangent
    ref first = states[offset]
    if not first.thermal_point:
        first.thermal_point = ThermalShellPointState(0.0, 0.0, 0.0, 0.0, 0, 0.0)
    ref point = first.thermal_point.value()
    if plate > 0.0:
        var stiffness = abs(bottom_modulus) * 12.0e-6
        force = stiffness * plate * abs(profile.temperatures[0] + profile.temperatures[8]) / 2.0
        moment = (
            abs(profile.temperatures[0] - profile.temperatures[8])
            * stiffness
            * plate
            * plate
            / 12.0
            / 0.7
        )
        point.force_increment = force
        point.moment_increment = moment
    else:
        point.force_increment = force - point.force
        point.moment_increment = moment - point.moment
    point.force = force
    point.moment = moment
    point.corrections_remaining = 2


@fieldwise_init
struct ShellConcreteStates(ImplicitlyCopyable):
    """Two effective-stress/crack banks per layer, two deformation banks per Gauss point.

    The low selector bit identifies the committed bank. Bit 1 says the other
    bank contains a later trial. Bit 2 marks the initial zero layer strains.
    A failed step leaves both banks alone, as ConcreteS retains its trial
    crack strain across revert.
    """

    # Each bank holds the eight section deformation components or the three
    # effective stresses and one crack strain of a single concrete layer.
    comptime DEFORMATION_BANK_WIDTH = 8
    comptime HISTORY_BANK_WIDTH = 4
    comptime DEFORMATION_WIDTH = 2 * Self.DEFORMATION_BANK_WIDTH
    comptime HISTORY_WIDTH = 2 * Self.HISTORY_BANK_WIDTH
    comptime BANK_BIT = UInt8(1)
    comptime TRIAL_BIT = UInt8(2)
    comptime INITIAL_BIT = UInt8(4)

    var selectors: Pointer[UInt8, MutUntrackedOrigin]
    var deformation: Pointer[Float64, MutUntrackedOrigin]
    var history: Pointer[Float64, MutUntrackedOrigin]

    @staticmethod
    def dangling() -> Self:
        return Self(
            Pointer[UInt8, MutUntrackedOrigin].unsafe_dangling(),
            Pointer[Float64, MutUntrackedOrigin].unsafe_dangling(),
            Pointer[Float64, MutUntrackedOrigin].unsafe_dangling(),
        )

    @always_inline
    def unsafe_offset(self, gp: Int, layer: Int) -> Self:
        return Self(
            self.selectors.unsafe_offset(gp),
            self.deformation.unsafe_offset(Self.DEFORMATION_WIDTH * gp),
            self.history.unsafe_offset(Self.HISTORY_WIDTH * layer),
        )

    @always_inline
    def write_trial_deformation(self, gp: Int, strain: Pointer[Float64, _]):
        var selector = self.selectors[unsafe_offset=gp]
        var trial = Int((selector ^ Self.BANK_BIT) & Self.BANK_BIT)
        self.deformation.unsafe_store(
            Self.DEFORMATION_WIDTH * gp + Self.DEFORMATION_BANK_WIDTH * trial,
            strain.unsafe_load[width=Self.DEFORMATION_BANK_WIDTH](),
        )
        self.selectors[unsafe_offset=gp] = selector | Self.TRIAL_BIT

    @staticmethod
    def commit(mut selectors: List[UInt8]):
        """Promote only points that received a trial since the previous commit."""
        for gp in range(len(selectors)):
            var selector = selectors[gp]
            if selector & Self.TRIAL_BIT != 0:
                selectors[gp] = (selector ^ Self.BANK_BIT) & Self.BANK_BIT

    def unpack_point(self, sec_def: LayeredShellSectionDef, gp: Int) -> List[ConcreteSState]:
        var count = len(sec_def.concretes)
        var states = List[ConcreteSState](capacity=count)
        var selector = self.selectors[unsafe_offset=gp]
        var committed = Int(selector & Self.BANK_BIT)
        var previous = committed ^ Int(selector & Self.TRIAL_BIT != 0)
        var strain = self.deformation.unsafe_offset(
            Self.DEFORMATION_WIDTH * gp + Self.DEFORMATION_BANK_WIDTH * committed
        )
        for slot in range(count):
            var history = self.history.unsafe_offset(Self.HISTORY_WIDTH * (gp * count + slot))
            var z = sec_def.concretes[slot].z
            var state = ConcreteSState()
            for i in range(3):
                if selector & Self.INITIAL_BIT == 0:
                    state.strain_c[i] = strain[unsafe_offset=i] - z * strain[unsafe_offset=i + 3]
                state.effective_stress_c[i] = history[
                    unsafe_offset=Self.HISTORY_BANK_WIDTH * committed + i
                ]
            state.crack_strain_c = history[unsafe_offset=Self.HISTORY_BANK_WIDTH * committed + 3]
            state.crack_strain_t = history[unsafe_offset=Self.HISTORY_BANK_WIDTH * previous + 3]
            states.append(state)
        return states^

    def pack_point(self, gp: Int, states: List[ConcreteSState], strain: Pointer[Float64, _]):
        var selector = self.selectors[unsafe_offset=gp]
        var trial = Int((selector ^ Self.BANK_BIT) & Self.BANK_BIT)
        var first = Self.HISTORY_WIDTH * gp * len(states) + Self.HISTORY_BANK_WIDTH * trial
        for slot in range(len(states)):
            ref state = states[slot]
            self.history.unsafe_store(
                first + Self.HISTORY_WIDTH * slot,
                SIMD[DType.float64, 4](
                    state.effective_stress_t[0],
                    state.effective_stress_t[1],
                    state.effective_stress_t[2],
                    state.crack_strain_t,
                ),
            )
        self.write_trial_deformation(gp, strain)


def layered_shell_set_trial_from_offset[
    tangent: Bool
](
    sec_def: LayeredShellSectionDef,
    definitions: Pointer[UniMaterialDef, _],
    states: ShellRebarStates,
    concrete_states: MutPointer[ConcreteSState, _],
    j2_states: MutPointer[ShellNDLayerState, _],
    strain: Pointer[Float64, _],
    stress: MutPointer[Float64, _],
    d: MutPointer[Float64, _],
    dt: Float64 = 0.0,
    use_trial_stress: Bool = False,
    thermal_recording: Bool = False,
    update_thermal_trial: Bool = False,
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

    var thermal_force_correction = False
    if sec_def.thermal_shell and not thermal_recording:
        if not j2_states[].thermal_point:
            j2_states[].thermal_point = ThermalShellPointState(0.0, 0.0, 0.0, 0.0, 0, 0.0)
        if j2_states[].thermal_point:
            ref point = j2_states[].thermal_point.value()
            thermal_force_correction = point.corrections_remaining > 0
            if thermal_force_correction:
                # A combined assembly represents OpenSees' separate residual and tangent calls.
                point.corrections_remaining = max(
                    0, point.corrections_remaining - (2 if tangent else 1)
                )
                stress[unsafe_offset=0] -= point.force_increment
                stress[unsafe_offset=1] -= point.force_increment
                stress[unsafe_offset=3] -= point.moment_increment
                stress[unsafe_offset=4] -= point.moment_increment
            if not thermal_force_correction or update_thermal_trial:
                point.strain = eps

    for slot in range(len(sec_def.j2_layers)):
        ref layer = sec_def.j2_layers.unsafe_ptr()[unsafe_offset=slot]
        ref state = j2_states[unsafe_offset=slot]
        var z = layer.z
        var material_tangent = J2Tangent(fill=0.0)
        var material_stress: J2Vector
        if layer.thermal_rebar_slot >= 0:
            ref rebar = sec_def.rebars.unsafe_ptr()[unsafe_offset=layer.thermal_rebar_slot]
            ref rebar_state = states.generic[
                unsafe_offset=states.generic_index(layer.thermal_rebar_slot)
            ]
            ref definition = definitions[unsafe_offset=rebar.definition]
            ref thermal = state.thermal.value()
            if (not thermal_force_correction or update_thermal_trial) and not thermal_recording:
                var axial_strain = (
                    (eps[0] - z * eps[3] - thermal.elongation) * rebar.direction[0]
                    + (eps[1] - z * eps[4] - thermal.elongation) * rebar.direction[1]
                    + (eps[2] - z * eps[5]) * rebar.direction[2]
                )
                if definition.mat_type == UniMaterialTypeTag.Steel01Thermal:
                    steel01_thermal_set_trial(
                        definition,
                        rebar_state,
                        axial_strain + thermal.elongation,
                        thermal.temperature,
                    )
                elif definition.mat_type == UniMaterialTypeTag.ElasticThermal:
                    elastic_thermal_set_trial(
                        definition,
                        rebar_state,
                        axial_strain + thermal.elongation,
                        thermal.temperature,
                    )
                else:
                    uniaxial_set_trial_strain(definition, rebar_state, axial_strain)
            material_stress = J2Vector(fill=0.0)
            var components = [0, 1, 3]
            for i in range(3):
                material_stress[components[i]] = rebar_state.sig_t * rebar.direction[i]
            comptime if tangent:
                var values = rebar.thermal_membrane_tangent()
                for i in range(3):
                    for j in range(3):
                        material_tangent[6 * components[i] + components[j]] = (
                            rebar_state.tangent_t * values[3 * i + j]
                        )
        elif state.thermal_j2:
            if (not thermal_force_correction or update_thermal_trial) and not thermal_recording:
                var elongation = state.thermal.value().elongation
                var mechanical: J2Vector = [
                    eps[0] - z * eps[3] - elongation,
                    eps[1] - z * eps[4] - elongation,
                    state.j2.thickness_strain,
                    eps[2] - z * eps[5],
                    sec_def.shear_scale * eps[7],
                    sec_def.shear_scale * eps[6],
                ]
                var trial = thermal_j2_plate_trial(
                    state.thermal_j2.value(), state.j2.committed, mechanical, dt
                )
                state.j2.thickness_strain = mechanical[2]
                state.out_of_plane_strain = trial.strain.copy()
                state.thermal_j2_tangent = trial.tangent.copy()
                state.j2.trial = trial.history
                state.j2.trial_stress = trial.stress.copy()
            material_stress = state.j2.trial_stress.copy()
            comptime if tangent:
                material_tangent = state.thermal_j2_tangent.value().copy()
        elif layer.thermal:
            ref thermal = state.thermal.value()
            var nu = layer.thermal.value().poisson
            var plane = thermal.modulus / (1.0 - nu * nu)
            var shear = thermal.modulus / (2.0 * (1.0 + nu))
            var transverse_shear = layer.thermal_plane_shear.or_else(shear)
            if (not thermal_force_correction or update_thermal_trial) and not thermal_recording:
                state.out_of_plane_strain[0] = eps[0] - z * eps[3] - thermal.elongation
                state.out_of_plane_strain[1] = eps[1] - z * eps[4] - thermal.elongation
                state.out_of_plane_strain[3] = eps[2] - z * eps[5]
                state.out_of_plane_strain[4] = sec_def.shear_scale * eps[7]
                state.out_of_plane_strain[5] = sec_def.shear_scale * eps[6]
            ref mechanical = state.out_of_plane_strain
            material_stress = [
                plane * (mechanical[0] + nu * mechanical[1]),
                plane * (mechanical[1] + nu * mechanical[0]),
                0.0,
                shear * mechanical[3],
                transverse_shear * mechanical[4],
                transverse_shear * mechanical[5],
            ]
            comptime if tangent:
                material_tangent[0] = plane
                material_tangent[1] = plane * nu
                material_tangent[6] = plane * nu
                material_tangent[7] = plane
                material_tangent[21] = shear
                material_tangent[28] = transverse_shear
                material_tangent[35] = transverse_shear
        elif layer.von_papa:
            ref point = state.von_papa[0]
            point.state.strain = SIMD[DType.float64, 4](
                eps[0] - z * eps[3], eps[1] - z * eps[4], eps[2] - z * eps[5], 0.0
            )
            var stress = point.state.stress(point.definition)
            material_stress = [stress[0], stress[1], 0.0, stress[2], 0.0, 0.0]
            comptime if tangent:
                var plane = point.definition.tangent(point.state.damage)
                var active = [0, 1, 3]
                for p in range(3):
                    for q in range(3):
                        material_tangent[6 * active[p] + active[q]] = plane[3 * p + q]
        elif layer.asd or layer.damage:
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
        elif layer.j2_fiber:
            ref j2 = state.j2
            var strain_5d: J2Vector = [
                eps[0] - z * eps[3],
                eps[1] - z * eps[4],
                eps[2] - z * eps[5],
                sec_def.shear_scale * eps[7],
                sec_def.shear_scale * eps[6],
                0.0,
            ]
            var trial = j2_fiber_trial(layer.j2_fiber.value(), j2.committed, j2.trial, strain_5d)
            j2.trial = trial.history
            material_stress = J2Vector(fill=0.0)
            var active = [0, 1, 3, 4, 5]
            for p in range(5):
                material_stress[active[p]] = trial.stress[p]
                for q in range(5):
                    material_tangent[6 * active[p] + active[q]] = trial.tangent[6 * p + q]
            j2.trial_stress = material_stress.copy()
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
        if layer.thermal:
            continue
        ref definition = definitions[unsafe_offset=layer.definition]
        var axis = layer.axis
        if axis >= 0:
            var moment = axis + 3
            var axial_strain = strain[unsafe_offset=axis] - layer.z * strain[unsafe_offset=moment]
            var response = states.set_trial(definition, slot, axial_strain)
            stress[unsafe_offset=axis] += response[0] * layer.weight
            stress[unsafe_offset=moment] += response[0] * layer.moment_weight

            comptime if tangent:
                var axial_tangent = response[1]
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
            var response = states.set_trial(definition, slot, axial_strain)
            var resultant = Pointer(to=layer.resultant[0]).unsafe_load[width=8]()
            stress.unsafe_store(0, stress.unsafe_load[width=8]() + response[0] * resultant)

            comptime if tangent:
                var contribution = Pointer(to=layer.tangent[0])

                comptime for i in range(6):
                    var row = d.unsafe_load[width=8](i * 8)
                    d.unsafe_store(
                        i * 8, row + response[1] * contribution.unsafe_load[width=8](i * 8)
                    )
