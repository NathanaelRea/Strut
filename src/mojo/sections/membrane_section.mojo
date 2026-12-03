"""Three-component membrane force resultants for the MEFI element."""

from std.collections import Array
from std.os import abort
from materials import UniMaterialDef, UniMaterialState
from materials.concrete_s import ConcreteSDef, ConcreteSState
from materials.rotating_membrane import RotatingMembranePoint
from materials.rc_plane_stress import RCPlaneStressPoint
from materials.uniaxial.steel_z01 import SteelZ01Definition
from materials.uniaxial.core import concrete_z01_parameters, steel_z01_parameters
from tag_types import UniMaterialTypeTag
from sections.shell_layered import (
    LayeredShellSectionDef,
    ShellNDLayer,
    ShellNDLayerState,
    ShellConcreteLayer,
    _add_elastic_plate,
    _add_orthotropic_plate,
    layered_shell_set_trial_from_offset,
)
from solver.run_case.input_types import SectionInput, ShellLayerInput, MaterialInput

comptime MembraneVector = SIMD[DType.float64, 4]
comptime MembraneTangent = Array[Float64, 9]


struct MembraneSection(ImplicitlyCopyable, Movable):
    var definition: LayeredShellSectionDef
    var nd_states: List[ShellNDLayerState]
    var concrete_states: List[ConcreteSState]
    var rotating_points: List[RotatingMembranePoint]
    var rc_plane_stress: List[RCPlaneStressPoint]
    var initial: MembraneTangent
    var trial_strain: MembraneVector
    var trial_stress: MembraneVector
    var committed_strain: MembraneVector
    var committed_stress: MembraneVector

    def __init__(
        out self,
        var definition: LayeredShellSectionDef,
        var rotating_points: List[RotatingMembranePoint],
        var rc_plane_stress: List[RCPlaneStressPoint] = [],
    ):
        self.definition = definition^
        self.nd_states = []
        self.concrete_states = []
        self.rotating_points = []
        self.rc_plane_stress = []
        for layer in self.definition.j2_layers:
            self.nd_states.append(ShellNDLayerState(layer, 0.0))
        self.concrete_states.resize(len(self.definition.concretes), ConcreteSState())
        self.initial = MembraneTangent(fill=0.0)
        self.trial_strain = MembraneVector(0.0)
        self.trial_stress = MembraneVector(0.0)
        self.committed_strain = MembraneVector(0.0)
        self.committed_stress = MembraneVector(0.0)
        var response = self.evaluate(MembraneVector(0.0))
        self.initial = response[1].copy()
        self.revert()
        self.rotating_points = rotating_points^
        self.rc_plane_stress = rc_plane_stress^
        for point in self.rotating_points:
            var initial = point.initial()
            for i in range(9):
                self.initial[i] += point.weight * initial[i]

    def __init__(out self, *, copy: Self):
        self.definition = copy.definition
        self.nd_states = copy.nd_states.copy()
        self.concrete_states = copy.concrete_states.copy()
        self.rotating_points = copy.rotating_points.copy()
        self.rc_plane_stress = copy.rc_plane_stress.copy()
        self.initial = copy.initial.copy()
        self.trial_strain = copy.trial_strain
        self.trial_stress = copy.trial_stress
        self.committed_strain = copy.committed_strain
        self.committed_stress = copy.committed_stress

    def update_von_papa(mut self, name: String, value: Float64):
        for i in range(len(self.nd_states)):
            ref points = self.nd_states[i].von_papa
            if len(points) > 0:
                points[0].update(name, value)

    def density(self) -> Float64:
        return self.definition.rho_area

    def initial_tangent(self) -> MembraneTangent:
        return self.initial.copy()

    def evaluate(
        mut self, strain: MembraneVector, dt: Float64 = 0.0
    ) -> Tuple[MembraneVector, MembraneTangent]:
        var deformation = Array[Float64, 8](fill=0.0)
        var stress = Array[Float64, 8](fill=0.0)
        var tangent = Array[Float64, 64](fill=0.0)
        for i in range(3):
            deformation[i] = strain[i]
        # The membrane law uses the in-plane block of the layered section. It
        # has no uniaxial rebar slots and every layer is at zero curvature.
        var defs = List[UniMaterialDef]()
        var states = List[UniMaterialState]()
        layered_shell_set_trial_from_offset[True](
            self.definition,
            defs.unsafe_ptr(),
            states.unsafe_ptr(),
            self.concrete_states.unsafe_ptr(),
            self.nd_states.unsafe_ptr(),
            Pointer(to=deformation[0]),
            Pointer(to=stress[0]),
            Pointer(to=tangent[0]),
            dt,
        )
        var reduced = MembraneTangent(fill=0.0)
        for i in range(3):
            for j in range(3):
                reduced[3 * i + j] = tangent[8 * i + j]
        var resultant = MembraneVector(stress[0], stress[1], stress[2], 0.0)
        for i in range(len(self.rotating_points)):
            ref point = self.rotating_points[i]
            var layer_tangent = MembraneTangent(fill=0.0)
            resultant += point.weight * point.trial(strain, layer_tangent)
            for j in range(9):
                reduced[j] += point.weight * layer_tangent[j]
        for i in range(len(self.rc_plane_stress)):
            ref point = self.rc_plane_stress[i]
            point.evaluate(strain)
            resultant += point.weight * point.stress
            for j in range(9):
                reduced[j] += point.weight * point.tangent[j]
        self.trial_strain = strain
        self.trial_stress = resultant
        return (resultant, reduced^)

    def commit(mut self):
        self.committed_strain = self.trial_strain
        self.committed_stress = self.trial_stress
        for i in range(len(self.rotating_points)):
            self.rotating_points[i].commit()
        for i in range(len(self.rc_plane_stress)):
            self.rc_plane_stress[i].commit()
        for i in range(len(self.nd_states)):
            self.nd_states[i].commit()
        for i in range(len(self.concrete_states)):
            self.concrete_states[i].commit()

    def revert(mut self):
        self.trial_strain = self.committed_strain
        self.trial_stress = self.committed_stress
        for i in range(len(self.rotating_points)):
            self.rotating_points[i].revert()
        for i in range(len(self.rc_plane_stress)):
            self.rc_plane_stress[i].revert()
        for i in range(len(self.nd_states)):
            self.nd_states[i].revert_trial()
        for i in range(len(self.concrete_states)):
            ref state = self.concrete_states[i]
            state.strain_t = state.strain_c
            state.effective_stress_t = state.effective_stress_c
            state.crack_strain_t = state.crack_strain_c


def _expand_plane_stress_layer(
    layer: ShellLayerInput,
    materials: List[MaterialInput],
    depth: Int,
    mut expanded: List[ShellLayerInput],
):
    if layer.material < 0 or layer.material >= len(materials):
        abort("membrane layer material not found")
    if depth >= len(materials):
        abort("cyclic PlaneStressLayeredMaterial reference")
    ref children = materials[layer.material].plane_stress_layers
    if len(children) == 0:
        expanded.append(layer)
        return
    var start = len(expanded)
    for material in children:
        var child = material
        if child.material < 0 or child.material >= len(materials):
            abort("plane stress layer material not found")
        if len(materials[child.material].plane_stress_layers) > 0:
            # OpenSees clears the shared stress and tangent when evaluating a
            # nested wrapper, then adds that wrapper's result to itself.
            for i in range(start, len(expanded)):
                expanded[i].thickness = 0.0
            child.thickness += 1.0
        child.thickness *= layer.thickness
        child.reinforcement = layer.reinforcement
        _expand_plane_stress_layer(child, materials, depth + 1, expanded)


def _plane_stress_layer_density(tag: Int, materials: List[MaterialInput], depth: Int) -> Float64:
    if tag < 0 or tag >= len(materials):
        abort("plane stress layer material not found")
    if depth >= len(materials):
        abort("cyclic plane stress material reference")
    ref material = materials[tag]
    if material.type == "PlaneStress":
        return _plane_stress_layer_density(material.base_material, materials, depth + 1)
    if len(material.plane_stress_layers) == 0:
        return material.rho
    var density = 0.0
    for layer in material.plane_stress_layers:
        density += layer.thickness * _plane_stress_layer_density(
            layer.material, materials, depth + 1
        )
    return density


def make_layered_plane_stress_material(
    tag: Int,
    materials: List[MaterialInput],
    uniaxial_defs: List[UniMaterialDef],
    uniaxial_def_by_id: List[Int],
) -> MembraneSection:
    var section = SectionInput()
    section.type = "LayeredMembraneSection"
    section.shell_layer_count = 1
    var material = ShellLayerInput()
    material.material = tag
    material.thickness = 1.0
    return make_membrane_section(section, [material], materials, uniaxial_defs, uniaxial_def_by_id)


def make_membrane_section(
    section: SectionInput,
    layers: List[ShellLayerInput],
    materials_by_id: List[MaterialInput],
    uniaxial_defs: List[UniMaterialDef],
    uniaxial_def_by_id: List[Int],
) -> MembraneSection:
    var definition = LayeredShellSectionDef()
    var rotating_points: List[RotatingMembranePoint] = []
    var rc_plane_stress: List[RCPlaneStressPoint] = []
    if section.type == "ElasticMembraneSection":
        _add_elastic_plate(definition.elastic_tangent, section.E, section.nu, 0.0, section.h, 0.0)
        # ElasticMembraneSection::getCopy passes areal density to its constructor.
        definition.rho_area = section.rho * section.h * section.h
    elif section.type in ["LayeredMembraneSection", "ReinforcedConcreteLayeredMembraneSection"]:
        var expanded: List[ShellLayerInput] = []
        for i in range(section.shell_layer_count):
            ref layer = layers[section.shell_layer_offset + i]
            if not layer.reinforcement:
                definition.rho_area += layer.thickness * _plane_stress_layer_density(
                    layer.material, materials_by_id, 0
                )
            _expand_plane_stress_layer(layer, materials_by_id, 0, expanded)
        for layer in expanded:
            ref material = materials_by_id[layer.material]
            var wrapped = material.type == "PlaneStress"
            var base_id = material.base_material if wrapped else layer.material
            ref base = materials_by_id[base_id]
            var h = layer.thickness
            if base.type == "ElasticIsotropic":
                _add_elastic_plate(definition.elastic_tangent, base.E, base.nu, 0.0, h, 0.0)
            elif base.type == "ElasticOrthotropic":
                _add_orthotropic_plate(
                    definition.elastic_tangent, base.orthotropic, h, 0.0, 0.0, 0.0
                )
            elif base.type == "PlaneStressRebarMaterial":
                var tag = base.base_material
                if tag < 0 or uniaxial_def_by_id[tag] < 0:
                    abort(base.type + " requires a supported uniaxial base material")
                ref uniaxial = uniaxial_defs[uniaxial_def_by_id[tag]]
                rotating_points.append(
                    RotatingMembranePoint(uniaxial, uniaxial, h, None, None, base.angle)
                )
            elif base.smeared_steel or base.rotating_concrete:
                var primary: Int
                var secondary: Int
                if base.smeared_steel:
                    primary = base.smeared_steel.value().steel1
                    secondary = base.smeared_steel.value().steel2
                else:
                    primary = base.rotating_concrete.value().concrete
                    secondary = primary
                if (
                    primary < 0
                    or secondary < 0
                    or uniaxial_def_by_id[primary] < 0
                    or uniaxial_def_by_id[secondary] < 0
                ):
                    abort(base.type + " requires a supported uniaxial base material")
                rotating_points.append(
                    RotatingMembranePoint(
                        uniaxial_defs[uniaxial_def_by_id[primary]],
                        uniaxial_defs[uniaxial_def_by_id[secondary]],
                        h,
                        base.smeared_steel,
                        base.rotating_concrete,
                    )
                )
            elif base.rc_plane_stress:
                ref input = base.rc_plane_stress.value()
                var steel_defs: List[SteelZ01Definition] = []
                for layer in input.reinforcement:
                    var index = _rc_constituent(uniaxial_def_by_id, layer.material)
                    ref steel = uniaxial_defs[index]
                    if steel.mat_type not in [
                        UniMaterialTypeTag.SteelZ01,
                        UniMaterialTypeTag.TendonL01,
                    ]:
                        abort(base.type + " requires SteelZ01 or TendonL01 reinforcement")
                    steel_defs.append(steel_z01_parameters(steel))
                var first = _rc_constituent(uniaxial_def_by_id, input.concrete1)
                var second = _rc_constituent(uniaxial_def_by_id, input.concrete2)
                for index in [first, second]:
                    if uniaxial_defs[index].mat_type not in [
                        UniMaterialTypeTag.ConcreteZ01,
                        UniMaterialTypeTag.ConcreteL01,
                    ]:
                        abort(base.type + " requires ConcreteZ01 or ConcreteL01 concrete")
                rc_plane_stress.append(
                    RCPlaneStressPoint(
                        input,
                        h,
                        concrete_z01_parameters(uniaxial_defs[first]),
                        concrete_z01_parameters(uniaxial_defs[second]),
                        steel_defs^,
                    )
                )
            elif base.von_papa and base.type == "InitStressNDMaterial":
                definition.j2_layers.append(
                    ShellNDLayer(None, 0.0, h, False, True, von_papa=base.von_papa)
                )
            elif base.j2:
                definition.j2_layers.append(ShellNDLayer(base.j2, 0.0, h, wrapped, True))
            elif base.type == "ConcreteS":
                definition.concretes.append(
                    ShellConcreteLayer(
                        ConcreteSDef(base.E, base.nu, base.fc, base.ft, base.Es), 0.0, h
                    )
                )
            elif base.concrete_damage:
                definition.j2_layers.append(
                    ShellNDLayer(None, 0.0, h, wrapped, True, base.concrete_damage, not wrapped)
                )
            elif wrapped and base.asd_concrete:
                definition.j2_layers.append(
                    ShellNDLayer(None, 0.0, h, True, True, asd=base.asd_concrete)
                )
            else:
                abort("LayeredMembraneSection unsupported plane stress material " + base.type)
    else:
        abort("MEFI requires a membrane section")
    return MembraneSection(definition^, rotating_points^, rc_plane_stress^)


def _rc_constituent(by_tag: List[Int], tag: Int) -> Int:
    if tag < 0 or tag >= len(by_tag) or by_tag[tag] < 0:
        abort("reinforced concrete plane-stress constituent not found")
    return by_tag[tag]
