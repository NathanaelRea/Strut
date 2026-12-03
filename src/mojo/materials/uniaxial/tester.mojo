from materials.uniaxial.concrete02_thermal import concrete_ec_thermal_set_trial
from std.collections import Dict
from materials.uniaxial.core import (
    UniMaterialDef,
    UniMaterialState,
    UniMaterialDefinition,
    UniMaterialPointState,
)
from tag_types import UniMaterialTypeTag
from materials.uniaxial.thermal_steel import thermal_steel_set_trial
from materials.uniaxial.ops import (
    uniaxial_set_trial_strain_rate,
    uniaxial_commit,
    uniaxial_set_trial_strain_steel01,
    _composite_damping_tangent,
)
from solver.run_case.input_types import MaterialInput
from solver.run_case.loader import material_for_testing


def initialize_damping(material: UniMaterialDefinition, mut point: UniMaterialPointState):
    if material.mat_type in [
        UniMaterialTypeTag.Elastic,
        UniMaterialTypeTag.ElasticPowerFunc,
        UniMaterialTypeTag.Elastic2,
    ]:
        point.damping_tangent = material.p1
    if material.mat_type == UniMaterialTypeTag.Viscous:
        point.damping_tangent = material.p0


@fieldwise_init
struct TestedMaterial(ImplicitlyCopyable, Movable):
    var definition: UniMaterialDef
    var state: UniMaterialState


struct UniaxialTester:
    var enabled: Bool
    var commit_interval: Int
    var count: Int
    var selected: Optional[Int]
    var points: Dict[Int, TestedMaterial]

    def __init__(out self):
        self.enabled = False
        self.commit_interval = 1
        self.count = 1
        self.selected = None
        self.points = {}

    def select(mut self, tag: Int, materials: List[MaterialInput], keep: Bool = False) raises:
        self.selected = None
        self.count = 1
        if not keep:
            self.points.clear()
        if tag not in self.points:
            var definition = material_for_testing(materials, tag)
            var state = UniMaterialState(definition)
            initialize_damping(definition, state)
            if definition.components:
                ref components = definition.components.value()[]
                ref states = state.components.value()
                for i in range(len(components) - 1, -1, -1):
                    ref child = components[i]
                    if child.descendants == 0:
                        initialize_damping(child.definition, states[i])
                    else:
                        states[i].damping_tangent = _composite_damping_tangent(
                            child.definition.mat_type,
                            components,
                            states,
                            i + 1,
                            i + 1 + child.descendants,
                        )
                state.damping_tangent = _composite_damping_tangent(
                    definition.mat_type, components, states, 0, len(components)
                )
            self.points[tag] = TestedMaterial(definition^, state^)
        self.selected = tag

    def strain(
        mut self, value: Float64, rate: Float64, temperature: Optional[Float64] = None
    ) raises:
        if not self.selected:
            return
        ref point = self.points[self.selected.value()]
        if point.definition.mat_type == UniMaterialTypeTag.Steel01Thermal:
            # The two-argument call is a no-op. The thermal overload uses current
            # material properties, which the tester has not reduced with ElongTangent.
            if temperature:
                uniaxial_set_trial_strain_steel01(point.definition, point.state, value)
        elif len(point.state.thermal_steel):
            if temperature:
                thermal_steel_set_trial(
                    point.definition,
                    point.state,
                    value,
                    temperature.value(),
                    update_properties=False,
                )
        elif point.definition.mat_type == UniMaterialTypeTag.ConcreteECThermal:
            if temperature:
                concrete_ec_thermal_set_trial(
                    point.definition,
                    point.state,
                    value,
                    temperature.value(),
                    update_properties=False,
                )
        elif point.definition.mat_type == UniMaterialTypeTag.Viscous:
            point.state.eps_t = value
            point.state.sig_t = point.definition.p0 * rate
        else:
            uniaxial_set_trial_strain_rate(point.definition, point.state, value, rate, 0.0)
        if self.count == self.commit_interval:
            uniaxial_commit(point.state)
            self.count = 1
        else:
            self.count += 1

    def response(self, kind: String) raises -> Float64:
        if not self.selected:
            raise Error("no active uniaxial material")
        ref point = self.points[self.selected.value()]
        if kind == "getStrain":
            return point.state.eps_t
        if kind in ["getStress", "stressUniaxialTest"]:
            return point.state.sig_t
        if kind == "getDampTangent":
            return point.state.damping_tangent
        return point.state.tangent_t


def uniaxial_tester_commands() -> List[String]:
    return ["uniaxialTest", "strainUniaxialTest", "stressUniaxialTest", "tangUniaxialTest"]
