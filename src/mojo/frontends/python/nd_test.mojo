from std.math import isfinite
from std.utils import StaticTuple
from elements.continuum import isotropic_continuum_tangent
from engine_api.builder.parameters import update_material_stage
from engine_api.case_builder import CaseBuilder
from frontends.opensees.args import expect, require
from frontends.opensees.reply import Reply
from frontends.opensees.value_args import ValueArgs
from materials.multi_yield import SoilVector
from materials.pressure_independ_multi_yield import PressureIndependMultiYieldState


struct NDTestPoint(Copyable, Movable):
    var strain: SoilVector
    var pimy: Optional[PressureIndependMultiYieldState]

    def __init__(out self):
        self.strain = SoilVector(fill=0.0)
        self.pimy = None


def nd_test_values[count: Int](values: StaticTuple[Float64, count]) -> List[Float64]:
    var result: List[Float64] = []
    for i in range(count):
        result.append(values[i])
    return result^


def nd_test(
    mut model: CaseBuilder, mut points: Dict[Int, NDTestPoint], args: ValueArgs
) raises -> Reply:
    var n = args.count()
    expect(n >= 3, "NDTest expects a subcommand and material tag")
    var command = args.word(1)
    var tag = args.integer(2)
    var index = -1
    for i in range(len(model.input.materials)):
        if model.input.materials[i].id == tag and model.input.materials[i].nd_material:
            index = i
            break
    require(index >= 0, "NDTest material not found")
    ref material = model.input.materials[index]
    var independent = (
        material.type == "PressureIndependMultiYield" and material.soil_dimensions == 3
    )
    var elastic = material.type == "ElasticIsotropic" and material.isotropic_3d
    require(
        independent or elastic,
        "NDTest requires ElasticIsotropic3D or 3D PressureIndependMultiYield",
    )

    if tag not in points:
        var point = NDTestPoint()
        if independent:
            point.pimy = PressureIndependMultiYieldState(
                model.input.pimy_definitions[material.pimy_index]
            )
        points[tag] = point^

    if command == "UpdateIntegerParameter" or command == "UpdateDoubleParameter":
        expect(n >= 5, command + " expects a parameter ID and value")
        var parameter = args.integer(3)
        if command == "UpdateIntegerParameter":
            var value = args.integer(4)
            if independent and parameter == 1:
                update_material_stage(model, tag, value)
        else:
            var value = args.number(4)
            if elastic:
                if parameter == 1:
                    material.E = value
                elif parameter == 2:
                    material.nu = value
                elif parameter == 3:
                    material.rho = value
            elif parameter == 10:
                points[tag].pimy.value().shear = value
            elif parameter == 11:
                points[tag].pimy.value().bulk = value
            elif parameter == 12 or parameter == 13:
                ref definition = model.input.pimy_definitions[material.pimy_index]
                var friction = definition.friction_angle if parameter == 13 else value
                var cohesion = definition.cohesion if parameter == 12 else value
                require(
                    isfinite(value) and friction >= 0.0 and (friction > 0.0 or cohesion > 0.0),
                    "NDTest requires a nonnegative friction angle and nonzero strength",
                )
                points[tag].pimy.value().update_strength(definition, parameter == 12, value)
        return Reply()

    ref point = points[tag]
    if command == "SetStrain":
        expect(n >= 9, "NDTest SetStrain expects six strain components")
        var strain = SoilVector(fill=0.0)
        for i in range(6):
            strain[i] = args.number(3 + i)
        point.strain = strain
        return Reply()

    var exposing_response = command == "GetResponse"
    var response = command
    if exposing_response:
        expect(n >= 4, "NDTest GetResponse expects a response name")
        var kind = args.word(3)
        if kind in ["stress", "stresses"]:
            response = "GetStress"
        elif kind in ["strain", "strains"]:
            response = "GetStrain"
        else:
            raise Error("NDTest GetResponse requires a stress or strain vector")

    if independent:
        var stage = 0
        for update in model.analysis_state.material_stages:
            if update.material == tag:
                stage = update.stage
                break
        ref state = point.pimy.value()
        ref definition = model.input.pimy_definitions[material.pimy_index]
        if response == "GetStrain":
            return Reply(nd_test_values(state.strain_c))
        if response == "GetTangentStiffness":
            return Reply(nd_test_values(state.tangent(definition, stage)))
        if response == "GetStress" and exposing_response:
            var result = nd_test_values(state.stress_c.vector())
            result.append(state.committed_stress_ratio(stage))
            return Reply(result^)
        if response in ["GetStress", "PrintStress"]:
            # The source stores the strain increment on SetStrain and integrates it here.
            state.set_trial_strain(definition, stage, point.strain)
            if response == "GetStress":
                return Reply(nd_test_values(state.stress_t.vector()))
            return Reply()
        if response == "CommitState":
            state.strain_t = point.strain
            state.commit(stage)
            return Reply()
    else:
        if response == "GetStrain":
            return Reply(nd_test_values(point.strain))
        if response in ["GetTangentStiffness", "GetStress"]:
            var tangent = isotropic_continuum_tangent(material.E, material.nu, 6, False)
            var values: List[Float64] = []
            if response == "GetTangentStiffness":
                for component in tangent:
                    values.append(component)
            else:
                for i in range(6):
                    var value = 0.0
                    for j in range(6):
                        value += tangent[6 * i + j] * point.strain[j]
                    values.append(value)
            return Reply(values^)
        if response in ["CommitState", "PrintStress"]:
            return Reply()

    if response == "PrintStrain":
        return Reply()
    raise Error("unknown NDTest subcommand " + command)
