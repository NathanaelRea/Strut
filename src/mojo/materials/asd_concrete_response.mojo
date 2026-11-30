from std.collections import Array
from std.math import acos
from std.os import abort

from materials.asd_concrete_3d import ASDConcrete3D, ASDConcreteTrial, Vector3, _dot
from materials.asd_concrete_hardening import ASDHardeningLaw


def _aggregate(values: List[Float64], average: Bool) -> Float64:
    var result = 0.0
    for x in values:
        result = result + x if average else max(result, x)
    return result / Float64(len(values)) if average else result


def _width(law: ASDHardeningLaw, equivalent_strain: Float64, length: Float64) -> Float64:
    var peak = law.fracture_energy()[1]
    return max(equivalent_strain - law.points[peak].x, 0.0) * length if peak >= 0 else 0.0


def _orientation_pattern(
    values: List[Float64],
    normals: List[Vector3],
    isotropic_direction: Vector3,
    isotropic_max: Float64,
    law: ASDHardeningLaw,
    length: Float64,
    smoothing: Float64,
) -> List[Float64]:
    var result: List[Float64] = []
    result.resize(9, 0.0)
    var peak = law.fracture_energy()[1]
    if peak < 0:
        return result^
    var onset = law.points[peak].x
    if len(normals) == 0:
        var width = max(isotropic_max - onset, 0.0) * length
        for i in range(3):
            result[i] = isotropic_direction[i] * width
        return result^

    var selected: List[Int] = []
    for i in range(3):
        var best = 0.0
        var index = -1
        for j in range(len(normals)):
            if values[j] <= best:
                continue
            var eligible = True
            for k in selected:
                if acos(abs(_dot(normals[j], normals[k]))) < smoothing:
                    eligible = False
                    break
            if eligible:
                best = values[j]
                index = j
        if index < 0:
            break
        selected.append(index)
        var width = max(values[index] - onset, 0.0) * length
        for j in range(3):
            result[3 * i + j] = normals[index][j] * width
    return result^


def _normal_info(
    values: List[Float64], normals: List[Vector3], direction: Vector3
) -> List[Float64]:
    var index = 0
    var max_dot = 0.0
    for i in range(len(normals)):
        var dot = abs(_dot(normals[i], direction))
        if dot > max_dot:
            index = i
            max_dot = dot
    return [Float64(index), values[index]]


def asd_material_response(
    mat: ASDConcrete3D,
    trial: ASDConcreteTrial,
    name: String,
    average: Bool,
    args: Array[Float64, 3],
) -> List[Float64]:
    ref state = trial.history
    if name == "time":
        return [state.dt, state.dt, state.first_dt]
    if name == "implexError":
        return [trial.error]
    if name == "crackPattern":
        return _orientation_pattern(
            state.tensile,
            mat.normals_t,
            state.crack_normal,
            state.tensile_max,
            mat.tensile,
            mat.characteristic_length,
            mat.smoothing_angle,
        )
    if name == "crushPattern":
        return _orientation_pattern(
            state.compressive,
            mat.normals_c,
            state.crush_normal,
            state.compressive_max,
            mat.compressive,
            mat.characteristic_length,
            mat.smoothing_angle,
        )
    if name == "crackInfo":
        return _normal_info(state.tensile, mat.normals_t, args)
    if name == "crushInfo":
        return _normal_info(state.compressive, mat.normals_c, args)
    if name in ["Ce", "Cs", "Cq", "Te", "Ts", "Tq"]:
        var law = mat.tensile if name in ["Te", "Ts", "Tq"] else mat.compressive
        var values: List[Float64] = []
        for point in law.points:
            var value = point.effective
            if name == "Te" or name == "Ce":
                value = point.x
            elif name == "Ts" or name == "Cs":
                value = point.stress
            values.append(value)
        return values^
    var t = _aggregate(state.tensile, average)
    var c = _aggregate(state.compressive, average)
    if name == "equivalentTotalStrain":
        return [t, c]
    if name == "damage":
        return [mat.tensile.evaluate(t).damage, mat.compressive.evaluate(c).damage]
    if name == "equivalentPlasticStrain":
        return [
            mat.tensile.evaluate(t).plastic_strain(mat.E),
            mat.compressive.evaluate(c).plastic_strain(mat.E),
        ]
    if name == "crackWidth":
        return [_width(mat.tensile, t, mat.characteristic_length)]
    if name == "crackStrain":
        return [_width(mat.tensile, t, mat.characteristic_length) / args[0], args[0]]
    if name == "crushStrain":
        return [_width(mat.compressive, c, mat.characteristic_length) / args[0], args[0]]
    abort("unsupported ASDConcrete3D recorder response: " + name)
