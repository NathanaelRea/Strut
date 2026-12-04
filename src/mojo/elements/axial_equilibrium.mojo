from std.math import abs
from std.os import abort

from elements.force_beam_column2d import (
    force_beam_column2d_basic_displacement,
    nd_beam2d_basic_to_global,
)
from sections.fiber2d import (
    FiberSection2dDef,
    FiberSection2dResponse,
    fiber_section2d_set_trial_from_offset,
)
from materials import UniMaterialState
from sections.nd_fiber import NDSectionResponse

comptime AxialBasic = Array[Float64, 3]


def axial_equilibrium_section_base(definition: FiberSection2dDef, state_offset: Int) -> Int:
    return (state_offset - definition.runtime_state_offset_base) // definition.fiber_count


def axial_equilibrium_response(
    definition: FiberSection2dDef,
    instance: Int,
    locations: List[Float64],
    weights: List[Float64],
) -> NDSectionResponse:
    var result = NDSectionResponse()
    for ip in range(len(locations)):
        ref section = definition.axial_equilibrium[instance + ip].result
        var x = 6.0 * locations[ip]
        var w = weights[ip]
        result.force[0] += section.axial_force * w
        result.force[1] += section.moment_z * w * (x - 4.0)
        result.force[2] += section.moment_z * w * (x - 2.0)
    return result^


def axial_equilibrium_beam(
    length: Float64,
    cosine: Float64,
    sine: Float64,
    u_local: List[Float64],
    transformation: String,
    mut definition: FiberSection2dDef,
    mut states: List[UniMaterialState],
    state_offset: Int,
    locations: List[Float64],
    weights: List[Float64],
    loads: Tuple[Float64, Float64, Float64, Float64, Float64, Float64],
    record_committed: Bool,
    mut tangent: List[List[Float64]],
    mut force: List[Float64],
):
    var base = axial_equilibrium_section_base(definition, state_offset)
    var count = len(locations)
    var inv_length = 1.0 / length
    var max_iterations = definition.axial_equilibrium[base].iterations
    var tolerance = definition.axial_equilibrium[base].tolerance
    var compatible_gradient = True
    if not record_committed:
        var deformation = force_beam_column2d_basic_displacement(
            length, u_local, transformation == "Corotational"
        )
        var trial = SIMD[DType.float64, 4](deformation[0], deformation[1], deformation[2], 0.0)
        for p in range(count):
            ref point = definition.axial_equilibrium[base + p]
            point.trial_basic = trial
            var x = 6.0 * locations[p]
            point.trial_eps = point.committed_eps + inv_length * (
                trial[0] - point.committed_basic[0]
            )
            point.trial_curvature = point.committed_curvature + inv_length * (
                (x - 4.0) * (trial[1] - point.committed_basic[1])
                + (x - 2.0) * (trial[2] - point.committed_basic[2])
            )
        for iteration in range(max_iterations + 1):
            var imbalance = 0.0
            var previous = 0.0
            for p in range(count):
                var eps = definition.axial_equilibrium[base + p].trial_eps
                var curvature = definition.axial_equilibrium[base + p].trial_curvature
                var section = fiber_section2d_set_trial_from_offset(
                    definition,
                    states,
                    state_offset + p * definition.fiber_count,
                    definition.fiber_count,
                    eps,
                    curvature,
                )
                definition.axial_equilibrium[base + p].result = section
                if p != 0:
                    imbalance += abs(section.axial_force - previous)
                previous = section.axial_force
            if imbalance < tolerance:
                break
            if iteration == max_iterations:
                abort("AxEqDispBeamColumn2d axial equilibration did not converge")
            compatible_gradient = False
            var denominator = 0.0
            var numerator = 0.0
            var first = definition.axial_equilibrium[base].result
            for p in range(count):
                ref point = definition.axial_equilibrium[base + p]
                ref section = point.result
                if section.k11 == 0.0:
                    abort("AxEqDispBeamColumn2d requires a nonzero section axial tangent")
                numerator += weights[p] * (
                    point.trial_eps + (first.axial_force - section.axial_force) / section.k11
                )
                denominator += weights[p] * first.k11 / section.k11
            var delta_first = (trial[0] * inv_length - numerator) / denominator
            for p in range(count):
                ref point = definition.axial_equilibrium[base + p]
                ref section = point.result
                point.trial_eps += (
                    first.axial_force - section.axial_force + first.k11 * delta_first
                ) / section.k11
    var result = axial_equilibrium_response(definition, base, locations, weights)
    var flexibility = 0.0
    var coupling = AxialBasic(fill=0.0)
    if not compatible_gradient:
        for p in range(count):
            ref section = definition.axial_equilibrium[base + p].result
            var w = weights[p] / section.k11
            var x = 6.0 * locations[p]
            flexibility += w
            coupling[1] += w * section.k12 * (x - 4.0)
            coupling[2] += w * section.k12 * (x - 2.0)
    for p in range(count):
        ref section = definition.axial_equilibrium[base + p].result
        var x = 6.0 * locations[p]
        var curvature: AxialBasic = [0.0, x - 4.0, x - 2.0]
        var axial: AxialBasic = [1.0, 0.0, 0.0]
        if not compatible_gradient:
            axial[0] = 1.0 / (flexibility * section.k11)
            for j in range(1, 3):
                axial[j] = (coupling[j] / flexibility - section.k12 * curvature[j]) / section.k11
        var scale = weights[p] * inv_length
        for j in range(3):
            var dn = section.k11 * axial[j] + section.k12 * curvature[j]
            var dm = section.k12 * axial[j] + section.k22 * curvature[j]
            result.tangent[j] += scale * dn
            result.tangent[6 + j] += scale * curvature[1] * dm
            result.tangent[12 + j] += scale * curvature[2] * dm
    comptime for i in range(3):
        result.force[i] += loads[i]
    nd_beam2d_basic_to_global(
        length,
        cosine,
        sine,
        u_local,
        transformation,
        result,
        loads,
        tangent,
        force,
    )
