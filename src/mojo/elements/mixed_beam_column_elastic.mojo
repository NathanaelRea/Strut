from std.os import abort

from elements.beam_integration import BeamIntegrationCache


@fieldwise_init
struct MixedBendingResponse(ImplicitlyCopyable, Movable):
    var k11: Float64
    var k12: Float64
    var k22: Float64
    var end1: Float64
    var end2: Float64
    var natural1: Float64
    var natural2: Float64


def mixed_elastic_bending(
    length: Float64,
    rigidity: Float64,
    quadrature: BeamIntegrationCache,
    loads: List[Float64],
    rotation1: Float64,
    rotation2: Float64,
) -> MixedBendingResponse:
    # For a linear elastic section, the mixed compatibility correction
    # eliminates the natural-force residual exactly: Q = H^-1 (G v - l).
    var h00 = 0.0
    var h01 = 0.0
    var h11 = 0.0
    var g00 = 0.0
    var g01 = 0.0
    var g10 = 0.0
    var g11 = 0.0
    var load0 = 0.0
    var load1 = 0.0
    for ip in range(quadrature.num_int_pts):
        var xi = quadrature.xis[ip]
        var weight_length = quadrature.weights[ip] * length
        var n0 = 1.0 - xi
        var d0 = (-4.0 + 6.0 * xi) / length
        var d1 = (-2.0 + 6.0 * xi) / length
        var flex = weight_length / rigidity
        h00 += n0 * n0 * flex
        h01 += n0 * xi * flex
        h11 += xi * xi * flex
        g00 += n0 * d0 * weight_length
        g01 += n0 * d1 * weight_length
        g10 += xi * d0 * weight_length
        g11 += xi * d1 * weight_length
        load0 += n0 * flex * loads[ip]
        load1 += xi * flex * loads[ip]
    var determinant = h00 * h11 - h01 * h01
    if determinant == 0.0:
        abort("mixedBeamColumn bending flexibility is singular")
    var i00 = h11 / determinant
    var i01 = -h01 / determinant
    var i11 = h00 / determinant
    var b00 = i00 * g00 + i01 * g10
    var b01 = i00 * g01 + i01 * g11
    var b10 = i01 * g00 + i11 * g10
    var b11 = i01 * g01 + i11 * g11
    var q0 = b00 * rotation1 + b01 * rotation2 - i00 * load0 - i01 * load1
    var q1 = b10 * rotation1 + b11 * rotation2 - i01 * load0 - i11 * load1
    return MixedBendingResponse(
        g00 * b00 + g10 * b10,
        g00 * b01 + g10 * b11,
        g01 * b01 + g11 * b11,
        g00 * q0 + g10 * q1,
        g01 * q0 + g11 * q1,
        -q0,
        q1,
    )
