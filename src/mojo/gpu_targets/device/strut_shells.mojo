"""Device-resident ConcreteS and Steel02 rebar histories of layered shell sections.

The device form of `layered_shell_set_trial_batch` for sections that have only
ConcreteS layers and PlateRebar layers of plain Steel02.

One instance is one Gauss point, and one device thread serves it. The thread
walks the point's ConcreteS layers and then its rebar layers in section order,
which is the order of the host's sums. A group shares one layer table across
its points. Groups may have different layer counts; the state reserves the
largest count (`concrete_stride`, `rebar_stride`) for every point.

A trial reads six generalized strains per point (membrane xx, yy, xy, then
curvature xx, yy, xy: entries 0 to 5 of the shell's eight) and writes
`SHELL_TERMS` sums per point, all starting from zero:

- 0..2: N[p], the sum of stress_p * weight (host `stresses[p]`).
- 3..5: M[p], the sum of (z * stress_p) * weight (host `stresses[p + 3]`).
- 6..14: A[3 p + q], the sum of C_pq * weight (host `d[p * 8 + q]`).
- 15..23: B[3 p + q], the sum of z * (C_pq * weight). The host adds it to
  `d[(p + 3) * 8 + q]` and subtracts it from `d[p * 8 + q + 3]`.
- 24..32: D[3 p + q], the sum of z * z * (C_pq * weight), which the host
  subtracts from `d[(p + 3) * 8 + q + 3]`.

The host adds the section's elastic part, which includes all transverse shear.

`commit` re-evaluates the strains still on the device and replaces the
committed history. A trial stores only the ConcreteS trial crack strain, which
OpenSees also keeps across `revertToLastCommit`, so `revert` has nothing to do.

State fields are addressed by `(field * stride + layer) * count + point`.

- ConcreteS: effective stress xx, yy, xy, committed crack strain, trial crack
  strain (40 bytes per layer and point). The committed strain of a layer comes
  from the point's six committed generalized strains.
- Steel02: eps, sig, epsmin, epsmax, epspl, epss0, sigs0, epsr, sigr and a
  separate Int32 kon (76 bytes per layer and point).

Differences from the host path, none of which is a different material law:

- The device has no libm. ConcreteS takes the cosine and sine of its principal
  angle as diff / radius and tau / radius instead of `atan2` and `sincos`, and
  uses `simd_math.simd_exp` for damage. Results agree to rounding, not bits.
- The host returns a rebar point's previous response when its trial strain
  repeats. The device recomputes it, which gives the same values.
"""

from heuristics import GPU_SHELL_THREADS as _THREADS
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from simd_math import pow_below_half_ulp_of_one, pow_nonneg, simd_exp
from std.collections import List
from std.math import cos, sin, sqrt
from std.memory import unsafe_stack_allocation
from std.os import abort
from std.time import perf_counter_ns

comptime SHELL_STRAINS = 6
comptime SHELL_TERMS = 33
# z, weight, then `ConcreteSDef` as the solver stores it: E, fc, ft, Ep,
# inverse_modulus, beta and initial tangent entries 0, 1, 3, 4, 8. The device
# reads these rows as they are.
comptime CONCRETE_INPUT_FIELDS = 13
# z, weight, angle in degrees, then Steel02 p0 to p10:
# Fy, E0, b, R0, cR1, cR2, a1, a2, a3, a4, sigini.
comptime REBAR_INPUT_FIELDS = 14

comptime _CONCRETE_STATE_FIELDS = 5
comptime _STEEL_STATE_FIELDS = 9
comptime _CONCRETE_FIELDS = CONCRETE_INPUT_FIELDS
# Device rebar row: 0 z, 1 weight, 2 z weight, 3 z z weight, 4 axis (-1 when
# inclined), 5..7 direction (c c, s s, c s), 8..18 Steel02 p0 to p10.
comptime _REBAR_FIELDS = 19
# ConcreteS scratch: 0..2 stress, 3..11 tangent, 12..14 effective stress,
# 15 trial crack strain.
comptime _CONCRETE_SCRATCH = 16
# Steel02 scratch: eps, sig, tangent, then the seven history values.
comptime _STEEL_SCRATCH = 10


@always_inline
def _abs_keep_sign(x: Float64) -> Float64:
    # `materials.uniaxial.core._abs`: -0.0 and NaN keep their sign.
    return -x if x < 0.0 else x


@always_inline
def _concrete_s_point(
    x: Float64,
    y: Float64,
    xy: Float64,
    strain_c0: Float64,
    strain_c1: Float64,
    strain_c2: Float64,
    stress_c0: Float64,
    stress_c1: Float64,
    stress_c2: Float64,
    crack_c: Float64,
    crack_previous: Float64,
    row: Pointer[Float64, MutAnyOrigin],
    result: MutPointer[Float64, _],
):
    """`concrete_s_set_trial_strain` for one layer; see the module note on the angle."""
    var E = row[unsafe_offset=2]
    var fc = row[unsafe_offset=3]
    var ft = row[unsafe_offset=4]
    var Ep = row[unsafe_offset=5]
    var inverse_modulus = row[unsafe_offset=6]
    var beta = row[unsafe_offset=7]
    var t0 = row[unsafe_offset=8]
    var t1 = row[unsafe_offset=9]
    var t3 = row[unsafe_offset=10]
    var t4 = row[unsafe_offset=11]
    var t8 = row[unsafe_offset=12]

    comptime for k in range(9):
        result[unsafe_offset=3 + k] = 0.0
    result[unsafe_offset=3] = t0
    result[unsafe_offset=4] = t1
    result[unsafe_offset=6] = t3
    result[unsafe_offset=7] = t4
    result[unsafe_offset=11] = t8

    var dx = x - strain_c0
    var dy = y - strain_c1
    var dxy = xy - strain_c2
    var sx = t0 * dx + t1 * dy
    var sy = t3 * dx + t4 * dy
    var tau = t8 * dxy
    sx += stress_c0
    sy += stress_c1
    tau += stress_c2

    var mean = 0.5 * (sx + sy)
    var diff = 0.5 * (sx - sy)
    var radius = sqrt(diff * diff + tau * tau)
    var major = mean + radius
    var minor = mean - radius

    if major <= ft and minor <= ft:
        var equivalent = sqrt(sx * sx - sx * sy + sy * sy + tau * tau * 3.0)
        var yield_value = equivalent - fc
        if yield_value > 0.0:
            var inverse_equivalent = 1.0 / equivalent
            var flow_x = (sx - 0.5 * sy) * inverse_equivalent
            var flow_y = (sy - 0.5 * sx) * inverse_equivalent
            var flow_xy = 3.0 * tau * inverse_equivalent
            var cf0 = t0 * flow_x + t1 * flow_y
            var cf1 = t3 * flow_x + t4 * flow_y
            var cf2 = t8 * flow_xy
            var fcf = flow_x * cf0 + flow_y * cf1 + flow_xy * cf2
            var multiplier = yield_value / fcf
            var mx = multiplier * flow_x
            var my = multiplier * flow_y
            var mxy = multiplier * flow_xy
            sx -= t0 * mx + t1 * my
            sy -= t3 * mx + t4 * my
            tau -= t8 * mxy
            var denominator = fcf + 1.0e-3 * E

            comptime for i in range(3):
                var cf_i = cf0 if i == 0 else (cf1 if i == 1 else cf2)

                comptime for j in range(3):
                    var cf_j = cf0 if j == 0 else (cf1 if j == 1 else cf2)
                    result[unsafe_offset=3 + 3 * i + j] -= cf_i * cf_j / denominator
            mean = 0.5 * (sx + sy)
            diff = 0.5 * (sx - sy)
            radius = sqrt(diff * diff + tau * tau)
            major = mean + radius
            minor = mean - radius

    # cos and sin of atan2(tau, diff).
    var c = 1.0
    var s = 0.0
    if radius > 0.0:
        c = diff / radius
        s = tau / radius
    if minor > 0.0 and major < -fc:
        major = -fc
    if major > 0.0 and minor < -fc:
        minor = -fc

    # A point that exceeds neither surface keeps its previous trial crack strain.
    var crack_t = crack_previous
    var tensile_limit = ft + Ep * crack_c
    var yield_value = major - tensile_limit
    if yield_value > 0.0:
        crack_t = crack_c + yield_value * inverse_modulus
        major = ft + Ep * crack_t
    yield_value = minor - tensile_limit
    if yield_value > 0.0:
        var crack_strain = crack_c + yield_value * inverse_modulus
        minor = ft + Ep * crack_strain
        if crack_t < crack_strain:
            crack_t = crack_strain

    var principal_mean = 0.5 * (major + minor)
    var principal_radius = 0.5 * abs(major - minor)
    var normal = principal_radius * c
    var effective0 = principal_mean + normal
    var effective1 = principal_mean - normal
    var effective2 = principal_radius * s
    result[unsafe_offset=0] = effective0
    result[unsafe_offset=1] = effective1
    result[unsafe_offset=2] = effective2
    result[unsafe_offset=12] = effective0
    result[unsafe_offset=13] = effective1
    result[unsafe_offset=14] = effective2
    result[unsafe_offset=15] = crack_t
    if major > 0.0 or minor > 0.0:
        var damage_exponent = beta * crack_t
        if damage_exponent != 0.0:
            var damage = simd_exp[1](SIMD[DType.float64, 1](damage_exponent))[0]
            if major > 0.0:
                major *= damage
            if minor > 0.0:
                minor *= damage
            var damaged_mean = 0.5 * (major + minor)
            var damaged_radius = 0.5 * abs(major - minor)
            var damaged_normal = damaged_radius * c
            result[unsafe_offset=0] = damaged_mean + damaged_normal
            result[unsafe_offset=1] = damaged_mean - damaged_normal
            result[unsafe_offset=2] = damaged_radius * s


@always_inline
def _steel02_point(
    trial_eps: Float64,
    eps_c: Float64,
    sig_c: Float64,
    epsmin_c: Float64,
    epsmax_c: Float64,
    epspl_c: Float64,
    epss0_c: Float64,
    sigs0_c: Float64,
    epsr_c: Float64,
    sigr_c: Float64,
    kon_c: Int32,
    p: Pointer[Float64, MutAnyOrigin],
    result: MutPointer[Float64, _],
) -> Int32:
    """`steel02_trial_response` (no fuse, `pow_nonneg`, yield at Fy); returns the trial kon."""
    var Fy = p[unsafe_offset=0]
    var E0 = p[unsafe_offset=1]
    var b = p[unsafe_offset=2]
    var R0 = p[unsafe_offset=3]
    var cR1 = p[unsafe_offset=4]
    var cR2 = p[unsafe_offset=5]
    var a1 = p[unsafe_offset=6]
    var a2 = p[unsafe_offset=7]
    var a3 = p[unsafe_offset=8]
    var a4 = p[unsafe_offset=9]
    var sigini = p[unsafe_offset=10]

    var Esh = b * E0
    var epsy = Fy / E0
    var eps = trial_eps
    if sigini != 0.0:
        eps = trial_eps + sigini / E0
    var deps = eps - eps_c

    var epsmin = epsmin_c
    var epsmax = epsmax_c
    var epspl = epspl_c
    var epss0 = epss0_c
    var sigs0 = sigs0_c
    var epsr = epsr_c
    var sigr = sigr_c
    var kon = kon_c
    var still = False

    if kon == 0 or kon == 3:
        if _abs_keep_sign(deps) < 2.220446049250313e-15:
            still = True
        else:
            epsmax = epsy
            epsmin = -epsy
            if deps < 0.0:
                kon = 2
                epss0 = epsmin
                sigs0 = -Fy
                epspl = epsmin
            else:
                kon = 1
                epss0 = epsmax
                sigs0 = Fy
                epspl = epsmax

    var sig = sigini
    var e = E0
    if still:
        kon = 3
    else:
        if kon == 2 and deps > 0.0:
            kon = 1
            epsr = eps_c
            sigr = sig_c
            if eps_c < epsmin:
                epsmin = eps_c
            var d1 = (epsmax - epsmin) / (2.0 * (a4 * epsy))
            var shft = 1.0 + a3 * pow_nonneg(d1, 0.8)
            epss0 = (Fy * shft - Esh * epsy * shft - sigr + E0 * epsr) / (E0 - Esh)
            sigs0 = Fy * shft + Esh * (epss0 - epsy * shft)
            epspl = epsmax
        elif kon == 1 and deps < 0.0:
            kon = 2
            epsr = eps_c
            sigr = sig_c
            if eps_c > epsmax:
                epsmax = eps_c
            var d1 = (epsmax - epsmin) / (2.0 * (a2 * epsy))
            var shft = 1.0 + a1 * pow_nonneg(d1, 0.8)
            epss0 = (-Fy * shft + Esh * epsy * shft - sigr + E0 * epsr) / (E0 - Esh)
            sigs0 = -Fy * shft + Esh * (epss0 + epsy * shft)
            epspl = epsmin

        var xi = _abs_keep_sign((epspl - epss0) / epsy)
        var R = R0 * (1.0 - (cR1 * xi) / (cR2 + xi))
        var epsrat = (eps - epsr) / (epss0 - epsr)
        var abs_epsrat = _abs_keep_sign(epsrat)
        # A power below half an ulp of one leaves 1 + |epsrat|**R at exactly 1.
        var dum1 = 1.0
        var dum2 = 1.0
        if not pow_below_half_ulp_of_one[1](abs_epsrat, R)[0]:
            dum1 = 1.0 + pow_nonneg(abs_epsrat, R)
            dum2 = pow_nonneg(dum1, 1.0 / R)
        sig = b * epsrat + (1.0 - b) * epsrat / dum2
        sig = sig * (sigs0 - sigr) + sigr
        e = b + (1.0 - b) / (dum1 * dum2)
        e = e * (sigs0 - sigr) / (epss0 - epsr)

    result[unsafe_offset=0] = eps
    result[unsafe_offset=1] = sig
    result[unsafe_offset=2] = e
    result[unsafe_offset=3] = epsmin
    result[unsafe_offset=4] = epsmax
    result[unsafe_offset=5] = epspl
    result[unsafe_offset=6] = epss0
    result[unsafe_offset=7] = sigs0
    result[unsafe_offset=8] = epsr
    result[unsafe_offset=9] = sigr
    return kon


def _shell_virgin(
    concrete_state: Pointer[Float64, MutAnyOrigin],
    steel_state: Pointer[Float64, MutAnyOrigin],
    kon: Pointer[Int32, MutAnyOrigin],
    groups: Pointer[Int32, MutAnyOrigin],
    layer_counts: Pointer[Int32, MutAnyOrigin],
    rebar: Pointer[Float64, MutAnyOrigin],
    committed: Pointer[Float64, MutAnyOrigin],
    count_arg: Int32,
    concrete_stride_arg: Int32,
    rebar_stride_arg: Int32,
):
    """One thread per point: zero ConcreteS history and virgin Steel02 history."""
    var count = Int(count_arg)
    var concrete_stride = Int(concrete_stride_arg)
    var rebar_stride = Int(rebar_stride_arg)
    var point = Int(block_idx.x * block_dim.x + thread_idx.x)
    if point < count:
        var group = Int(groups[unsafe_offset=point])
        var concrete_count = Int(layer_counts[unsafe_offset=2 * group])
        var rebar_count = Int(layer_counts[unsafe_offset=2 * group + 1])

        comptime for k in range(SHELL_STRAINS):
            committed[unsafe_offset=k * count + point] = 0.0
        for layer in range(concrete_count):
            comptime for field in range(_CONCRETE_STATE_FIELDS):
                concrete_state[
                    unsafe_offset=(field * concrete_stride + layer) * count + point
                ] = 0.0
        for layer in range(rebar_count):
            var p = rebar.unsafe_offset((group * rebar_stride + layer) * _REBAR_FIELDS + 8)
            var E0 = p[unsafe_offset=1]
            var epsy = p[unsafe_offset=0] / E0
            var sigini = p[unsafe_offset=10]
            var eps = 0.0
            var sig = 0.0
            if sigini != 0.0:
                eps = sigini / E0
                sig = sigini
            var slot = layer * count + point
            var plane = rebar_stride * count
            steel_state[unsafe_offset=slot] = eps
            steel_state[unsafe_offset=plane + slot] = sig
            steel_state[unsafe_offset=2 * plane + slot] = -epsy
            steel_state[unsafe_offset=3 * plane + slot] = epsy

            comptime for field in range(4, _STEEL_STATE_FIELDS):
                steel_state[unsafe_offset=field * plane + slot] = 0.0
            kon[unsafe_offset=slot] = 0


def _shell_sweep[
    commit: Bool
](
    concrete_state: Pointer[Float64, MutAnyOrigin],
    steel_state: Pointer[Float64, MutAnyOrigin],
    kon: Pointer[Int32, MutAnyOrigin],
    groups: Pointer[Int32, MutAnyOrigin],
    layer_counts: Pointer[Int32, MutAnyOrigin],
    concrete: Pointer[Float64, MutAnyOrigin],
    rebar: Pointer[Float64, MutAnyOrigin],
    strains: Pointer[Float64, MutAnyOrigin],
    committed: Pointer[Float64, MutAnyOrigin],
    responses: Pointer[Float64, MutAnyOrigin],
    count_arg: Int32,
    concrete_stride_arg: Int32,
    rebar_stride_arg: Int32,
):
    """One thread per point. Trial writes `responses`; commit writes the history."""
    var count = Int(count_arg)
    var concrete_stride = Int(concrete_stride_arg)
    var rebar_stride = Int(rebar_stride_arg)
    var point = Int(block_idx.x * block_dim.x + thread_idx.x)
    if point >= count:
        return
    var group = Int(groups[unsafe_offset=point])
    var concrete_count = Int(layer_counts[unsafe_offset=2 * group])
    var rebar_count = Int(layer_counts[unsafe_offset=2 * group + 1])

    var eps = unsafe_stack_allocation[SHELL_STRAINS, Float64]()
    var eps_c = unsafe_stack_allocation[SHELL_STRAINS, Float64]()
    var acc = unsafe_stack_allocation[SHELL_TERMS, Float64]()
    var concrete_out = unsafe_stack_allocation[_CONCRETE_SCRATCH, Float64]()
    var steel_out = unsafe_stack_allocation[_STEEL_SCRATCH, Float64]()

    comptime for k in range(SHELL_STRAINS):
        eps[unsafe_offset=k] = strains[unsafe_offset=SHELL_STRAINS * point + k]
        eps_c[unsafe_offset=k] = committed[unsafe_offset=k * count + point]

    comptime for k in range(SHELL_TERMS):
        acc[unsafe_offset=k] = 0.0

    var concrete_plane = concrete_stride * count
    for layer in range(concrete_count):
        var row = concrete.unsafe_offset((group * concrete_stride + layer) * _CONCRETE_FIELDS)
        var z = row[unsafe_offset=0]
        var slot = layer * count + point
        _concrete_s_point(
            eps[unsafe_offset=0] - z * eps[unsafe_offset=3],
            eps[unsafe_offset=1] - z * eps[unsafe_offset=4],
            eps[unsafe_offset=2] - z * eps[unsafe_offset=5],
            eps_c[unsafe_offset=0] - z * eps_c[unsafe_offset=3],
            eps_c[unsafe_offset=1] - z * eps_c[unsafe_offset=4],
            eps_c[unsafe_offset=2] - z * eps_c[unsafe_offset=5],
            concrete_state[unsafe_offset=slot],
            concrete_state[unsafe_offset=concrete_plane + slot],
            concrete_state[unsafe_offset=2 * concrete_plane + slot],
            concrete_state[unsafe_offset=3 * concrete_plane + slot],
            concrete_state[unsafe_offset=4 * concrete_plane + slot],
            row,
            concrete_out,
        )
        var crack_t = concrete_out[unsafe_offset=15]
        concrete_state[unsafe_offset=4 * concrete_plane + slot] = crack_t
        comptime if commit:
            concrete_state[unsafe_offset=slot] = concrete_out[unsafe_offset=12]
            concrete_state[unsafe_offset=concrete_plane + slot] = concrete_out[unsafe_offset=13]
            concrete_state[unsafe_offset=2 * concrete_plane + slot] = concrete_out[unsafe_offset=14]
            concrete_state[unsafe_offset=3 * concrete_plane + slot] = crack_t
        else:
            # The ConcreteS sum of `_add_concrete_layer`.
            var weight = row[unsafe_offset=1]

            comptime for p in range(3):
                var layer_stress = concrete_out[unsafe_offset=p]
                acc[unsafe_offset=p] += layer_stress * weight
                acc[unsafe_offset=p + 3] += (z * layer_stress) * weight

                comptime for q in range(3):
                    var weighted = concrete_out[unsafe_offset=3 + 3 * p + q] * weight
                    acc[unsafe_offset=6 + 3 * p + q] += weighted
                    acc[unsafe_offset=15 + 3 * p + q] += z * weighted
                    acc[unsafe_offset=24 + 3 * p + q] += z * z * weighted

    var steel_plane = rebar_stride * count
    for layer in range(rebar_count):
        var row = rebar.unsafe_offset((group * rebar_stride + layer) * _REBAR_FIELDS)
        var z = row[unsafe_offset=0]
        var axis = Int(row[unsafe_offset=4])
        var trial_eps = 0.0
        if axis >= 0:
            trial_eps = eps[unsafe_offset=axis] - z * eps[unsafe_offset=axis + 3]
        else:
            trial_eps = (
                (eps[unsafe_offset=0] - z * eps[unsafe_offset=3]) * row[unsafe_offset=5]
                + (eps[unsafe_offset=1] - z * eps[unsafe_offset=4]) * row[unsafe_offset=6]
                + (eps[unsafe_offset=2] - z * eps[unsafe_offset=5]) * row[unsafe_offset=7]
            )
        var slot = layer * count + point
        var kon_t = _steel02_point(
            trial_eps,
            steel_state[unsafe_offset=slot],
            steel_state[unsafe_offset=steel_plane + slot],
            steel_state[unsafe_offset=2 * steel_plane + slot],
            steel_state[unsafe_offset=3 * steel_plane + slot],
            steel_state[unsafe_offset=4 * steel_plane + slot],
            steel_state[unsafe_offset=5 * steel_plane + slot],
            steel_state[unsafe_offset=6 * steel_plane + slot],
            steel_state[unsafe_offset=7 * steel_plane + slot],
            steel_state[unsafe_offset=8 * steel_plane + slot],
            kon[unsafe_offset=slot],
            row.unsafe_offset(8),
            steel_out,
        )
        comptime if commit:
            steel_state[unsafe_offset=slot] = steel_out[unsafe_offset=0]
            steel_state[unsafe_offset=steel_plane + slot] = steel_out[unsafe_offset=1]

            comptime for field in range(2, _STEEL_STATE_FIELDS):
                steel_state[unsafe_offset=field * steel_plane + slot] = steel_out[
                    unsafe_offset=field + 1
                ]
            kon[unsafe_offset=slot] = kon_t
        else:
            # The rebar sum of `_sum_rebar`.
            var sig_t = steel_out[unsafe_offset=1]
            var tangent_t = steel_out[unsafe_offset=2]
            var weight = row[unsafe_offset=1]
            var moment_weight = row[unsafe_offset=2]
            var bending_weight = row[unsafe_offset=3]
            if axis >= 0:
                acc[unsafe_offset=axis] += sig_t * weight
                acc[unsafe_offset=axis + 3] += sig_t * moment_weight
                acc[unsafe_offset=6 + 4 * axis] += tangent_t * weight
                acc[unsafe_offset=15 + 4 * axis] += tangent_t * moment_weight
                acc[unsafe_offset=24 + 4 * axis] += tangent_t * bending_weight
            else:
                comptime for i in range(3):
                    var direction_i = row[unsafe_offset=5 + i]
                    acc[unsafe_offset=i] += sig_t * (direction_i * weight)
                    acc[unsafe_offset=i + 3] += sig_t * (direction_i * moment_weight)

                    comptime for j in range(3):
                        var c_ij = direction_i * row[unsafe_offset=5 + j]
                        acc[unsafe_offset=6 + 3 * i + j] += tangent_t * (c_ij * weight)
                        acc[unsafe_offset=15 + 3 * i + j] += tangent_t * (c_ij * moment_weight)
                        acc[unsafe_offset=24 + 3 * i + j] += tangent_t * (c_ij * bending_weight)

    comptime if commit:
        comptime for k in range(SHELL_STRAINS):
            committed[unsafe_offset=k * count + point] = eps[unsafe_offset=k]
    else:
        comptime for k in range(SHELL_TERMS):
            responses[unsafe_offset=SHELL_TERMS * point + k] = acc[unsafe_offset=k]


def _rebar_table(rebar: List[Float64], rows: Int) -> List[Float64]:
    var table = List[Float64](length=max(1, rows * _REBAR_FIELDS), fill=0.0)
    for i in range(rows):
        var source = i * REBAR_INPUT_FIELDS
        var z = rebar[source]
        var weight = rebar[source + 1]
        var angle = rebar[source + 2]
        var row = i * _REBAR_FIELDS
        table[row] = z
        table[row + 1] = weight
        table[row + 2] = z * weight
        table[row + 3] = z * z * weight
        # `ShellRebarLayer.__init__` without the thermal case.
        if angle == 0.0 or angle == 90.0:
            table[row + 4] = 0.0 if angle == 0.0 else 1.0
        else:
            table[row + 4] = -1.0
            var radians = angle * 3.141592653589793 / 180.0
            var c = cos(radians)
            var s = sin(radians)
            table[row + 5] = c * c
            table[row + 6] = s * s
            table[row + 7] = c * s
        for k in range(11):
            table[row + 8 + k] = rebar[source + 3 + k]
    return table^


struct ShellLayerDevice(Movable):
    """Device-resident ConcreteS and Steel02 rebar histories across shell Gauss points."""

    var context: DeviceContext
    var count: Int
    var concrete_stride: Int
    var rebar_stride: Int
    var concrete_state: DeviceBuffer[DType.float64]
    var steel_state: DeviceBuffer[DType.float64]
    var kon: DeviceBuffer[DType.int32]
    var groups: DeviceBuffer[DType.int32]
    var layer_counts: DeviceBuffer[DType.int32]
    var concrete: DeviceBuffer[DType.float64]
    var rebar: DeviceBuffer[DType.float64]
    var strains: DeviceBuffer[DType.float64]
    var committed: DeviceBuffer[DType.float64]
    var responses: DeviceBuffer[DType.float64]
    var output: List[Float64]
    var pinned: Optional[DeviceBuffer[DType.float64]]

    def __init__(
        out self,
        count: Int,
        groups: List[Int32],
        layer_counts: List[Int32],
        concrete: List[Float64],
        rebar: List[Float64],
    ) raises:
        """Upload the tables and create the virgin history on the device.

        Args:
            count: Number of Gauss points.
            groups: Section group of each point.
            layer_counts: ConcreteS and rebar layer count of each group.
            concrete: `CONCRETE_INPUT_FIELDS` precomputed values for each of
                the largest ConcreteS layer count's rows of each group, in
                layer order.
            rebar: `REBAR_INPUT_FIELDS` values for each of the largest rebar
                layer count's rows of each group, in `sec_def.rebars` order.
        """
        var group_count = len(layer_counts) // 2
        if count <= 0 or len(groups) != count or group_count == 0:
            raise Error("shell device needs points and one group per point")
        if len(layer_counts) != 2 * group_count:
            raise Error("shell device needs two layer counts per group")
        var concrete_stride = 0
        var rebar_stride = 0
        for g in range(group_count):
            if layer_counts[2 * g] < 0 or layer_counts[2 * g + 1] < 0:
                raise Error("shell device layer count is negative")
            concrete_stride = max(concrete_stride, Int(layer_counts[2 * g]))
            rebar_stride = max(rebar_stride, Int(layer_counts[2 * g + 1]))
        if (
            len(concrete) != group_count * concrete_stride * CONCRETE_INPUT_FIELDS
            or len(rebar) != group_count * rebar_stride * REBAR_INPUT_FIELDS
        ):
            raise Error("shell device tables disagree on the group or layer count")
        if count * max(1, max(concrete_stride, rebar_stride)) > 2_147_483_647:
            raise Error("shell device slots exceed signed 32-bit kernel arguments")
        for i in range(count):
            if groups[i] < 0 or Int(groups[i]) >= group_count:
                raise Error("shell device point refers to a missing group")
        for g in range(group_count):
            for layer in range(Int(layer_counts[2 * g])):
                if concrete[(g * concrete_stride + layer) * CONCRETE_INPUT_FIELDS + 2] == 0.0:
                    raise Error("shell device ConcreteS layer has no modulus")

        var rebar_rows = _rebar_table(rebar, group_count * rebar_stride)
        var context = DeviceContext()
        var concrete_state = context.enqueue_create_buffer[DType.float64](
            max(1, _CONCRETE_STATE_FIELDS * concrete_stride * count)
        )
        var steel_state = context.enqueue_create_buffer[DType.float64](
            max(1, _STEEL_STATE_FIELDS * rebar_stride * count)
        )
        var kon = context.enqueue_create_buffer[DType.int32](max(1, rebar_stride * count))
        var device_groups = context.enqueue_create_buffer[DType.int32](count)
        var device_counts = context.enqueue_create_buffer[DType.int32](len(layer_counts))
        # At least one entry, so a section without ConcreteS still has a buffer.
        var device_concrete = context.enqueue_create_buffer[DType.float64](max(1, len(concrete)))
        var device_rebar = context.enqueue_create_buffer[DType.float64](len(rebar_rows))
        var committed = context.enqueue_create_buffer[DType.float64](SHELL_STRAINS * count)
        device_groups.enqueue_copy_from(Span(groups))
        device_counts.enqueue_copy_from(Span(layer_counts))
        if len(concrete) > 0:
            device_concrete.enqueue_copy_from(Span(concrete))
        device_rebar.enqueue_copy_from(Span(rebar_rows))
        context.enqueue_function[_shell_virgin](
            concrete_state,
            steel_state,
            kon,
            device_groups,
            device_counts,
            device_rebar,
            committed,
            Int32(count),
            Int32(concrete_stride),
            Int32(rebar_stride),
            grid_dim=(count + _THREADS - 1) // _THREADS,
            block_dim=_THREADS,
        )
        # The uploads read host lists that end with this call.
        context.synchronize()

        self.context = context
        self.count = count
        self.concrete_stride = concrete_stride
        self.rebar_stride = rebar_stride
        self.concrete_state = concrete_state
        self.steel_state = steel_state
        self.kon = kon
        self.groups = device_groups
        self.layer_counts = device_counts
        self.concrete = device_concrete
        self.rebar = device_rebar
        self.strains = context.enqueue_create_buffer[DType.float64](SHELL_STRAINS * count)
        self.committed = committed
        self.responses = context.enqueue_create_buffer[DType.float64](SHELL_TERMS * count)
        self.output = List[Float64](length=SHELL_TERMS * count, fill=0.0)
        self.pinned = None
        self.pinned = context.wrap_host_memory[DType.float64](
            self.output.unsafe_ptr(), len(self.output)
        )

    def __deinit__(deinit self):
        # The stream may still be copying to the registered list.
        self.pinned = None
        try:
            self.context.synchronize()
        except e:
            abort(String(e))

    def _enqueue[commit: Bool](self) raises:
        self.context.enqueue_function[_shell_sweep[commit]](
            self.concrete_state,
            self.steel_state,
            self.kon,
            self.groups,
            self.layer_counts,
            self.concrete,
            self.rebar,
            self.strains,
            self.committed,
            self.responses,
            Int32(self.count),
            Int32(self.concrete_stride),
            Int32(self.rebar_stride),
            grid_dim=(self.count + _THREADS - 1) // _THREADS,
            block_dim=_THREADS,
        )

    def upload(self, strains: List[Float64]) raises:
        """Queue the copy of six strains per point. `strains` must outlive the next `finish`."""
        if len(strains) != SHELL_STRAINS * self.count:
            raise Error("shell device strain array disagrees on the point count")
        self.strains.enqueue_copy_from(Span(strains))

    def sweep(self) raises:
        """Queue a trial of the uploaded strains."""
        self._enqueue[False]()

    def download(self) raises:
        """Queue the copy of `SHELL_TERMS` sums per point into `output`."""
        self.responses.enqueue_copy_to(self.pinned.value())

    def trial(self, strains: List[Float64]) raises:
        """Queue an upload, a trial and a download; `finish` completes them."""
        self.upload(strains)
        self.sweep()
        self.download()

    def commit(mut self) raises:
        """Commit the uploaded strains. Returns once the kernel is queued."""
        self._enqueue[True]()

    def revert(mut self) raises:
        """Nothing to undo: a trial stores only the crack strain ConcreteS keeps."""
        pass

    def finish(self) raises:
        self.context.synchronize()

    def time_phases(self, inputs: List[Float64]) raises -> Tuple[Int, Int, Int]:
        """Repeat a trial with synchronization between phases for the standalone benchmark."""
        var start = perf_counter_ns()
        self.upload(inputs)
        self.finish()
        var uploaded = perf_counter_ns()
        self.sweep()
        self.finish()
        var evaluated = perf_counter_ns()
        self.download()
        self.finish()
        return (uploaded - start, evaluated - uploaded, perf_counter_ns() - evaluated)
