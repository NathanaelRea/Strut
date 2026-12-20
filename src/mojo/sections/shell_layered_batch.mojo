"""Layered-shell ConcreteS and rebar layers of a whole element, eight lanes at a time.

`layered_shell_set_trial_from_offset` updates one Gauss point and evaluates its
layers one after another. When a section has only elastic, ConcreteS and rebar
layers (`LayeredShellSectionDef.batch`, set at model build), the shell kernels
call `layered_shell_set_trial_batch` once per element instead. It evaluates
each layer type at every Gauss point of the element in SIMD lanes:

- ConcreteS: every layer at every point, in lanes ordered layer by layer.
- Rebar: compact Steel02 and Elastic points in lanes, masked by kind. Generic
  points (any other material) take `ShellRebarStates.set_trial` one lane at a
  time.

Each Gauss point then adds its layers in layer order, ConcreteS before rebar,
as the per-point path does.

Bit-identity with the per-point path. Each lane performs exactly the scalar
operation sequence: branches become masks, and masked-off lanes compute values
that are discarded. That holds only while these functions give the same bits in
a SIMD lane as at width 1: `std.math` `atan2`, `exp` and `sqrt`, and
`simd_math.simd_pow_nonneg` (`pow_nonneg` is its width-1 case). The scalar
ConcreteS update compiles `cos` and `sin` into one glibc `sincos` call, so the
lanes call `sincos` once per lane. Steel02 skips its first power under the same
exact rule as the scalar response (`pow_below_half_ulp_of_one`), and only when
it holds in every used lane. `tests/mojo/test_shell_layered_batch.mojo`
compares both paths bit for bit on random strain histories. Rerun it after a
Mojo upgrade, and keep `concrete_s.mojo`, `steel02_trial_response` and the
rebar bank's `_steel02_trial` and `_elastic_trial` in step with this file.
"""

from std.collections import Array
from std.math import exp, sqrt
from std.sys import size_of
from std.sys.intrinsics import prefetch

from materials import UniMaterialDef
from materials.concrete_s import ConcreteSState
from sections.shell_layered import LayeredShellSectionDef, ShellConcreteLayer, ShellConcreteStates
from sections.shell_rebar_bank import ShellRebarKind, ShellRebarStates
from simd_math import pow_below_half_ulp_of_one, simd_pow_nonneg


comptime _W = 8
comptime _F = SIMD[DType.float64, _W]
comptime _I = SIMD[DType.int64, _W]
comptime _M = SIMD[DType.bool, _W]

# Lanes per evaluation chunk. A section with more layers than fit is evaluated
# in several chunks, which keeps each point's sums in layer order.
comptime _CONCRETE_LANES = 64
comptime _REBAR_LANES = 32
# Per-lane ConcreteS results: three stresses, then nine tangent entries.
comptime _CONCRETE_OUTPUTS = 12


@always_inline
def _abs_keep_sign(x: _F) -> _F:
    # `materials.uniaxial.core._abs`: -0.0 and NaN keep their sign.
    return x.lt(0.0).select(-x, x)


@always_inline
def _concrete_s_trial(
    x: _F,
    y: _F,
    xy: _F,
    strain_c0: _F,
    strain_c1: _F,
    strain_c2: _F,
    stress_c0: _F,
    stress_c1: _F,
    stress_c2: _F,
    crack_c: _F,
    crack_previous: _F,
    E: _F,
    fc: _F,
    ft: _F,
    Ep: _F,
    inverse_modulus: _F,
    beta: _F,
    mut tangent: Array[_F, 9],
    mut effective: Array[_F, 3],
    mut crack_t: _F,
    mut stress: Array[_F, 3],
) -> Bool:
    """`concrete_s_set_trial_strain` in eight lanes; `tangent` enters as the initial tangent.
    Returns True if any lane entered compressive plasticity."""
    var dx = x - strain_c0
    var dy = y - strain_c1
    var dxy = xy - strain_c2
    var sx = tangent[0] * dx + tangent[1] * dy
    var sy = tangent[3] * dx + tangent[4] * dy
    var tau = tangent[8] * dxy
    sx += stress_c0
    sy += stress_c1
    tau += stress_c2

    var mean = 0.5 * (sx + sy)
    var diff = 0.5 * (sx - sy)
    var radius = sqrt(diff * diff + tau * tau)
    var major = mean + radius
    var minor = mean - radius
    var any_plastic = False

    var inside = major.le(ft) & minor.le(ft)
    if any(inside):
        var equivalent = sqrt(sx * sx - sx * sy + sy * sy + tau * tau * 3.0)
        var yield_value = equivalent - fc
        var plastic = inside & yield_value.gt(0.0)
        if any(plastic):
            any_plastic = True
            var inverse_equivalent = 1.0 / equivalent
            var flow_x = (sx - 0.5 * sy) * inverse_equivalent
            var flow_y = (sy - 0.5 * sx) * inverse_equivalent
            var flow_xy = 3.0 * tau * inverse_equivalent
            var cf = Array[_F, 3](fill=_F(0.0))
            cf[0] = tangent[0] * flow_x + tangent[1] * flow_y
            cf[1] = tangent[3] * flow_x + tangent[4] * flow_y
            cf[2] = tangent[8] * flow_xy
            var fcf = flow_x * cf[0] + flow_y * cf[1] + flow_xy * cf[2]
            var multiplier = yield_value / fcf
            var mx = multiplier * flow_x
            var my = multiplier * flow_y
            var mxy = multiplier * flow_xy
            var correction_x = tangent[0] * mx + tangent[1] * my
            var correction_y = tangent[3] * mx + tangent[4] * my
            var correction_xy = tangent[8] * mxy
            sx = plastic.select(sx - correction_x, sx)
            sy = plastic.select(sy - correction_y, sy)
            tau = plastic.select(tau - correction_xy, tau)
            var denominator = fcf + 1.0e-3 * E

            comptime for i in range(3):
                comptime for j in range(3):
                    var entry = tangent[3 * i + j]
                    tangent[3 * i + j] = plastic.select(entry - cf[i] * cf[j] / denominator, entry)
            var plastic_mean = 0.5 * (sx + sy)
            var plastic_diff = 0.5 * (sx - sy)
            var plastic_radius = sqrt(plastic_diff * plastic_diff + tau * tau)
            diff = plastic.select(plastic_diff, diff)
            radius = plastic.select(plastic_radius, radius)
            major = plastic.select(plastic_mean + plastic_radius, major)
            minor = plastic.select(plastic_mean - plastic_radius, minor)

    var clamp_major = minor.gt(0.0) & major.lt(-fc)
    major = clamp_major.select(-fc, major)
    var clamp_minor = major.gt(0.0) & minor.lt(-fc)
    minor = clamp_minor.select(-fc, minor)

    # A point that exceeds neither surface keeps its previous trial crack strain.
    var tensile_limit = ft + Ep * crack_c
    var major_yield = major - tensile_limit
    var major_cracks = major_yield.gt(0.0)
    crack_t = major_cracks.select(crack_c + major_yield * inverse_modulus, crack_previous)
    major = major_cracks.select(ft + Ep * crack_t, major)
    var minor_yield = minor - tensile_limit
    var minor_cracks = minor_yield.gt(0.0)
    var minor_crack = crack_c + minor_yield * inverse_modulus
    minor = minor_cracks.select(ft + Ep * minor_crack, minor)
    crack_t = (minor_cracks & crack_t.lt(minor_crack)).select(minor_crack, crack_t)

    var modified = clamp_major | clamp_minor | major_cracks | minor_cracks
    var damage_exponent = beta * crack_t
    var damaged = (major.gt(0.0) | minor.gt(0.0)) & damage_exponent.ne(0.0)
    effective[0] = sx
    effective[1] = sy
    effective[2] = tau
    stress[0] = sx
    stress[1] = sy
    stress[2] = tau
    if any(modified | damaged):
        var pos_r = radius.gt(0.0)
        var inv_r = pos_r.select(1.0 / radius, _F(0.0))
        var c = pos_r.select(diff * inv_r, _F(1.0))
        var s = pos_r.select(tau * inv_r, _F(0.0))
        if any(modified):
            var principal_mean = 0.5 * (major + minor)
            var principal_radius = 0.5 * abs(major - minor)
            var normal = principal_radius * c
            effective[0] = modified.select(principal_mean + normal, effective[0])
            effective[1] = modified.select(principal_mean - normal, effective[1])
            effective[2] = modified.select(principal_radius * s, effective[2])
            stress[0] = effective[0]
            stress[1] = effective[1]
            stress[2] = effective[2]
        if any(damaged):
            var damage = exp(damage_exponent)
            var damaged_major = (damaged & major.gt(0.0)).select(major * damage, major)
            var damaged_minor = (damaged & minor.gt(0.0)).select(minor * damage, minor)
            var damaged_mean = 0.5 * (damaged_major + damaged_minor)
            var damaged_radius = 0.5 * abs(damaged_major - damaged_minor)
            var damaged_normal = damaged_radius * c
            stress[0] = damaged.select(damaged_mean + damaged_normal, stress[0])
            stress[1] = damaged.select(damaged_mean - damaged_normal, stress[1])
            stress[2] = damaged.select(damaged_radius * s, stress[2])
    return any_plastic


@always_inline
def _evaluate_concrete[
    tangent: Bool, points: Int, banked: Bool
](
    sec_def: LayeredShellSectionDef,
    concrete_states: MutPointer[ConcreteSState, _],
    bank: ShellConcreteStates,
    strains: Pointer[Float64, _],
    first_slot: Int,
    slots: Int,
    results: MutPointer[Float64, _],
) -> Bool:
    """Update the ConcreteS states of layers `first_slot` to `first_slot + slots - 1`.

    Lane `i` holds layer `first_slot + i // points` at Gauss point `i % points`,
    so each layer's points sit in consecutive lanes for `_sum_concrete`.
    `results` holds `_CONCRETE_OUTPUTS` rows of `_CONCRETE_LANES` lanes; the
    tangent rows are written only when `tangent` is set.
    """
    var count = len(sec_def.concretes)
    var layers = sec_def.concretes.unsafe_ptr()
    var lanes = points * slots
    var uniform = sec_def.uniform_concrete
    ref first = layers[].definition
    var E = _F(first.E)
    var fc = _F(first.fc)
    var ft = _F(first.ft)
    var Ep = _F(first.Ep)
    var inverse_modulus = _F(first.inverse_modulus)
    var beta = _F(first.beta)
    var initial = Array[_F, 9](fill=_F(0.0))

    comptime for k in range(9):
        initial[k] = _F(first.initial_tangent[k])

    var base = 0
    var gp = 0
    var slot = first_slot
    var any_plastic = False
    while base < lanes:
        var active = min(_W, lanes - base)
        var indices = _I(0)
        var trial_offsets = _I(0)
        var x = _F(0.0)
        var y = _F(0.0)
        var xy = _F(0.0)
        var strain_c0 = _F(0.0)
        var strain_c1 = _F(0.0)
        var strain_c2 = _F(0.0)
        var stress_c0 = _F(0.0)
        var stress_c1 = _F(0.0)
        var stress_c2 = _F(0.0)
        var crack_c = _F(0.0)
        var crack_previous = _F(0.0)
        var material_tangent = initial.copy()

        comptime for lane in range(_W):
            var index = gp * count + slot
            indices[lane] = Int64(index)
            ref layer = layers[unsafe_offset=slot]
            var z = layer.z
            var strain = strains.unsafe_offset(gp * 8)
            x[lane] = strain[unsafe_offset=0] - z * strain[unsafe_offset=3]
            y[lane] = strain[unsafe_offset=1] - z * strain[unsafe_offset=4]
            xy[lane] = strain[unsafe_offset=2] - z * strain[unsafe_offset=5]
            comptime if banked:
                var selected = bank.selectors[unsafe_offset=gp]
                var committed = Int(selected & ShellConcreteStates.BANK_BIT)
                var trial = Int(
                    (selected ^ ShellConcreteStates.BANK_BIT) & ShellConcreteStates.BANK_BIT
                )
                var previous = committed ^ Int(selected & ShellConcreteStates.TRIAL_BIT != 0)
                trial_offsets[lane] = Int64(
                    ShellConcreteStates.HISTORY_WIDTH * index
                    + ShellConcreteStates.HISTORY_BANK_WIDTH * trial
                )
                var deformation = bank.deformation.unsafe_offset(
                    ShellConcreteStates.DEFORMATION_WIDTH * gp
                    + ShellConcreteStates.DEFORMATION_BANK_WIDTH * committed
                )
                if selected & ShellConcreteStates.INITIAL_BIT == 0:
                    strain_c0[lane] = (
                        deformation[unsafe_offset=0] - z * deformation[unsafe_offset=3]
                    )
                    strain_c1[lane] = (
                        deformation[unsafe_offset=1] - z * deformation[unsafe_offset=4]
                    )
                    strain_c2[lane] = (
                        deformation[unsafe_offset=2] - z * deformation[unsafe_offset=5]
                    )
                var history = bank.history.unsafe_offset(ShellConcreteStates.HISTORY_WIDTH * index)
                var current = history.unsafe_offset(
                    ShellConcreteStates.HISTORY_BANK_WIDTH * committed
                )
                stress_c0[lane] = current[unsafe_offset=0]
                stress_c1[lane] = current[unsafe_offset=1]
                stress_c2[lane] = current[unsafe_offset=2]
                crack_c[lane] = current[unsafe_offset=3]
                crack_previous[lane] = history[
                    unsafe_offset=ShellConcreteStates.HISTORY_BANK_WIDTH * previous + 3
                ]
            else:
                ref state = concrete_states[unsafe_offset=index]
                strain_c0[lane] = state.strain_c[0]
                strain_c1[lane] = state.strain_c[1]
                strain_c2[lane] = state.strain_c[2]
                stress_c0[lane] = state.effective_stress_c[0]
                stress_c1[lane] = state.effective_stress_c[1]
                stress_c2[lane] = state.effective_stress_c[2]
                crack_c[lane] = state.crack_strain_c
                crack_previous[lane] = state.crack_strain_t
            if not uniform:
                ref definition = layer.definition
                E[lane] = definition.E
                fc[lane] = definition.fc
                ft[lane] = definition.ft
                Ep[lane] = definition.Ep
                inverse_modulus[lane] = definition.inverse_modulus
                beta[lane] = definition.beta

                comptime for k in range(9):
                    material_tangent[k][lane] = definition.initial_tangent[k]
            # Lanes past the end repeat the last layer and point and are not stored.
            if lane + 1 < active:
                gp += 1
                if gp == points:
                    gp = 0
                    slot += 1

        var effective = Array[_F, 3](fill=_F(0.0))
        var stress = Array[_F, 3](fill=_F(0.0))
        var crack_t = _F(0.0)
        if _concrete_s_trial(
            x,
            y,
            xy,
            strain_c0,
            strain_c1,
            strain_c2,
            stress_c0,
            stress_c1,
            stress_c2,
            crack_c,
            crack_previous,
            E,
            fc,
            ft,
            Ep,
            inverse_modulus,
            beta,
            material_tangent,
            effective,
            crack_t,
            stress,
        ):
            any_plastic = True

        comptime for lane in range(_W):
            if lane < active:
                comptime if banked:
                    bank.history.unsafe_store(
                        Int(trial_offsets[lane]),
                        SIMD[DType.float64, 4](
                            effective[0][lane],
                            effective[1][lane],
                            effective[2][lane],
                            crack_t[lane],
                        ),
                    )
                else:
                    ref state = concrete_states[unsafe_offset=Int(indices[lane])]
                    state.strain_t[0] = x[lane]
                    state.strain_t[1] = y[lane]
                    state.strain_t[2] = xy[lane]
                    state.effective_stress_t[0] = effective[0][lane]
                    state.effective_stress_t[1] = effective[1][lane]
                    state.effective_stress_t[2] = effective[2][lane]
                    state.crack_strain_t = crack_t[lane]

        comptime for k in range(3):
            results.unsafe_store(k * _CONCRETE_LANES + base, stress[k])

        comptime if tangent:
            comptime for k in range(9):
                results.unsafe_store((3 + k) * _CONCRETE_LANES + base, material_tangent[k])
        base += _W
        gp += 1
        if gp == points:
            gp = 0
            slot += 1
    return any_plastic


@always_inline
def _add_concrete_layer[
    tangent: Bool
](
    z: Float64,
    weight: Float64,
    lane: Int,
    results: Pointer[Float64, _],
    stress: MutPointer[Float64, _],
    d: MutPointer[Float64, _],
):
    # The ConcreteS sum of `layered_shell_set_trial_from_offset` for one layer.
    comptime for p in range(3):
        var layer_stress = results[unsafe_offset=p * _CONCRETE_LANES + lane]
        stress[unsafe_offset=p] += layer_stress * weight
        stress[unsafe_offset=p + 3] += (z * layer_stress) * weight

        comptime if tangent:
            comptime for q in range(3):
                var weighted = (
                    results[unsafe_offset=(3 + 3 * p + q) * _CONCRETE_LANES + lane] * weight
                )
                d[unsafe_offset=p * 8 + q] += weighted
                d[unsafe_offset=p * 8 + q + 3] -= z * weighted
                d[unsafe_offset=(p + 3) * 8 + q] += z * weighted
                d[unsafe_offset=(p + 3) * 8 + q + 3] -= z * z * weighted


@always_inline
def _sum_concrete[
    tangent: Bool, points: Int
](
    sec_def: LayeredShellSectionDef,
    results: Pointer[Float64, _],
    first_slot: Int,
    slots: Int,
    stresses: MutPointer[Float64, _],
    ds: MutPointer[Float64, _],
):
    """Add layers `first_slot` to `first_slot + slots - 1` to each point's stress and tangent.

    Every stress and tangent entry receives the per-point path's terms in the
    per-point path's order. For a power-of-two point count one vector lane is
    one Gauss point; other counts sum point by point.
    """
    var layers = sec_def.concretes.unsafe_ptr()

    comptime if points & (points - 1) != 0:
        for gp in range(points):
            var stress = stresses.unsafe_offset(gp * 8)
            var d = ds.unsafe_offset(gp * 64)
            for i in range(slots):
                ref layer = layers[unsafe_offset=first_slot + i]
                _add_concrete_layer[tangent](
                    layer.z, layer.weight, i * points + gp, results, stress, d
                )
    else:
        _sum_concrete_lanes[tangent, points](layers, results, first_slot, slots, stresses, ds)


@always_inline
def _sum_concrete_lanes[
    tangent: Bool, points: Int
](
    layers: Pointer[ShellConcreteLayer, _],
    results: Pointer[Float64, _],
    first_slot: Int,
    slots: Int,
    stresses: MutPointer[Float64, _],
    ds: MutPointer[Float64, _],
):
    # `_sum_concrete` with one vector lane per Gauss point.
    comptime P = SIMD[DType.float64, points]

    comptime for p in range(3):
        var membrane = P(0.0)
        var bending = P(0.0)
        var top = Array[P, 6](fill=P(0.0))
        var bottom = Array[P, 6](fill=P(0.0))

        comptime for gp in range(points):
            membrane[gp] = stresses[unsafe_offset=gp * 8 + p]
            bending[gp] = stresses[unsafe_offset=gp * 8 + p + 3]

            comptime if tangent:
                comptime for c in range(6):
                    top[c][gp] = ds[unsafe_offset=gp * 64 + p * 8 + c]
                    bottom[c][gp] = ds[unsafe_offset=gp * 64 + (p + 3) * 8 + c]

        for i in range(slots):
            ref layer = layers[unsafe_offset=first_slot + i]
            var z = P(layer.z)
            var weight = P(layer.weight)
            var lane = i * points
            var layer_stress = results.unsafe_load[width=points](p * _CONCRETE_LANES + lane)
            membrane += layer_stress * weight
            bending += (z * layer_stress) * weight

            comptime if tangent:
                var z2 = z * z

                comptime for q in range(3):
                    var weighted = (
                        results.unsafe_load[width=points]((3 + 3 * p + q) * _CONCRETE_LANES + lane)
                        * weight
                    )
                    top[q] += weighted
                    top[q + 3] -= z * weighted
                    bottom[q] += z * weighted
                    bottom[q + 3] -= z2 * weighted

        comptime for gp in range(points):
            stresses[unsafe_offset=gp * 8 + p] = membrane[gp]
            stresses[unsafe_offset=gp * 8 + p + 3] = bending[gp]

            comptime if tangent:
                comptime for c in range(6):
                    ds[unsafe_offset=gp * 64 + p * 8 + c] = top[c][gp]
                    ds[unsafe_offset=gp * 64 + (p + 3) * 8 + c] = bottom[c][gp]


@always_inline
def _steel02_trial(
    trial_eps: _F,
    eps_c: _F,
    sig_c: _F,
    kon_c: _I,
    Fy: _F,
    E0: _F,
    b: _F,
    R0: _F,
    cR1: _F,
    cR2: _F,
    a1: _F,
    a2: _F,
    a3: _F,
    a4: _F,
    sigini: _F,
    keep: _M,
    mut history: Array[_F, 7],
    mut kon: _I,
    mut eps: _F,
    mut sig: _F,
    mut e: _F,
):
    """`steel02_trial_response` (no fuse, `pow_nonneg`, yield at Fy) in eight lanes.

    `history` enters as the committed (epsmin, epsmax, epspl, epss0, sigs0,
    epsr, sigr) and leaves as the trial history. Only lanes in `keep` are used.
    """
    var Esh = b * E0
    var epsy = Fy / E0
    eps = sigini.ne(0.0).select(trial_eps + sigini / E0, trial_eps)
    var deps = eps - eps_c
    var epsmin = history[0]
    var epsmax = history[1]
    var epspl = history[2]
    var epss0 = history[3]
    var sigs0 = history[4]
    var epsr = history[5]
    var sigr = history[6]
    kon = kon_c

    var unloaded = kon.eq(0) | kon.eq(3)
    var still = unloaded & _abs_keep_sign(deps).lt(2.220446049250313e-15)
    var start = unloaded & ~still
    if any(start):
        var negative = start & deps.lt(0.0)
        var positive = start & ~deps.lt(0.0)
        epsmax = start.select(epsy, epsmax)
        epsmin = start.select(-epsy, epsmin)
        kon = negative.select(_I(2), positive.select(_I(1), kon))
        epss0 = negative.select(epsmin, positive.select(epsmax, epss0))
        sigs0 = negative.select(-Fy, positive.select(Fy, sigs0))
        epspl = negative.select(epsmin, positive.select(epsmax, epspl))

    var moving = ~still
    var reverse_up = moving & kon.eq(2) & deps.gt(0.0)
    if any(reverse_up):
        var low = eps_c.lt(epsmin).select(eps_c, epsmin)
        var d1 = (epsmax - low) / (2.0 * (a4 * epsy))
        var shft = 1.0 + a3 * simd_pow_nonneg[_W](d1, _F(0.8))
        var target = (Fy * shft - Esh * epsy * shft - sig_c + E0 * eps_c) / (E0 - Esh)
        var target_stress = Fy * shft + Esh * (target - epsy * shft)
        kon = reverse_up.select(_I(1), kon)
        epsr = reverse_up.select(eps_c, epsr)
        sigr = reverse_up.select(sig_c, sigr)
        epsmin = reverse_up.select(low, epsmin)
        epss0 = reverse_up.select(target, epss0)
        sigs0 = reverse_up.select(target_stress, sigs0)
        epspl = reverse_up.select(epsmax, epspl)

    # deps cannot be both positive and negative, so this is the scalar `elif`.
    var reverse_down = moving & kon.eq(1) & deps.lt(0.0)
    if any(reverse_down):
        var high = eps_c.gt(epsmax).select(eps_c, epsmax)
        var d1 = (high - epsmin) / (2.0 * (a2 * epsy))
        var shft = 1.0 + a1 * simd_pow_nonneg[_W](d1, _F(0.8))
        var target = (-Fy * shft + Esh * epsy * shft - sig_c + E0 * eps_c) / (E0 - Esh)
        var target_stress = -Fy * shft + Esh * (target + epsy * shft)
        kon = reverse_down.select(_I(2), kon)
        epsr = reverse_down.select(eps_c, epsr)
        sigr = reverse_down.select(sig_c, sigr)
        epsmax = reverse_down.select(high, epsmax)
        epss0 = reverse_down.select(target, epss0)
        sigs0 = reverse_down.select(target_stress, sigs0)
        epspl = reverse_down.select(epsmin, epspl)

    var xi = _abs_keep_sign((epspl - epss0) / epsy)
    var R = R0 * (1.0 - (cR1 * xi) / (cR2 + xi))
    var epsrat = (eps - epsr) / (epss0 - epsr)
    var abs_epsrat = _abs_keep_sign(epsrat)
    # As in the scalar response: a power below half an ulp of one leaves
    # 1 + |epsrat|**R at exactly 1. Skip it when that holds in every used lane.
    var dum1 = _F(1.0)
    if not all(pow_below_half_ulp_of_one[_W](abs_epsrat, R) | still | ~keep):
        dum1 = 1.0 + simd_pow_nonneg[_W](abs_epsrat, R)
    var inverse_R = 1.0 / R
    # pow_nonneg(1, y) is exactly 1 for finite y, so skipping it is exact.
    var dum2 = _F(1.0)
    if not all((dum1.eq(1.0) & abs(inverse_R).le(Float64.MAX_FINITE)) | still | ~keep):
        dum2 = simd_pow_nonneg[_W](dum1, inverse_R)
    var stress = b * epsrat + (1.0 - b) * epsrat / dum2
    stress = stress * (sigs0 - sigr) + sigr
    var modulus = b + (1.0 - b) / (dum1 * dum2)
    modulus = modulus * (sigs0 - sigr) / (epss0 - epsr)

    sig = still.select(sigini, stress)
    e = still.select(E0, modulus)
    kon = still.select(_I(3), kon)
    history[0] = epsmin
    history[1] = epsmax
    history[2] = epspl
    history[3] = epss0
    history[4] = sigs0
    history[5] = epsr
    history[6] = sigr


@always_inline
def _evaluate_rebar(
    sec_def: LayeredShellSectionDef,
    definitions: Pointer[UniMaterialDef, _],
    states: ShellRebarStates,
    strains: Pointer[Float64, _],
    first_point: Int,
    lanes: Int,
    results: MutPointer[Float64, _],
):
    """Set the trial strain of the element's rebar points `first_point` onward.

    Point `i` is rebar layer `i % count` at Gauss point `i // count`, the order
    of the element's states, and lane `i - first_point` of `results` gets its
    stress (first row) and tangent (second row). Each lane follows
    `ShellRebarStates.set_trial` for its point's kind.
    """
    var count = len(sec_def.rebars)
    var layers = sec_def.rebars.unsafe_ptr()
    var base = 0
    var gp = first_point // count
    var slot = first_point % count
    while base < lanes:
        var active = min(_W, lanes - base)
        var indices = _I(0)
        var slots = _I(0)
        var kind = _I(0)
        var trial_eps = _F(0.0)
        var eps_c = _F(0.0)
        var sig_c = _F(0.0)
        var kon_c = _I(0)
        var previous_eps = _F(0.0)
        var previous_sig = _F(0.0)
        var previous_tangent = _F(0.0)
        var history = Array[_F, 7](fill=_F(0.0))
        var p = Array[_F, 11](fill=_F(0.0))

        comptime for lane in range(_W):
            var index = gp * count + slot
            indices[lane] = Int64(index)
            slots[lane] = Int64(slot)
            ref layer = layers[unsafe_offset=slot]
            var strain = strains.unsafe_offset(gp * 8)
            var axis = layer.axis
            if axis >= 0:
                trial_eps[lane] = (
                    strain[unsafe_offset=axis] - layer.z * strain[unsafe_offset=axis + 3]
                )
            else:
                trial_eps[lane] = (
                    (strain[unsafe_offset=0] - layer.z * strain[unsafe_offset=3])
                    * layer.direction[0]
                    + (strain[unsafe_offset=1] - layer.z * strain[unsafe_offset=4])
                    * layer.direction[1]
                    + (strain[unsafe_offset=2] - layer.z * strain[unsafe_offset=5])
                    * layer.direction[2]
                )
            ref point = states.points[unsafe_offset=index]
            kind[lane] = Int64(point.kind)
            eps_c[lane] = point.committed_strain
            sig_c[lane] = point.committed_stress
            kon_c[lane] = Int64(point.committed_history.kon)
            previous_eps[lane] = point.strain
            previous_sig[lane] = point.stress
            previous_tangent[lane] = point.tangent
            history[0][lane] = point.committed_history.epsmin
            history[1][lane] = point.committed_history.epsmax
            history[2][lane] = point.committed_history.epspl
            history[3][lane] = point.committed_history.epss0
            history[4][lane] = point.committed_history.sigs0
            history[5][lane] = point.committed_history.epsr
            history[6][lane] = point.committed_history.sigr
            ref definition = definitions[unsafe_offset=layer.definition]
            p[0][lane] = definition.p0
            p[1][lane] = definition.p1
            p[2][lane] = definition.p2
            p[3][lane] = definition.p3
            p[4][lane] = definition.p4
            p[5][lane] = definition.p5
            p[6][lane] = definition.p6
            p[7][lane] = definition.p7
            p[8][lane] = definition.p8
            p[9][lane] = definition.p9
            p[10][lane] = definition.p10
            # Lanes past the end repeat the last point and are not stored.
            if lane + 1 < active:
                slot += 1
                if slot == count:
                    slot = 0
                    gp += 1

        var steel = kind.eq(Int64(ShellRebarKind.Steel02))
        var elastic = kind.eq(Int64(ShellRebarKind.Elastic))
        var sig = previous_sig
        var e = previous_tangent

        # The bank's `_steel02_trial`: a repeated trial strain keeps the response.
        var steel_update = steel & ~(trial_eps.eq(previous_eps) & p[10].eq(0.0))
        if any(steel_update):
            var kon = _I(0)
            var eps = _F(0.0)
            var trial_sig = _F(0.0)
            var trial_e = _F(0.0)
            _steel02_trial(
                trial_eps,
                eps_c,
                sig_c,
                kon_c,
                p[0],
                p[1],
                p[2],
                p[3],
                p[4],
                p[5],
                p[6],
                p[7],
                p[8],
                p[9],
                p[10],
                steel_update,
                history,
                kon,
                eps,
                trial_sig,
                trial_e,
            )
            sig = steel_update.select(trial_sig, sig)
            e = steel_update.select(trial_e, e)

            comptime for lane in range(_W):
                if lane < active and steel_update[lane]:
                    ref point = states.points[unsafe_offset=Int(indices[lane])]
                    point.strain = eps[lane]
                    point.stress = trial_sig[lane]
                    point.tangent = trial_e[lane]
                    if kon[lane] != kon_c[lane] or Int64(point.index_or_trial_kon) != kon_c[lane]:
                        point.history.epsmin = history[0][lane]
                        point.history.epsmax = history[1][lane]
                        point.history.epspl = history[2][lane]
                        point.history.epss0 = history[3][lane]
                        point.history.sigs0 = history[4][lane]
                        point.history.epsr = history[5][lane]
                        point.history.sigr = history[6][lane]
                        point.history.kon = Int(kon[lane])
                        point.index_or_trial_kon = Int(kon[lane])

        # The bank's `_elastic_trial`: no strain rate and no actuator control
        # strain; p0 is E, p1 eta, p2 the negative modulus when p3 is set.
        var elastic_update = elastic & ~(trial_eps.eq(previous_eps) & p[1].eq(0.0))
        if any(elastic_update):
            var modulus = (trial_eps.lt(0.0) & p[3].ne(0.0)).select(p[2], p[0])
            var control = _F(0.0)
            var rate = _F(0.0)
            var elastic_stress = modulus * (trial_eps - control) + p[1] * rate
            sig = elastic_update.select(elastic_stress, sig)
            e = elastic_update.select(modulus, e)

            comptime for lane in range(_W):
                if lane < active and elastic_update[lane]:
                    ref point = states.points[unsafe_offset=Int(indices[lane])]
                    point.strain = trial_eps[lane]
                    point.stress = elastic_stress[lane]
                    point.tangent = modulus[lane]

        var generic = ~(steel | elastic)
        if any(generic):
            comptime for lane in range(_W):
                if lane < active and generic[lane]:
                    var response = states.set_trial(
                        definitions[
                            unsafe_offset=layers[unsafe_offset=Int(slots[lane])].definition
                        ],
                        Int(indices[lane]),
                        trial_eps[lane],
                    )
                    sig[lane] = response[0]
                    e[lane] = response[1]
        results.unsafe_store(base, sig)
        results.unsafe_store(_REBAR_LANES + base, e)
        base += _W
        slot += 1
        if slot == count:
            slot = 0
            gp += 1


@always_inline
def _sum_rebar[
    tangent: Bool
](
    sec_def: LayeredShellSectionDef,
    results: Pointer[Float64, _],
    first_point: Int,
    lanes: Int,
    stresses: MutPointer[Float64, _],
    ds: MutPointer[Float64, _],
):
    """Add rebar points `first_point` onward to their Gauss points, in layer order."""
    var count = len(sec_def.rebars)
    var layers = sec_def.rebars.unsafe_ptr()
    var gp = first_point // count
    var slot = first_point % count
    for i in range(lanes):
        ref layer = layers[unsafe_offset=slot]
        var stress = stresses.unsafe_offset(gp * 8)
        var d = ds.unsafe_offset(gp * 64)
        var sig_t = results[unsafe_offset=i]
        var tangent_t = results[unsafe_offset=_REBAR_LANES + i]
        var axis = layer.axis
        if axis >= 0:
            var moment = axis + 3
            stress[unsafe_offset=axis] += sig_t * layer.weight
            stress[unsafe_offset=moment] += sig_t * layer.moment_weight

            comptime if tangent:
                d[unsafe_offset=axis * 8 + axis] += tangent_t * layer.weight
                d[unsafe_offset=axis * 8 + moment] -= tangent_t * layer.moment_weight
                d[unsafe_offset=moment * 8 + axis] += tangent_t * layer.moment_weight
                d[unsafe_offset=moment * 8 + moment] -= tangent_t * layer.bending_weight
        else:
            var resultant = Pointer(to=layer.resultant[0]).unsafe_load[width=8]()
            stress.unsafe_store(0, stress.unsafe_load[width=8]() + sig_t * resultant)

            comptime if tangent:
                var contribution = Pointer(to=layer.tangent[0])

                comptime for row in range(6):
                    var values = d.unsafe_load[width=8](row * 8)
                    d.unsafe_store(
                        row * 8, values + tangent_t * contribution.unsafe_load[width=8](row * 8)
                    )
        slot += 1
        if slot == count:
            slot = 0
            gp += 1


@always_inline
def _prefetch_bytes(base: Pointer[Float64, _], bytes: Int):
    if bytes <= 0:
        return
    var byte = 0
    while byte < bytes:
        prefetch(base.unsafe_offset(byte // 8))
        byte += 64
    prefetch(base.unsafe_offset((bytes - 1) // 8))


def layered_shell_set_trial_batch[
    tangent: Bool, points: Int, banked: Bool = False
](
    sec_def: LayeredShellSectionDef,
    definitions: Pointer[UniMaterialDef, _],
    states: ShellRebarStates,
    concrete_states: MutPointer[ConcreteSState, _],
    strains: Pointer[Float64, _],
    stresses: MutPointer[Float64, _],
    ds: MutPointer[Float64, _],
    bank: ShellConcreteStates = ShellConcreteStates.dangling(),
    plastic_flag: Optional[Pointer[UInt8, MutUntrackedOrigin]] = None,
):
    """`layered_shell_set_trial_from_offset` for all `points` Gauss points of an element.

    Requires `sec_def.batch`. `strains` and `stresses` hold 8 entries per point
    and `ds` 64. `states` and `concrete_states` address the first point's first
    rebar and ConcreteS state, and each point's states follow the previous
    point's, as the shell kernels lay them out. Residual-only calls leave `ds`
    untouched.
    """
    var rebar_count = len(sec_def.rebars)
    var concrete_count = len(sec_def.concretes)
    # The element's states are contiguous: start loading them before use.
    for i in range(points * rebar_count):
        var point = states.points.unsafe_offset(i)
        prefetch(point.unsafe_bitcast[Float64]())
        prefetch(Pointer(to=point[].committed_history).unsafe_bitcast[Float64]())
    comptime if banked:
        _prefetch_bytes(
            bank.history,
            points * concrete_count * ShellConcreteStates.HISTORY_WIDTH * size_of[Float64](),
        )
    else:
        _prefetch_bytes(
            concrete_states.unsafe_bitcast[Float64](),
            points * concrete_count * size_of[ConcreteSState](),
        )

    var elastic = Pointer(to=sec_def.elastic_tangent[0])
    for gp in range(points):
        var eps = strains.unsafe_load[width=8](gp * 8)

        comptime for i in range(8):
            var row = elastic.unsafe_load[width=8](i * 8)
            stresses[unsafe_offset=gp * 8 + i] = (row * eps).reduce_add()

            comptime if tangent:
                ds.unsafe_store(gp * 64 + i * 8, row)

    if concrete_count > 0:
        var results = Array[Float64, _CONCRETE_OUTPUTS * _CONCRETE_LANES](uninitialized=True)
        var output = Pointer(to=results[0])
        comptime layers_per_chunk = max(1, _CONCRETE_LANES // points)
        var first = 0
        while first < concrete_count:
            var slots = min(layers_per_chunk, concrete_count - first)
            if _evaluate_concrete[tangent, points, banked](
                sec_def, concrete_states, bank, strains, first, slots, output
            ):
                if plastic_flag:
                    plastic_flag.value()[] = 1
            _sum_concrete[tangent, points](sec_def, output, first, slots, stresses, ds)
            first += slots

        comptime if banked:
            for gp in range(points):
                bank.write_trial_deformation(gp, strains.unsafe_offset(8 * gp))

    if rebar_count > 0:
        var results = Array[Float64, 2 * _REBAR_LANES](uninitialized=True)
        var output = Pointer(to=results[0])
        var total = points * rebar_count
        var first = 0
        while first < total:
            var lanes = min(_REBAR_LANES, total - first)
            _evaluate_rebar(sec_def, definitions, states, strains, first, lanes, output)
            _sum_rebar[tangent](sec_def, output, first, lanes, stresses, ds)
            first += lanes
