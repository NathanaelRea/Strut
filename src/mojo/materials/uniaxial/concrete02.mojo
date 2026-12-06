from std.math import pow

from tag_types import UniMaterialTypeTag
from materials.uniaxial.core import (
    _abs,
    StressTangent,
    UniMaterialDefinition,
    UniMaterialPointState,
)


def _concrete02_tens_envlp(
    fc: Float64,
    epsc0: Float64,
    ft: Float64,
    Ets: Float64,
    strain: Float64,
    initial_stiffness: Optional[Float64] = None,
    eurocode_thermal: Bool = False,
) -> StressTangent:
    var Ec0 = initial_stiffness.value() if initial_stiffness else (2.0 * fc) / epsc0
    if eurocode_thermal:
        Ec0 = 1.5 * fc / epsc0
    var eps0 = ft / Ec0
    var epsu = ft * (1.0 / Ets + 1.0 / Ec0)
    if strain <= eps0:
        return StressTangent(strain * Ec0, Ec0)
    elif strain <= epsu:
        return StressTangent(ft - Ets * (strain - eps0), -0.1 * Ets if eurocode_thermal else -Ets)
    else:
        return StressTangent(1.0e-10 if initial_stiffness or eurocode_thermal else 0.0, 1.0e-10)


def _concrete02_compr_envlp(
    fc: Float64,
    epsc0: Float64,
    fcu: Float64,
    epscu: Float64,
    strain: Float64,
    initial_stiffness: Optional[Float64] = None,
    eurocode_thermal: Bool = False,
) -> StressTangent:
    var Ec0 = (2.0 * fc) / epsc0
    var rat = strain / epsc0
    if eurocode_thermal and strain > epsc0:
        var cube = rat * rat * rat
        return StressTangent(
            3.0 * rat * fc / (2.0 + cube),
            3.0 * fc / epsc0 / (2.0 + cube) * (1.0 - 3.0 / (2.0 / cube + 1.0)),
        )
    if not eurocode_thermal and strain >= epsc0:
        if initial_stiffness:
            var Ec = initial_stiffness.value()
            var secant = fc / epsc0
            var exponent = 400.0 if secant >= Ec else Ec / (Ec - secant)
            var power = pow(rat, exponent)
            var denominator = exponent - 1.0 + power
            return StressTangent(
                fc * rat * exponent / denominator,
                fc * exponent * (exponent - 1.0) * (1.0 - power) / (pow(denominator, 2.0) * epsc0),
            )
        var sig = fc * rat * (2.0 - rat)
        var Ect = Ec0 * (1.0 - rat)
        return StressTangent(sig, Ect)
    elif strain > epscu:
        var sig = (fcu - fc) * (strain - epsc0) / (epscu - epsc0) + fc
        var Ect = (fcu - fc) / (epscu - epsc0)
        return StressTangent(sig, Ect)
    else:
        return StressTangent(fcu, 1.0e-10)


def _concrete02_set_trial(
    mat_def: UniMaterialDefinition, mut state: UniMaterialPointState, strain: Float64
):
    concrete02_response(
        mat_def,
        strain,
        state.eps_c,
        state.sig_c,
        state.c2_ecmin_c,
        state.c2_dept_c,
        state.sig_t,
        state.tangent_t,
        state.c2_ecmin_t,
        state.c2_dept_t,
    )
    state.eps_t = strain
    state.eps_p_t = state.eps_p_c
    state.alpha_t = state.alpha_c


@always_inline
def concrete02_response(
    mat_def: UniMaterialDefinition,
    strain: Float64,
    committed_strain: Float64,
    committed_stress: Float64,
    committed_minimum: Float64,
    committed_tension: Float64,
    mut stress: Float64,
    mut tangent: Float64,
    mut minimum: Float64,
    mut tension: Float64,
):
    var fc = mat_def.p0
    var epsc0 = mat_def.p1
    var fcu = mat_def.p2
    var epscu = mat_def.p3
    var rat = mat_def.p4
    var ft = mat_def.p5
    var Ets = mat_def.p6

    var eurocode_thermal = mat_def.mat_type == UniMaterialTypeTag.ConcreteECThermal
    var initial_stiffness: Optional[Float64] = None
    if mat_def.mat_type == UniMaterialTypeTag.Concrete02IS:
        initial_stiffness = mat_def.p7
    var Ec0 = initial_stiffness.value() if initial_stiffness else (2.0 * fc) / epsc0

    if eurocode_thermal:
        Ec0 = 1.5 * fc / epsc0

    minimum = committed_minimum
    tension = committed_tension

    var deps = strain - committed_strain
    if (
        mat_def.mat_type != UniMaterialTypeTag.Concrete02Thermal
        and not eurocode_thermal
        and _abs(deps) < 2.220446049250313e-16
    ):
        # OpenSees preserves the preceding trial stress and tangent here.
        return

    if strain < minimum:
        var env = _concrete02_compr_envlp(
            fc, epsc0, fcu, epscu, strain, initial_stiffness, eurocode_thermal
        )
        stress = env.stress
        tangent = env.tangent
        minimum = strain
        return

    var epsr = (fcu - rat * Ec0 * epscu) / (Ec0 * (1.0 - rat))
    var sigmr = Ec0 * epsr

    var sigmm_env = _concrete02_compr_envlp(
        fc, epsc0, fcu, epscu, minimum, initial_stiffness, eurocode_thermal
    )
    var sigmm = sigmm_env.stress

    var er = (sigmm - sigmr) / (minimum - epsr)
    var ept = minimum - sigmm / er

    if strain <= ept:
        var sigmin = sigmm + er * (strain - minimum)
        var sigmax = 0.5 * er * (strain - ept)
        stress = committed_stress + Ec0 * deps
        tangent = Ec0
        if stress <= sigmin:
            stress = sigmin
            tangent = er
        if stress >= sigmax:
            stress = sigmax
            tangent = 0.5 * er
        return

    var epn = ept + tension
    if strain <= epn:
        var sicn_env = _concrete02_tens_envlp(
            fc, epsc0, ft, Ets, tension, initial_stiffness, eurocode_thermal
        )
        var e = Ec0
        if tension != 0.0:
            e = sicn_env.stress / tension
        tangent = e
        stress = e * (strain - ept)
    else:
        var env = _concrete02_tens_envlp(
            fc, epsc0, ft, Ets, strain - ept, initial_stiffness, eurocode_thermal
        )
        stress = env.stress
        tangent = env.tangent
        tension = strain - ept
