from materials.uniaxial.confined_concrete01 import (
    ConfinedConcreteParameters,
    ConfinedTransverseSteel,
    confined_concrete_envelope,
)
from materials.uniaxial.sand_cpt import qb_sand_cpt_points, tz_sand_cpt_points
from std.memory import ArcPointer
from materials.uniaxial.pinching4 import Pinching4History
from materials.uniaxial.bar_slip import bar_slip_backbone
from materials.uniaxial.reinforcing_steel import ReinforcingSteelHistory
from materials.uniaxial.multilinear import StressStrainPoint, elastic_multilinear_response
from std.math import isfinite
from solver.run_case.input_types import MaterialInput, ParallelComponentInput
from materials.uniaxial.core import UniMaterialDef
from tag_types import UniMaterialTypeTag
from engine_api.case_builder import CaseBuilder, require_builder


def add_elastic_material(
    mut self: CaseBuilder,
    tag: Int,
    modulus: Float64,
    viscosity: Float64 = 0.0,
    negative_modulus: Optional[Float64] = None,
) raises:
    var material = MaterialInput()
    material.id = tag
    material.type = "Elastic"
    material.E = modulus
    material.viscous_coefficient = viscosity
    material.elastic_negative_modulus = negative_modulus
    add_material(self, material)


def add_elastic_pp_material(
    mut self: CaseBuilder,
    tag: Int,
    modulus: Float64,
    positive: Float64,
    negative: Float64,
    offset: Float64,
) raises:
    require_builder(isfinite(positive) and isfinite(negative) and isfinite(offset) and modulus > 0)
    var material = MaterialInput()
    material.id = tag
    material.type = "ElasticPP"
    material.E = modulus
    material.direct_uniaxial_def = UniMaterialDef(
        UniMaterialTypeTag.ElasticPP, modulus, abs(positive), -abs(negative), offset
    )
    add_material(self, material)


def add_material(mut self: CaseBuilder, material: MaterialInput) raises:
    require_builder(
        self.dimension > 0
        and self.analysis_state.steps == 0
        and (
            material.id
            not in self.materials_state.nd_tags if material.nd_material else material.id
            not in self.materials_state.uniaxial_tags
        )
    )
    require_builder(isfinite(material.E))
    self.input.materials.append(material)
    var index = len(self.input.materials) - 1
    while index > 0 and (
        self.input.materials[index - 1].id > material.id
        or (
            self.input.materials[index - 1].id == material.id
            and self.input.materials[index - 1].nd_material
            and not material.nd_material
        )
    ):
        self.input.materials[index] = self.input.materials[index - 1]
        index -= 1
    self.input.materials[index] = material
    self.materials_state.material_tags.add(material.id)
    if material.nd_material:
        self.materials_state.nd_tags.add(material.id)
    else:
        self.materials_state.uniaxial_tags.add(material.id)


def add_ent(
    mut self: CaseBuilder,
    tag: Int,
    E: Float64,
    ent_a: Float64 = 0.0,
    ent_b: Float64 = 1.0,
    has_b: Bool = False,
) raises:
    var material = MaterialInput()
    material.id = tag
    material.type = "ENT"
    material.E = E
    material.ent_a = ent_a
    material.ent_b = ent_b
    material.b = ent_b if has_b else 0.0
    add_material(self, material)


def add_steel01(
    mut self: CaseBuilder,
    tag: Int,
    kind: String,
    Fy: Float64,
    E0: Float64,
    b: Float64,
    isotropic: List[Float64],
) raises:
    var material = MaterialInput()
    material.id = tag
    material.type = kind
    material.Fy = Fy
    material.E0 = E0
    material.b = b
    if len(isotropic) == 4:
        material.a1 = isotropic[0]
        material.a2 = isotropic[1]
        material.a3 = isotropic[2]
        material.a4 = isotropic[3]
        material.has_a1 = True
        material.has_a2 = True
        material.has_a3 = True
        material.has_a4 = True
    add_material(self, material)


def add_steel02(
    mut self: CaseBuilder, tag: Int, Fy: Float64, E0: Float64, b: Float64, extra: List[Float64]
) raises:
    var material = MaterialInput()
    material.id = tag
    material.type = "Steel02"
    material.Fy = Fy
    material.E0 = E0
    material.b = b
    if len(extra) > 0:
        material.has_r0 = True
        material.R0 = extra[0]
    if len(extra) > 1:
        material.has_cr1 = True
        material.cR1 = extra[1]
    if len(extra) > 2:
        material.has_cr2 = True
        material.cR2 = extra[2]
    if len(extra) > 3:
        material.has_a1 = True
        material.a1 = extra[3]
    if len(extra) > 4:
        material.has_a2 = True
        material.a2 = extra[4]
    if len(extra) > 5:
        material.has_a3 = True
        material.a3 = extra[5]
    if len(extra) > 6:
        material.has_a4 = True
        material.a4 = extra[6]
    if len(extra) > 7:
        material.has_siginit = True
        material.sigInit = extra[7]
    add_material(self, material)


def add_concrete(
    mut self: CaseBuilder,
    tag: Int,
    kind: String,
    fpc: Float64,
    epsc0: Float64,
    fpcu: Float64,
    epscu: Float64,
    rat: Float64 = 0.0,
    ft: Float64 = 0.0,
    Ets: Float64 = 0.0,
) raises:
    var material = MaterialInput()
    material.id = tag
    material.type = kind
    material.fpc = fpc
    material.epsc0 = epsc0
    material.fpcu = fpcu
    material.epscu = epscu
    if kind == "Concrete02":
        material.has_rat = True
        material.rat = rat
        material.has_ft = True
        material.ft = ft
        material.has_ets = True
        material.Ets = Ets
    add_material(self, material)


def add_soil_spring(
    mut self: CaseBuilder,
    tag: Int,
    kind: String,
    soil_type: Int,
    soil_ultimate: Float64,
    soil_disp50: Float64,
    soil_drag_or_suction: Float64 = 0.0,
    soil_dashpot: Float64 = 0.0,
) raises:
    var material = MaterialInput()
    material.id = tag
    material.type = kind
    material.soil_type = soil_type
    material.soil_ultimate = soil_ultimate
    material.soil_disp50 = soil_disp50
    material.soil_drag_or_suction = soil_drag_or_suction
    material.soil_dashpot = soil_dashpot
    add_material(self, material)


def add_viscous(mut self: CaseBuilder, tag: Int, coefficient: Float64, alpha: Float64) raises:
    var material = MaterialInput()
    material.id = tag
    material.type = "Viscous"
    material.viscous_coefficient = coefficient
    material.viscous_exponent = alpha if alpha >= 0 else 1.0
    add_material(self, material)


def add_viscous_damper(
    mut self: CaseBuilder,
    tag: Int,
    K: Float64,
    C: Float64,
    alpha: Float64,
    LGap: Float64,
    NM: Float64,
    RelTol: Float64,
    AbsTol: Float64,
    MaxHalf: Float64,
) raises:
    var material = MaterialInput()
    material.id = tag
    material.type = "ViscousDamper"
    material.K = K
    material.C = C
    material.alpha = alpha
    material.LGap = LGap
    material.NM = NM
    material.RelTol = RelTol
    material.AbsTol = AbsTol
    material.MaxHalf = MaxHalf
    add_material(self, material)


def add_direct_uniaxial(
    mut self: CaseBuilder, tag: Int, kind: String, var definition: UniMaterialDef
) raises:
    var material = MaterialInput()
    material.id = tag
    material.type = kind
    if kind == "BilinearOilDamper":
        material.K = definition.p0
        material.C = definition.p1
        material.LGap = definition.p4
        material.NM = definition.p5
        material.RelTol = definition.p6
        material.AbsTol = definition.p7
        material.MaxHalf = definition.p8
    elif kind == "PySimple3":
        material.C = definition.p3
    elif kind == "ViscoelasticGap":
        material.K = definition.p0
        material.C = definition.p1
    elif kind == "SteelBRB":
        material.E = definition.p0
    elif kind == "Concrete07":
        material.fpc = definition.p0
        material.epsc0 = definition.p1
    material.direct_uniaxial_def = definition^
    add_material(self, material)


def add_bar_slip(
    mut self: CaseBuilder,
    tag: Int,
    inputs: List[Float64],
    weak: Bool,
    column: Bool,
    damage: Int,
    unit: Int,
) raises:
    require_builder(len(inputs) == 10)
    var values = bar_slip_backbone(inputs, weak, column, damage, unit)
    var history = Pinching4History(values, False, damage)
    var definition = UniMaterialDef(
        UniMaterialTypeTag.BarSlip, history.initial_tangent, 0.0, Float64(damage), 0.0
    )
    definition.parameters = ArcPointer(values^)
    add_direct_uniaxial(self, tag, "BarSlip", definition^)


def add_hardening(
    mut self: CaseBuilder,
    tag: Int,
    E: Float64,
    yield_stress: Float64,
    isotropic: Float64,
    kinematic: Float64,
    eta: Float64 = 0.0,
    drain: Bool = False,
) raises:
    var material = MaterialInput()
    material.id = tag
    material.type = "Hardening02" if drain else "Hardening"
    if not drain:
        require_builder(E > 0 and E + isotropic + kinematic != 0)
    material.E = E
    material.direct_uniaxial_def = UniMaterialDef(
        UniMaterialTypeTag.DrainHardening if drain else UniMaterialTypeTag.Hardening,
        E,
        yield_stress,
        isotropic,
        kinematic,
    )
    material.direct_uniaxial_def.p4 = eta
    add_material(self, material)


def add_gap(
    mut self: CaseBuilder,
    tag: Int,
    E: Float64,
    Fy: Float64,
    gap: Float64,
    eta: Float64,
    damage: Bool,
) raises:
    var material = MaterialInput()
    material.id = tag
    material.type = "ElasticPPGap"
    require_builder(E != 0 or Fy != 0)
    material.E = E
    material.Fy = Fy
    var modulus = E if E != 0 else abs(Fy) / 0.002
    material.direct_uniaxial_def = UniMaterialDef(
        UniMaterialTypeTag.ElasticPPGap, modulus, Fy, gap, eta if eta < 1 else 0.0
    )
    material.direct_uniaxial_def.p4 = 1.0 if damage else 0.0
    add_material(self, material)


def add_elastic_bilin(
    mut self: CaseBuilder,
    tag: Int,
    first: Float64,
    second: Float64,
    breakpoint: Float64,
    negative_first: Float64,
    negative_second: Float64,
    negative_breakpoint: Float64,
) raises:
    var material = MaterialInput()
    material.id = tag
    material.type = "ElasticBilin"
    material.direct_uniaxial_def = UniMaterialDef(
        UniMaterialTypeTag.ElasticBilin,
        first,
        second,
        abs(breakpoint),
        negative_first,
        negative_second,
        -abs(negative_breakpoint),
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    )
    add_material(self, material)


def add_ratchet(
    mut self: CaseBuilder, tag: Int, E: Float64, travel: Float64, initial: Float64, mode: Int
) raises:
    var material = MaterialInput()
    material.id = tag
    material.type = "Ratchet"
    require_builder(E > 0 and (mode != 1 or travel > 0))
    material.E = E
    material.direct_uniaxial_def = UniMaterialDef(
        UniMaterialTypeTag.Ratchet, E, travel, initial, Float64(mode)
    )
    add_material(self, material)


def add_concrete04(
    mut self: CaseBuilder,
    tag: Int,
    fpc: Float64,
    epsc0: Float64,
    epscu: Float64,
    Ec: Float64,
    ft: Optional[Float64] = None,
    etu: Float64 = 0.0,
    beta: Float64 = 0.1,
) raises:
    var material = MaterialInput()
    material.id = tag
    material.type = "Concrete04"
    material.fpc = fpc
    material.epsc0 = epsc0
    material.epscu = epscu
    material.has_ft = Bool(ft)
    material.ft = ft.value() if ft else 0.0
    material.direct_uniaxial_def = UniMaterialDef(
        UniMaterialTypeTag.Concrete04, -abs(fpc), -abs(epsc0), -abs(epscu), Ec
    )
    material.direct_uniaxial_def.p4 = max(material.ft, 0.0)
    material.direct_uniaxial_def.p5 = etu
    material.direct_uniaxial_def.p6 = beta
    add_material(self, material)


def add_concrete06(
    mut self: CaseBuilder,
    tag: Int,
    fc: Float64,
    eo: Float64,
    r: Float64,
    k: Float64,
    alphaC: Float64,
    fcr: Float64,
    ecr: Float64,
    b: Float64,
    alphaT: Float64,
) raises:
    var material = MaterialInput()
    material.id = tag
    material.type = "Concrete06"
    material.b = b
    material.direct_uniaxial_def = UniMaterialDef(
        UniMaterialTypeTag.Concrete06,
        -abs(fc),
        -abs(eo),
        r,
        k,
        alphaC,
        fcr,
        ecr,
        b,
        alphaT,
        0.0,
        0.0,
    )
    add_material(self, material)


def add_steelmpf(
    mut self: CaseBuilder,
    tag: Int,
    fyp: Float64,
    fyn: Float64,
    E0: Float64,
    bp: Float64,
    bn: Float64,
    R0: Float64,
    cR1: Float64,
    cR2: Float64,
    a1: Float64 = 0.0,
    a2: Float64 = 1.0,
    a3: Float64 = 0.0,
    a4: Float64 = 1.0,
) raises:
    var material = MaterialInput()
    material.id = tag
    material.type = "SteelMPF"
    material.direct_uniaxial_def = UniMaterialDef(
        UniMaterialTypeTag.SteelMPF, fyp, fyn, E0, bp, bn, R0, cR1, cR2, a1, a2, a3, a4
    )
    add_material(self, material)


def add_selfcentering(
    mut self: CaseBuilder,
    tag: Int,
    k1: Float64,
    k2: Float64,
    ActF: Float64,
    beta: Float64,
    SlipDef: Float64 = 0.0,
    BearDef: Float64 = 0.0,
    rBear: Float64 = 0.0,
) raises:
    var material = MaterialInput()
    material.id = tag
    material.type = "SelfCentering"
    material.direct_uniaxial_def = UniMaterialDef(
        UniMaterialTypeTag.SelfCentering,
        k1,
        k2,
        ActF,
        beta,
        SlipDef,
        BearDef,
        rBear,
        0.0,
        0.0,
        0.0,
        0.0,
    )
    add_material(self, material)


def add_boucwen(
    mut self: CaseBuilder,
    tag: Int,
    alpha: Float64,
    k0: Float64,
    exponent: Float64,
    gamma: Float64,
    beta: Float64,
    A0: Float64,
    deltaA: Float64,
    deltaNu: Float64,
    deltaEta: Float64,
    tolerance: Float64,
    iterations: Int,
) raises:
    var material = MaterialInput()
    material.id = tag
    material.type = "BoucWen"
    material.alpha = alpha
    material.direct_uniaxial_def = UniMaterialDef(
        UniMaterialTypeTag.BoucWen,
        alpha,
        k0,
        exponent,
        gamma,
        beta,
        A0,
        deltaA,
        deltaNu,
        deltaEta,
        tolerance,
        Float64(iterations),
    )
    add_material(self, material)


def add_concrete_cm(
    mut self: CaseBuilder,
    tag: Int,
    fpcc: Float64,
    epcc: Float64,
    Ec: Float64,
    rc: Float64,
    xcrn: Float64,
    ft: Float64,
    et: Float64,
    rt: Float64,
    xcrp: Float64,
    gap_close: Int,
    monotonic: Int,
) raises:
    var material = MaterialInput()
    material.id = tag
    material.type = "ConcreteCM"
    require_builder(gap_close in [0, 1] and monotonic in [0, 1])
    material.direct_uniaxial_def = UniMaterialDef(
        UniMaterialTypeTag.ConcreteCM,
        fpcc,
        epcc,
        Ec,
        rc,
        xcrn,
        ft,
        et,
        rt,
        xcrp,
        Float64(gap_close),
        Float64(monotonic),
    )
    add_material(self, material)


def add_asd_steel_slip(
    mut self: CaseBuilder, tag: Int, base: Int, var definition: UniMaterialDef
) raises:
    require_builder(base in self.materials_state.uniaxial_tags)
    var material = MaterialInput()
    material.id = tag
    material.type = "ASDSteel1D"
    material.base_material = base
    material.direct_uniaxial_def = definition^
    add_material(self, material)


def add_ductile_fracture(
    mut self: CaseBuilder, tag: Int, base: Int, properties: UniMaterialDef
) raises:
    require_builder(base in self.materials_state.uniaxial_tags)
    var material = MaterialInput()
    material.id = tag
    material.type = "DuctileFracture"
    material.base_material = base
    material.direct_uniaxial_def = properties
    add_material(self, material)


def add_penalty_material(
    mut self: CaseBuilder, tag: Int, base: Int, penalty: Float64, add_stress: Bool
) raises:
    require_builder(base in self.materials_state.uniaxial_tags)
    var material = MaterialInput()
    material.id = tag
    material.type = "Penalty"
    material.base_material = base
    material.direct_uniaxial_def = UniMaterialDef(
        UniMaterialTypeTag.Penalty, 0.0, penalty, Float64(add_stress), 0.0
    )
    add_material(self, material)


def add_creep_wrapper(
    mut self: CaseBuilder,
    tag: Int,
    kind: String,
    base: Int,
    var parameters: List[Float64],
    concrete: SIMD[DType.float64, 4],
) raises:
    require_builder(base < 0 or base in self.materials_state.uniaxial_tags)
    var material = MaterialInput()
    material.id = tag
    material.type = kind
    material.base_material = base
    var definition = UniMaterialDef(
        UniMaterialTypeTag.CreepWrapper, 0.0, Float64(kind == "CreepShrinkageACI209"), 0.0, 0.0
    )
    definition.p4 = concrete[0]
    definition.p5 = concrete[1]
    definition.p6 = concrete[2]
    definition.p7 = concrete[3]
    definition.parameters = ArcPointer(parameters^)
    material.direct_uniaxial_def = definition^
    add_material(self, material)


def add_material_wrapper(
    mut self: CaseBuilder,
    tag: Int,
    kind: String,
    base: Int,
    offset: Float64 = 0.0,
    minimum: Float64 = -1.0e16,
    maximum: Float64 = 1.0e16,
    fatigue_scale: Float64 = 0.191,
    fatigue_limit: Float64 = 1.0,
    fatigue_slope: Float64 = -0.458,
) raises:
    require_builder(base in self.materials_state.uniaxial_tags)
    var material = MaterialInput()
    material.id = tag
    material.type = kind
    material.base_material = base
    material.initial_offset = offset
    material.strain_min = minimum
    material.strain_max = maximum
    if kind == "Fatigue":
        material.E0 = fatigue_scale
        material.fatigue_dmax = fatigue_limit
        material.fatigue_slope = fatigue_slope
    if kind == "InitStressMaterial":
        material.has_siginit = True
        material.sigInit = offset
    add_material(self, material)


def add_composite_material(
    mut self: CaseBuilder,
    tag: Int,
    kind: String,
    children: List[Int],
    factors: List[Float64],
    iterations: Int = 1,
    tolerance: Float64 = 1.0e-10,
) raises:
    require_builder(len(children) > 0 and (len(factors) == 0 or len(factors) == len(children)))
    var material = MaterialInput()
    material.id = tag
    material.type = kind
    material.series_iterations = iterations
    material.series_tolerance = tolerance
    var components: List[ParallelComponentInput] = []
    for i in range(len(children)):
        require_builder(children[i] in self.materials_state.uniaxial_tags)
        var factor = factors[i] if len(factors) > 0 else 1.0
        components.append(ParallelComponentInput(children[i], factor))
    material.parallel_components = components^
    add_material(self, material)


def add_hysteretic_values(
    mut self: CaseBuilder, tag: Int, kind: String, values: List[Float64]
) raises:
    var material = MaterialInput()
    material.id = tag
    material.type = kind
    if kind == "Hysteretic" and len(values) <= 13:
        for i in range(len(values)):
            var position = i if i < 2 else i + 2 if i < 6 else i + 4
            material.uniaxial_values[position] = values[i]
        for i in range(2):
            material.uniaxial_values[2 + i] = 0.5 * (
                material.uniaxial_values[i] + material.uniaxial_values[4 + i]
            )
            material.uniaxial_values[8 + i] = 0.5 * (
                material.uniaxial_values[6 + i] + material.uniaxial_values[10 + i]
            )
    else:
        for i in range(len(values)):
            material.uniaxial_values[i] = values[i]
    add_material(self, material)


def add_smooth_hysteretic(
    mut self: CaseBuilder,
    tag: Int,
    kind: String,
    ka: Float64,
    kb: Float64,
    fbar: Float64,
    beta1: Float64,
    beta2: Float64,
    gamma: Float64,
    alpha_form: Bool,
) raises:
    var material = MaterialInput()
    material.id = tag
    material.type = kind
    material.ka = ka
    material.kb = kb
    material.fbar = (ka - kb) / (2 * fbar) if alpha_form else fbar
    material.beta1 = beta1
    material.beta2 = beta2
    material.gamma = gamma
    add_material(self, material)


def add_multilinear(
    mut self: CaseBuilder,
    tag: Int,
    kind: String,
    deformations: List[Float64],
    forces: List[Float64],
    eta: Float64,
) raises:
    require_builder(len(deformations) == len(forces) and len(deformations) >= 2)
    var points: List[StressStrainPoint] = []
    for i in range(len(deformations)):
        require_builder(i == 0 or deformations[i] > deformations[i - 1])
        points.append(StressStrainPoint(deformations[i], forces[i]))
    var material = MaterialInput()
    material.id = tag
    material.type = kind
    if kind == "ElasticMultiLinear":
        var segment = 0
        var response = elastic_multilinear_response(points, segment, 0.0, 0.0)
        material.direct_uniaxial_def = UniMaterialDef(
            UniMaterialTypeTag.ElasticMultiLinear, response[1], eta, Float64(segment), 0.0
        )
        material.viscous_coefficient = eta
    else:
        require_builder(deformations[0] > 0)
        material.direct_uniaxial_def = UniMaterialDef(
            UniMaterialTypeTag.MultiLinear, forces[0] / deformations[0], 0.0, 0.0, 0.0
        )
    material.direct_uniaxial_def.points = ArcPointer(points^)
    add_material(self, material)


def add_parameterized_material(
    mut self: CaseBuilder,
    tag: Int,
    kind: String,
    var values: List[Float64],
    cycle_damage: Bool = False,
) raises:
    var definition: UniMaterialDef
    if kind == "IMKBilin":
        require_builder(len(values) == 21)
        definition = UniMaterialDef(UniMaterialTypeTag.IMKBilin, values[0], 0.0, 0.0, 0.0)
    elif kind == "ModIMKPinching":
        require_builder(len(values) in [26, 27])
        if len(values) == 26:
            values.append(0.0)
        definition = UniMaterialDef(
            UniMaterialTypeTag.ModIMKPinching, values[0] * (1.0 + values[26]), 0.0, 0.0, 0.0
        )
    elif kind == "IMKPeakOriented":
        require_builder(len(values) == 23)
        definition = UniMaterialDef(UniMaterialTypeTag.IMKPeakOriented, values[0], 0.0, 0.0, 0.0)
    elif kind == "IMKPinching":
        require_builder(len(values) == 25)
        definition = UniMaterialDef(UniMaterialTypeTag.IMKPinching, values[0], 0.0, 0.0, 0.0)
    elif kind == "HystereticSM":
        require_builder(len(values) >= 37)
        definition = UniMaterialDef(
            UniMaterialTypeTag.HystereticSM, values[0] / values[1], Float64(tag), 0.0, 0.0
        )
    elif kind == "Pinching4":
        require_builder(len(values) in [27, 38])
        for i in range(1, 8, 2):
            require_builder(values[i] > 0 and (len(values) == 27 or values[i + 8] < 0))
        var history = Pinching4History(values, cycle_damage)
        definition = UniMaterialDef(
            UniMaterialTypeTag.Pinching4,
            history.initial_tangent,
            1.0 if cycle_damage else 0.0,
            0.0,
            0.0,
        )
    elif kind == "ReinforcingSteel":
        require_builder(len(values) == 19)
        require_builder(values[6] != 2.0 or 0.75 <= values[8] <= 1.0)
        var history = ReinforcingSteelHistory(values)
        definition = UniMaterialDef(
            UniMaterialTypeTag.ReinforcingSteel, history.natural_modulus, 0.0, 0.0, 0.0
        )
    else:
        require_builder(kind == "Steel4" and len(values) == 25)
        definition = UniMaterialDef(UniMaterialTypeTag.Steel4, values[1], 0.0, 0.0, 0.0)
    definition.parameters = ArcPointer(values^)
    var material = MaterialInput()
    material.id = tag
    material.type = kind
    material.direct_uniaxial_def = definition^
    add_material(self, material)


def expand_hysteretic_envelope(
    raw: List[Float64],
    direction: Float64,
    xy_order: Bool,
    mut output: List[Float64],
) raises:
    require_builder(len(raw) in [4, 6, 8, 10, 12, 14])
    var strain_index = 0 if xy_order else 1
    var stress_index = 1 - strain_index
    var last = len(raw) - 2
    var left_x = direction * raw[last - 2 + strain_index]
    var right_x = direction * raw[last + strain_index]
    var left_y = direction * raw[last - 2 + stress_index]
    var right_y = direction * raw[last + stress_index]
    require_builder(direction * raw[strain_index] > 0 and direction * raw[stress_index] > 0)
    var previous = direction * raw[strain_index]
    for i in range(0, len(raw), 2):
        var strain = direction * raw[i + strain_index]
        require_builder(i == 0 or strain > previous)
        previous = strain
        if i < last:
            output.append(direction * raw[i + stress_index])
            output.append(strain)
    var slope = (right_y - left_y) / (right_x - left_x)
    for i in range(last // 2, 6):
        var strain = left_x + 0.1 * Float64(i + 1) * (right_x - left_x)
        output.append(left_y + (strain - left_x) * slope)
        output.append(strain)
    output.append(right_y)
    output.append(right_x)


def append_hysteretic_pair(
    mut values: List[Float64],
    pair: List[Float64],
    default: Float64,
    absolute: Bool = False,
) raises:
    require_builder(len(pair) <= 2)
    var first = pair[0] if len(pair) > 0 else default
    var second = pair[1] if len(pair) == 2 else first
    values.append(abs(first) if absolute else first)
    values.append(abs(second) if absolute else second)


def add_hysteretic_sm(
    mut self: CaseBuilder,
    tag: Int,
    positive: List[Float64],
    negative: List[Float64],
    pinch: List[Float64],
    damage: List[Float64],
    beta: Float64,
    degradation: List[Float64],
    rotation: List[Float64],
    xy_order: Bool,
    deformation_limits: List[Float64],
    force_limits: List[Float64],
) raises:
    var values: List[Float64] = []
    expand_hysteretic_envelope(positive, 1.0, xy_order, values)
    if len(negative) == 0:
        for i in range(14):
            var value = values[i]
            values.append(value)
    else:
        expand_hysteretic_envelope(negative, -1.0, xy_order, values)
    append_hysteretic_pair(values, pinch, 1.0)
    append_hysteretic_pair(values, damage, 0.0)
    values.append(beta)
    append_hysteretic_pair(values, degradation, 0.0)
    append_hysteretic_pair(values, rotation, 0.0, True)
    if len(deformation_limits) or len(force_limits):
        values.append(Float64(len(deformation_limits)))
        values.extend(deformation_limits.copy())
        values.extend(force_limits.copy())
    add_parameterized_material(self, tag, "HystereticSM", values^)


def add_bilin02(mut self: CaseBuilder, tag: Int, values: List[Float64]) raises:
    require_builder(len(values) in [23, 24])
    var parameters = Array[Float64, 24](fill=0.0)
    for i in range(len(values)):
        parameters[i] = values[i]
    var definition = UniMaterialDef(UniMaterialTypeTag.Bilin, parameters)
    definition.bilin.update_capping_slope = False
    add_direct_uniaxial(self, tag, "Bilin02", definition^)


def add_maxwell(
    mut self: CaseBuilder,
    tag: Int,
    K: Float64,
    C: Float64,
    alpha: Float64,
    length: Float64,
    return_displacement: Bool,
) raises:
    var material = MaterialInput()
    material.id = tag
    material.type = "Maxwell"
    material.K = K
    material.C = C
    material.alpha = alpha
    material.direct_uniaxial_def = UniMaterialDef(
        UniMaterialTypeTag.Maxwell,
        K,
        C,
        1.0 if alpha < 0.0 else alpha,
        length,
        1.0 if return_displacement else 0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    )
    add_material(self, material)


def add_sand_cpt(mut self: CaseBuilder, tag: Int, kind: String, values: List[Float64]) raises:
    var definition: UniMaterialDef
    if kind == "QbSandCPT":
        require_builder(len(values) == 4)
        var points = qb_sand_cpt_points(values[0], values[1], values[2], values[3])
        definition = UniMaterialDef(UniMaterialTypeTag.QbSandCPT, 0.0, 0.0, 0.0, 0.0)
        definition.points = ArcPointer(points^)
    else:
        require_builder(kind == "TzSandCPT" and len(values) in [8, 9])
        var points = tz_sand_cpt_points(
            values[0],
            values[1],
            values[2],
            values[3],
            values[4],
            values[5],
            values[6],
            values[7],
            values[8] if len(values) == 9 else 29.0,
        )
        definition = UniMaterialDef(UniMaterialTypeTag.TzSandCPT, 0.0, 0.0, 0.0, 0.0)
        definition.points = ArcPointer(points^)
    add_direct_uniaxial(self, tag, kind, definition^)


def add_steel02_fatigue(mut self: CaseBuilder, tag: Int, values: List[Float64]) raises:
    var count = len(values)
    require_builder(count in [9, 12, 16, 17])
    var steel: List[Float64] = [15.0, 0.925, 0.15, 0.0, 1.0, 0.0, 1.0]
    var fatigue_start = 3
    if count >= 12:
        for i in range(3):
            steel[i] = values[3 + i]
        fatigue_start = 6
    if count >= 16:
        for i in range(4):
            steel[3 + i] = values[6 + i]
        fatigue_start = 10
    var definition = UniMaterialDef(
        UniMaterialTypeTag.Steel02Fatigue,
        values[0],
        values[1],
        values[2],
        steel[0],
        steel[1],
        steel[2],
        steel[3],
        steel[4],
        steel[5],
        steel[6],
        values[16] if count == 17 else 0.0,
    )
    var fatigue_values: List[Float64] = [
        values[fatigue_start],
        values[fatigue_start + 1],
        values[fatigue_start + 2],
        values[fatigue_start + 4],
        values[fatigue_start + 5],
    ]
    definition.parameters = ArcPointer(fatigue_values^)
    add_direct_uniaxial(self, tag, "Steel02Fatigue", definition^)


def add_steel_mp(mut self: CaseBuilder, tag: Int, values: List[Float64]) raises:
    var has_options = len(values) == 8
    require_builder(len(values) == 3 or has_options)
    var material = MaterialInput()
    material.id = tag
    material.type = "SteelMP"
    material.Fy = values[0]
    material.E0 = values[1]
    material.b = values[2]
    if has_options:
        material.has_r0 = True
        material.has_cr1 = True
        material.has_cr2 = True
        material.has_a1 = True
        material.has_a2 = True
        material.R0 = values[3]
        material.cR1 = values[4]
        material.cR2 = values[5]
        material.a1 = values[6]
        material.a2 = values[7]
    material.direct_uniaxial_def = UniMaterialDef(
        UniMaterialTypeTag.SteelMP,
        material.Fy,
        material.E0,
        material.b,
        material.R0 if has_options else 20.0,
        material.cR1 if has_options else 18.5,
        material.cR2 if has_options else 0.15,
        material.a1,
        material.a2,
        0.0,
        0.0,
        0.0,
    )
    add_material(self, material)


def add_confined_concrete(
    mut self: CaseBuilder,
    tag: Int,
    params: ConfinedConcreteParameters,
    steel: List[ConfinedTransverseSteel],
) raises:
    var envelope, tangent, peak_strain, ultimate_strain = confined_concrete_envelope(params, steel)
    var definition = UniMaterialDef(
        UniMaterialTypeTag.ConfinedConcrete01, tangent, peak_strain, ultimate_strain, 0.0
    )
    definition.parameters = envelope
    add_direct_uniaxial(self, tag, "ConfinedConcrete01", definition^)
