from std.math import sqrt
from materials.uniaxial.confined_concrete01 import (
    ConfinedConcreteParameters,
    ConfinedTransverseSteel,
)
from engine_api.case_builder import CaseBuilder
from materials.uniaxial.core import UniMaterialDef
from tag_types import UniMaterialTypeTag
from frontends.tcl.arguments import (
    Raw,
    Words,
    expect,
    require,
    word,
    integer,
    number,
    doubles,
    result,
    optional_number,
)
from engine_api.builder.materials import (
    add_elastic_material,
    add_elastic_pp_material,
    add_ent,
    add_steel01,
    add_steel02,
    add_concrete,
    add_soil_spring,
    add_viscous,
    add_viscous_damper,
    add_hardening,
    add_gap,
    add_elastic_bilin,
    add_ratchet,
    add_concrete04,
    add_concrete06,
    add_steelmpf,
    add_selfcentering,
    add_boucwen,
    add_concrete_cm,
    add_material_wrapper,
    add_composite_material,
    add_hysteretic_values,
    add_smooth_hysteretic,
    add_hysteretic_sm,
    add_multilinear,
    add_parameterized_material,
    add_direct_uniaxial,
    add_bar_slip,
    add_bilin02,
    add_maxwell,
    add_sand_cpt,
    add_steel02_fatigue,
    add_steel_mp,
    add_confined_concrete,
)


def handle(
    mut s: CaseBuilder, mut in_pattern: Bool, interp: Raw, command: String, n: Int, w: Words
) raises:
    if command == "uniaxialMaterial":
        expect(n >= 3, "uniaxialMaterial expects type and tag")
        var kind = word(w, 1)
        var tag = integer(interp, w, 2)
        require(
            tag not in s.materials_state.material_tags,
            "uniaxial material redefinition for tag " + String(tag),
        )
        if kind == "Elastic":
            expect(4 <= n <= 6, "Elastic expects tag E ?eta? ?Eneg?")
            var negative_modulus: Optional[Float64] = None
            if n == 6:
                negative_modulus = number(interp, w, 5)
            add_elastic_material(
                s,
                tag,
                number(interp, w, 3),
                optional_number(interp, w, n, 4, 0.0),
                negative_modulus,
            )
        elif kind == "ElasticPP":
            expect(5 <= n <= 7, "ElasticPP expects tag E epsyP ?epsyN? ?eps0?")
            var positive = number(interp, w, 4)
            var negative = optional_number(interp, w, n, 5, -positive)
            var offset = optional_number(interp, w, n, 6, 0.0)
            add_elastic_pp_material(s, tag, number(interp, w, 3), positive, negative, offset)
        elif kind == "ENT":
            expect(4 <= n <= 6, kind + " has an invalid number of parameters")
            add_ent(
                s,
                tag,
                number(interp, w, 3),
                optional_number(interp, w, n, 4, 0.0),
                optional_number(interp, w, n, 5, 1.0),
                n == 6,
            )
        elif kind == "Steel01" or kind == "Steel01Thermal":
            require(
                kind != "Steel01Thermal" or n != 10, "Steel01Thermal isotropic hardening parameters"
            )
            expect(
                n == 6 or (kind == "Steel01" and n == 10),
                kind + " has an invalid number of parameters",
            )
            add_steel01(
                s,
                tag,
                kind,
                number(interp, w, 3),
                number(interp, w, 4),
                number(interp, w, 5),
                doubles(interp, w, 6, n),
            )
        elif kind == "Steel02":
            expect(n in [6, 9, 13, 14], kind + " has an invalid number of parameters")
            add_steel02(
                s,
                tag,
                number(interp, w, 3),
                number(interp, w, 4),
                number(interp, w, 5),
                doubles(interp, w, 6, n),
            )
        elif kind == "Concrete01" or kind == "Concrete02":
            require(kind != "Concrete02" or n != 7, "Concrete02 without rat, ft and Ets")
            expect(
                n >= (7 if kind == "Concrete01" else 10),
                kind + " has an invalid number of parameters",
            )
            var limit = 7 if kind == "Concrete01" else 10
            add_concrete(
                s,
                tag,
                kind,
                number(interp, w, 3),
                number(interp, w, 4),
                number(interp, w, 5),
                number(interp, w, 6),
                optional_number(interp, w, limit, 7, 0.0),
                optional_number(interp, w, limit, 8, 0.0),
                optional_number(interp, w, limit, 9, 0.0),
            )
        elif kind in ["PySimple1", "PySimple2", "TzSimple1", "QzSimple1"]:
            var minimum = 7 if kind in ["PySimple1", "PySimple2"] else 6
            var maximum = 7 if kind == "TzSimple1" else 8
            expect(minimum <= n <= maximum, kind + " has an invalid number of parameters")
            var drag = 0.0
            var dashpot = optional_number(interp, w, n, 6, 0.0)
            if kind != "TzSimple1":
                drag = dashpot
                dashpot = optional_number(interp, w, n, 7, 0.0)
            add_soil_spring(
                s,
                tag,
                kind,
                integer(interp, w, 3),
                number(interp, w, 4),
                number(interp, w, 5),
                drag,
                dashpot,
            )
        elif kind in ["QbSandCPT", "TzSandCPT"]:
            expect(n == 7 if kind == "QbSandCPT" else n in [11, 12], kind + " parameter count")
            add_sand_cpt(s, tag, kind, doubles(interp, w, 3, n))
        elif kind in ["PyLiq1", "TzLiq1"]:
            liquefaction(s, interp, n, w, tag, kind)
        elif kind == "PySimple3":
            expect(n >= 7, "PySimple3 expects tag pult pyield ke C ?dashpot?")
            require(n <= 8, "PySimple3 trailing arguments")
            add_direct_uniaxial(
                s,
                tag,
                kind,
                UniMaterialDef(
                    UniMaterialTypeTag.PySimple3,
                    number(interp, w, 3),
                    number(interp, w, 4),
                    number(interp, w, 5),
                    number(interp, w, 6),
                    optional_number(interp, w, n, 7, 0.0),
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                ),
            )
        elif kind in ["Maxwell", "MaxwellMaterial"]:
            expect(n >= 7, "Maxwell expects tag K C alpha L ?-returnD?")
            require(n <= 8, "Maxwell trailing arguments")
            var displacement = n == 8 and word(w, 7) in ["-returnD", "-D"]
            var p = doubles(interp, w, 3, 7)
            add_maxwell(s, tag, p[0], p[1], p[2], p[3], displacement)
        elif kind == "Hertzdamp":
            expect(n >= 6, "Hertzdamp expects tag Kh xiNorm gap ?n?")
            add_direct_uniaxial(
                s,
                tag,
                kind,
                UniMaterialDef(
                    UniMaterialTypeTag.Hertzdamp,
                    number(interp, w, 3),
                    number(interp, w, 4),
                    -abs(number(interp, w, 5)),
                    optional_number(interp, w, n, 6, 1.5),
                ),
            )
        elif kind == "CoulombDamper":
            add_coulomb_damper(s, tag, interp, n, w)
        elif kind in ["Damper", "DamperMaterial"]:
            expect(n >= 4, "Damper expects tag material")
            add_material_wrapper(s, tag, "Damper", integer(interp, w, 3))
        elif kind == "ViscoelasticGap":
            expect(n >= 6, "ViscoelasticGap expects tag K C gap")
            add_direct_uniaxial(
                s,
                tag,
                kind,
                UniMaterialDef(
                    UniMaterialTypeTag.ViscoelasticGap,
                    number(interp, w, 3),
                    number(interp, w, 4),
                    -abs(number(interp, w, 5)),
                    0.0,
                ),
            )
        elif kind == "BilinearOilDamper":
            expect(n in [5, 7, 8, 12], "BilinearOilDamper expects 2, 4, 5 or 9 parameters")
            add_direct_uniaxial(
                s,
                tag,
                kind,
                UniMaterialDef(
                    UniMaterialTypeTag.BilinearOilDamper,
                    number(interp, w, 3),
                    number(interp, w, 4),
                    optional_number(interp, w, n, 5, 1.0),
                    max(0.0, optional_number(interp, w, n, 6, 1.0)),
                    optional_number(interp, w, n, 7, 0.0),
                    optional_number(interp, w, n, 8, 1.0),
                    optional_number(interp, w, n, 9, 1.0e-6),
                    optional_number(interp, w, n, 10, 1.0e-10),
                    optional_number(interp, w, n, 11, 15.0),
                    0.0,
                    0.0,
                ),
            )
        elif kind == "BarSlip":
            bar_slip(s, interp, n, w, tag)
        elif kind == "Viscous":
            expect(n in [5, 6], kind + " has an invalid number of parameters")
            if n == 6:
                # Validate minVel, which the typed JSON input currently drops.
                _ = number(interp, w, 5)
            add_viscous(s, tag, number(interp, w, 3), number(interp, w, 4))
        elif kind == "ViscousDamper":
            expect(n in [6, 7, 11], kind + " has an invalid number of parameters")
            add_viscous_damper(
                s,
                tag,
                number(interp, w, 3),
                number(interp, w, 4),
                number(interp, w, 5),
                optional_number(interp, w, n, 6, 0.0),
                optional_number(interp, w, n, 7, 1.0),
                optional_number(interp, w, n, 8, 1.0e-6),
                optional_number(interp, w, n, 9, 1.0e-10),
                optional_number(interp, w, n, 10, 15.0),
            )
        elif kind == "Hardening":
            expect(n >= 7, kind + " has an invalid number of parameters")
            add_hardening(
                s,
                tag,
                number(interp, w, 3),
                number(interp, w, 4),
                number(interp, w, 5),
                number(interp, w, 6),
                optional_number(interp, w, n, 7, 0.0),
            )
        elif kind == "ElasticPPGap":
            expect(6 <= n <= 8, kind + " has an invalid number of parameters")
            var mode = word(w, 7) if n == 8 else "noDamage"
            expect(
                mode in ["damage", "Damage", "noDamage", "NoDamage"],
                "ElasticPPGap expects damage or noDamage",
            )
            add_gap(
                s,
                tag,
                number(interp, w, 3),
                number(interp, w, 4),
                number(interp, w, 5),
                optional_number(interp, w, n, 6, 0.0),
                mode in ["damage", "Damage"],
            )
        elif kind == "ElasticBilin" or kind == "ElasticBilinear":
            expect(n in [6, 9], kind + " has an invalid number of parameters")
            var first = number(interp, w, 3)
            var second = number(interp, w, 4)
            var breakpoint = number(interp, w, 5)
            add_elastic_bilin(
                s,
                tag,
                first,
                second,
                breakpoint,
                optional_number(interp, w, n, 6, first),
                optional_number(interp, w, n, 7, second),
                optional_number(interp, w, n, 8, breakpoint),
            )
        elif kind == "Ratchet":
            expect(n == 7, kind + " has an invalid number of parameters")
            add_ratchet(
                s,
                tag,
                number(interp, w, 3),
                number(interp, w, 4),
                number(interp, w, 5),
                integer(interp, w, 6),
            )
        elif kind == "Concrete04":
            expect(n in [7, 9, 10], kind + " has an invalid number of parameters")
            var ft: Optional[Float64] = None
            if n >= 9:
                ft = number(interp, w, 7)
            add_concrete04(
                s,
                tag,
                number(interp, w, 3),
                number(interp, w, 4),
                number(interp, w, 5),
                number(interp, w, 6),
                ft,
                optional_number(interp, w, n, 8, 0.0),
                optional_number(interp, w, n, 9, 0.1),
            )
        elif kind == "Concrete07":
            expect(n >= 11, "Concrete07 expects eight parameters")
            var p = doubles(interp, w, 3, 11)
            add_direct_uniaxial(
                s,
                tag,
                kind,
                UniMaterialDef(
                    UniMaterialTypeTag.Concrete07,
                    p[0],
                    p[1],
                    p[2],
                    p[3],
                    p[4],
                    p[5],
                    p[6],
                    p[7],
                    0.0,
                    0.0,
                    0.0,
                ),
            )
        elif kind in ["ConfinedConcrete01", "ConfinedConcrete"]:
            add_confined(s, tag, interp, n, w)
        elif kind == "Concrete06":
            expect(n == 12, kind + " has an invalid number of parameters")
            add_concrete06(
                s,
                tag,
                number(interp, w, 3),
                number(interp, w, 4),
                number(interp, w, 5),
                number(interp, w, 6),
                number(interp, w, 7),
                number(interp, w, 8),
                number(interp, w, 9),
                number(interp, w, 10),
                number(interp, w, 11),
            )
        elif kind == "Steel02Fatigue":
            expect(n - 3 in [9, 12, 16, 17], "Steel02Fatigue expects 9, 12, 16, or 17 parameters")
            add_steel02_fatigue(s, tag, doubles(interp, w, 3, n))
        elif kind == "SteelBRB":
            expect(n in [13, 14], "SteelBRB expects 10 parameters and optional tolerance")
            var p = doubles(interp, w, 3, 13)
            add_direct_uniaxial(
                s,
                tag,
                kind,
                UniMaterialDef(
                    UniMaterialTypeTag.SteelBRB,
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
                    optional_number(interp, w, n, 13, 1e-14),
                ),
            )
        elif kind == "SteelMP":
            expect(n >= 6 and (n <= 8 or n >= 11), "incomplete SteelMP parameters")
            add_steel_mp(s, tag, doubles(interp, w, 3, 11 if n >= 11 else 6))
        elif kind == "SteelMPF":
            expect(n in [11, 15], kind + " has an invalid number of parameters")
            add_steelmpf(
                s,
                tag,
                number(interp, w, 3),
                number(interp, w, 4),
                number(interp, w, 5),
                number(interp, w, 6),
                number(interp, w, 7),
                number(interp, w, 8),
                number(interp, w, 9),
                number(interp, w, 10),
                optional_number(interp, w, n, 11, 0.0),
                optional_number(interp, w, n, 12, 1.0),
                optional_number(interp, w, n, 13, 0.0),
                optional_number(interp, w, n, 14, 1.0),
            )
        elif kind == "SelfCentering":
            expect(7 <= n <= 10, kind + " has an invalid number of parameters")
            add_selfcentering(
                s,
                tag,
                number(interp, w, 3),
                number(interp, w, 4),
                number(interp, w, 5),
                number(interp, w, 6),
                optional_number(interp, w, n, 7, 0.0),
                optional_number(interp, w, n, 8, 0.0),
                optional_number(interp, w, n, 9, 0.0),
            )
        elif kind == "BoucWen":
            expect(12 <= n <= 14, kind + " has an invalid number of parameters")
            var iterations = integer(interp, w, 13) if n == 14 else 20
            add_boucwen(
                s,
                tag,
                number(interp, w, 3),
                number(interp, w, 4),
                number(interp, w, 5),
                number(interp, w, 6),
                number(interp, w, 7),
                number(interp, w, 8),
                number(interp, w, 9),
                number(interp, w, 10),
                number(interp, w, 11),
                optional_number(interp, w, n, 12, 1.0e-8),
                iterations,
            )
        elif kind == "ConcreteCM":
            expect(n in [12, 13, 14], kind + " has an invalid number of parameters")
            if n == 14:
                require(word(w, 12) == "-GapClose", "ConcreteCM option " + word(w, 12))
            var gap_close = integer(interp, w, 13) if n == 14 else 0
            var monotonic = integer(interp, w, 12) if n == 13 else 0
            add_concrete_cm(
                s,
                tag,
                number(interp, w, 3),
                number(interp, w, 4),
                number(interp, w, 5),
                number(interp, w, 6),
                number(interp, w, 7),
                number(interp, w, 8),
                number(interp, w, 9),
                number(interp, w, 10),
                number(interp, w, 11),
                gap_close,
                monotonic,
            )
        elif kind in [
            "MinMax",
            "Fatigue",
            "TensionOnly",
            "InitStrain",
            "InitStrainMaterial",
            "InitStress",
            "InitStressMaterial",
        ]:
            parse_wrapper(s, interp, w, n, tag, kind)
        elif kind == "Parallel" or kind == "Series":
            parse_composite(s, interp, w, n, tag, kind)
        elif kind == "Bilin02":
            expect(n in [26, 27], "Bilin02 expects 23 or 24 parameters")
            add_bilin02(s, tag, doubles(interp, w, 3, n))
        elif kind == "ModIMKPinching":
            expect(n in [29, 30], "ModIMKPinching expects 26 or 27 parameters")
            add_parameterized_material(s, tag, kind, doubles(interp, w, 3, n))
        elif kind in ["Bilin", "ModIMKPeakOriented", "Hysteretic"]:
            var count = n - 3
            expect(
                count in [12, 13, 16, 17] if kind == "Hysteretic" else count in [23, 24],
                kind + " has an invalid number of parameters",
            )
            add_hysteretic_values(s, tag, kind, doubles(interp, w, 3, n))
        elif kind == "HystereticSmooth" or kind == "HystereticAsym":
            var end = 7 if kind == "HystereticSmooth" else 9
            expect(end <= n <= end + 1, kind + " has an invalid number of parameters")
            var ka = number(interp, w, 3)
            var kb = number(interp, w, 4)
            var fbar = number(interp, w, 5)
            expect(
                ka > 0 and kb < ka and fbar > 0, kind + " requires ka > 0, kb < ka, and fbar > 0"
            )
            add_smooth_hysteretic(
                s,
                tag,
                kind,
                ka,
                kb,
                fbar,
                number(interp, w, 6),
                optional_number(interp, w, end, 7, 0.0),
                optional_number(interp, w, end, 8, 0.0),
                n > end and word(w, end) == "-alpha",
            )
        elif kind in ["MultiLinear", "ElasticMultiLinear"]:
            parse_multilinear(s, interp, w, n, tag, kind)
        elif kind in ["IMKBilin", "IMKPinching"]:
            expect(
                n == (24 if kind == "IMKBilin" else 28),
                kind + " has an invalid number of parameters",
            )
            add_parameterized_material(s, tag, kind, doubles(interp, w, 3, n))
        elif kind == "Pinching4":
            expect(n in [31, 42], "Pinching4 expects 27 or 38 numbers and a damage mode")
            var mode = word(w, n - 1)
            var cycle = mode in ["cycle", "Cycle", "DamageCycle", "damageCycle"]
            require(
                cycle or mode in ["energy", "Energy", "DamageEnergy", "damageEnergy"],
                "Pinching4 damage mode " + mode,
            )
            add_parameterized_material(s, tag, kind, doubles(interp, w, 3, n - 1), cycle)
        elif kind == "ReinforcingSteel":
            parse_reinforcing_steel(s, interp, w, n, tag)
        elif kind == "HystereticSM":
            parse_hysteretic_sm(s, interp, w, n, tag)
        elif kind == "Steel4":
            parse_steel4(s, interp, w, n, tag)
        else:
            require(False, "uniaxial material " + kind)
        result(interp, "")


def liquefaction(mut s: CaseBuilder, interp: Raw, n: Int, w: Words, tag: Int, kind: String) raises:
    var py = kind == "PyLiq1"
    var end = 9 if py else 7
    expect(n >= end + 2, kind + " expects soil parameters and element tags or -timeSeries")
    require(n == end + 2, kind + " trailing arguments")
    var element_1 = -1
    var element_2 = -1
    var series = -1
    if word(w, end) == "-timeSeries":
        series = integer(interp, w, end + 1)
    else:
        element_1 = integer(interp, w, end)
        element_2 = integer(interp, w, end + 1)
    add_direct_uniaxial(
        s,
        tag,
        kind,
        UniMaterialDef(
            UniMaterialTypeTag.PyLiq1 if py else UniMaterialTypeTag.TzLiq1,
            Float64(integer(interp, w, 3)),
            number(interp, w, 4),
            number(interp, w, 5),
            number(interp, w, 6) if py else 0.0,
            number(interp, w, 7 if py else 6),
            number(interp, w, 8) if py else 0.0,
            Float64(element_1),
            Float64(element_2),
            Float64(series),
            0.0,
            0.0,
        ),
    )


def bar_slip(mut s: CaseBuilder, interp: Raw, n: Int, w: Words, tag: Int) raises:
    expect(
        n in [15, 17],
        "BarSlip expects ten numeric parameters, bond and location, and optional damage and units",
    )
    var bond = word(w, 13).lower()
    var location = word(w, 14).lower()
    expect(bond in ["strong", "weak"], "invalid BarSlip bond")
    expect(
        location in ["beam", "beamtop", "beambot", "beambottom", "column"],
        "invalid BarSlip location",
    )
    var damage = 1
    var unit = 0
    if n == 17:
        var mode = word(w, 15).lower()
        expect(mode in ["nodamage", "damage1", "damage2"], "invalid BarSlip damage mode")
        damage = 0 if mode == "nodamage" else 2 if mode == "damage2" else 1
        var name = word(w, 16).lower()
        var units = ["mpa", "psi", "pa", "psf", "ksi", "ksf"]
        for i in range(len(units)):
            if name == units[i]:
                unit = i + 1
                break
        expect(unit > 0, "invalid BarSlip units")
    add_bar_slip(
        s, tag, doubles(interp, w, 3, 13), bond == "weak", location == "column", damage, unit
    )


def parse_wrapper(mut s: CaseBuilder, interp: Raw, w: Words, n: Int, tag: Int, kind: String) raises:
    expect(n >= 4, kind + " expects an existing material tag")
    var base = integer(interp, w, 3)
    expect(base in s.materials_state.material_tags, kind + " requires an existing material")
    if kind in ["InitStress", "InitStressMaterial", "InitStrain", "InitStrainMaterial"]:
        expect(n == 5, kind + " expects a material tag and initial offset")
        var canonical = (
            "InitStressMaterial" if kind
            in ["InitStress", "InitStressMaterial"] else "InitStrainMaterial"
        )
        add_material_wrapper(s, tag, canonical, base, number(interp, w, 4))
        return
    if kind == "TensionOnly":
        expect(n == 4, "TensionOnly expects tag existingMaterial")
    elif kind == "MinMax":
        expect(n in [4, 6, 8], "MinMax expects tag existingMaterial ?-min strain? ?-max strain?")
    else:
        expect(n % 2 == 0, "Fatigue expects option/value pairs")
    var minimum = -1.0e16
    var maximum = 1.0e16
    var scale = 0.191
    var limit = 1.0
    var slope = -0.458
    for i in range(4, n, 2):
        var option = word(w, i)
        require(
            option in ["-min", "-max"] or (kind == "Fatigue" and option in ["-E0", "-m", "-Dmax"]),
            kind + " option " + option,
        )
        var value = number(interp, w, i + 1)
        if option == "-min":
            minimum = value
        elif option == "-max":
            maximum = value
        elif option == "-E0":
            scale = value
        elif option == "-Dmax":
            limit = value
        else:
            slope = value
    add_material_wrapper(s, tag, kind, base, 0.0, minimum, maximum, scale, limit, slope)


def parse_composite(
    mut s: CaseBuilder, interp: Raw, w: Words, n: Int, tag: Int, kind: String
) raises:
    var children: List[Int] = []
    var factors: List[Float64] = []
    var iterations = 1
    var tolerance = 1.0e-10
    for i in range(3, n):
        var token = word(w, i)
        if kind == "Parallel" and token == "-factors":
            expect(n - i - 1 == len(children), "Parallel requires one factor per material")
            factors = doubles(interp, w, i + 1, n)
            break
        if kind == "Series" and token == "-iter":
            expect(i + 3 == n, "Series -iter expects maxIterations and tolerance")
            iterations = integer(interp, w, i + 1)
            tolerance = number(interp, w, i + 2)
            break
        var child = integer(interp, w, i)
        expect(
            child in s.materials_state.material_tags, kind + " requires existing child materials"
        )
        children.append(child)
    expect(len(children) > 0, kind + " requires existing child materials")
    add_composite_material(s, tag, kind, children, factors, iterations, tolerance)


def parse_multilinear(
    mut s: CaseBuilder, interp: Raw, w: Words, n: Int, tag: Int, kind: String
) raises:
    var deformations: List[Float64] = []
    var forces: List[Float64] = []
    var eta = 0.0
    expect(n >= 7, kind + " expects at least two points")
    if kind == "MultiLinear":
        expect(n % 2 == 1, "MultiLinear expects strain/stress pairs")
        for i in range(3, n, 2):
            deformations.append(number(interp, w, i))
            forces.append(number(interp, w, i + 1))
    else:
        var first = 3
        if word(w, first) != "-strain":
            eta = number(interp, w, first)
            first += 1
        expect(word(w, first) == "-strain", "ElasticMultiLinear expects -strain")
        var split = first + (n - first) // 2
        expect(
            n >= first + 6 and (n - first) % 2 == 0 and word(w, split) == "-stress",
            "ElasticMultiLinear expects equally sized -strain and -stress lists",
        )
        deformations = doubles(interp, w, first + 1, split)
        forces = doubles(interp, w, split + 1, n)
    add_multilinear(s, tag, kind, deformations, forces, eta)


def parse_reinforcing_steel(mut s: CaseBuilder, interp: Raw, w: Words, n: Int, tag: Int) raises:
    expect(n >= 9, "ReinforcingSteel expects tag fy fu Es Esh esh eult")
    var values = doubles(interp, w, 3, 9)
    var defaults: List[Float64] = [
        0.0,
        0.0,
        1.0,
        1.0,
        0.5,
        0.0,
        -4.46,
        0.0,
        1.0 / 3.0,
        18.0,
        4.0,
        0.0,
        0.01,
    ]
    for value in defaults:
        values.append(value)
    var i = 9
    while i < n:
        var option = word(w, i)
        var start: Int
        var count: Int
        if option == "-GABuck":
            start, count = 7, 4
            values[6] = 1.0
        elif option == "-DMBuck":
            start, count = 7, 2
            values[6] = 2.0
        elif option == "-CMFatigue":
            start, count = 11, 3
        elif option == "-MPCurveParams":
            start, count = 14, 3
        elif option == "-IsoHard":
            start, count = 17, 2
        else:
            require(False, "ReinforcingSteel option " + option)
            return
        expect(
            i + count < n, "ReinforcingSteel " + option + " expects " + String(count) + " numbers"
        )
        for j in range(count):
            values[start + j] = number(interp, w, i + j + 1)
        if option == "-DMBuck":
            expect(
                0.75 <= values[8] <= 1.0,
                "ReinforcingSteel -DMBuck alpha must be between 0.75 and 1.0",
            )
        i += count + 1
    add_parameterized_material(s, tag, "ReinforcingSteel", values^)


def parse_steel4(mut s: CaseBuilder, interp: Raw, w: Words, n: Int, tag: Int) raises:
    expect(n >= 5, "Steel4 expects tag Fy E0")
    var fy = number(interp, w, 3)
    var stiffness = number(interp, w, 4)
    var ultimate = 1.0e8 * fy
    var values: List[Float64] = [
        fy,
        stiffness,
        0.0,
        50.0,
        0.1,
        0.15,
        0.0,
        50.0,
        0.1,
        0.15,
        0.0,
        1.0,
        0.0,
        50.0,
        0.0,
        0.0,
        1.0,
        0.0,
        50.0,
        ultimate,
        50.0,
        ultimate,
        50.0,
        50.0,
        0.0,
    ]
    var asymmetric = False
    var i = 5
    while i < n:
        var option = word(w, i)
        i += 1
        if option == "-asym":
            asymmetric = True
            continue
        if option == "-mem" or option == "-init":
            expect(i < n, "Steel4 " + option + " expects a value")
            if option == "-mem":
                var memory = integer(interp, w, i)
                expect(memory >= 0, "Steel4 -mem expects a nonnegative size")
                values[23] = Float64(memory)
            else:
                values[24] = number(interp, w, i)
            i += 1
            continue
        var start: Int
        var positive: Int
        var negative: Int
        if option == "-kin":
            start, positive, negative = 2, 4, 4
        elif option == "-iso":
            start, positive, negative = 10, 5, 4
        elif option == "-ult":
            start, positive, negative = 19, 2, 2
        else:
            require(False, "Steel4 option " + option)
            return
        var count = positive + negative if asymmetric else positive
        expect(i + count <= n, "Steel4 " + option + " expects " + String(count) + " numbers")
        for j in range(count):
            values[start + j] = number(interp, w, i + j)
        if not asymmetric:
            for j in range(negative):
                values[start + positive + j] = values[start + j]
        i += count
    add_parameterized_material(s, tag, "Steel4", values^)


def read_numeric_prefix(interp: Raw, w: Words, n: Int, mut i: Int, mut values: List[Float64]):
    while i < n:
        try:
            values.append(number(interp, w, i))
        except:
            return
        i += 1


def parse_hysteretic_sm(mut s: CaseBuilder, interp: Raw, w: Words, n: Int, tag: Int) raises:
    var positional: List[Float64] = []
    var groups: List[List[Float64]] = [[], [], [], [], [], []]
    var beta = 0.0
    var xy_order = False
    var i = 3
    read_numeric_prefix(interp, w, n, i, positional)
    while i < n:
        var raw = word(w, i)
        var flag = String(raw[byte=1:]) if raw.startswith("-") else raw
        i += 1
        if flag in ["XYorder", "xyOrder"]:
            xy_order = True
            continue
        var index: Int
        if flag in ["posEnv", "Env", "env", "posEnvXY", "EnvXY", "envXY"]:
            index = 0
            xy_order = xy_order or flag in ["posEnvXY", "EnvXY", "envXY"]
        elif flag in ["negEnv", "negEnvXY"]:
            index = 1
        elif flag == "pinch":
            index = 2
        elif flag == "damage":
            index = 3
        elif flag == "degEnv":
            index = 4
        elif flag == "rotY":
            index = 5
        elif flag == "beta":
            var values: List[Float64] = []
            read_numeric_prefix(interp, w, n, i, values)
            expect(len(values) == 1, "HystereticSM beta expects one number")
            beta = values[0]
            continue
        else:
            require(False, "HystereticSM option " + raw)
            return
        var start = i
        read_numeric_prefix(interp, w, n, i, groups[index])
        expect(i > start, "HystereticSM " + raw + " expects numbers")

    if len(positional) > 0:
        var count = len(positional)
        if count % 2 == 1:
            count -= 1
            beta = positional[count]
        var envelope_size = (count - 4) // 2
        expect(
            count >= 12 and count % 4 == 0 and envelope_size <= 14,
            (
                "HystereticSM positional form expects equal envelopes, pinch, damage, and optional"
                " beta"
            ),
        )
        for j in range(envelope_size):
            groups[0].append(positional[j])
            groups[1].append(positional[envelope_size + j])
        for j in range(2):
            groups[2].append(positional[count - 4 + j])
            groups[3].append(positional[count - 2 + j])
    add_hysteretic_sm(
        s, tag, groups[0], groups[1], groups[2], groups[3], beta, groups[4], groups[5], xy_order
    )


def add_coulomb_damper(mut builder: CaseBuilder, tag: Int, interp: Raw, n: Int, w: Words) raises:
    expect(n >= 5, "CoulombDamper expects tangent and friction force")
    var tangent = number(interp, w, 3)
    var friction = number(interp, w, 4)
    var tolerance = 1e-6
    var damp_out_tangent = 1.0
    var method = 1
    var num_flipped = 2
    var i = 5
    while i < n:
        var option = word(w, i)
        i += 1
        if option == "-reduceFc":
            method = 2
        elif i < n and option == "-tol":
            tolerance = number(interp, w, i)
            i += 1
        elif i < n and option == "-numFlipped":
            num_flipped = integer(interp, w, i)
            i += 1
        elif i < n and option == "-dampOutTangent":
            damp_out_tangent = number(interp, w, i)
            if damp_out_tangent > 0.0:
                method = 3
            i += 1
    add_direct_uniaxial(
        builder,
        tag,
        "CoulombDamper",
        UniMaterialDef(
            UniMaterialTypeTag.CoulombDamper,
            tangent,
            friction,
            tolerance,
            damp_out_tangent,
            Float64(method),
            Float64(num_flipped),
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ),
    )


def _confined_word(w: Words, n: Int, mut i: Int) raises -> String:
    expect(i < n, "ConfinedConcrete01 missing section or option")
    var value = word(w, i)
    i += 1
    return value^


def _confined_number(interp: Raw, w: Words, n: Int, mut i: Int) raises -> Float64:
    expect(i < n, "ConfinedConcrete01 missing numeric parameter")
    var value = number(interp, w, i)
    i += 1
    return value


def _confined_reinforcement(
    interp: Raw,
    w: Words,
    n: Int,
    mut i: Int,
    length: Float64,
) raises -> ConfinedTransverseSteel:
    expect(i + 6 <= n, "ConfinedConcrete01 incomplete transverse reinforcement")
    var p = doubles(interp, w, i, i + 6)
    i += 6
    return ConfinedTransverseSteel(length, p[0], p[1], p[2], p[3], p[4], p[5])


def add_confined(mut builder: CaseBuilder, tag: Int, interp: Raw, n: Int, w: Words) raises:
    var i = 3
    var shape = _confined_word(w, n, i)
    var section: Int
    if shape == "S1" or shape == "s1":
        section = 1
    elif shape == "S2" or shape == "s2":
        section = 2
    elif shape == "S3" or shape == "s3":
        section = 3
    elif shape == "S4a" or shape == "s4a":
        section = 41
    elif shape == "S4b" or shape == "s4b":
        section = 42
    elif shape == "S5" or shape == "s5":
        section = 5
    elif shape == "C" or shape == "c":
        section = 6
    elif shape == "R" or shape == "r":
        section = 7
    else:
        require(False, "ConfinedConcrete01 section " + shape)
        return

    var strength = abs(_confined_number(interp, w, n, i))
    var modulus = _confined_number(interp, w, n, i)
    var params = ConfinedConcreteParameters(
        section, strength, 1.0, modulus, 0, 0.0, 0.05, 0, 0.0, 0.0, False, False, 1.0e-6, 500
    )
    var ultimate = _confined_word(w, n, i)
    if ultimate == "-scott" or ultimate == "-Scott":
        params.ultimate_mode = 1
    else:
        if ultimate == "-gamma":
            params.ultimate_mode = 2
        params.ultimate = abs(_confined_number(interp, w, n, i))
    var poisson = _confined_word(w, n, i)
    if poisson == "-varub" or poisson == "-varUB":
        params.poisson_mode = 1
    elif poisson == "-varnoub" or poisson == "-varNoUB":
        params.poisson_mode = 2
    else:
        params.poisson = _confined_number(interp, w, n, i)

    var first_length = _confined_number(interp, w, n, i) / 2.0
    var lengths = List[Float64]()
    if section == 2 or section == 3:
        lengths.append(first_length * sqrt(2.0) / 2.0)
    elif section == 5 or section == 42:
        lengths.append(first_length)
    if section == 41 or section == 42 or section == 7:
        lengths.append(_confined_number(interp, w, n, i) / 2.0)
    if section == 41:
        lengths.append(first_length)
        lengths.append(_confined_number(interp, w, n, i) / 2.0)
    var external = _confined_reinforcement(interp, w, n, i, first_length)
    var steel: List[ConfinedTransverseSteel] = [external]
    for i in range(len(lengths)):
        var internal = external
        internal.half_length = lengths[i]
        if section == 2:
            internal.area = external.area * sqrt(2.0) / 2.0 / 2.0
            internal.inertia = 0.0
        steel.append(internal)
    params.longitudinal_diameter = _confined_number(interp, w, n, i)

    while i < n:
        var option = _confined_word(w, n, i)
        if option == "-stRatio":
            params.strength_ratio = _confined_number(interp, w, n, i)
            if params.strength_ratio < 0.0 or params.strength_ratio > 1.0:
                raise Error("ConfinedConcrete01 -stRatio must lie between zero and one")
        elif option == "-epscuLimit":
            params.ultimate_limit = _confined_number(interp, w, n, i)
        elif option == "-internal" or option == "-internalT":
            if section != 2 and section != 3 and section != 5 and section != 41 and section != 42:
                raise Error("ConfinedConcrete01 -internal requires S2, S3, S4a, S4b, or S5")
            var index = len(steel) - 1
            var length = steel[index].half_length
            var internal = _confined_reinforcement(interp, w, n, i, length)
            if section == 2:
                internal.area = internal.diameter * sqrt(2.0) / 2.0 / 2.0
                internal.inertia = 0.0
            steel[index] = internal
        elif option == "-wrap":
            var cover = _confined_number(interp, w, n, i)
            var area = _confined_number(interp, w, n, i)
            var spacing = _confined_number(interp, w, n, i)
            var yield_stress = _confined_number(interp, w, n, i)
            var elastic_modulus = _confined_number(interp, w, n, i)
            var wrap = ConfinedTransverseSteel(
                steel[0].half_length + steel[0].diameter / 2.0 + cover,
                0.0,
                spacing,
                yield_stress,
                elastic_modulus,
                1.0,
                1.0,
            )
            wrap.area = area
            steel.append(wrap)
            if section == 7:
                var other = wrap
                other.half_length = steel[1].half_length + steel[1].diameter / 2.0 + cover
                steel.append(other)
        elif option == "-gravel":
            params.gravel = True
        elif option == "-silica":
            params.silica = True
        elif option == "-tol":
            params.tolerance = _confined_number(interp, w, n, i)
        elif option == "-maxNumIter":
            expect(i < n, "ConfinedConcrete01 expects max iterations")
            params.max_iterations = integer(interp, w, i)
            i += 1
        else:
            require(False, "ConfinedConcrete01 option " + option)

    add_confined_concrete(builder, tag, params, steel)
