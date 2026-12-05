if "ops" not in globals():
    import openseespy.opensees as ops


materials = (
    ("Steel01", 50.0, 29000.0, 0.02),
    ("Steel02", 50.0, 29000.0, 0.02, 18.0, 0.925, 0.15),
    ("Concrete01", -4.0, -0.002, -1.0, -0.008),
    ("Concrete02", -4.0, -0.002, -1.0, -0.008, 0.1, 0.4, 200.0),
    ("Elastic", 29000.0),
)
accepted = (
    "stress",
    "strain",
    "stressStrain",
    "stressANDstrain",
    "stressAndStrain",
    "tangent",
    "stressStrainTangent",
    "stressANDstrainANDtangent",
    "plasticStrain",
    "TempElong",
    "tempANDelong",
    "energy",
    "Energy",
)
rejected = ("strainAndStress", "stresses", "strains")
section_responses = (
    "force",
    "forces",
    "deformation",
    "deformations",
    "forceAndDeformation",
    "stiffness",
    "flexibility",
    "fiberData",
    "fiberData2",
    "centroid",
    "code",
    "energy",
    "Energy",
    "hasFailed",
    "hasSectionFailed",
    "sectionFailed",
    "numFailedFiber",
    "numFiberFailed",
)

for element in ("forceBeamColumn", "dispBeamColumn"):
    ops.wipe()
    ops.model("basic", "-ndm", 3, "-ndf", 6)
    ops.node(1, 0.0, 0.0, 0.0)
    ops.node(2, 100.0, 0.0, 0.0)
    ops.fix(1, 1, 1, 1, 1, 1, 1)
    ops.fix(2, 0, 1, 1, 1, 1, 1)
    for tag, (material, *params) in enumerate(materials, 1):
        ops.uniaxialMaterial(material, tag, *params)
    ops.uniaxialMaterial("MinMax", 6, 5, "-min", -0.0025)
    ops.section("Fiber", 1, "-GJ", 1000.0)
    for tag in range(1, len(materials) + 1):
        ops.fiber(tag - 3, (-1, 1, -2, 2, 0)[tag - 1], 1.0, tag)
    ops.fiber(-2, 2.0, 0.25, 1)
    ops.fiber(3.0, 3.0, 0.125, 6)
    ops.geomTransf("Linear", 1, 0.0, 0.0, 1.0)
    ops.beamIntegration("Lobatto", 1, 1, 3)
    ops.element(element, 1, 1, 2, 1, 1)
    for name in accepted:
        ops.recorder(
            "Element",
            "-file",
            f"{element}-{name}.out",
            "-ele",
            1,
            "section",
            1,
            "fiber",
            -1.5,
            0.0,
            name,
        )
    ops.recorder(
        "Element",
        "-file",
        f"{element}-indexed-fiber.out",
        "-ele",
        1,
        "section",
        1,
        "fiber",
        0,
        "stressStrain",
    )
    for name in section_responses:
        ops.recorder(
            "Element",
            "-file",
            f"{element}-section-{name}.out",
            "-ele",
            1,
            "section",
            1,
            name,
        )
    for name in section_responses:
        if name not in ("stiffness", "flexibility"):
            ops.recorder(
                "Element",
                "-file",
                f"{element}-all-sections-{name}.out",
                "-ele",
                1,
                "section",
                name,
            )
    ops.recorder(
        "Element",
        "-file",
        f"{element}-all-sections-fiber.out",
        "-ele",
        1,
        "section",
        "fiber",
        -1.5,
        0.9,
        "stressStrain",
    )
    for name in ("force", "deformation", "fiberData", "stiffness"):
        ops.recorder(
            "Element",
            "-file",
            f"{element}-sectionX-{name}.out",
            "-ele",
            1,
            "sectionX",
            75.01,
            name,
        )
    ops.recorder(
        "Element",
        "-file",
        f"{element}-sectionX-fiber.out",
        "-ele",
        1,
        "sectionX",
        75.01,
        "fiber",
        -1.5,
        0.9,
        "stressAndStrain",
    )
    ops.recorder(
        "Element",
        "-file",
        f"{element}-sectionX-rejected.out",
        "-time",
        "-ele",
        1,
        "sectionX",
        75.01,
        "fiber",
        -1.5,
        0.9,
        "stresses",
    )
    ops.recorder(
        "Element",
        "-file",
        f"{element}-section-rejected.out",
        "-ele",
        1,
        "section",
        1,
        "fiber",
        -1.5,
        0.9,
        "stresses",
    )
    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    ops.load(2, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    ops.constraints("Plain")
    ops.numberer("Plain")
    ops.system("BandGeneral")
    ops.test("NormDispIncr", 1.0e-11, 30)
    ops.algorithm("Newton")
    ops.integrator("DisplacementControl", 2, 1, -0.11)
    ops.analysis("Static")
    ops.analyze(3)
    ops.eleResponse(1, "section", 1, "fiber", 0, "stressStrain")
    for name in section_responses:
        ops.eleResponse(1, "section", 1, name)
        if name not in ("stiffness", "flexibility"):
            ops.eleResponse(1, "section", name)
    ops.eleResponse(1, "section", "fiber", -1.5, 0.9, "stressStrain")
    ops.eleResponse(1, "section", "fiber", -1.5, 0.9, 1, "stressStrain")
    for name in section_responses:
        ops.eleResponse(1, "sectionX", 75.01, name)
    ops.eleResponse(1, "sectionX", 75.01, "fiber", -1.5, 0.9, "stressAndStrain")
    ops.eleResponse(1, "sectionX", 75.01, "fiber", -1.5, 0.9, "stresses")
    for name in (*accepted, *rejected):
        ops.eleResponse(1, "section", 1, "fiber", -1.5, 0.0, name)
        ops.eleResponse(1, "section", 1, "fiber", -1.5, 0.9, name)
        for tag in range(1, len(materials) + 1):
            ops.eleResponse(1, "section", 1, "fiber", 0.0, 0.0, tag, name)
ops.wipe()

ops.model("basic", "-ndm", 3, "-ndf", 6)
ops.node(1, 0.0, 0.0, 0.0)
ops.node(2, 100.0, 0.0, 0.0)
ops.fix(1, 1, 1, 1, 1, 1, 1)
ops.uniaxialMaterial("Steel01", 1, 50.0, 29000.0, 0.02)
ops.section("Fiber", 1, "-GJ", 30000.0)
ops.patch("rect", 1, 8, 2, -5.0, -3.0, 5.0, 3.0)
ops.geomTransf("Linear", 1, 0.0, 0.0, 1.0)
ops.beamIntegration("Lobatto", 1, 1, 3)
ops.element("dispBeamColumn", 1, 1, 2, 1, 1)
ops.recorder(
    "Element",
    "-file",
    "spatial-bending-fiber.out",
    "-ele",
    1,
    "section",
    1,
    "fiber",
    4.0,
    -1.5,
    "stressStrainTangent",
)
ops.recorder(
    "Element",
    "-file",
    "spatial-bending-patch.out",
    "-ele",
    1,
    "section",
    1,
    "fiberData2",
)
ops.timeSeries("Linear", 1)
ops.pattern("Plain", 1, 1)
ops.load(2, -100.0, 5.0, 1.0, 2.0, 0.0, 0.0)
ops.constraints("Plain")
ops.numberer("Plain")
ops.system("BandGeneral")
ops.test("NormDispIncr", 1e-10, 20)
ops.algorithm("Newton")
ops.integrator("LoadControl", 1.0)
ops.analysis("Static")
ops.analyze(1)
for x in (0.0, 25.0, 25.00000001, 25.01, 75.0, 200.0):
    ops.eleResponse(1, "sectionX", x, "force")
ops.eleResponse(1, "section", 1, "fiberData2")
for z in (-1.5, 1.5):
    ops.eleResponse(1, "section", 1, "fiber", 4.0, z, "stressStrainTangent")
ops.wipe()
