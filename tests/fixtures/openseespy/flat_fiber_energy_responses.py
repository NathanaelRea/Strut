if "ops" not in globals():
    import openseespy.opensees as ops


materials = (
    (
        "Hysteretic",
        50.0,
        0.002,
        65.0,
        0.05,
        -50.0,
        -0.002,
        -65.0,
        -0.05,
        0.4,
        0.6,
        0.02,
        0.01,
    ),
    ("Concrete04", -4.0, -0.002, -0.02, 4000.0),
    ("SteelMPF", 50.0, 50.0, 29000.0, 0.02, 0.02, 18.0, 0.925, 0.15),
    ("Steel4", 50.0, 29000.0, "-kin", 0.02, 18.0, 0.925, 0.15),
)

for ndm, ndf in ((2, 3), (3, 6)):
    ops.wipe()
    ops.model("basic", "-ndm", ndm, "-ndf", ndf)
    ops.node(1, *(0.0,) * ndm)
    ops.node(2, 100.0, *(0.0,) * (ndm - 1))
    ops.fix(1, *(1,) * ndf)
    ops.fix(2, 0, *(1,) * (ndf - 1))
    for tag, (material, *params) in enumerate(materials, 1):
        ops.uniaxialMaterial(material, tag, *params)
    ops.section("Fiber", 1, *("-GJ", 1000.0) * (ndm == 3))
    for tag in range(1, len(materials) + 1):
        ops.patch("rect", tag, 4, 2, 2.0 * tag, -1.0, 2.0 * tag + 1.0, 1.0)
    ops.geomTransf("Linear", 1, *(0.0, 0.0, 1.0) * (ndm == 3))
    ops.beamIntegration("Lobatto", 1, 1, 3)
    ops.element("dispBeamColumn", 1, 1, 2, 1, 1)
    for name, args in (
        ("fiber", ("section", 1, "fiber", 2.5, 0.0, 1, "energy")),
        ("section", ("section", 1, "Energy")),
        ("beam", ("energy",)),
    ):
        ops.recorder("Element", "-file", f"{ndm}d-{name}-energy.out", "-ele", 1, *args)
    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    ops.load(2, -1.0, *(0.0,) * (ndf - 1))
    ops.constraints("Plain")
    ops.numberer("Plain")
    ops.system("BandGeneral")
    ops.test("NormDispIncr", 1.0e-11, 30)
    ops.algorithm("Newton")
    ops.analysis("Static")
    for step in (-0.25, -0.2, 0.15, 0.2):
        ops.integrator("DisplacementControl", 2, 1, step)
        ops.analyze(1)
        for tag in range(1, len(materials) + 1):
            fiber = ("section", 1, "fiber", 2.0 * tag + 0.5, 0.0, tag)
            ops.eleResponse(1, *fiber, "energy")
            ops.eleResponse(1, *fiber, "stressStrainTangent")
        ops.eleResponse(1, "section", 1, "energy")
        ops.eleResponse(1, "energy")

ops.wipe()
