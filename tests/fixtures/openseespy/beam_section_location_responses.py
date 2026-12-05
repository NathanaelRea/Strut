if "ops" not in globals():
    import openseespy.opensees as ops

for dimension in (2, 3):
    dofs = 3 if dimension == 2 else 6
    responses = ("force", "deformation")
    for rule, points, coordinates in (
        (
            "UserDefined",
            (3, 1, 1, 1, 0.0, 0.25, 1.0, 0.125, 0.5, 0.375),
            (1.00000001, 1.01),
        ),
        ("HingeRadauTwo", (1, 0.75, 1, 1.5, 1), (7.1,)),
    ):
        ops.wipe()
        ops.model("basic", "-ndm", dimension, "-ndf", dofs)
        ops.node(1, *((0.0,) * dimension))
        ops.node(2, 8.0, *((0.0,) * (dimension - 1)))
        ops.fix(1, *((1,) * dofs))
        ops.geomTransf("Linear", 1, *((0.0, 0.0, 1.0) if dimension == 3 else ()))
        spatial = (80.0, 11000.0, 20.0) if dimension == 3 else ()
        ops.section("Elastic", 1, 29000.0, 10.0, 100.0, *spatial)
        ops.beamIntegration(rule, 1, *points)
        ops.element("forceBeamColumn", 1, 1, 2, 1, 1)
        for index, x in enumerate(coordinates):
            for response in responses:
                ops.recorder(
                    "Element",
                    "-file",
                    f"{rule}-{dimension}-{index}-{response}.out",
                    "-ele",
                    1,
                    "sectionX",
                    x,
                    response,
                )
        ops.timeSeries("Linear", 1)
        ops.pattern("Plain", 1, 1)
        ops.load(2, 1.0, 2.0, *((0.0,) * (dofs - 2)))
        ops.constraints("Plain")
        ops.numberer("Plain")
        ops.system("BandGeneral")
        ops.integrator("LoadControl", 1.0)
        ops.algorithm("Newton")
        ops.analysis("Static")
        ops.analyze(1)
        # At length 8 the first two UserDefined stations straddle x = 1.
        # OpenSees rounds 1.00000001 to the midpoint and selects the first.
        for x in coordinates:
            for response in responses:
                ops.eleResponse(1, "sectionX", x, response)
ops.wipe()
