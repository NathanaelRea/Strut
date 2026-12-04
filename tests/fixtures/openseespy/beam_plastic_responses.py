if "ops" not in globals():
    import openseespy.opensees as ops

for dimension in (2, 3):
    for kind in ("forceBeamColumn", "dispBeamColumn"):
        ops.wipe()
        dofs = 3 if dimension == 2 else 6
        ops.model("basic", "-ndm", dimension, "-ndf", dofs)
        ops.node(1, *((0.0,) * dimension))
        ops.node(2, *((0.0, 100.0) if dimension == 2 else (0.0, 100.0, 0.0)))
        ops.fix(1, *((1,) * dofs))
        ops.geomTransf("Linear", 1, *((0.0, 0.0, 1.0) if dimension == 3 else ()))
        ops.uniaxialMaterial("Steel01", 1, 50.0, 29000.0, 0.02)
        ops.section("Fiber", 1, *(("-GJ", 220000.0) if dimension == 3 else ()))
        ops.patch("rect", 1, 8, 2, -5.0, -3.0, 5.0, 3.0)
        ops.beamIntegration("Lobatto", 1, 1, 3)
        ops.element(kind, 1, 1, 2, 1, 1)
        for response in ("plasticRotation", "plasticDeformation", "energy"):
            ops.recorder(
                "Element",
                "-file",
                f"{kind}-{dimension}-{response}.out",
                "-ele",
                1,
                response,
            )
        ops.timeSeries("Linear", 1)
        ops.pattern("Plain", 1, 1)
        ops.load(2, 65.0, -100.0, *((0.0,) * (dofs - 2)))
        ops.constraints("Plain")
        ops.numberer("Plain")
        ops.system("BandGeneral")
        ops.test("NormDispIncr", 1.0e-10, 30)
        ops.algorithm("Newton")
        ops.integrator("LoadControl", 0.25)
        ops.analysis("Static")
        ops.analyze(4)
        ops.eleResponse(1, "plasticRotation")
        ops.eleResponse(1, "plasticDeformation")
        ops.eleResponse(1, "energy")
ops.wipe()
