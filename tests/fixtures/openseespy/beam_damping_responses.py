if "ops" not in globals():
    import openseespy.opensees as ops

for dimension in (2, 3):
    for kind in ("elasticBeamColumn", "forceBeamColumn", "dispBeamColumn"):
        ops.wipe()
        dofs = 3 if dimension == 2 else 6
        ops.model("basic", "-ndm", dimension, "-ndf", dofs)
        ops.node(1, *((0.0,) * dimension))
        ops.node(2, 5.0, *((0.0,) * (dimension - 1)))
        ops.fix(1, *((1,) * dofs))
        ops.geomTransf("Linear", 1, *((0.0, 0.0, 1.0) if dimension == 3 else ()))
        if kind == "elasticBeamColumn":
            properties = (
                (2.0, 1000.0, 3.0)
                if dimension == 2
                else (2.0, 1000.0, 500.0, 1.5, 2.0, 3.0)
            )
            ops.element(kind, 1, 1, 2, *properties, 1, "-mass", 3.0)
        else:
            spatial = (2.0, 500.0, 1.5) if dimension == 3 else ()
            ops.section("Elastic", 1, 1000.0, 2.0, 3.0, *spatial)
            ops.beamIntegration("Lobatto", 1, 1, 3)
            ops.element(kind, 1, 1, 2, 1, 1, "-mass", 3.0)
        responses = ["basicStiffness"]
        if dimension == 2 or kind != "elasticBeamColumn":
            responses.extend(["RayleighForces", "rayleighForces"])
        if dimension == 2 and kind != "elasticBeamColumn":
            responses.append("dampingForces")
        if dimension == 2 and kind == "dispBeamColumn":
            responses.extend(
                [
                    "dampingForce",
                    "dynamicForce",
                    "dynamicForces",
                    "inertialForce",
                    "inertialForces",
                ]
            )
        for response in responses:
            ops.recorder(
                "Element",
                "-file",
                f"{kind}-{dimension}-{response}.out",
                "-ele",
                1,
                response,
            )
        ops.rayleigh(0.5, 0.02, 0.01, 0.03)
        ops.timeSeries("Constant", 1)
        ops.pattern("Plain", 1, 1)
        ops.load(2, 2.0, 3.0, 1.0, *((0.0,) * (dofs - 3)))
        ops.constraints("Plain")
        ops.numberer("Plain")
        ops.system("BandGeneral")
        ops.integrator("Newmark", 0.5, 0.25)
        ops.algorithm("Newton")
        ops.analysis("Transient")
        ops.analyze(1, 0.1)
        for response in responses:
            ops.eleResponse(1, response)
ops.wipe()
