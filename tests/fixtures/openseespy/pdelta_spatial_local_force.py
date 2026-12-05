if "ops" not in globals():
    import openseespy.opensees as ops

for element in ("elasticBeamColumn", "forceBeamColumn", "dispBeamColumn"):
    ops.wipe()
    ops.model("basic", "-ndm", 3, "-ndf", 6)
    ops.node(1, 0.0, 0.0, 0.0)
    ops.node(2, 100.0, 0.0, 0.0)
    ops.fix(1, 1, 1, 1, 1, 1, 1)
    ops.geomTransf("PDelta", 1, 0.0, 0.0, 1.0)
    if element == "elasticBeamColumn":
        ops.element(element, 1, 1, 2, 10.0, 29000.0, 12000.0, 50.0, 100.0, 120.0, 1)
    else:
        ops.section("Elastic", 1, 29000.0, 10.0, 120.0, 100.0, 12000.0, 50.0)
        ops.beamIntegration("Lobatto", 1, 1, 3)
        ops.element(element, 1, 1, 2, 1, 1)
    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    ops.load(2, -200.0, 5.0, 3.0, 0.0, 0.0, 0.0)
    ops.recorder("Element", "-file", f"{element}.out", "-ele", 1, "localForce")
    ops.constraints("Plain")
    ops.numberer("Plain")
    ops.system("BandGeneral")
    ops.test("NormDispIncr", 1.0e-10, 20)
    ops.algorithm("Newton")
    ops.integrator("LoadControl", 1.0)
    ops.analysis("Static")
    ops.analyze(1)
    ops.eleResponse(1, "localForce")
    ops.eleResponse(1, "localForces")
    ops.eleForce(1)
ops.wipe()
