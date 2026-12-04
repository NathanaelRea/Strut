if "ops" not in globals():
    import openseespy.opensees as ops


def model(section_kind):
    ops.wipe()
    ops.model("basic", "-ndm", 3, "-ndf", 6)
    ops.node(1, 0.0, 0.0, 0.0)
    ops.node(2, 3.0, 0.0, 0.0)
    ops.fix(1, 1, 1, 1, 1, 1, 1)
    if section_kind == "Elastic":
        ops.section("Elastic", 1, 20000.0, 2.0, 0.2, 0.15, 700.0, 1.5)
    else:
        ops.nDMaterial("J2BeamFiber", 2, 30000.0, 0.25, 45.0, 500.0, 650.0, 2.5)
        ops.section("NDFiber", 1, "-GJ", 9951.0)
        ops.patch("rect", 2, 4, 3, -0.25, -0.15, 0.25, 0.15)
    ops.geomTransf("Linear", 1, 0.0, 0.0, 1.0)
    ops.beamIntegration("Lobatto", 1, 1, 5)
    ops.element("dispBeamColumnNL", 1, 1, 2, 1, 1)
    assert ops.getEleClassTags(1) == [640]
    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    ops.constraints("Plain")
    ops.numberer("RCM")
    ops.system("BandGeneral")
    ops.test("NormDispIncr", 1e-10, 50)
    ops.algorithm("Newton")


def responses():
    ops.nodeDisp(2)
    ops.eleForce(1)
    ops.eleResponse(1, "localForce")
    for point in (1, 3):
        ops.eleResponse(1, "section", point, "deformation")
        ops.eleResponse(1, "section", point, "force")


model("Elastic")
ops.load(2, -15.0, -14.0, 8.0, 0.4, -0.7, 0.5)
ops.eleLoad("-ele", 1, "-type", "-beamUniform", -0.6, 0.4, 0.2)
ops.eleLoad("-ele", 1, "-type", "-beamPoint", 0.3, -0.15, 0.35, 0.1)
ops.integrator("LoadControl", 0.2)
ops.analysis("Static")
assert ops.analyze(5) == 0
responses()
model("NDFiber")
ops.load(2, 1.0, 1.0, 0.4, 0.2, 0.0, 0.0)
ops.integrator("DisplacementControl", 2, 2, 0.001)
ops.analysis("Static")
assert ops.analyze(30) == 0
responses()
ops.integrator("DisplacementControl", 2, 2, -0.001)
assert ops.analyze(60) == 0
responses()
ops.wipe()
