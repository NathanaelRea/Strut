if "ops" not in globals():
    import openseespy.opensees as ops


def analyze():
    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    ops.load(2, 5.0, -200.0, 0.0)
    ops.constraints("Plain")
    ops.numberer("Plain")
    ops.system("BandGeneral")
    ops.test("NormDispIncr", 1.0e-10, 20)
    ops.algorithm("Newton")
    ops.integrator("LoadControl", 1.0)
    ops.analysis("Static")
    ops.analyze(1)


for element in ("elasticBeamColumn", "forceBeamColumn", "dispBeamColumn"):
    ops.wipe()
    ops.model("basic", "-ndm", 2, "-ndf", 3)
    ops.node(1, 0.0, 0.0)
    ops.node(2, 0.0, 100.0)
    ops.fix(1, 1, 1, 1)
    if element == "elasticBeamColumn":
        ops.geomTransf("PDelta", 1)
        ops.element(element, 1, 1, 2, 10.0, 29000.0, 100.0, 1)
        ops.recorder("Element", "-file", "pdelta-local.out", "-ele", 1, "localForce")
    else:
        ops.geomTransf("Linear", 1)
        ops.section("Elastic", 1, 29000.0, 10.0, 100.0)
        ops.beamIntegration("Lobatto", 1, 1, 3)
        ops.element(element, 1, 1, 2, 1, 1)
    analyze()
    for response in (
        "basicForce",
        "basicForces",
        "globalForces",
        "basicDeformations",
        "deformatons",
        "deformation",
        "localForce",
        "chordRotation",
        "axialForce",
    ):
        ops.eleResponse(1, response)
    ops.basicForce(1)
    ops.basicDeformation(1)
    ops.basicStiffness(1)
ops.wipe()

ops.model("basic", "-ndm", 2, "-ndf", 3)
ops.node(1, 0.0, 0.0)
ops.node(2, 0.0, 100.0)
ops.fix(1, 1, 1, 1)
ops.fix(2, 1, 0, 1)
ops.uniaxialMaterial("Elastic", 1, 29000.0)
ops.element("truss", 1, 1, 2, 10.0, 1)
analyze()
for response in ("localForce", "localForces", "defo", "deformation", "deformations"):
    ops.eleResponse(1, response)
ops.wipe()

ops.model("basic", "-ndm", 2, "-ndf", 3)
ops.node(1, 0.0, 0.0)
ops.node(2, 0.0, 0.0)
ops.fix(1, 1, 1, 1)
ops.fix(2, 1, 0, 1)
ops.uniaxialMaterial("Steel01", 1, 250.0, 29000.0, 0.02)
ops.element("zeroLength", 1, 1, 2, "-mat", 1, "-dir", 2)
analyze()
for response in (
    "defo",
    "deformation",
    "deformations",
    "defoANDforce",
    "deformationsANDforces",
    "basicStiffness",
    "basicDeformations",
    "globalForce",
):
    ops.eleResponse(1, response)
for response in ("stressStrainTangent", "plasticStrain"):
    ops.eleResponse(1, "material", 1, response)
ops.wipe()
