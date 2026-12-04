"""Elastic parameters and displacement gradients in a distorted B-bar brick."""

if "ops" not in globals():
    import openseespy.opensees as ops

ops.wipe()
ops.model("basic", "-ndm", 3, "-ndf", 3)
coordinates = (
    (0, 0, 0),
    (2, 0, 0),
    (2, 1, 0),
    (0.2, 1, 0),
    (0, 0, 1),
    (2, 0, 1),
    (2.3, 1.2, 1),
    (0.2, 1, 1),
)
for tag, position in enumerate(coordinates, 1):
    ops.node(tag, *position)
for tag in range(1, 5):
    ops.fix(tag, 1, 1, 1)
ops.nDMaterial("ElasticIsotropic", 1, 1000, 0.25, 3)
ops.element("bbarBrickWithSensitivity", 1, *range(1, 9), 1, 0.3, 0.4, 0.5)
for tag, parameter in enumerate(("E", "nu", "rho"), 1):
    ops.parameter(tag, "element", 1, "material", parameter)
ops.timeSeries("Linear", 1)
ops.pattern("Plain", 1, 1)
ops.load(7, 3, 4, 5)
ops.constraints("Plain")
ops.numberer("Plain")
ops.system("FullGeneral")
ops.test("NormDispIncr", 1e-12, 10)
ops.algorithm("Newton")
ops.integrator("LoadControl", 0.5)
ops.analysis("Static")
ops.sensitivityAlgorithm("-computeAtEachStep")
for i in range(3):
    if i == 1:
        ops.updateParameter(1, 1200.0)
    elif i == 2:
        ops.sensitivityAlgorithm("-computeByCommand")
    if ops.analyze(1) != 0:
        raise RuntimeError("B-bar brick failed to converge")
    if i == 2:
        ops.computeGradients()
    ops.nodeDisp(7)
    for parameter in range(1, 4):
        ops.sensNodeDisp(7, 3, parameter)
    ops.eleResponse(1, "force")
    ops.eleResponse(1, "stresses")
    ops.eleResponse(1, "strains")
    ops.eleResponse(1, "material", 1, "stress")
    ops.eleResponse(1, "integrPoint", 8, "strain")
