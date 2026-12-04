"""Plane-stress quadrilateral point responses and pressure updates."""

if "ops" not in globals():
    import openseespy.opensees as ops

ops.wipe()
ops.model("basic", "-ndm", 2, "-ndf", 2)
for tag, (x, y) in enumerate(((0, 0), (2, 0), (2, 1), (0.2, 1)), 1):
    ops.node(tag, x, y)
ops.fix(1, 1, 1)
ops.fix(2, 0, 1)
ops.nDMaterial("ElasticIsotropic", 1, 1000, 0.25, 3)
ops.element("quadWithSensitivity", 1, 1, 2, 3, 4, 0.8, "PlaneStress", 1, 2, 0, 0.3, 0.4)
ops.parameter(1, "element", 1, "material", "E")
ops.parameter(2, "element", 1, "pressure")
ops.timeSeries("Linear", 1)
ops.pattern("Plain", 1, 1)
ops.load(3, 3, 4)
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
        ops.updateParameter(2, 3.5)
    elif i == 2:
        ops.updateParameter(1, 1250.0)
    if ops.analyze(1) != 0:
        raise RuntimeError("Quadrilateral failed to converge")
    ops.nodeDisp(3)
    ops.sensNodeDisp(3, 2, 1)
    ops.sensNodeDisp(3, 2, 2)
    ops.eleResponse(1, "force")
    ops.eleResponse(1, "stiffness")
    ops.eleResponse(1, "stresses")
    ops.eleResponse(1, "strains")
    ops.eleResponse(1, "material", 1, "stress")
    ops.eleResponse(1, "integrPoint", 4, "strain")
