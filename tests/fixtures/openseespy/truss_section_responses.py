if "ops" not in globals():
    import openseespy.opensees as ops


responses = [
    (name,)
    for name in (
        "force",
        "forces",
        "globalForce",
        "globalForces",
        "localForce",
        "localForces",
        "axialForce",
        "basicForce",
        "basicForces",
        "defo",
        "deformation",
        "deformations",
        "basicDefo",
        "basicDeformation",
        "basicDeformations",
        "basicStiffness",
        "energy",
    )
]
responses += [
    (*selector, name)
    for selector in (("section",), ("section", 1))
    for name in (
        "code",
        "force",
        "forces",
        "deformation",
        "deformations",
        "forceAndDeformation",
        "stiffness",
        "flexibility",
        "energy",
    )
]
responses += [("material", "stress"), ("section", 2, "force")]

for element in ("trussSection", "corotTrussSection"):
    for dimension in (2, 3):
        for section_name in ("Uniaxial", "Elastic"):
            ops.wipe()
            ops.model("basic", "-ndm", dimension, "-ndf", dimension)
            ops.node(1, *([0.0] * dimension))
            ops.node(2, *(10.0, 3.0, 2.0)[:dimension])
            ops.fix(1, *([1] * dimension))
            ops.fix(2, 0, *([1] * (dimension - 1)))
            if section_name == "Uniaxial":
                ops.uniaxialMaterial("Steel01", 1, 50.0, 29000.0, 0.02)
                ops.section(section_name, 11, 1, "P")
            elif dimension == 2:
                ops.section(section_name, 11, 29000.0, 2.0, 3.0)
            else:
                ops.section(section_name, 11, 29000.0, 2.0, 3.0, 4.0, 14000.0, 5.0)
            ops.element(element, 91, 1, 2, 11)
            prefix = "" if element == "trussSection" else "corot-"
            for index, response in enumerate(responses):
                ops.recorder(
                    "Element",
                    "-file",
                    f"{prefix}{dimension}d-{section_name}-{index}.out",
                    "-time",
                    "-ele",
                    91,
                    *response,
                )
            ops.timeSeries("Linear", 1)
            ops.pattern("Plain", 1, 1)
            ops.load(2, 120.0, *([0.0] * (dimension - 1)))
            ops.constraints("Plain")
            ops.numberer("Plain")
            ops.system("BandGeneral")
            ops.test("NormDispIncr", 1e-10, 20)
            ops.algorithm("Newton")
            ops.integrator("LoadControl", 0.5)
            ops.analysis("Static")
            ops.analyze(2)
            for response in responses:
                ops.eleResponse(91, *response)
ops.wipe()
