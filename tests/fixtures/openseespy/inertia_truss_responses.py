if "ops" not in globals():
    import openseespy.opensees as ops


responses = (
    "relativeAcceleration",
    "acceleration",
    "accel",
    "relAccel",
    "axialForce",
    "basicForce",
    "basicForces",
    "force",
    "forces",
    "globalForce",
    "globalForces",
    "basicDeformation",
)

for dimension in (2, 3):
    ops.wipe()
    ops.model("basic", "-ndm", dimension, "-ndf", dimension)
    ops.node(1, *([0.0] * dimension))
    ops.node(2, *(4.0, 3.0, 0.0)[:dimension])
    ops.fix(1, *([1] * dimension))
    ops.fix(2, 0, *([1] * (dimension - 1)))
    ops.mass(2, *([1.0] * dimension))
    ops.uniaxialMaterial("Elastic", 11, 2500.0)
    ops.element("InertiaTruss", 91, 1, 2, 2.5)
    ops.element("truss", 92, 1, 2, 1.0, 11)
    for response in responses:
        ops.recorder(
            "Element",
            "-file",
            f"{dimension}d-{response}.out",
            "-time",
            "-ele",
            91,
            response,
        )
    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    ops.load(2, 300.0, *([0.0] * (dimension - 1)))
    ops.constraints("Plain")
    ops.numberer("Plain")
    ops.system("BandGeneral")
    ops.test("NormDispIncr", 1e-10, 20)
    ops.algorithm("Newton")
    ops.integrator("Newmark", 0.5, 0.25)
    ops.analysis("Transient")
    ops.analyze(10, 0.02)
    for response in responses:
        ops.eleResponse(91, response)
ops.wipe()
