"""UniformExcitation using a Python list of samples and Rayleigh damping."""

if "ops" not in globals():
    import openseespy.opensees as ops

ops.wipe()
ops.model("basic", "-ndm", 2, "-ndf", 2)
ops.node(1, 0, 0)
ops.node(2, 0, 0)
ops.fix(1, 1, 1)
ops.fix(2, 0, 1)
ops.mass(2, 2, 0)
ops.uniaxialMaterial("Elastic", 1, 40)
ops.element("zeroLength", 1, 1, 2, "-mat", 1, "-dir", 1, "-doRayleigh", 1)
ops.rayleigh(0.14, 0.001, 0.002, 0.003)

samples = [0, 0.4, 0.8, 0.3, -0.5, -0.9, -0.2, 0.0]
ops.timeSeries("Path", 1, "-dt", 0.04, "-values", samples, "-factor", 2.0)
ops.pattern("UniformExcitation", 1, 1, "-accel", 1)
ops.recorder(
    "Node", "-precision", 16, "-time", "-file", "vel.out", "-node", 2, "-dof", 1, "vel"
)
ops.recorder(
    "Node",
    "-precision",
    16,
    "-time",
    "-file",
    "accel.out",
    "-node",
    2,
    "-dof",
    1,
    "accel",
)
ops.constraints("Plain")
ops.numberer("Plain")
ops.system("BandGeneral")
ops.algorithm("Linear")
ops.integrator("Newmark", 0.5, 0.25)
ops.analysis("Transient")

history = []
for _ in range(16):
    ok = ops.analyze(1, 0.02)
    if ok != 0:
        raise RuntimeError(f"Newmark analysis failed: {ok}")
    time = ops.getTime()
    displacement = ops.nodeDisp(2, 1)
    velocity = ops.nodeVel(2)
    acceleration = ops.nodeAccel(2)
    history.append((time, displacement, velocity, acceleration))
