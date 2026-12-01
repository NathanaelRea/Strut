"""UniformExcitation reads its accelerogram relative to the working directory."""

from pathlib import Path

if "ops" not in globals():
    import openseespy.opensees as ops

ops.wipe()
ops.model("basic", "-ndm", 2, "-ndf", 2)
ops.node(1, 0, 0)
ops.node(2, 1, 0)
ops.fix(1, 1, 1)
ops.fix(2, 0, 1)
ops.mass(2, 1.5, 0)
ops.uniaxialMaterial("Elastic", 1, 80)
ops.element("truss", 1, 1, 2, 1.0, 1, "-doRayleigh", 1)
ops.rayleigh(0.02, 0.001, 0, 0)
ops.timeSeries("Path", 1, "-dt", 0.04, "-filePath", "motions/pulse.dat", "-factor", 1.5)
ops.pattern("UniformExcitation", 1, 1, "-accel", 1)

Path("output").mkdir(exist_ok=True)
ops.recorder(
    "Node",
    "-precision",
    16,
    "-time",
    "-file",
    "output/disp.out",
    "-node",
    2,
    "-dof",
    1,
    "disp",
)
ops.recorder(
    "Element",
    "-precision",
    16,
    "-time",
    "-file",
    "output/force.out",
    "-ele",
    1,
    "force",
)
ops.constraints("Plain")
ops.numberer("RCM")
ops.system("BandGeneral")
ops.test("NormDispIncr", 1e-12, 10)
ops.algorithm("Newton")
ops.integrator("Newmark", 0.5, 0.25)
ops.analysis("Transient")

for _ in range(16):
    ok = ops.analyze(1, 0.02)
    if ok != 0:
        raise RuntimeError(f"Ground-motion analysis failed: {ok}")
    ops.nodeDisp(2)
    ops.nodeVel(2, 1)
    ops.nodeAccel(2, 1)
    ops.reactions()
    ops.nodeReaction(1)
