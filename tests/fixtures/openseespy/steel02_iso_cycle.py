"""Steel02 isotropic hardening and initial stress in a zeroLength spring.

Model from strut_parity/uniaxial_steel02_iso_init.tcl.
"""

if "ops" not in globals():
    import openseespy.opensees as ops

ops.wipe()
ops.model("basic", "-ndm", 2, "-ndf", 2)

ops.node(1, 0.0, 0.0)
ops.node(2, 0.0, 0.0)

ops.fix(1, 1, 1)
ops.fix(2, 0, 1)

ops.uniaxialMaterial(
    "Steel02", 1, 400.0, 200000.0, 0.02, 18.0, 0.925, 0.15, 0.05, 1.0, 0.04, 1.0, 80.0
)

ops.element("zeroLength", 1, 1, 2, "-mat", 1, "-dir", 1)

ops.recorder(
    "Node", "-precision", 16, "-file", "disp.out", "-node", 2, "-dof", 1, "disp"
)
ops.recorder(
    "Node", "-precision", 16, "-file", "react.out", "-node", 1, "-dof", 1, "reaction"
)
ops.recorder("Element", "-precision", 16, "-file", "ele1_force.out", "-ele", 1, "force")
ops.recorder(
    "Element", "-precision", 16, "-file", "ele1_def.out", "-ele", 1, "deformation"
)

ops.timeSeries("Linear", 1)
ops.pattern("Plain", 1, 1)
ops.load(2, 1.0, 0.0)

ops.constraints("Plain")
ops.numberer("Plain")
ops.system("BandGeneral")
ops.test("NormDispIncr", 1e-11, 40, 0)
ops.algorithm("Newton")
ops.integrator("DisplacementControl", 2, 1, 0.001)
ops.analysis("Static")

for du, nsteps in ((0.001, 12), (-0.001, 24), (0.001, 32), (-0.001, 40), (0.001, 36)):
    ops.integrator("DisplacementControl", 2, 1, du)
    for _ in range(nsteps):
        ok = ops.analyze(1)
        if ok != 0:
            raise RuntimeError(f"Analysis failed at {ops.getTime()}: {ok}")
        ops.nodeDisp(2, 1)
        ops.eleResponse(1, "material", 1, "stressStrain")
