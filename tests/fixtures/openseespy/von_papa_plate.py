if "ops" not in globals():
    import openseespy.opensees as ops

ops.wipe()
ops.model("basic", "-ndm", 3, "-ndf", 6)
ops.node(1, 0.0, 0.0, 0.0)
ops.node(2, 1.0, 0.0, 0.0)
ops.node(3, 1.0, 1.0, 0.0)
ops.node(4, 0.0, 1.0, 0.0)
ops.fix(1, 1, 1, 1, 1, 1, 1)
ops.fix(2, 1, 1, 1, 1, 1, 1)
ops.fix(3, 0, 1, 1, 1, 1, 1)
ops.fix(4, 0, 1, 1, 1, 1, 1)
ops.equalDOF(3, 4, 1)
ops.nDMaterial(
    "VonPapaDamage",
    5,
    45000.0,
    12000.0,
    0.24,
    0.062,
    4500.0,
    0.0,
    650.0,
    450.0,
    80.0,
    225.0,
    55.0,
    0.003,
    0.4,
    0.02,
    1.1,
    6.0,
    0.8,
    0.35,
    0.6,
    0.1,
    0.7,
)
ops.nDMaterial("InitStressNDMaterial", 9, 5, 6.0)
ops.nDMaterial("PlateFromPlaneStress", 10, 9, 700.0)
ops.section("PlateFiber", 12, 10, 0.2)
ops.element("ShellMITC4", 1, 1, 2, 3, 4, 12)
ops.recorder(
    "Element", "-precision", 16, "-file", "stress.out", "-ele", 1, "section", 1, "force"
)
ops.recorder(
    "Element",
    "-precision",
    16,
    "-file",
    "strain.out",
    "-ele",
    1,
    "section",
    1,
    "deformation",
)
ops.recorder("Element", "-precision", 16, "-file", "force.out", "-ele", 1, "forces")
ops.recorder(
    "Node", "-precision", 16, "-file", "disp.out", "-node", 3, "-dof", 1, 2, "disp"
)
ops.timeSeries("Linear", 1)
ops.pattern("Plain", 1, 1)
ops.load(3, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0)
ops.constraints("Transformation")
ops.numberer("RCM")
ops.system("BandGeneral")
ops.test("NormDispIncr", 1.0e-11, 30)
ops.algorithm("Newton")
ops.integrator("DisplacementControl", 3, 1, 0.0005)
ops.analysis("Static")
for fatigue_steps in (20.0, 30.0, 80.0):
    for du, steps in ((0.0005, 8), (-0.0005, 16), (0.0005, 8)):
        ops.integrator("DisplacementControl", 3, 1, du)
        if ops.analyze(steps) != 0:
            raise RuntimeError("VonPapaDamage analysis failed")
    selector = ("fiber", "2") if fatigue_steps == 20.0 else ()
    ops.setParameter("-val", 0.1, "-ele", 1, *selector, "calculateNJUMP")
    ops.setParameter("-val", fatigue_steps, "-ele", 1, *selector, "advanceDamageState")
    ops.setParameter("-val", 0.0, "-ele", 1, *selector, "resetMaxStress")
ops.wipe()
