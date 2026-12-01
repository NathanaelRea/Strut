"""UniformExcitation on two 3D fiber columns tied by a rigid diaphragm.

Model from tests/validation/rigid_diaphragm_columns_uniform_excitation.
"""

if "ops" not in globals():
    import openseespy.opensees as ops

ops.wipe()
ops.model("basic", "-ndm", 3, "-ndf", 6)
for start, x in ((1, 0), (5, 1)):
    for z in range(4):
        ops.node(start + z, x, 0, z)
    ops.fix(start, 1, 1, 1, 1, 1, 1)

ops.uniaxialMaterial("Elastic", 1, 3e10)
ops.section("Fiber", 1, "-GJ", 12e9 * 0.0002)
ops.patch("rect", 1, 8, 8, -0.2, -0.1, 0.2, 0.1)
ops.geomTransf("Linear", 1, 1, 0, 0)
ops.beamIntegration("Lobatto", 1, 1, 5)
for tag, lower_node in enumerate((1, 2, 3, 5, 6, 7), start=1):
    ops.element(
        "dispBeamColumn", tag, lower_node, lower_node + 1, 1, 1, "-mass", 2000.0
    )

ops.rigidDiaphragm(3, 4, 8)
ops.mass(4, 5000, 5000, 5000, 0, 0, 0)
motion = [
    0.0,
    0.349756,
    0.669986,
    0.919469,
    1.064286,
    1.082385,
    0.966794,
    0.727052,
    0.388586,
    -0.009921,
    -0.42094,
    -0.793763,
    -1.080754,
    -1.243423,
    -1.257539,
    -1.116615,
    -0.833272,
    -0.438253,
    0.022867,
    0.494929,
    0.919781,
    1.243447,
    1.422962,
    1.432041,
    1.264806,
    0.937086,
    0.48503,
    -0.038838,
    -0.571707,
    -1.048017,
    -1.407513,
    -1.602865,
    -1.605851,
    -1.411337,
    -1.03847,
    -0.528903,
    0.057832,
    0.651262,
    1.178443,
    1.572919,
    1.783093,
    1.778934,
    1.556174,
    1.137402,
    0.569863,
    -0.079846,
    -0.733577,
    -1.311034,
    -1.739631,
    -1.963609,
    -1.951252,
    -1.699287,
    -1.233859,
    -0.607898,
    0.104879,
    0.818637,
    1.445763,
    1.907615,
    2.144375,
    2.122768,
]
ops.timeSeries("Path", 5, "-dt", 0.01, "-values", *motion)
ops.pattern("UniformExcitation", 1, 1, "-accel", 5)
ops.recorder("Node", "-file", "disp.out", "-node", 4, 8, "-dof", 1, 2, 3, "disp")
ops.recorder(
    "Node", "-file", "reaction.out", "-node", 1, 5, "-dof", 1, 2, 3, "reaction"
)
ops.constraints("Transformation")
ops.numberer("RCM")
ops.system("BandGeneral")
ops.test("NormDispIncr", 1e-10, 20)
ops.algorithm("Newton")
ops.integrator("Newmark", 0.5, 0.25)
ops.analysis("Transient")

for _ in range(40):
    ok = ops.analyze(1, 0.01)
    if ok != 0:
        raise RuntimeError(f"Diaphragm analysis failed: {ok}")
    ops.nodeDisp(4, 1)
    ops.nodeDisp(8, 1)
    ops.reactions()
    ops.nodeReaction(5, 1)
