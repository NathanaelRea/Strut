"""Default ARPACK and full LAPACK eigen solves on an asymmetric 3D frame.

Model from strut_parity/analysis_modal_eigen_3d.tcl.
"""

if "ops" not in globals():
    import openseespy.opensees as ops

ops.wipe()
ops.model("basic", "-ndm", 3, "-ndf", 6)
corners = [(0, 0), (200, 0), (200, 150), (0, 150)]
for story, y in enumerate((0, 120, 230, 330)):
    for corner, (x, z) in enumerate(corners, start=1):
        ops.node(10 * story + corner, x, y, z)
for corner in range(1, 5):
    ops.fix(corner, 1, 1, 1, 1, 1, 1)

for story, scale in enumerate((1.0, 0.85, 0.70), start=1):
    for corner, corner_scale in enumerate((1.0, 1.25, 1.15, 0.90), start=1):
        m = 0.35 * scale * corner_scale
        mv = 0.20 * scale * corner_scale
        mr = 25.0 * scale * corner_scale
        ops.mass(10 * story + corner, m, mv, m, mr, 1.5 * mr, mr)

ops.geomTransf("Linear", 1, 0, 0, 1)
ops.geomTransf("Linear", 2, 0, 1, 0)
elastic_modulus, shear_modulus = 29000.0, 11200.0
tag = 1
for story in range(3):
    scale = 1.0 - 0.15 * story
    for corner in range(1, 5):
        cf = 1.15 if corner <= 2 else 0.90
        area = 16.0 * scale * cf
        j, iy, iz = 85.0 * scale * cf, 320.0 * scale * cf, 480.0 * scale * cf
        ops.element(
            "elasticBeamColumn",
            tag,
            10 * story + corner,
            10 * (story + 1) + corner,
            area,
            elastic_modulus,
            shear_modulus,
            j,
            iy,
            iz,
            1,
        )
        tag += 1

for story in range(1, 4):
    scale = 1.0 - 0.10 * (story - 1)
    for i, j, area, torsion, iy, iz in (
        (1, 2, 14.0, 60.0, 240.0, 520.0),
        (4, 3, 12.5, 55.0, 210.0, 450.0),
        (1, 4, 13.0, 50.0, 190.0, 390.0),
        (2, 3, 11.5, 45.0, 175.0, 350.0),
    ):
        ops.element(
            "elasticBeamColumn",
            tag,
            10 * story + i,
            10 * story + j,
            area * scale,
            elastic_modulus,
            shear_modulus,
            torsion * scale,
            iy * scale,
            iz * scale,
            2,
        )
        tag += 1

eigenvalues = ops.eigen(18)
for mode in range(1, len(eigenvalues) + 1):
    for node in (11, 23, 31, 33):
        ops.nodeEigenvector(node, mode)
eigenvalues = ops.eigen("-fullGenLapack", 18)
for mode in range(1, len(eigenvalues) + 1):
    for node in (11, 23, 31, 33):
        ops.nodeEigenvector(node, mode, 1)

damping = [
    0.05,
    0.045,
    0.042,
    0.04,
    0.038,
    0.036,
    0.035,
    0.034,
    0.032,
    0.030,
    0.028,
    0.026,
    0.025,
    0.024,
    0.023,
    0.022,
    0.021,
    0.020,
]
ops.modalDamping(*damping)
ops.recorder(
    "Node",
    "-precision",
    16,
    "-file",
    "disp.out",
    "-node",
    11,
    23,
    31,
    33,
    "-dof",
    1,
    2,
    3,
    4,
    5,
    6,
    "disp",
)
ops.recorder(
    "Node",
    "-precision",
    16,
    "-file",
    "react.out",
    "-node",
    1,
    3,
    "-dof",
    1,
    2,
    3,
    4,
    5,
    6,
    "reaction",
)

ops.timeSeries("Trig", 1, 0.0, 0.50, 0.25)
ops.pattern("Plain", 1, 1)
ops.load(31, 15.0, -4.0, 10.0, 0.0, 120.0, 0.0)
ops.load(33, -5.0, 3.0, 12.0, 0.0, -80.0, 0.0)
ops.load(22, 10.0, 0.0, -8.0, 0.0, 0.0, 0.0)
ops.constraints("Plain")
ops.numberer("Plain")
ops.system("BandGeneral")
ops.test("NormDispIncr", 1e-11, 20, 0)
ops.algorithm("Newton")
ops.integrator("Newmark", 0.5, 0.25)
ops.analysis("Transient")

for _ in range(30):
    ok = ops.analyze(1, 0.02)
    if ok != 0:
        raise RuntimeError(f"Frame transient analysis failed: {ok}")
    ops.nodeDisp(31)
    ops.reactions()
    ops.nodeReaction(1)
