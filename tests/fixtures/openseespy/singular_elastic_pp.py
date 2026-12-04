if "ops" not in globals():
    import openseespy.opensees as ops

for system, algorithm in (
    ("FullGeneral", "Newton"),
    ("BandGeneral", "Newton"),
    ("BandSPD", "Newton"),
    ("ProfileSPD", "Newton"),
    ("UmfPack", "Newton"),
    ("SparseGeneral", "Newton"),
    ("ProfileSPD", "Linear"),
):
    ops.wipe()
    ops.model("basic", "-ndm", 1, "-ndf", 1)
    ops.node(1, 0.0)
    ops.node(2, 0.0)
    ops.fix(1, 1)
    ops.uniaxialMaterial("ElasticPP", 1, 100.0, 0.02)
    ops.element("zeroLength", 1, 1, 2, "-mat", 1, "-dir", 1)
    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    ops.load(2, 1.0)
    ops.constraints("Plain")
    ops.numberer("Plain")
    ops.system(system)
    ops.test("NormDispIncr", 1e-12, 10)
    ops.algorithm(algorithm)
    ops.integrator("LoadControl", 0.5)
    ops.analysis("Static")
    for _ in range(6):
        ops.analyze(1)
        ops.getTime()
        ops.nodeDisp(2, 1)

# A free massless equation makes the effective Newmark tangent singular.
for algorithm in ("Newton", "Linear"):
    ops.wipe()
    ops.model("basic", "-ndm", 1, "-ndf", 1)
    ops.node(1, 0.0)
    ops.node(2, 0.0)
    ops.node(3, 0.0)
    ops.fix(1, 1)
    if algorithm == "Newton":
        ops.mass(2, 1.0)
    ops.uniaxialMaterial("Elastic", 1, 100.0)
    ops.element("zeroLength", 1, 1, 2, "-mat", 1, "-dir", 1)
    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    ops.load(2, 1.0)
    ops.constraints("Plain")
    ops.numberer("Plain")
    ops.system("ProfileSPD")
    ops.test("NormDispIncr", 1e-12, 10)
    ops.algorithm(algorithm)
    ops.integrator("Newmark", 0.5, 0.25)
    ops.analysis("Transient")
    ops.analyze(1, 0.1)
    ops.getTime()
    ops.nodeDisp(2, 1)
    ops.nodeVel(2, 1)
    ops.nodeAccel(2, 1)
