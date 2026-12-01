"""Full general eigen solve and modal damping for independent oscillators.

Model from strut_parity/analysis_modal_damping_single_ratio.tcl.
"""

if "ops" not in globals():
    import openseespy.opensees as ops

ops.wipe()
ops.model("basic", "-ndm", 2, "-ndf", 2)
ops.node(1, 0, 0)
ops.node(2, 0, 0, "-mass", 1.0, 0.0)
ops.node(3, 0, 0, "-mass", 2.0, 0.0)
ops.fix(1, 1, 1)
ops.fix(2, 0, 1)
ops.fix(3, 0, 1)
ops.uniaxialMaterial("Elastic", 1, 25.0)
ops.uniaxialMaterial("Elastic", 2, 162.0)
ops.element("zeroLength", 1, 1, 2, "-mat", 1, "-dir", 1)
ops.element("zeroLength", 2, 1, 3, "-mat", 2, "-dir", 1)
ops.recorder("Node", "-file", "disp.out", "-time", "-node", 2, 3, "-dof", 1, "disp")

ops.timeSeries("Trig", 1, 0.0, 1.0, 0.8)
ops.pattern("Plain", 1, 1)
ops.load(2, 1.0, 0.0)
ops.load(3, -2.0, 0.0)
ops.constraints("Plain")
ops.numberer("Plain")
ops.system("BandGeneral")
ops.test("NormDispIncr", 1e-12, 10, 0)
ops.algorithm("Newton")
ops.integrator("Newmark", 0.5, 0.25)
ops.analysis("Transient")

eigenvalues = ops.eigen("-fullGenLapack", 2)
for mode in range(1, len(eigenvalues) + 1):
    for node in (2, 3):
        ops.nodeEigenvector(node, mode)
        ops.nodeEigenvector(node, mode, 1)
ops.modalDamping(0.04)

for _ in range(160):
    ok = ops.analyze(1, 0.01)
    if ok != 0:
        raise RuntimeError(f"Modal transient analysis failed: {ok}")
    ops.nodeDisp(2, 1)
    ops.nodeDisp(3, 1)
