"""Independently ramp beam loads, freeze both patterns, then add a moment.

Model from strut_parity/analysis_multiple_plain_static.tcl.
"""

if "ops" not in globals():
    import openseespy.opensees as ops

ops.wipe()
ops.model("basic", "-ndm", 2, "-ndf", 3)
ops.node(1, 0.0, 0.0)
ops.node(2, 4.0, 0.0)
ops.fix(1, 1, 1, 1)
ops.geomTransf("Linear", 1)
ops.element("elasticBeamColumn", 1, 1, 2, 1.0, 1000.0, 2.0, 1)

ops.timeSeries("Linear", 1, "-factor", 2.0)
ops.timeSeries("Trig", 2, 0.0, 1.0, 1.0, "-factor", 3.0)
ops.pattern("Plain", 1, 1)
ops.load(2, 1.0, -3.0, 0.0)
ops.pattern("Plain", 2, 2)
ops.load(2, -2.0, 0.0, 0.0)
ops.eleLoad("-ele", 1, "-type", "-beamUniform", -4.0, 0.0)

ops.recorder("Node", "-file", "disp.out", "-node", 2, "-dof", 1, 2, 3, "disp")
ops.recorder("Node", "-file", "reaction.out", "-node", 1, "-dof", 1, 2, 3, "reaction")
ops.recorder("Element", "-file", "force.out", "-ele", 1, "force")
ops.constraints("Plain")
ops.numberer("Plain")
ops.system("BandGeneral")
ops.test("NormDispIncr", 1e-12, 10, 0)
ops.algorithm("Newton")
ops.integrator("LoadControl", 0.05)
ops.analysis("Static")
for _ in range(7):
    ok = ops.analyze(1)
    if ok != 0:
        raise RuntimeError(f"Analysis failed at {ops.getTime()}: {ok}")
    ops.nodeDisp(2)
    ops.eleResponse(1, "force")
    ops.reactions()
    ops.nodeReaction(1)
    ops.getTime()
ops.loadConst("-time", 0.0)
ops.getTime()

ops.pattern("Plain", 3, 1)
ops.load(2, 0.0, 0.0, 1.0)
for _ in range(4):
    ok = ops.analyze(1)
    if ok != 0:
        raise RuntimeError(f"Analysis failed at {ops.getTime()}: {ok}")
    ops.nodeDisp(2)
    ops.eleResponse(1, "force")
    ops.reactions()
    ops.nodeReaction(1)
    ops.getTime()
