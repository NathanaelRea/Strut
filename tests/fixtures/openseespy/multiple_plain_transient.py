"""Newmark response to two load patterns, one removed partway through.

Model from strut_parity/analysis_multiple_plain_transient.tcl.
"""

if "ops" not in globals():
    import openseespy.opensees as ops

ops.wipe()
ops.model("basic", "-ndm", 2, "-ndf", 3)
ops.node(1, 0.0, 0.0)
ops.node(2, 4.0, 0.0, "-mass", 1.0, 2.0, 1.0)
ops.fix(1, 1, 1, 1)
ops.geomTransf("Linear", 1)
ops.element("elasticBeamColumn", 1, 1, 2, 1.0, 1000.0, 2.0, 1)

ops.timeSeries("Linear", 1, "-factor", 2.0)
ops.timeSeries("Trig", 2, 0.0, 1.0, 0.8, "-factor", 3.0)
ops.pattern("Plain", 1, 1)
ops.load(2, 1.0, -3.0, 0.0)
ops.eleLoad("-ele", 1, "-type", "-beamUniform", 0.0, 2.0)
ops.pattern("Plain", 2, 2)
ops.load(2, -2.0, 0.0, 0.0)
ops.eleLoad("-ele", 1, "-type", "-beamUniform", -4.0, 0.0)

ops.recorder("Node", "-file", "disp.out", "-time", "-node", 2, "-dof", 1, 2, 3, "disp")
ops.recorder("Element", "-file", "force.out", "-ele", 1, "force")
ops.constraints("Plain")
ops.numberer("Plain")
ops.system("BandGeneral")
ops.algorithm("Linear")
ops.integrator("Newmark", 0.5, 0.25)
ops.analysis("Transient")
for _ in range(35):
    ok = ops.analyze(1, 0.01)
    if ok != 0:
        raise RuntimeError(f"Analysis failed at {ops.getTime()}: {ok}")
    ops.nodeDisp(2)
    ops.nodeVel(2)
    ops.nodeAccel(2)
ops.remove("loadPattern", 2)
for _ in range(25):
    ok = ops.analyze(1, 0.01)
    if ok != 0:
        raise RuntimeError(f"Analysis failed at {ops.getTime()}: {ok}")
    ops.nodeDisp(2)
    ops.nodeVel(2)
    ops.nodeAccel(2)
