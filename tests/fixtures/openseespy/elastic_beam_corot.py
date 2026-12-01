"""Four Newton load steps on a 2D corotational cantilever.

Model from strut_parity/elem_elastic_beam2d_corot.tcl.
"""

if "ops" not in globals():
    import openseespy.opensees as ops

ops.wipe()
ops.model("basic", "-ndm", 2, "-ndf", 3)

ops.node(1, 0.0, 0.0)
ops.node(2, 4.0, 0.0)
ops.fix(1, 1, 1, 1)

ops.geomTransf("Corotational", 1)
ops.element("elasticBeamColumn", 1, 1, 2, 2.0, 10000.0, 0.5, 1)

ops.recorder("Element", "-file", "global_force.out", "-ele", 1, "globalForce")
ops.recorder("Element", "-file", "local_force.out", "-ele", 1, "localForce")

ops.timeSeries("Linear", 1)
ops.pattern("Plain", 1, 1)
ops.load(2, 0.0, 100.0, 0.0)
ops.constraints("Plain")
ops.numberer("Plain")
ops.system("BandGeneral")
ops.test("NormDispIncr", 1e-10, 20, 0)
ops.algorithm("Newton")
ops.integrator("LoadControl", 0.25)
ops.analysis("Static")
for _ in range(4):
    ok = ops.analyze(1)
    if ok != 0:
        raise RuntimeError(f"Analysis failed at {ops.getTime()}: {ok}")
    ops.nodeDisp(2)
    ops.eleResponse(1, "force")
    ops.reactions()
    ops.nodeReaction(1)
