"""Linear elasticBeamColumn cantilever with nodal and uniform beam loads."""

if "ops" not in globals():
    import openseespy.opensees as ops

ops.wipe()
ops.model("basic", "-ndm", 2, "-ndf", 3)
ops.node(1, 0, 0)
ops.node(2, 4, 0)
ops.fix(1, 1, 1, 1)
ops.geomTransf("Linear", 1)
ops.element("elasticBeamColumn", 1, 1, 2, 1.0, 1000, 2.0, 1)
ops.timeSeries("Linear", 1)
ops.pattern("Plain", 1, 1)
ops.load(2, 1, -3, 0)
ops.eleLoad("-ele", 1, "-type", "-beamUniform", -4, 0)

ops.recorder(
    "Node",
    "-precision",
    16,
    "-time",
    "-file",
    "tip.out",
    "-node",
    2,
    "-dof",
    1,
    2,
    3,
    "disp",
)
ops.recorder(
    "Element", "-precision", 16, "-time", "-file", "forces.out", "-ele", 1, "localForce"
)
ops.constraints("Plain")
ops.numberer("Plain")
ops.system("BandGeneral")
ops.algorithm("Linear")
ops.integrator("LoadControl", 0.2)
ops.analysis("Static")

history = []
for _ in range(5):
    ok = ops.analyze(1)
    if ok != 0:
        raise RuntimeError(f"Beam analysis failed: {ok}")
    tip_displacement = ops.nodeDisp(2)
    local_forces = ops.eleResponse(1, "localForce")
    ops.reactions()
    base_reaction = ops.nodeReaction(1)
    load_factor = ops.getLoadFactor(1)
    history.append((load_factor, tip_displacement, local_forces, base_reaction))
