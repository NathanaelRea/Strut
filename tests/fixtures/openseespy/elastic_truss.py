"""Elastic two-bar truss with integer coordinates and list-unpacked loads."""

if "ops" not in globals():
    import openseespy.opensees as ops

ops.wipe()
ops.model("basic", "-ndm", 2, "-ndf", 2)
ops.node(1, 0, 0)
ops.node(2, 3, 4)
ops.node(3, 6, 0)
ops.fix(1, 1, 1)
ops.fix(3, 1, 1)
ops.uniaxialMaterial("Elastic", 1, 29000)
for tag, nodes in enumerate(((1, 2), (3, 2)), start=1):
    ops.element("truss", tag, *nodes, 2.0, 1)

ops.timeSeries("Linear", 1)
ops.pattern("Plain", 1, 1)
tip_load = [4, -10.0]
ops.load(2, *tip_load)
ops.recorder("Node", "-file", "tip.out", "-time", "-node", 2, "-dof", 1, 2, "disp")
ops.recorder("Element", "-file", "axial.out", "-time", "-ele", 1, 2, "axialForce")
ops.constraints("Plain")
ops.numberer("RCM")
ops.system("BandGeneral")
ops.algorithm("Linear")
ops.integrator("LoadControl", 0.25)
ops.analysis("Static")

history = []
for _ in range(4):
    ok = ops.analyze(1)
    if ok != 0:
        raise RuntimeError(f"Truss analysis failed: {ok}")
    displacement = ops.nodeDisp(2)
    vertical_displacement = ops.nodeDisp(2, 2)
    (axial_force,) = ops.eleResponse(1, "axialForce")
    end_forces = ops.eleForce(2)
    ops.reactions()
    vertical_reaction = ops.nodeReaction(1, 2)
    load_factor = ops.getTime()
    history.append(
        (
            load_factor,
            displacement,
            vertical_displacement,
            axial_force,
            end_forces,
            vertical_reaction,
        )
    )
