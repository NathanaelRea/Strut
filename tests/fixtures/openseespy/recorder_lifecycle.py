"""Remove recorders, wipe a model, and rebuild with the same tags."""

from pathlib import Path

if "ops" not in globals():
    import openseespy.opensees as ops

for stiffness, output in (
    (100, "removed.out"),
    (200, "wiped.out"),
    (400, "at_exit.out"),
):
    ops.wipe()
    ops.getNodeTags()
    ops.getEleTags()
    ops.getTime()
    ops.model("basic", "-ndm", 2, "-ndf", 2)
    ops.node(1, 0, 0)
    ops.node(2, 1, 0)
    ops.fix(1, 1, 1)
    ops.fix(2, 0, 1)
    ops.uniaxialMaterial("Elastic", 1, stiffness)
    ops.element("truss", 1, 1, 2, 1.0, 1)
    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    ops.load(2, 10, 0)
    ops.recorder("Node", "-time", "-file", output, "-node", 2, "-dof", 1, "disp")
    ops.constraints("Plain")
    ops.numberer("Plain")
    ops.system("BandGeneral")
    ops.algorithm("Linear")
    ops.integrator("LoadControl", 0.25)
    ops.analysis("Static")
    for _ in range(2):
        ok = ops.analyze(1)
        if ok != 0:
            raise RuntimeError(f"Rebuilt model analysis failed: {ok}")
        ops.nodeDisp(2, 1)

    if output == "removed.out":
        ops.remove("recorders")
        assert len(Path(output).read_text().splitlines()) == 2
        ok = ops.analyze(1)
        if ok != 0:
            raise RuntimeError(f"Analysis without recorders failed: {ok}")
    elif output == "wiped.out":
        ops.wipe()
        assert len(Path(output).read_text().splitlines()) == 2
