if "ops" not in globals():
    import openseespy.opensees as ops

ops.wipe()
ops.model("basic", "-ndm", 2, "-ndf", 2)
for tag, point in enumerate(((0, 0), (2, 0), (0.7, 1), (1.5, 1.2)), 1):
    ops.node(tag, *point)
ops.fix(1, 1, 1)
ops.fix(2, 1, 1)
ops.uniaxialMaterial("Elastic", 1, 123.0)
for tag, (i, j) in enumerate(((1, 3), (2, 3), (1, 4), (2, 4), (3, 4)), 1):
    ops.element("truss", tag, i, j, 0.3 + 0.1 * tag, 1)
ops.mass(3, 1.0, 1.2)
ops.mass(4, 1.7, 2.0)
ops.eigen("-standard", "-symmBandLapack", 2)
for mode in (1, 2):
    for node in (3, 4):
        ops.nodeEigenvector(node, mode)
