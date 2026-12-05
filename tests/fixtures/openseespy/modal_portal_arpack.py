if "ops" not in globals():
    import openseespy.opensees as ops

ops.wipe()
ops.model("basic", "-ndm", 2, "-ndf", 3)
h, w = 144.0, 360.0
ops.node(1, 0.0, 0.0)
ops.node(2, w, 0.0)
ops.node(3, 0.0, h)
ops.node(4, w, h)
ops.node(5, 0.0, 2 * h)
ops.node(6, w, 2 * h)
ops.fix(1, 1, 1, 1)
ops.fix(2, 1, 1, 1)
m = 0.5
for n in (3, 4, 5, 6):
    ops.mass(n, m, m, 0.0)
ops.geomTransf("PDelta", 1)
ops.geomTransf("Linear", 2)
E = 29000.0
for tag, (i, j) in enumerate([(1, 3), (2, 4), (3, 5), (4, 6)], start=1):
    ops.element("elasticBeamColumn", tag, i, j, 20.0, E, 800.0, 1)
ops.element("elasticBeamColumn", 5, 3, 4, 30.0, E, 2000.0, 2)
ops.element("elasticBeamColumn", 6, 5, 6, 30.0, E, 2000.0, 2)
ops.eigen(4)
for mode in range(1, 5):
    for node in range(3, 7):
        ops.nodeEigenvector(node, mode)
