if "ops" not in globals():
    import openseespy.opensees as ops

ops.wipe()
ops.model("basic", "-ndm", 1, "-ndf", 1)
ops.node(1, 0.0)
ops.node(2, 0.0)
ops.node(3, 0.0)
ops.fix(1, 1)
ops.mass(2, 1.0)
ops.uniaxialMaterial("Elastic", 1, 100.0)
ops.element("zeroLength", 1, 1, 2, "-mat", 1, "-dir", 1)
ops.system("UmfPack")
try:
    ops.eigen(1)
except ops.OpenSeesError:
    pass
else:
    raise AssertionError("the singular eigen solve should report an error")
ops.getNodeTags()
