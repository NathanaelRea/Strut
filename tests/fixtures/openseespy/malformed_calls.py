"""Malformed model and material calls raise OpenSeesError and allow recovery."""

if "ops" not in globals():
    import openseespy.opensees as ops

try:
    ops.node(7, 0, 0)
except ops.OpenSeesError:
    pass
else:
    raise AssertionError("Expected node before model to raise OpenSeesError")

ops.model("basic", "-ndm", 2, "-ndf", 2)
try:
    ops.uniaxialMaterial("NoSuchMaterial", 1)
except ops.OpenSeesError:
    pass
else:
    raise AssertionError("Expected unknown material to raise OpenSeesError")

ops.node(7, 0, 0)
ops.uniaxialMaterial("Elastic", 1, 1000)
ops.getNodeTags()
