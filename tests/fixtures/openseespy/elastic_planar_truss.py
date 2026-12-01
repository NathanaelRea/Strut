"""Elastic three-bar Popov example from OpenSeesSource/EXAMPLES/verification/PlanarTruss.tcl."""

from math import cos, radians, tan

if "ops" not in globals():
    import openseespy.opensees as ops

area, modulus, length, force = 10.0, 3000.0, 200.0, 200.0
angle = radians(30)
dx = length * tan(angle)

ops.wipe()
ops.model("basic", "-ndm", 2, "-ndf", 2)
for tag, x in enumerate((0, dx, 2 * dx), start=1):
    ops.node(tag, x, 0)
    ops.fix(tag, 1, 1)
ops.node(4, dx, -length)

ops.uniaxialMaterial("Elastic", 1, modulus)
for tag in range(1, 4):
    ops.element("Truss", tag, tag, 4, area, 1)
ops.timeSeries("Linear", 1)
ops.pattern("Plain", 1, 1)
ops.load(4, 0, -force)
ops.numberer("Plain")
ops.constraints("Plain")
ops.algorithm("Linear")
ops.system("ProfileSPD")
ops.integrator("LoadControl", 1.0)
ops.analysis("Static")
ok = ops.analyze(1)
if ok != 0:
    raise RuntimeError(f"Popov example analysis failed: {ok}")

center_force = force / (2 * cos(angle) ** 3 + 1)
outer_force = center_force * cos(angle) ** 2
for tag, expected in enumerate((outer_force, center_force, outer_force), start=1):
    (axial_force,) = ops.eleResponse(tag, "axialForce")
    assert abs(axial_force - expected) < 1e-6
assert abs(ops.nodeDisp(4, 2) + center_force * length / (area * modulus)) < 1e-6
