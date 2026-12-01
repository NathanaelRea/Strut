"""OpenSeesPy counterparts of the two 5×5×8 cases in benchmark/README.md."""

from collections import defaultdict
from math import pi, sin

from .advanced_frames import rc_section


def run_rc_frame(ops, *, pdelta=False):
    ops.wipe()
    ops.model("basic", "-ndm", 3, "-ndf", 6)
    bays, stories, span, height = 5, 8, 288.0, 144.0
    width = bays + 1
    floor_nodes = width * width
    line_load = 0.158
    gravity, dt, steps = 386.4, 0.01, 40
    floor_mass = line_load * span * (2 * bays + 1) / gravity
    mass = floor_mass / floor_nodes

    def node_id(x, z, floor):
        return floor * floor_nodes + z * width + x + 1

    for floor in range(stories + 1):
        for z in range(width):
            for x in range(width):
                tag = node_id(x, z, floor)
                ops.node(tag, x * span, floor * height, z * span)
                if floor == 0:
                    ops.fix(tag, 1, 1, 1, 1, 1, 1)
                else:
                    ops.mass(tag, mass, 0.0, mass, 0.0, 0.0, 0.0)

    ops.uniaxialMaterial(
        "Concrete02", 1, -5.2, -0.0028848, -1.04, -0.057697, 0.1, 0.728, 280.0
    )
    ops.uniaxialMaterial("Concrete02", 2, -4.0, -0.003, -0.8, -0.01, 0.1, 0.56, 280.0)
    ops.uniaxialMaterial("Steel02", 3, 66.8, 29000.0, 0.01, 18.0, 0.925, 0.15)
    rc_section(ops, 1, 24, 24, 8, 6, torsion=("-GJ", 30_000_000.0))
    rc_section(ops, 2, 24, 18, 6, 2, torsion=("-GJ", 30_000_000.0))
    ops.beamIntegration("Lobatto", 1, 1, 5)
    ops.beamIntegration("Lobatto", 2, 2, 5)
    ops.geomTransf("PDelta" if pdelta else "Linear", 1, 0, 0, 1)
    along_x, along_z = (2, 3) if pdelta else (1, 2)
    if pdelta:
        ops.geomTransf("Linear", along_x, 0, 0, 1)
    ops.geomTransf("Linear", along_z, 1, 0, 0)
    kind = "dispBeamColumn" if pdelta else "forceBeamColumn"

    tag = 0
    loads = defaultdict(float)
    for z in range(width):
        for x in range(width):
            for floor in range(stories):
                tag += 1
                ops.element(
                    kind, tag, node_id(x, z, floor), node_id(x, z, floor + 1), 1, 1
                )
    for floor in range(1, stories + 1):
        for nz, nx, dx, dz, transf in (
            (width, bays, 1, 0, along_x),
            (bays, width, 0, 1, along_z),
        ):
            for z in range(nz):
                for x in range(nx):
                    first, second = node_id(x, z, floor), node_id(x + dx, z + dz, floor)
                    tag += 1
                    ops.element(kind, tag, first, second, transf, 2)
                    for node in (first, second):
                        loads[node] -= line_load * span / 2.0

    duration = steps * dt
    samples = []
    for step in range(steps + 1):
        time = step * dt
        envelope = sin(pi * min(time / duration, 1.0)) ** 2
        amplitude = 0.4 * gravity
        samples.append(
            amplitude
            * envelope
            * (0.65 * sin(2.0 * pi * 1.1 * time) + 0.35 * sin(2.0 * pi * 3.7 * time))
        )
    roof = node_id(bays, bays, stories)
    ops.recorder(
        "Node",
        "-file",
        f"roof_disp_node{roof}.out",
        "-node",
        roof,
        "-dof",
        1,
        2,
        3,
        "disp",
    )
    ops.timeSeries("Linear", 101, "-factor", 1.0)
    ops.timeSeries("Path", 102, "-dt", dt, "-values", *samples, "-factor", 1.0)
    ops.pattern("Plain", 101, 101)
    for node, weight in sorted(loads.items()):
        ops.load(node, 0.0, weight, 0.0, 0.0, 0.0, 0.0)
    ops.constraints("Plain")
    ops.numberer("RCM")
    ops.system("SparseSYM")
    ops.test("NormDispIncr", 1.0e-8, 10)
    ops.algorithm("Newton")
    ops.integrator("LoadControl", 0.1)
    ops.analysis("Static")
    if ops.analyze(10):
        raise RuntimeError("gravity analysis failed")
    ops.loadConst("-time", 0.0)
    ops.wipeAnalysis()

    ops.pattern("UniformExcitation", 400, 1, "-accel", 102)
    ops.rayleigh(0.5, 0.0, 0.0, 0.00035)
    ops.constraints("Plain")
    ops.numberer("RCM")
    ops.system("SparseSYM")
    ops.test("EnergyIncr", 1.0e-8, 25)
    ops.algorithm("Newton")
    ops.integrator("Newmark", 0.5, 0.25)
    ops.analysis("Transient")
    ops.analyze(steps, dt)
    ops.wipe()
