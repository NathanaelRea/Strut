"""Deterministic OpenSeesPy models for the CPU benchmark runner."""

import argparse
from math import exp, pi, sin


def fiber_frame(ops, bays, stories, steps):
    ops.wipe()
    ops.model("basic", "-ndm", 2, "-ndf", 3)
    ops.uniaxialMaterial("Steel01", 1, 250e6, 200e9, 0.01)
    ops.section("Fiber", 1)
    ops.patch("rect", 1, 8, 4, -0.15, -0.10, 0.15, 0.10)
    ops.geomTransf("Linear", 1)
    ops.beamIntegration("Lobatto", 1, 1, 5)
    width = bays + 1
    element = 0
    for floor in range(stories + 1):
        for bay in range(width):
            node = floor * width + bay + 1
            ops.node(node, 5.0 * bay, 3.0 * floor)
            if floor == 0:
                ops.fix(node, 1, 1, 1)
                continue
            ops.mass(node, 2500.0, 2500.0, 0.0)
            element += 1
            ops.element("dispBeamColumn", element, node - width, node, 1, 1)
            if bay:
                element += 1
                ops.element("dispBeamColumn", element, node - 1, node, 1, 1)

    dt = 0.01
    samples = [0.4 * sin(2 * pi * i * dt) for i in range(steps + 1)]
    ops.timeSeries("Path", 1, "-dt", dt, "-values", *samples)
    ops.pattern("UniformExcitation", 1, 1, "-accel", 1)
    ops.constraints("Plain")
    ops.numberer("RCM")
    ops.system("BandGeneral")
    ops.algorithm("Newton")
    ops.test("NormDispIncr", 1e-10, 20)
    ops.integrator("Newmark", 0.5, 0.25)
    ops.analysis("Transient")
    for _ in range(steps):
        assert ops.analyze(1, dt) == 0
        ops.nodeDisp(node, 1)
    ops.wipe()


def fiber_wall(ops, steps, batch):
    """The 60-story recorder-heavy cantilever wall from issue #53."""
    node_count = 121
    floor_nodes = range(3, node_count + 1, 2)
    # Use MN and m to keep nearly zero force components within the oracle's
    # absolute tolerance when the solvers round their internal forces.
    floor_mass = 0.1
    half_width = 4.0
    half_thickness = 0.3
    cover = 0.05
    dt = 0.01

    ops.wipe()
    ops.model("basic", "-ndm", 2, "-ndf", 3)
    ops.uniaxialMaterial("Concrete02", 1, -40.0, -0.002, -8.0, -0.006, 0.1, 3.0, 2000.0)
    ops.uniaxialMaterial("Steel02", 2, 420.0, 200_000.0, 0.01, 18.0, 0.925, 0.15)
    ops.section("Fiber", 1)
    ops.patch(
        "rect", 1, 24, 2, -half_width, -half_thickness, half_width, half_thickness
    )
    for depth in (-half_thickness + cover, half_thickness - cover):
        ops.layer(
            "straight",
            2,
            20,
            500e-6,
            -half_width + cover,
            depth,
            half_width - cover,
            depth,
        )
    ops.geomTransf("PDelta", 1)
    ops.beamIntegration("Legendre", 1, 1, 2)
    for node in range(1, node_count + 1):
        ops.node(node, 0.0, (node - 1) * 1.5)
    ops.fix(1, 1, 1, 1)
    for node in floor_nodes:
        ops.mass(node, floor_mass, floor_mass, 0.0)
    elements = range(1, node_count)
    for element in elements:
        ops.element("dispBeamColumn", element, element, element + 1, 1, 1)

    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    for node in floor_nodes:
        ops.load(node, 0.0, -floor_mass * 9.81, 0.0)
    ops.constraints("Plain")
    ops.numberer("RCM")
    ops.system("UmfPack")
    ops.test("NormDispIncr", 1e-6, 30)
    ops.algorithm("Newton")
    ops.integrator("LoadControl", 0.1)
    ops.analysis("Static")
    assert ops.analyze(10) == 0
    ops.loadConst("-time", 0.0)

    samples = [
        sin(2 * pi * 1.1 * i * dt) * exp(-0.05 * i * dt)
        + 0.5 * sin(2 * pi * 3.7 * i * dt)
        for i in range(max(steps, 3000) + 1)
    ]
    ops.timeSeries("Path", 2, "-dt", dt, "-values", *samples)
    ops.pattern("UniformExcitation", 2, 1, "-accel", 2)
    ops.rayleigh(0.1, 0.0, 0.0, 0.002)
    ops.recorder(
        "Node",
        "-file",
        "disp.out",
        "-time",
        "-node",
        *range(1, node_count + 1),
        "-dof",
        1,
        2,
        3,
        "disp",
    )
    ops.recorder("Element", "-file", "force.out", "-time", "-ele", *elements, "force")
    for section in (1, 2):
        ops.recorder(
            "Element",
            "-file",
            f"sec{section}.out",
            "-time",
            "-ele",
            *elements,
            "section",
            section,
            "deformation",
        )

    ops.wipeAnalysis()
    ops.constraints("Plain")
    ops.numberer("RCM")
    ops.system("UmfPack")
    ops.test("NormDispIncr", 1e-6, 30)
    ops.algorithm("KrylovNewton")
    ops.integrator("Newmark", 0.5, 0.25)
    ops.analysis("Transient")
    for step in range(0, steps, batch):
        assert ops.analyze(min(batch, steps - step), dt) == 0
    ops.nodeDisp(node_count, 1)
    ops.wipe()


def truss_grid(ops, bays, stories, steps):
    ops.wipe()
    ops.model("basic", "-ndm", 2, "-ndf", 2)
    ops.uniaxialMaterial("Elastic", 1, 200e9)
    width = bays + 1
    element = 0
    for floor in range(stories + 1):
        for bay in range(width):
            node = floor * width + bay + 1
            ops.node(node, float(bay), float(floor))
            if floor == 0:
                ops.fix(node, 1, 1)
                continue
            for other in (node - width, node - 1, node - width - 1):
                if bay or other == node - width:
                    element += 1
                    ops.element("truss", element, other, node, 0.006, 1)

    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    for roof_node in range(node - bays, node + 1):
        ops.load(roof_node, 12.0, -100.0)
    ops.constraints("Plain")
    ops.numberer("RCM")
    ops.system("ProfileSPD")
    ops.algorithm("Linear")
    ops.integrator("LoadControl", 1.0 / steps)
    ops.analysis("Static")
    for _ in range(steps):
        assert ops.analyze(1) == 0
        ops.nodeDisp(node)
    ops.wipe()


def analyze_loop(ops, steps, batch):
    ops.wipe()
    ops.model("basic", "-ndm", 1, "-ndf", 1)
    ops.node(1, 0.0)
    ops.node(2, 1.0)
    ops.fix(1, 1)
    ops.uniaxialMaterial("Elastic", 1, 12.0)
    ops.element("truss", 1, 1, 2, 1.0, 1)
    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    ops.load(2, 1.0)
    ops.constraints("Plain")
    ops.numberer("Plain")
    ops.system("BandGeneral")
    ops.algorithm("Linear")
    ops.integrator("LoadControl", 1.0 / steps)
    ops.analysis("Static")
    for step in range(0, steps, batch):
        assert ops.analyze(min(batch, steps - step)) == 0
    ops.nodeDisp(2, 1)
    ops.getTime()
    ops.wipe()


def recorder_pushover(ops, steps):
    ops.wipe()
    ops.model("basic", "-ndm", 2, "-ndf", 3)
    ops.node(1, 0.0, 0.0)
    ops.node(2, 0.0, 3.0)
    ops.fix(1, 1, 1, 1)
    ops.uniaxialMaterial("Steel01", 1, 25.0, 20_000.0, 0.02)
    ops.section("Fiber", 1)
    ops.patch("rect", 1, 8, 2, -0.2, -0.1, 0.2, 0.1)
    ops.geomTransf("Linear", 1)
    ops.beamIntegration("Lobatto", 1, 1, 3)
    ops.element("dispBeamColumn", 1, 1, 2, 1, 1)
    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    ops.load(2, 1.0, 0.0, 0.0)
    ops.recorder("Node", "-file", "disp.out", "-time", "-node", 2, "-dof", 1, "disp")
    ops.recorder("Element", "-file", "force.out", "-time", "-ele", 1, "force")
    ops.recorder(
        "Element",
        "-file",
        "section.out",
        "-time",
        "-ele",
        1,
        "section",
        1,
        "deformation",
    )
    ops.constraints("Plain")
    ops.numberer("Plain")
    ops.system("BandGeneral")
    ops.test("NormDispIncr", 1e-10, 30)
    ops.algorithm("Newton")
    ops.integrator("DisplacementControl", 2, 1, 0.0005)
    ops.analysis("Static")
    for _ in range(steps):
        assert ops.analyze(1) == 0
    ops.wipe()


def recorder_nodes(ops, node_count, steps, batch):
    # Independent bars keep the bandwidth and solve cost small as recorder
    # fan-out grows. A single support anchors every bar.
    ops.wipe()
    ops.model("basic", "-ndm", 1, "-ndf", 1)
    ops.node(1, 0.0)
    ops.fix(1, 1)
    ops.uniaxialMaterial("Elastic", 1, 12.0)
    nodes = range(2, node_count + 2)
    for node in nodes:
        ops.node(node, 1.0)
        ops.element("truss", node, 1, node, 1.0, 1)
    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    for node in nodes:
        ops.load(node, 1.0)
    ops.recorder(
        "Node", "-file", "disp.out", "-time", "-node", *nodes, "-dof", 1, "disp"
    )
    ops.constraints("Plain")
    ops.numberer("Plain")
    ops.system("BandGeneral")
    ops.algorithm("Linear")
    ops.integrator("LoadControl", 1.0 / steps)
    ops.analysis("Static")
    for step in range(0, steps, batch):
        assert ops.analyze(min(batch, steps - step)) == 0
    ops.wipe()


MODELS = {
    "bench_fiber_frame": (fiber_frame, (5, 14, 150)),
    "bench_fiber_wall_loop": (fiber_wall, (200, 1)),
    "bench_fiber_wall_batch": (fiber_wall, (200, 200)),
    "bench_recorder_pushover": (recorder_pushover, (120,)),
    "bench_recorder_nodes_loop": (recorder_nodes, (2048, 24, 1)),
    "bench_recorder_nodes_batch": (recorder_nodes, (2048, 24, 24)),
    "bench_truss_grid": (truss_grid, (44, 20, 20)),
    "bench_analyze_loop": (analyze_loop, (4000, 1)),
    "bench_analyze_batch": (analyze_loop, (4000, 4000)),
}


def main(ops):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=MODELS)
    parser.add_argument("dimensions", type=int, nargs="*")
    args = parser.parse_args()
    model, defaults = MODELS[args.case]
    dimensions = args.dimensions or defaults
    if len(dimensions) != len(defaults) or any(
        dimension < 1 for dimension in dimensions
    ):
        parser.error("provide one positive integer per dimension")
    model(ops, *dimensions)


if __name__ == "__main__":
    if "ops" not in globals():
        import openseespy.opensees as ops

    main(ops)
