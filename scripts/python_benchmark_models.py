"""Deterministic OpenSeesPy models for the CPU benchmark runner."""

import argparse
from math import pi, sin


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


MODELS = {
    "bench_fiber_frame": (fiber_frame, (5, 14, 150)),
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
