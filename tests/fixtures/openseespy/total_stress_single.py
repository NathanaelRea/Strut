"""Site Response Analysis of a Layered Soil Column, freeFieldSingle.tcl."""

from math import ceil, sqrt
from pathlib import Path

if "ops" not in globals():
    import openseespy.opensees as ops


def recorders(ops, prefix, last_node, last_element):
    # The corresponding Tcl manifest samples these recorders every 0.1 s.
    for name, response in (
        ("displacement", "disp"),
        ("velocity", "vel"),
        ("acceleration", "accel"),
    ):
        ops.recorder(
            "Node",
            "-precision",
            17,
            "-dT",
            0.1,
            "-file",
            f"{prefix}{name}.out",
            "-time",
            "-nodeRange",
            1,
            last_node,
            "-dof",
            1,
            2,
            response,
        )
    for response in ("stress", "strain"):
        for point in range(1, 5):
            ops.recorder(
                "Element",
                "-precision",
                17,
                "-dT",
                0.1,
                "-file",
                f"{prefix}{response}{point}.out",
                "-time",
                "-eleRange",
                1,
                last_element,
                "material",
                point,
                response,
            )


def analysis(ops, tolerance, iterations):
    ops.constraints("Transformation")
    ops.test("NormDispIncr", tolerance, iterations, 1)
    ops.algorithm("Newton")
    ops.numberer("RCM")
    ops.system("ProfileSPD")
    ops.integrator("Newmark", 0.5, 0.25)


def run(ops):
    ops.wipe()
    thickness, density, shear_velocity = 40.0, 1.7, 250.0
    shear_modulus = density * shear_velocity * shear_velocity
    bulk_modulus = 2 * shear_modulus / 3
    num_elements = ceil(thickness / (shear_velocity / 100.0 / 10))
    size = thickness / num_elements
    last_node = 2 * (num_elements + 1)
    ops.model("basic", "-ndm", 2, "-ndf", 2)
    for level, node in enumerate(range(1, last_node + 1, 2)):
        ops.node(node, 0.0, level * size)
        ops.node(node + 1, size, level * size)
    ops.node(2000, 0.0, 0.0)
    ops.node(2001, 0.0, 0.0)
    for node in (1, 2, 2001):
        ops.fix(node, 0, 1)
    ops.fix(2000, 1, 1)
    for node in range(3, last_node + 1, 2):
        ops.equalDOF(node, node + 1, 1, 2)
    ops.equalDOF(1, 2, 1)
    ops.equalDOF(1, 2001, 1)
    ops.nDMaterial(
        "PressureIndependMultiYield",
        1,
        2,
        density,
        shear_modulus,
        bulk_modulus,
        95.0,
        0.05,
        0.0,
        80.0,
        0.0,
        25,
    )
    for element in range(1, num_elements + 1):
        node = 2 * element - 1
        ops.element(
            "quad",
            element,
            node,
            node + 1,
            node + 3,
            node + 2,
            1.0,
            "PlaneStrain",
            1,
            0.0,
            0.0,
            0.0,
            -9.81 * density,
        )
    dashpot = size * 2.4 * 760
    ops.uniaxialMaterial("Viscous", 4000, dashpot, 1)
    ops.element("zeroLength", 5000, 2000, 2001, "-mat", 4000, "-dir", 1)

    recorders(ops, "G", last_node, num_elements)
    analysis(ops, 1.0e-5, 30)
    ops.analysis("Transient")
    ops.analyze(10, 500.0)
    ops.updateMaterialStage("-material", 1, "-stage", 1)
    ops.analyze(40, 500.0)

    ops.setTime(0.0)
    ops.wipeAnalysis()
    recorders(ops, "", last_node, num_elements)
    motion_dt, motion_steps = 0.005, 7990
    velocity = (
        Path(__file__).resolve().parents[1]
        / "opensees/OpenSeesExamplesPractical"
        / "site_response_analysis_of_a_layered_soil_column_total_stress_analysis"
        / "siteResponseAnalysis/velocityHistory.out"
    )
    # Keep the trace independent of the repository's absolute path.
    samples = [float(value) for value in velocity.read_text().split()]
    ops.timeSeries(
        "Path", 10, "-dt", motion_dt, "-values", *samples, "-factor", dashpot
    )
    ops.pattern("Plain", 10, 10)
    ops.load(1, 1.0, 0.0)
    trial_dt = size / sqrt(shear_velocity)
    if motion_dt <= trial_dt:
        steps, dt = motion_steps, motion_dt
    else:
        duration = motion_dt * motion_steps
        steps = int(duration // trial_dt) + 1
        dt = duration / steps
    analysis(ops, 1.0e-3, 15)
    pi, damping = 3.141592654, 0.02
    low, high = 2 * pi * 0.2, 2 * pi * 20
    ops.rayleigh(
        2 * damping * low * high / (low + high), 2 * damping / (low + high), 0.0, 0.0
    )
    ops.analysis("Transient")
    ops.analyze(steps, dt)
    ops.wipe()


run(ops)
