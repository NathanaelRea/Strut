"""RC fiber frame ports of the headless OpenSees Examples Manual cases 5–8.

The corresponding direct-Tcl manifests select the RC builds. Display and plot
commands have no structural effect and are disabled by the Tcl harness too.
"""

from math import sqrt
from pathlib import Path

ADVANCED = Path(__file__).resolve().parents[2] / "opensees/OpenSeesExamplesAdvanced"
G = 32.2 * 12.0
CONCRETE_DENSITY = 150 * (0.001 / 12.0**3)


def rc_materials(ops):
    """LibMaterialsRC.tcl, in kip–inch–second units."""
    fc = -4.0
    ec = 57 * sqrt(-fc / 0.001)
    core = 1.3 * fc
    core_strain = 2.0 * core / ec
    tensile = -0.14 * fc
    softening = tensile / 0.002
    ops.uniaxialMaterial(
        "Concrete02",
        1,
        core,
        core_strain,
        0.2 * core,
        20 * core_strain,
        0.1,
        -0.14 * core,
        softening,
    )
    ops.uniaxialMaterial(
        "Concrete02", 2, fc, -0.003, 0.2 * fc, -0.01, 0.1, tensile, softening
    )
    ops.uniaxialMaterial("Steel02", 3, 66.8, 29000.0, 0.01, 18, 0.925, 0.15)


def rc_section(
    ops, tag, depth, width, outer_bars, interior_bars, *, torsion=(), core=20, cover=20
):
    """BuildRCrectSection.tcl, including the patch and layer insertion order."""
    y, z = depth / 2, width / 2
    cy, cz = y - 2.5, z - 2.5
    ops.section("Fiber", tag, *torsion)
    ops.patch("quad", 1, core, core, -cy, cz, -cy, -cz, cy, -cz, cy, cz)
    ops.patch("quad", 2, 2, cover, -y, z, -cy, cz, cy, cz, y, z)
    ops.patch("quad", 2, 2, cover, -cy, -cz, -y, -z, y, -z, cy, -cz)
    ops.patch("quad", 2, cover, 2, -y, z, -y, -z, -cy, -cz, -cy, cz)
    ops.patch("quad", 2, cover, 2, cy, cz, cy, -cz, y, -z, y, z)
    for side in (cz, -cz):
        ops.layer("straight", 3, interior_bars // 2, 1.0, -cy, side, cy, side)
    for side in (cy, -cy):
        ops.layer("straight", 3, outer_bars, 1.0, side, cz, side, -cz)


def element_recorders(ops, element, fibers):
    ops.recorder(
        "Element",
        "-precision",
        17,
        "-file",
        "Data/Fel1.out",
        "-time",
        "-ele",
        element,
        "localForce",
    )
    for point in (1, 5):
        for prefix, response in (("Force", "force"), ("Defo", "deformation")):
            ops.recorder(
                "Element",
                "-precision",
                17,
                "-file",
                f"Data/{prefix}Ele1sec{point}.out",
                "-time",
                "-ele",
                element,
                "section",
                point,
                response,
            )
    for name, y, z, material in fibers:
        ops.recorder(
            "Element",
            "-precision",
            17,
            "-file",
            f"Data/{name}.out",
            "-time",
            "-ele",
            element,
            "section",
            5,
            "fiber",
            y,
            z,
            material,
            "stressStrain",
        )


def frame_recorders(ops, free, base, element, fibers, *, node_range=False):
    Path("Data").mkdir(exist_ok=True)
    ops.recorder(
        "Node",
        "-precision",
        17,
        "-file",
        "Data/DFree.out",
        "-time",
        "-node",
        free,
        "-dof",
        1,
        2,
        3,
        "disp",
    )
    selection = ("-nodeRange", base[0], base[-1]) if node_range else ("-node", *base)
    for name, response in (("DBase", "disp"), ("RBase", "reaction")):
        ops.recorder(
            "Node",
            "-precision",
            17,
            "-file",
            f"Data/{name}.out",
            "-time",
            *selection,
            "-dof",
            1,
            2,
            3,
            response,
        )
    # The pinned Python Drift recorder rejects the Tcl argument form.
    element_recorders(ops, element, fibers)


def gravity(ops, handler, test):
    ops.constraints(*handler)
    ops.numberer("RCM")
    ops.system("BandGeneral")
    ops.test(test, 1.0e-8, 6)
    ops.algorithm("Newton")
    ops.integrator("LoadControl", 0.1)
    ops.analysis("Static")
    ops.analyze(10)
    ops.loadConst("-time", 0.0)


def planar_frame(ops, generic):
    ops.wipe()
    ops.model("basic", "-ndm", 2, "-ndf", 3)
    column_length, beam_length = 168.0, 288.0
    for level in range(1, 5):
        for pier in range(1, 5):
            ops.node(
                level * 10 + pier, (pier - 1) * beam_length, (level - 1) * column_length
            )
    if generic:
        ops.fixY(0.0, 1, 1, 0)
    else:
        for node in range(11, 15):
            ops.fix(node, 1, 1, 0)

    rc_materials(ops)
    rc_section(ops, 1, 24, 24, 8, 6)
    rc_section(ops, 2, 42, 24, 6, 2)
    for tag in (1, 2):
        ops.geomTransf("Linear", tag)
        ops.beamIntegration("Lobatto", tag, tag, 5)
    columns, beams = [], []
    for level in range(1, 4):
        for pier in range(1, 5):
            node = level * 10 + pier
            columns.append(100 + node)
            ops.element("forceBeamColumn", columns[-1], node, node + 10, 1, 1)
    for level in range(2, 5):
        for bay in range(1, 4):
            node = level * 10 + bay
            beams.append(200 + node)
            ops.element("forceBeamColumn", beams[-1], node, node + 1, 2, 2)

    slab = CONCRETE_DENSITY * 6 * beam_length
    column_load = CONCRETE_DENSITY * 24 * 24 if generic else 114 * 0.001 / 12
    beam_load = slab + (CONCRETE_DENSITY * 42 * 24 if generic else 94 * 0.001 / 12)
    column_weight, beam_weight = column_load * column_length, beam_load * beam_length
    floor_weights = []
    for level in range(2, 5):
        floor_weight = 0.0
        columns_above_and_below = 1 if level == 4 else 2
        for pier in range(1, 5):
            adjacent_beams = 1 if pier in (1, 4) else 2
            weight = (
                columns_above_and_below * column_weight / 2
                + adjacent_beams * beam_weight / 2
            )
            ops.mass(level * 10 + pier, weight / G, 0.0, 0.0)
            floor_weight += weight
        if not generic:
            floor_weight = (
                columns_above_and_below * column_weight * 4 / 2 + 3 * beam_weight
            )
        floor_weights.append(floor_weight)

    frame_recorders(
        ops,
        44 if generic else 41,
        [11, 12, 13, 14],
        111,
        [("SSEle1sec1", 0, 0, 3)],
        node_range=generic,
    )
    ops.timeSeries("Linear", 101)
    ops.pattern("Plain", 101, 101)
    if generic:
        for element in columns:
            ops.eleLoad("-ele", element, "-type", "-beamUniform", 0, -column_load)
        for element in beams:
            ops.eleLoad("-ele", element, "-type", "-beamUniform", -beam_load)
    else:
        for offset in range(0, len(beams), 3):
            ops.eleLoad(
                "-ele", *beams[offset : offset + 3], "-type", "-beamUniform", -beam_load
            )
        for offset in range(0, len(columns), 4):
            ops.eleLoad(
                "-ele",
                *columns[offset : offset + 4],
                "-type",
                "-beamUniform",
                0,
                -column_load,
            )
    gravity(ops, ("Plain",), "NormDispIncr")

    weight_by_height = [
        weight * (story * column_length)
        for story, weight in enumerate(floor_weights, 1)
    ]
    ops.timeSeries("Linear", 200)
    ops.pattern("Plain", 200, 200)
    for level, weight in enumerate(weight_by_height, 2):
        fraction = weight / sum(weight_by_height)
        force = (
            fraction / 4 * sum(floor_weights)
            if generic
            else fraction * sum(floor_weights) / 4
        )
        for pier in range(1, 5):
            ops.load(level * 10 + pier, force, 0.0, 0.0)
    height = 3 * column_length
    pushover(ops, 41, 0.1 * height, (0.001 if generic else 0.0001) * height)


def spatial_frame(ops, generic):
    ops.wipe()
    ops.model("basic", "-ndm", 3, "-ndf", 6)
    stories, bays = (2, 2) if generic else (3, 1)
    column_length, span = (168.0, 288.0) if generic else (144.0, 240.0)
    frame_count = bays + 1
    all_frames = range(1, frame_count + 1)
    all_piers = range(1, bays + 2)
    upper_levels = range(2, stories + 2)

    def node_id(frame, level, pier):
        if generic:
            return 100 * frame + 10000 * level + pier
        return 100 * frame + 10 * level + pier

    for frame in all_frames:
        for level in range(1, stories + 2):
            for pier in all_piers:
                ops.node(
                    node_id(frame, level, pier),
                    (pier - 1) * span,
                    (level - 1) * column_length,
                    (frame - 1) * span,
                )

    masters = []
    for level in upper_levels:
        master = 9900 + level if generic else 1101 + 10 * level
        masters.append(master)
        ops.node(master, bays * span / 2, (level - 1) * column_length, bays * span / 2)
        ops.fix(master, 0, 1, 0, 1, 0, 1)
        slaves = [
            node_id(frame, level, pier) for frame in all_frames for pier in all_piers
        ]
        if generic:
            for slave in slaves:
                ops.rigidDiaphragm(2, master, slave)
        else:
            ops.rigidDiaphragm(2, master, *slaves)
    ops.fixY(0.0, 1, 1, 1, 0, 1, 0)

    rc_materials(ops)
    column_depth = 18 if generic else 28
    # The Tcl parity wrapper combines the legacy Fiber + T aggregation into
    # one spatial Fiber section with the original elastic torsion material.
    ops.uniaxialMaterial("Elastic", 70, 1.0e10)
    torsion = ("-torsion", 70)
    core, cover = (12, 8) if generic else (20, 20)
    rc_section(
        ops,
        1,
        column_depth,
        column_depth,
        8,
        6,
        torsion=torsion,
        core=core,
        cover=cover,
    )
    for section in (2, 3):
        rc_section(ops, section, 24, 18, 6, 2, torsion=torsion, core=core, cover=cover)
    for tag, orientation in enumerate(((0, 0, 1), (0, 0, 1), (1, 0, 0)), 1):
        ops.geomTransf("Linear", tag, *orientation)
        ops.beamIntegration("Lobatto", tag, tag, 5)

    column_load = CONCRETE_DENSITY * column_depth * column_depth
    girder_load = CONCRETE_DENSITY * 24 * 18
    beam_load = CONCRETE_DENSITY * 6 * (span / 2) + girder_load
    loads = []

    def add_element(tag, i, j, section, uniform):
        ops.element("forceBeamColumn", tag, i, j, section, section)
        loads.append((tag, uniform))

    def add_columns(frame):
        for level in range(1, stories + 1):
            for pier in all_piers:
                node = node_id(frame, level, pier)
                tag = 9999 + node if generic else 1000 * frame + 100 + 10 * level + pier
                add_element(
                    tag, node, node_id(frame, level + 1, pier), 1, (0, 0, -column_load)
                )

    def add_beams(frame):
        for level in upper_levels:
            for bay in range(1, bays + 1):
                node = node_id(frame, level, bay)
                tag = (
                    1000000 + node if generic else 1000 * frame + 200 + 10 * level + bay
                )
                add_element(tag, node, node + 1, 2, (-beam_load, 0))

    if generic:
        for frame in all_frames:
            add_columns(frame)
        for frame in all_frames:
            add_beams(frame)
    else:
        for frame in all_frames:
            add_columns(frame)
            add_beams(frame)
    for frame in range(1, frame_count):
        for level in upper_levels:
            for pier in all_piers:
                node = node_id(frame, level, pier)
                tag = 2000000 + node if generic else 1300 + 10 * level + pier
                add_element(
                    tag, node, node_id(frame + 1, level, pier), 3, (-girder_load, 0)
                )

    column_weight = column_load * column_length
    beam_weight, girder_weight = beam_load * span, girder_load * span
    floor_weights = []
    total_weight, weight_by_height = 0.0, 0.0
    for frame in all_frames:
        girder_factor = 1 if frame in (1, frame_count) else 2
        for level in upper_levels:
            column_factor = 1 if level == stories + 1 else 2
            floor_weight = 0.0
            for pier in all_piers:
                beam_factor = 1 if pier in (1, bays + 1) else 2
                weight = (
                    column_factor * column_weight / 2
                    + beam_factor * beam_weight / 2
                    + girder_factor * girder_weight / 2
                )
                ops.mass(
                    node_id(frame, level, pier),
                    weight / G,
                    0.0,
                    weight / G,
                    0.0,
                    0.0,
                    0.0,
                )
                floor_weight += weight
            floor_weights.append(floor_weight)
            total_weight += floor_weight
            weight_by_height += floor_weight * (level - 1) * column_length

    if generic:
        # The Tcl build prints periods before gravity and bases its pushover
        # distribution on the first frame's entries in iFloorWeight.
        modes = ops.eigen(3)
        print("periods are", [2 * 3.141593 / sqrt(mode) for mode in modes])
        ops.wipeAnalysis()
    base = [node_id(frame, 1, pier) for frame in all_frames for pier in all_piers]
    control = node_id(1, stories + 1, 1)
    free = node_id(frame_count, stories + 1, bays + 1) if generic else control
    first_column = 9999 + base[0] if generic else 1111
    fiber = column_depth / 2 - 2.5
    frame_recorders(
        ops,
        free,
        base,
        first_column,
        [("SSconcEle1sec1", fiber, fiber, 1), ("SSreinfEle1sec1", fiber, fiber, 3)],
        node_range=generic,
    )
    # Ex7's XML plastic-rotation recorder is disabled by the Tcl parity staging.
    ops.timeSeries("Linear", 101)
    ops.pattern("Plain", 101, 101)
    for tag, uniform in loads:
        ops.eleLoad("-ele", tag, "-type", "-beamUniform", *uniform)
    gravity(ops, ("Penalty", 1.0e10, 1.0e10), "EnergyIncr")
    push_forces = [
        weight * ((level - 1) * column_length) / weight_by_height * total_weight
        for weight, level in zip(floor_weights, upper_levels)
    ]
    return control, stories * column_length, list(zip(masters, push_forces))


def retry(ops, status, step, *, dynamic, initial_tolerance):
    iterations = 10 if dynamic else 6
    algorithm = "ModifiedNewton" if dynamic else "Newton"
    if status:
        ops.test("NormDispIncr", initial_tolerance, 1000 if dynamic else 2000, 0)
        ops.algorithm("Newton", "-initial")
        status = step()
        ops.test("EnergyIncr", 1.0e-8, iterations, 0)
        ops.algorithm(algorithm)
    if status:
        ops.algorithm("Broyden", 8)
        status = step()
        ops.algorithm(algorithm)
    if status:
        ops.algorithm("NewtonLineSearch", 0.8)
        status = step()
        ops.algorithm(algorithm)
    return status


def pushover(ops, control, maximum, increment, *, spatial=False):
    # The Tcl compatibility wrapper uses Penalty for partial diaphragm MPs.
    if spatial:
        ops.wipeAnalysis()
        ops.constraints("Penalty", 1.0e10, 1.0e10)
    else:
        ops.constraints("Plain")
    ops.numberer("RCM")
    ops.system("BandGeneral")
    ops.test("EnergyIncr", 1.0e-8, 6, 0)
    ops.algorithm("Newton")
    ops.integrator("DisplacementControl", control, 1, increment)
    ops.analysis("Static")
    status = ops.analyze(int(maximum / increment))
    if status:
        fraction, status = 0.0, 0
        while fraction <= 1.0 and status == 0:
            fraction = ops.nodeDisp(control, 1) / maximum
            status = ops.analyze(1)
            if spatial and status:
                ops.integrator("DisplacementControl", control, 1, increment / 4)
                for _ in range(4):
                    status = retry(
                        ops,
                        ops.analyze(1),
                        lambda: ops.analyze(1),
                        dynamic=False,
                        initial_tolerance=1.0e-8,
                    )
                    if status:
                        break
                if status:
                    break
                ops.integrator("DisplacementControl", control, 1, increment)
            elif not spatial:
                status = retry(
                    ops,
                    status,
                    lambda: ops.analyze(1),
                    dynamic=False,
                    initial_tolerance=1.0e-8,
                )
    print(
        f"{'PROBLEM' if status else 'DONE'} Pushover analysis: "
        f"CtrlNode {control:03}, dof 1, Disp={ops.nodeDisp(control, 1):.4f} inch"
    )


def read_smd(name):
    """Read the PEER header and numerical samples as ReadSMDFile.tcl does."""
    path = ADVANCED / "GMfiles" / name
    with path.open() as record:
        for line in record:
            words = line.split()
            if "DT=" in words:
                dt = float(words[words.index("DT=") + 1])
                return dt, [float(value) for value in record.read().split()]
    raise ValueError(f"missing DT= header in {path}")


def earthquake(ops, *, bidirect=False, generic=False):
    ops.constraints("Transformation")
    ops.numberer("RCM")
    ops.system("BandGeneral")
    ops.test("EnergyIncr", 1.0e-8, 10, 0)
    ops.algorithm("ModifiedNewton")
    ops.integrator("Newmark", 0.5, 0.25)
    ops.analysis("Transient")
    modes = ops.eigen(3)
    first, third = sqrt(modes[0]), sqrt(modes[2])
    ops.rayleigh(
        0.02 * (2 * first * third) / (first + third),
        0.0,
        0.0,
        2 * 0.02 / (first + third),
    )
    name = "H-E01140.at2" if bidirect else "H-e12140.at2"
    dt, samples = read_smd(name)
    directions = [(1, 1.5), (3, 0.75)] if bidirect else [(1, 1.5)]
    for tag, (direction, factor) in enumerate(directions, 401):
        ops.timeSeries(
            "Path", tag, "-dt", dt, "-values", *samples, "-factor", G * factor
        )
        ops.pattern("UniformExcitation", tag, direction, "-accel", tag)
    dt_analysis, duration = 0.01, 10.0
    status = ops.analyze(int(duration / dt_analysis), dt_analysis)
    if status:
        time, status = ops.getTime(), 0
        while time < duration and status == 0:
            time = ops.getTime()
            status = retry(
                ops,
                ops.analyze(1, dt_analysis),
                lambda: ops.analyze(1, dt_analysis),
                dynamic=True,
                initial_tolerance=1.0e-8 if generic else 1.0e-6,
            )
    print(f"Ground Motion Done. End Time: {ops.getTime()}")


def run_spatial(ops, *, generic=False, bidirect=False, push=False):
    control, height, loads = spatial_frame(ops, generic)
    if push:
        ops.timeSeries("Linear", 200)
        ops.pattern("Plain", 200, 200)
        for master, force in loads:
            ops.load(master, force, 0.0, 0.0, 0.0, 0.0, 0.0)
        pushover(ops, control, 0.1 * height, 0.01, spatial=True)
    else:
        # The Tcl runtime lets the transient analysis replace the static handler.
        ops.wipeAnalysis()
        earthquake(ops, bidirect=bidirect, generic=generic)
    ops.wipe()
