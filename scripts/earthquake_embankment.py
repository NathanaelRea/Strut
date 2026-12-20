"""A synthetic plane-strain embankment on a liquefiable saturated foundation."""

from __future__ import annotations

from dataclasses import dataclass

from scripts.earthquake_motion import velocity


@dataclass(frozen=True)
class Preset:
    columns: int
    foundation_rows: int
    fill_rows: int
    steps: int


PRESETS = {
    "small": Preset(12, 4, 3, 900),
    "medium": Preset(40, 12, 6, 950),
    "large": Preset(104, 32, 16, 1800),
    "xl": Preset(176, 55, 28, 1200),
}


def generate(size: str, steps: int | None = None) -> str:
    """Return standalone OpenSees Tcl in metres, seconds, tonnes and kN."""
    preset = PRESETS[size]
    steps = preset.steps if steps is None else steps
    if steps < 1:
        raise ValueError("steps must be positive")

    nx, ny = preset.columns, preset.foundation_rows
    dx = 80.0 / nx
    lines = [
        "# Synthetic embankment earthquake benchmark. Units are m, s, tonne, kN.",
        "wipe",
        "model basic -ndm 2 -ndf 3",
        "# Dense basal sand, loose upper sand, and drained granular fill.",
        "nDMaterial PressureDependMultiYield02 1 2 2.07 130000 260000 36.5 .1 80 0.5 26. 0.013 0.0 0.3 0.0",
        "nDMaterial PressureDependMultiYield02 2 2 1.98 90000 300000 33. .1 80 0.5 26. 0.067 0.23 0.06 0.27",
        "nDMaterial ElasticIsotropic 3 60000.0 0.30 2.0",
    ]
    next_node = 1
    next_element = 1
    base = []
    pore = []
    stress = []
    previous = []

    for row in range(ny + 1):
        nodes = list(range(next_node, next_node + nx + 1))
        next_node += len(nodes)
        y = -18.0 + 18.0 * row / ny
        for col, node in enumerate(nodes):
            lines.append(f"node {node} {-40.0 + col * dx:.10g} {y:.10g}")
            if row in (0, ny):
                lines.append(f"fix {node} 0 {int(row == 0)} {int(row == ny)}")
        # Tie the far-field vertical sides at equal elevations. The bottom
        # vertical DOFs and water-table hydraulic DOFs are already fixed.
        dofs = "1 3" if row == 0 else "1 2" if row == ny else "1 2 3"
        lines.append(f"equalDOF {nodes[0]} {nodes[-1]} {dofs}")
        if row == 0:
            base = nodes
        if row in (ny // 2, ny - 1):
            pore.extend((nodes[nx // 2], nodes[3 * nx // 4]))
        if row:
            mat = 1 if row <= ny // 3 else 2
            perm = 1.0e-3 if mat == 1 else 2.0e-4
            for col in range(nx):
                lines.append(
                    f"element quadUP {next_element} {previous[col]} {previous[col + 1]} "
                    f"{nodes[col + 1]} {nodes[col]} 1.0 {mat} 4.4e6 1.0 "
                    f"{perm:g} {perm:g} 0.0 -9.81"
                )
                if row in (ny // 2 + 1, ny) and col in (nx // 2, 3 * nx // 4):
                    stress.append(next_element)
                next_element += 1
        previous = nodes

    shoulder = previous[3 * nx // 4]

    # A free-standing trapezoid. Prescribe zero excess pressure throughout
    # the drained fill and along the water table at the top of the foundation.
    left, right = nx // 4, 3 * nx // 4
    previous = previous[left : right + 1]
    for row in range(1, preset.fill_rows + 1):
        fraction = row / preset.fill_rows
        half_width = (right - left) * dx / 2 - 14.0 * fraction
        nodes = list(range(next_node, next_node + len(previous)))
        next_node += len(nodes)
        for col, node in enumerate(nodes):
            x = half_width * (2 * col / (len(nodes) - 1) - 1)
            lines.extend(
                (f"node {node} {x:.10g} {7.0 * fraction:.10g}", f"fix {node} 0 0 1")
            )
        for col in range(len(nodes) - 1):
            lines.append(
                f"element quadUP {next_element} {previous[col]} {previous[col + 1]} "
                f"{nodes[col + 1]} {nodes[col]} 1.0 3 4.4e6 1.0 1.0e-3 1.0e-3 0.0 -9.81"
            )
            next_element += 1
        previous = nodes

    # Dashpots absorb horizontal shear waves at the base. The incident-wave
    # traction is twice the tributary impedance times the incident velocity.
    impedance = 2.15 * 420.0 * dx
    lines.extend(
        (
            "# Horizontal absorbing base with tributary impedance rho*Vs*dx.",
            f"uniaxialMaterial Viscous 101 {impedance:.10g} 1.0",
            f"uniaxialMaterial Viscous 102 {0.5 * impedance:.10g} 1.0",
        )
    )
    for col, node in enumerate(base):
        anchor = next_node + col
        mat = 102 if col in (0, nx) else 101
        lines.extend(
            (
                f"node {anchor} {-40.0 + col * dx:.10g} -18.0",
                f"fix {anchor} 1 1 1",
                f"element zeroLength {next_element + col} {anchor} {node} -mat {mat} -dir 1",
            )
        )

    lines.extend(
        (
            "constraints Transformation",
            "numberer RCM",
            "system UmfPack",
            "test NormDispIncr 1.0e-7 40",
            "algorithm KrylovNewton",
            "integrator Newmark 1.0 0.5625",
            "analysis Transient",
            "updateMaterialStage -material 1 -stage 0",
            "updateMaterialStage -material 2 -stage 0",
            'if {[analyze 12 100.0] != 0} {error "elastic gravity consolidation failed"}',
            "test EnergyIncr 1.0e-5 80",
            "updateMaterialStage -material 1 -stage 1",
            "updateMaterialStage -material 2 -stage 1",
            'if {[analyze 50 0.01] != 0} {error "plastic gravity consolidation failed"}',
            "setTime 0.0",
            "integrator Newmark 0.6 0.3025",
            "# Incident velocity from the 1954 Ferndale City Hall 44-degree record.",
        )
    )
    dt = 0.01
    values = " ".join(f"{value:.10g}" for value in velocity(steps + 1, dt))
    lines.extend(
        (f"timeSeries Path 1 -dt {dt:g} -values {{{values}}}", "pattern Plain 1 1 {")
    )
    for col, node in enumerate(base):
        force = impedance if col in (0, nx) else 2 * impedance
        lines.append(f"    load {node} {force:.10g} 0.0 0.0")
    lines.extend(
        (
            "}",
            (
                "recorder Node -file disp.out -precision 12 -time "
                f"-node {base[nx // 2]} {previous[0]} {previous[len(previous) // 2]} -dof 1 2 disp"
            ),
            f"recorder Node -file pore.out -precision 12 -time -node {' '.join(map(str, pore))} -dof 3 vel",
            (
                f"recorder Element -file stress.out -precision 12 -time -ele {' '.join(map(str, stress))}"
                " material 1 stress"
            ),
            (
                "recorder Node -file accel.out -precision 12 -time "
                f"-node {base[nx // 2]} {shoulder} {previous[len(previous) // 2]} -dof 1 accel"
            ),
            "# The zero-time row records the consolidated reference state.",
            "record",
            f'if {{[analyze {steps} {dt:g}] != 0}} {{error "earthquake analysis failed at [getTime] s"}}',
            "wipe",
        )
    )
    return "\n".join(lines) + "\n"
