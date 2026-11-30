"""Build a displacement-controlled replay for rate-independent element responses."""

import numpy as np

from compare_case import _recorder_outputs

from response_parity import REPLAY_TOLERANCE, normalized_error

# The prescribed history is checked separately, so solver/conditioning failures
# cannot be mistaken for constitutive disagreements.
DISPLACEMENT_TOLERANCE = 1e-13
PENALTY = 1e24


def _history(path):
    data = np.loadtxt(path, ndmin=2)
    if not data.size or not np.isfinite(data).all():
        raise ValueError(f"empty or non-finite replay history: {path}")
    return data


def build_replay(case, config, reference):
    """Prescribe every free DOF of a selected, self-contained element model."""
    tags = set(config["elements"])
    elements = [element for element in case["elements"] if element["id"] in tags]
    if not elements or {element["id"] for element in elements} != tags:
        raise ValueError("element_replay needs existing element tags")
    # Explicit nodes accommodate elements with different connectivity schemas.
    nodes = [node for node in case["nodes"] if node["id"] in config["nodes"]]
    if {node["id"] for node in nodes} != set(config["nodes"]):
        raise ValueError("element_replay needs existing nodes")
    responses = [
        rec
        for rec in case["recorders"]
        if rec.get("output") in config["responses"]
        and rec.get("elements")
        and rec.get("start_stage", 0) == 0
        and set(rec["elements"]) <= tags
    ]
    if not responses or {rec["output"] for rec in responses} != set(
        config["responses"]
    ):
        raise ValueError(
            "element_replay needs element response recorders for the selected elements"
        )
    ndf = case["model"]["ndf"]
    tied_dofs = {}
    for constraint in case.get("mp_constraints", []):
        if constraint.get("type") != "equalDOF":
            raise ValueError(
                "element_replay supports only equalDOF multipoint constraints"
            )
        for dof in constraint["dofs"]:
            tied_dofs[constraint["constrained_node"], dof] = constraint["retained_node"]
    histories = {}
    recorders = []
    for node in nodes:
        tag = node["id"]
        dofs = sorted(set(range(1, ndf + 1)) - set(node.get("constraints", [])))
        if not dofs:
            continue
        sources = {tied_dofs.get((tag, dof), tag) for dof in dofs}
        if len(sources) != 1:
            raise ValueError(
                f"element_replay needs a single source node for node {tag}"
            )
        source = sources.pop()
        candidates = [
            rec
            for rec in case["recorders"]
            if rec["type"] == "node_displacement"
            and source in rec["nodes"]
            and rec.get("start_stage", 0) == 0
            and set(dofs) <= set(rec.get("dofs", ()))
        ]
        if len(candidates) != 1:
            raise ValueError(
                f"element_replay needs one complete displacement recorder for node {tag}"
            )
        recorder = candidates[0]
        name = f"{recorder.get('output', 'node_disp')}_node{source}.out"
        history = _history(reference / name)[
            :, [recorder["dofs"].index(dof) for dof in dofs]
        ]
        histories[tag] = (dofs, history)
        recorders.append(
            dict(type="node_displacement", nodes=[tag], dofs=dofs, output="replay_disp")
        )

    row_counts = {len(history) for _, history in histories.values()}
    if len(row_counts) != 1:
        raise ValueError(
            "element_replay needs nonempty, aligned displacement histories"
        )
    count = row_counts.pop()
    step_count = config.get("steps", count)
    if type(step_count) is not int or not 1 <= step_count <= count:
        raise ValueError("invalid element_replay steps")
    analysis = dict(
        type="static_nonlinear",
        constraints="Penalty",
        penalty_sp=PENALTY,
        penalty_mp=PENALTY,
        steps=1,
        integrator={"type": "LoadControl", "step": 1},
        system="BandGeneral",
        algorithm="Newton",
        test_type="NormDispIncr",
        tol=1e-12,
        max_iters=10,
    )
    stages = [
        dict(
            analysis=analysis,
            pattern=dict(
                type="Plain",
                tag=1,
                time_series=1,
                sp_constraints=[
                    dict(node=tag, dof=dof, value=float(history[row, col]))
                    for tag, (dofs, history) in histories.items()
                    for col, dof in enumerate(dofs)
                ],
            ),
        )
        for row in range(step_count)
    ]
    original_stages = case.get("analysis", {}).get("stages", [])
    unsupported_stage_fields = {
        "remove_nodes",
        "remove_elements",
        "nd_material_parameters",
        "quad_up_parameter_updates",
        "initial_state_analysis",
    }
    if any(
        stage.get(field)
        for stage in original_stages
        for field in unsupported_stage_fields
    ):
        raise ValueError(
            "element_replay cannot reproduce stage parameters or topology changes"
        )
    if any(stage.get("material_stages") for stage in original_stages):
        first_row = 0
        for stage in original_stages:
            if first_row >= step_count:
                break
            if stage.get("material_stages"):
                stages[first_row]["material_stages"] = stage["material_stages"]
            steps = stage["analysis"]["steps"]
            if type(steps) is not int or steps < 1:
                raise ValueError(
                    "element_replay material stages require fixed step counts"
                )
            first_row += steps
        if first_row < step_count:
            raise ValueError("element_replay could not align material stage changes")
    replay = {
        key: value
        for key, value in case.items()
        if key
        in {
            "schema_version",
            "metadata",
            "model",
            "materials",
            "sections",
            "geom_transforms",
            "beam_integrations",
            "friction_models",
        }
    }
    replay.update(
        nodes=nodes,
        elements=elements,
        analysis=dict(
            type="staged",
            constraints="Penalty",
            penalty_sp=PENALTY,
            penalty_mp=PENALTY,
            stages=stages,
        ),
        time_series=[dict(type="Constant", tag=1)],
        recorders=[*recorders, *responses],
    )
    targets = {
        f"replay_disp_node{tag}.out": history[:step_count]
        for tag, (_, history) in histories.items()
    }
    for rec in responses:
        for name, _, _, _ in _recorder_outputs(rec, "step"):
            history = _history(reference / name)
            if len(history) != count:
                raise ValueError(f"unaligned element_replay response {name}")
            targets[name] = history[:step_count]
    return replay, targets


def check_replay(targets, output):
    """Return peak-normalized pointwise errors, and reject shape mismatches."""
    metrics = {}
    for name, reference in targets.items():
        actual = _history(output / name)
        if reference.shape != actual.shape:
            raise ValueError(f"{name} replay shape {actual.shape} != {reference.shape}")
        scale = float(np.max(np.abs(reference)))
        tolerance = REPLAY_TOLERANCE
        if name.startswith("replay_disp_"):
            scale = max(scale, 1.0)
            tolerance = DISPLACEMENT_TOLERANCE
        error = float(normalized_error(reference, actual, scale).max())
        metrics[name] = (error, tolerance)
    return metrics
