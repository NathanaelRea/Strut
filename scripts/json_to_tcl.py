#!/usr/bin/env python3
import argparse
import json
import math
import re
from functools import partial
from pathlib import Path

from beam_quadrature import CUSTOM_BEAM_RULES
from opensees_script_writer import ListArgument, TclWriter, open_script


def _constraints_to_fix(ndf, constraints):
    if constraints is None:
        return None
    if isinstance(constraints, list):
        if constraints and all(isinstance(v, bool) for v in constraints):
            if len(constraints) != ndf:
                raise ValueError(
                    f"constraints bool list length {len(constraints)} != ndf {ndf}"
                )
            return [1 if v else 0 for v in constraints]
        # assume list of 1-based dof indices
        fix = [0] * ndf
        for dof in constraints:
            if not isinstance(dof, int):
                raise ValueError("constraints must be list of ints or bools")
            if dof < 1 or dof > ndf:
                raise ValueError(f"constraint dof {dof} out of range 1..{ndf}")
            fix[dof - 1] = 1
        return fix
    raise ValueError("constraints must be list")


def _require_field(obj, key):
    if key not in obj:
        raise ValueError(f"missing required field: {key}")
    return obj[key]


def _choose_vecxz(n1, n2):
    dx = n2["x"] - n1["x"]
    dy = n2["y"] - n1["y"]
    dz = n2["z"] - n1["z"]
    length = math.sqrt(dx * dx + dy * dy + dz * dz)
    if length == 0.0:
        raise ValueError("zero-length element")
    ax = dx / length
    ay = dy / length
    az = dz / length

    candidates = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    for vx, vy, vz in candidates:
        dot = abs(ax * vx + ay * vy + az * vz)
        if dot < 0.9:
            return (vx, vy, vz)
    return (1.0, 0.0, 0.0)


def _element_mass_option(elem):
    """` -mass rho` for a beam-column that carries its own mass per length.

    Strut lumps `rho` onto the element's end nodes. Leaving it out of the Tcl
    gives OpenSees a lighter structure than Strut analyses.
    """
    rho = float(elem.get("rho", 0.0) or 0.0)
    if rho == 0.0:
        return ""
    return f" -mass {rho}" + (" -cMass" if elem.get("cMass") else "")


def _element_vecxz(elem, node_by_id):
    """The element's own `vecxz` when it has one, else the solver's default.

    Strut honors `vecxz`, so OpenSees must get the same vector or it models the
    member rotated about its axis.
    """
    vecxz = elem.get("vecxz")
    if vecxz is not None:
        if len(vecxz) != 3:
            raise ValueError(f"element {elem.get('id')}: vecxz needs three components")
        return tuple(float(value) for value in vecxz)
    n1, n2 = elem["nodes"]
    return _choose_vecxz(node_by_id[n1], node_by_id[n2])


def _choose_ref_y_from_x(xvec):
    ax, ay, az = xvec
    candidates = ((0.0, 1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0))
    for vy in candidates:
        dot = abs(ax * vy[0] + ay * vy[1] + az * vy[2])
        if dot < 0.9:
            return vy
    return (0.0, 1.0, 0.0)


def _format_link_orient(elem, ndm):
    orient = elem.get("orient")
    if not orient:
        return ""
    xvec = orient.get("x")
    yvec = orient.get("y")
    if xvec is None and yvec is None:
        return ""
    if ndm == 2:
        if xvec is None:
            raise ValueError("2D link orientation requires orient.x")
        if len(xvec) != 3:
            raise ValueError("2D link orient.x must have 3 values")
        return f" -orient {_format_list(xvec)}"
    if xvec is None:
        raise ValueError("3D link orientation currently requires orient.x")
    if len(xvec) != 3:
        raise ValueError("3D link orient.x must have 3 values")
    if yvec is None:
        yvec = _choose_ref_y_from_x(xvec)
    if len(yvec) != 3:
        raise ValueError("3D link orient.y must have 3 values")
    return f" -orient {_format_list(xvec)} {_format_list(yvec)}"


_BEAM_INTEGRATION_MIN_POINTS = {
    "Lobatto": 2,
    "Legendre": 1,
    "Radau": 1,
    "Trapezoidal": 2,
    "NewtonCotes": 2,
    "CompositeSimpson": 3,
}


def _validate_beam_integration(elem_type, integration, num_int_pts):
    if integration not in _BEAM_INTEGRATION_MIN_POINTS:
        raise ValueError(f"{elem_type} has an unsupported beam integration rule")
    if integration == "NewtonCotes" and num_int_pts > 10:
        raise ValueError("NewtonCotes requires at most 10 points")
    if integration == "CompositeSimpson" and num_int_pts % 2 == 0:
        raise ValueError("CompositeSimpson requires an odd point count")
    min_points = _BEAM_INTEGRATION_MIN_POINTS[integration]
    if num_int_pts < min_points:
        raise ValueError(
            f"{elem_type} {integration} integration requires num_int_pts >= {min_points}"
        )


def _normalize_time_series(ts):
    if ts is None:
        return []
    if isinstance(ts, dict):
        return [ts]
    if isinstance(ts, list):
        return ts
    raise ValueError("time_series must be a list or object")


def _format_list(values):
    return " ".join(str(v) for v in values)


def _analysis_numberer(analysis, default="RCM"):
    numberer = analysis.get("numberer", default)
    if numberer not in ("RCM", "Plain"):
        raise ValueError(f"unsupported numberer: {numberer}")
    return numberer


_SUPPORTED_SYSTEM_NAMES = frozenset(
    {
        "BandGeneral",
        "BandSPD",
        "ProfileSPD",
        "SuperLU",
        "UmfPack",
        "FullGeneral",
        "SparseSYM",
    }
)

_SYSTEM_NAME_ALIASES = {
    "BandGEN": "BandGeneral",
    "BandGen": "BandGeneral",
    "SparseGeneral": "SuperLU",
    "SparseGEN": "SuperLU",
    "Mumps": "SuperLU",
    "SparseSPD": "SparseSYM",
    "Umfpack": "UmfPack",
}


def _analysis_kind(stage_type):
    """Return the OpenSees analysis object a staged analysis type runs in."""
    if stage_type in {"static_linear", "static_nonlinear"}:
        return "Static"
    if stage_type in {"transient_linear", "transient_nonlinear"}:
        return "Transient"
    return None


def _constraints_line(analysis, handler):
    if handler == "Penalty":
        return f"constraints Penalty {analysis['penalty_sp']} {analysis['penalty_mp']}"
    if handler not in {"Plain", "Transformation", "Lagrange"}:
        raise ValueError(f"unsupported constraints handler: {handler}")
    return f"constraints {handler}"


def _canonicalize_system_name(system):
    if not isinstance(system, str) or not system:
        raise ValueError("analysis system must be a non-empty string")
    canonical = _SYSTEM_NAME_ALIASES.get(system, system)
    if canonical not in _SUPPORTED_SYSTEM_NAMES:
        supported = ", ".join(sorted(_SUPPORTED_SYSTEM_NAMES))
        raise ValueError(
            f"unsupported analysis system `{system}` (supported: {supported})"
        )
    return canonical


def _analysis_system_line(analysis, default="BandGeneral", default_options=None):
    system = _canonicalize_system_name(analysis.get("system", default))
    options = analysis.get("system_options", default_options or [])
    if not isinstance(options, list) or not all(
        isinstance(opt, str) for opt in options
    ):
        raise ValueError("analysis system_options must be a list of strings")
    words = ["system", system, *options]
    return " ".join(words)


def _load_control_integrator_line(integrator, default_step):
    step = float(integrator.get("step", default_step))
    words = ["integrator", "LoadControl", str(step)]
    if any(key in integrator for key in ("num_iter", "min_step", "max_step")):
        words.extend(
            (
                str(int(integrator.get("num_iter", 1))),
                str(float(integrator.get("min_step", step))),
                str(float(integrator.get("max_step", step))),
            )
        )
    return " ".join(words)


def _min_unbal_disp_norm_integrator_line(integrator):
    step = float(integrator["step"])
    use_determinant = integrator.get("use_determinant", False)
    words = ["integrator", "MinUnbalDispNorm", str(step)]
    if use_determinant or any(
        key in integrator for key in ("num_iter", "min_step", "max_step")
    ):
        words.extend(
            (
                str(int(integrator.get("num_iter", 1))),
                str(float(integrator.get("min_step", step))),
                str(float(integrator.get("max_step", step))),
            )
        )
    if use_determinant:
        words.append("-det")
    return " ".join(words)


def _displacement_control_integrator_line(integrator, node, dof, du_token):
    words = [
        "integrator",
        "DisplacementControl",
        str(int(node)),
        str(int(dof)),
        du_token,
    ]
    if any(key in integrator for key in ("num_iter", "min_du", "max_du")):
        min_du = integrator.get("min_du", du_token)
        max_du = integrator.get("max_du", du_token)
        if not integrator.get("signed_bounds") and float(integrator.get("du", 0.0)) < 0:
            magnitude = abs(float(integrator["du"]))
            lower = abs(float(integrator.get("min_du", magnitude)))
            upper = abs(float(integrator.get("max_du", magnitude)))
            min_du, max_du = -max(lower, upper), -lower
        words.extend(
            (str(int(integrator.get("num_iter", 1))), str(min_du), str(max_du))
        )
    if integrator.get("initial_tangent"):
        words.append("-initial")
    return " ".join(words)


def _emit_print_commands(f, command_owner):
    commands = command_owner.get("print_commands", [])
    if not isinstance(commands, list):
        raise ValueError("print_commands must be a list")
    for command in commands:
        if not isinstance(command, dict):
            raise ValueError("print_commands entries must be objects")
        args = command.get("args", [])
        if not isinstance(args, list):
            raise ValueError("print command args must be a list")
        if args:
            f.write("print " + " ".join(str(arg) for arg in args) + "\n")
        else:
            f.write("print\n")


def _resolve_optional_repo_path(path_text, repo_root: Path):
    if not isinstance(path_text, str) or not path_text:
        return None
    path_obj = Path(path_text)
    if path_obj.is_absolute():
        return path_obj
    return (repo_root / path_obj).resolve()


def _iter_relative_path_candidates(
    base_dir: Path, rel_path: Path, stop_dir: Path | None = None
):
    current = base_dir.resolve()
    stop = stop_dir.resolve() if stop_dir is not None else None
    seen = set()
    while True:
        candidate = (current / rel_path).resolve()
        if candidate not in seen:
            seen.add(candidate)
            yield candidate
        if current.parent == current or (stop is not None and current == stop):
            break
        current = current.parent


def _load_path_time_series_values(ts, case_dir: Path, case_data: dict):
    values_path = ts.get("values_path", ts.get("path"))
    if values_path is None:
        raise ValueError("Path time_series missing values_path")

    src = Path(values_path)
    candidates = []
    if src.is_absolute():
        candidates.append(src)
    else:
        repo_root = Path(__file__).resolve().parents[1]
        candidates.extend(_iter_relative_path_candidates(case_dir, src, repo_root))
        candidates.append((repo_root / src).resolve())

        source_example = _resolve_optional_repo_path(
            case_data.get("source_example"), repo_root
        )
        if source_example is not None:
            candidates.extend(
                _iter_relative_path_candidates(source_example.parent, src, repo_root)
            )

        source_doc = _resolve_optional_repo_path(case_data.get("source_doc"), repo_root)
        if source_doc is not None:
            candidates.extend(
                _iter_relative_path_candidates(source_doc.parent, src, repo_root)
            )

        migration = case_data.get("migration", {})
        ground_motion = (
            migration.get("ground_motion", {}) if isinstance(migration, dict) else {}
        )
        source_file = _resolve_optional_repo_path(
            ground_motion.get("source_file"), repo_root
        )
        if source_file is not None:
            candidates.extend(
                _iter_relative_path_candidates(source_file.parent, src, repo_root)
            )

        # Keep backward compatibility with callers that rely on current working directory.
        candidates.append(Path(values_path))

    src = next((p for p in candidates if p.exists()), None)
    if src is None:
        checked = ", ".join(str(p) for p in candidates)
        raise ValueError(
            f"Path time_series values_path not found: {values_path}; checked: {checked}"
        )
    text = src.read_text(encoding="utf-8")
    tokens = re.findall(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eEdD][-+]?\d+)?", text)
    if not tokens:
        raise ValueError(f"Path time_series values_path had no numeric values: {src}")
    return [float(tok.replace("D", "E").replace("d", "e")) for tok in tokens]


def _material_dependency_ids(material):
    mat_type = material.get("type")
    params = material.get("params", {})
    if material.get("type") == "FluidSolidPorous":
        return [params["material"]]
    if mat_type in {
        "ReinforcedConcretePlaneStress",
        "ReinforceConcretePlaneStress",
        "FAReinforcedConcretePlaneStress",
        "FAReinforceConcretePlaneStress",
        "RAFourSteelRCPlaneStress",
        "FAFourSteelRCPlaneStress",
        "PrestressedConcretePlaneStress",
        "FAPrestressedConcretePlaneStress",
        "RAFourSteelPCPlaneStress",
        "FAFourSteelPCPlaneStress",
    }:
        steels = range(1, 5 if "FourSteel" in mat_type else 3)
        return [
            *(int(params[f"steel{i}"]) for i in steels),
            int(params["concrete1"]),
            int(params["concrete2"]),
        ]
    if mat_type in {"Parallel", "Series"}:
        return params["materials"]
    if mat_type == "ASDSteel1D" and "slip" in params:
        return [params["slip"]]
    if mat_type in {
        "Fatigue",
        "Continuum",
        "DuctileFracture",
        "MinMax",
        "TensionOnly",
        "Damper",
        "DamperMaterial",
        "InitStrainMaterial",
        "InitStressMaterial",
        "PlaneStress",
        "BeamFiber",
        "BeamFiber2d",
        "PlateFiber",
        "PlateFromPlaneStress",
        "PlateRebar",
        "FluidSolidPorous",
        "InitialStateAnalysisWrapper",
    }:
        dep_id = params.get("material")
        if isinstance(dep_id, int):
            return [dep_id]
    return []


def _ordered_materials(materials):
    ordered = []
    visiting = set()
    visited = set()

    def visit(material_id):
        if material_id in visited:
            return
        if material_id in visiting:
            raise ValueError(f"cyclic material dependency involving {material_id}")
        visiting.add(material_id)
        material = materials[material_id]
        for dep_id in _material_dependency_ids(material):
            if dep_id in materials:
                visit(dep_id)
        visiting.remove(material_id)
        visited.add(material_id)
        ordered.append(material)

    for material_id in sorted(materials):
        visit(material_id)
    return ordered


def _emit_time_series(f, ts, case_dir: Path, case_data: dict):
    ts_type = ts.get("type")
    tag = ts.get("tag")
    if ts_type is None or tag is None:
        raise ValueError("time_series requires type and tag")
    factor = ts.get("factor", 1.0)

    if ts_type in ("Constant", "Linear"):
        f.call("timeSeries", ts_type, tag, "-factor", factor)
    elif ts_type in ("Path", "PathFile"):
        if "dt" in ts and "time" in ts:
            raise ValueError("Path time_series cannot specify both dt and time")
        if "values" in ts and ("values_path" in ts or "path" in ts):
            raise ValueError(
                "Path time_series cannot specify both values and values_path/path"
            )
        values = ts.get("values")
        if values is None:
            values = _load_path_time_series_values(ts, case_dir, case_data)
        if "dt" in ts:
            abscissa = ("-dt", ts["dt"])
        elif "time" in ts:
            abscissa = ("-time", ListArgument(ts["time"]))
        else:
            raise ValueError("Path time_series requires dt or time")
        options = []
        if "start_time" in ts:
            options.extend(("-startTime", ts["start_time"]))
        if ts.get("use_last", False):
            options.append("-useLast")
        f.call(
            "timeSeries",
            "Path",
            tag,
            *abscissa,
            "-values",
            ListArgument(values),
            "-factor",
            factor,
            *options,
        )
    elif ts_type in ("Trig", "Triangle", "Pulse", "Rectangular", "Ramp", "MPAcc"):
        keys = ["t_start", "ramp_duration" if ts_type == "Ramp" else "t_finish"]
        if ts_type not in ("Rectangular", "Ramp"):
            keys.append("period")
        for key in keys:
            if key not in ts:
                raise ValueError(f"{ts_type} time_series missing {key}")
        options = ["-AFactor" if ts_type == "MPAcc" else "-factor", factor]
        if ts_type in ("Trig", "Triangle", "Pulse"):
            options.extend(
                (
                    "-phaseShift",
                    ts.get("phase_shift", 0.0),
                    "-zeroShift",
                    ts.get("zero_shift", 0.0),
                )
            )
        if ts_type == "Pulse":
            options.extend(("-width", ts.get("pulse_width", 0.5)))
        elif ts_type == "Ramp":
            options.extend(
                (
                    "-offset",
                    ts.get("zero_shift", 0.0),
                    "-smooth",
                    ts.get("smoothness", 0.0),
                )
            )
        elif ts_type == "MPAcc":
            options.extend(
                ("-gammaMP", ts.get("gamma_mp", 1.0), "-nuMP", ts.get("nu_mp", 90.0))
            )
        f.call("timeSeries", ts_type, tag, *(ts[key] for key in keys), *options)
    else:
        raise ValueError(f"unsupported time_series type: {ts_type}")


def _normalize_dampings(dampings):
    if dampings is None:
        return []
    if isinstance(dampings, dict):
        return [dampings]
    if isinstance(dampings, list):
        return dampings
    raise ValueError("dampings must be a list or object")


def _emit_damping(f, damping):
    damping_type = damping.get("type")
    damping_tag = damping.get("id", damping.get("tag"))
    if damping_type is None or damping_tag is None:
        raise ValueError("damping requires type and id/tag")
    if damping_type not in ("SecStif", "SecStiff"):
        raise ValueError(f"unsupported damping type: {damping_type}")
    if "beta" not in damping:
        raise ValueError("SecStif damping requires beta")
    line = f"damping SecStif {damping_tag} {damping['beta']}"
    for flag, field in (
        ("activateTime", "activate_time"),
        ("deactivateTime", "deactivate_time"),
        ("factor", "factor_time_series"),
    ):
        value = damping.get(flag, damping.get(field))
        if value is not None:
            line += f" -{flag} {value}"
    f.write(line + "\n")


def _emit_uniform_excitations(f, pattern, ndm, ts_tags):
    excitations = pattern.get("excitations", [pattern])
    if not excitations:
        raise ValueError("UniformExcitation requires at least one excitation")
    for index, excitation in enumerate(excitations, start=1):
        pattern_tag = int(excitation.get("tag", index))
        direction = int(excitation.get("direction", 0))
        if direction < 1 or direction > ndm * (ndm + 1) // 2:
            raise ValueError("UniformExcitation direction out of range")
        accel_tag = excitation.get("accel", excitation.get("time_series"))
        if accel_tag is None or int(accel_tag) not in ts_tags:
            raise ValueError(
                f"UniformExcitation accel time_series tag {accel_tag} not found"
            )
        velocity = float(excitation.get("vel0", 0.0))
        options = f" -vel0 {velocity}" if velocity else ""
        factor = float(excitation.get("factor", 1.0))
        if factor != 1.0:
            options += f" -fact {factor}"
        f.write(
            f"pattern UniformExcitation {pattern_tag} {direction} -accel {int(accel_tag)}{options}\n"
        )


def _emit_support_motions(f, tag, motions, ts_tags):
    if not motions:
        return
    f.group(f"pattern MultipleSupport {tag}")
    for motion_tag, motion in enumerate(motions, start=1):
        options = []
        for key, flag in (
            ("time_series", "-disp"),
            ("velocity_series", "-vel"),
            ("acceleration_series", "-accel"),
        ):
            series = motion.get(key, -1)
            if series >= 0:
                if series not in ts_tags:
                    raise ValueError(
                        f"support motion time_series tag {series} not found"
                    )
                options.extend((flag, str(series)))
        if not options:
            raise ValueError("support motion requires a time series")
        f.write(
            f"  groundMotion {motion_tag} Plain {' '.join(options)} "
            f"-fact {motion.get('factor', 1.0)}\n"
        )
        f.write(f"  imposedMotion {motion['node']} {motion['dof']} {motion_tag}\n")
    f.end_group()


def _emit_rayleigh(f, rayleigh):
    alpha_m, beta_k, beta_init, beta_comm = (
        float(rayleigh.get(key, 0.0))
        for key in ("alphaM", "betaK", "betaKInit", "betaKComm")
    )
    f.write(f"rayleigh {alpha_m} {beta_k} {beta_init} {beta_comm}\n")
    for entry in rayleigh.get("node_alpha_m", []):
        coefficient = entry["coefficient"]
        # OpenSees skips an all-zero region assignment. On a node-only
        # region, betaK can be nonzero without changing any damping force.
        beta = 1.0 if coefficient == 0.0 else 0.0
        f.write(
            f"region [incr __strut_rayleigh_region] -nodeOnly {entry['tag']} "
            f"-rayleigh {coefficient} {beta} 0.0 0.0\n"
        )
    for entry in rayleigh.get("element_beta_k_init", []):
        f.write(
            f"setElementRayleighDampingFactors {entry['tag']} "
            f"{alpha_m} {beta_k} {entry['coefficient']} {beta_comm}\n"
        )


def _emit_plain_nodal_loads(f, loads, nodes, ndm, ndf, builder_ndf):
    loads_by_node = {}
    for load in loads:
        node_id = load["node"]
        node_ndf = nodes[node_id].get("ndf", ndf)
        values = loads_by_node.setdefault(node_id, [0.0] * node_ndf)
        dof = load["dof"]
        if not 1 <= dof <= node_ndf:
            raise ValueError(f"load dof {dof} out of range 1..{node_ndf}")
        values[dof - 1] += load["value"]
    for node_id, values in loads_by_node.items():
        if len(values) != builder_ndf:
            f.write(f"  model BasicBuilder -ndm {ndm} -ndf {len(values)}\n")
        f.call("load", node_id, *values, indent="  ")
        if len(values) != builder_ndf:
            f.write(f"  model BasicBuilder -ndm {ndm} -ndf {builder_ndf}\n")


def _emit_element_load(f, elem_load, ndm):
    elem_id = _require_field(elem_load, "element")
    load_type = _require_field(elem_load, "type")

    if load_type == "selfWeight":
        factors = [elem_load.get("factor_x", 0.0), elem_load.get("factor_y", 0.0)]
        if "factor_z" in elem_load:
            factors.append(elem_load["factor_z"])
        f.write(f"  eleLoad -ele {elem_id} -type -selfWeight {_format_list(factors)}\n")
        return

    if load_type == "beamThermal":
        pairs = zip(elem_load["temperatures"], elem_load["locations"], strict=True)
        values = " ".join(str(value) for pair in pairs for value in pair)
        f.write(f"  eleLoad -ele {elem_id} -type -beamThermal {values}\n")
        return

    if load_type == "beamUniform":
        if ndm == 2:
            wy = float(elem_load.get("wy", elem_load.get("w", 0.0)))
            if "wx" in elem_load:
                wx = float(elem_load["wx"])
                f.write(f"  eleLoad -ele {elem_id} -type -beamUniform {wy} {wx}\n")
            else:
                f.write(f"  eleLoad -ele {elem_id} -type -beamUniform {wy}\n")
            return
        if ndm == 3:
            if "wy" not in elem_load or "wz" not in elem_load:
                raise ValueError("3D beamUniform requires wy and wz")
            wy = float(elem_load["wy"])
            wz = float(elem_load["wz"])
            if "wx" in elem_load:
                wx = float(elem_load["wx"])
                f.write(f"  eleLoad -ele {elem_id} -type -beamUniform {wy} {wz} {wx}\n")
            else:
                f.write(f"  eleLoad -ele {elem_id} -type -beamUniform {wy} {wz}\n")
            return
        raise ValueError("beamUniform only supports ndm=2 or ndm=3")

    if load_type == "beamPoint":
        x = float(_require_field(elem_load, "x"))
        if x < 0.0 or x > 1.0:
            raise ValueError("beamPoint x must be in [0, 1]")
        if ndm == 2:
            if "py" not in elem_load:
                raise ValueError("2D beamPoint requires py")
            py = float(elem_load["py"])
            if "px" in elem_load:
                px = float(elem_load["px"])
                f.write(f"  eleLoad -ele {elem_id} -type -beamPoint {py} {x} {px}\n")
            else:
                f.write(f"  eleLoad -ele {elem_id} -type -beamPoint {py} {x}\n")
            return
        if ndm == 3:
            if "py" not in elem_load or "pz" not in elem_load:
                raise ValueError("3D beamPoint requires py and pz")
            py = float(elem_load["py"])
            pz = float(elem_load["pz"])
            if "px" in elem_load:
                px = float(elem_load["px"])
                f.write(
                    f"  eleLoad -ele {elem_id} -type -beamPoint {py} {pz} {x} {px}\n"
                )
            else:
                f.write(f"  eleLoad -ele {elem_id} -type -beamPoint {py} {pz} {x}\n")
            return
        raise ValueError("beamPoint only supports ndm=2 or ndm=3")

    raise ValueError(f"unsupported element load type: {load_type}")


def _algorithm_cmd(algorithm_name, cfg):
    algorithm_options = {}
    algorithm_options = cfg.get("algorithm_options", {})
    if algorithm_options is None:
        algorithm_options = {}
    if not isinstance(algorithm_options, dict):
        raise ValueError("algorithm_options must be an object")
    if algorithm_name == "ModifiedNewtonInitial":
        return "ModifiedNewton -initial"
    if algorithm_name == "ModifiedNewton":
        tangent = algorithm_options.get("tangent", "current")
        if tangent == "hall":
            initial = float(algorithm_options.get("initialFactor", 0.1))
            current = float(algorithm_options.get("currentFactor", 0.9))
            return f"ModifiedNewton -hall {initial} {current}"
        if tangent in {"initial", "secant"}:
            return f"ModifiedNewton -{tangent}"
        if tangent != "current":
            raise ValueError(f"unsupported ModifiedNewton tangent: {tangent}")
        return (
            "ModifiedNewton -factoronce"
            if algorithm_options.get("factorOnce", False)
            else "ModifiedNewton"
        )
    if algorithm_name == "Broyden":
        count = int(cfg.get("broyden_count", algorithm_options.get("max_iters", 10)))
        return f"Broyden -count {count}"
    if algorithm_name == "BFGS":
        tangent = algorithm_options.get("tangent", "current")
        if tangent not in {"current", "initial", "secant"}:
            raise ValueError(f"unsupported BFGS tangent: {tangent}")
        flag = "" if tangent == "current" else f" -{tangent}"
        count = int(cfg.get("bfgs_count", algorithm_options.get("max_iters", 10)))
        return f"BFGS{flag} -count {count}"
    if algorithm_name == "NewtonLineSearch":
        eta = float(cfg.get("line_search_eta", algorithm_options.get("alpha", 0.8)))
        return f"NewtonLineSearch {eta}"
    if algorithm_name == "KrylovNewton":
        max_dim = cfg.get("krylov_max_dim", algorithm_options.get("maxDim"))
        if max_dim is None:
            return "KrylovNewton"
        return f"KrylovNewton -maxDim {int(max_dim)}"
    if algorithm_name in {"SecantNewton", "RaphsonNewton", "PeriodicNewton"}:
        for field in ("increment", "iterate"):
            if field in algorithm_options and algorithm_options[field] not in {
                "current",
                "initial",
                "noTangent",
            }:
                raise ValueError(f"unsupported {algorithm_name} {field} tangent")
        flags = "".join(
            f" -{field} {algorithm_options[field]}"
            for field in ("increment", "iterate")
            if field in algorithm_options
        )
        for field in ("maxDim", "numTerms"):
            if field in algorithm_options:
                flags += f" -{field} {int(algorithm_options[field])}"
        if "cutOut" in algorithm_options:
            r1, r2 = algorithm_options["cutOut"]
            flags += f" -cutOut {float(r1)} {float(r2)}"
        return algorithm_name + flags
    if algorithm_name == "ExpressNewton":
        iterations = int(algorithm_options.get("nIter", 2))
        multiplier = float(algorithm_options.get("kMultiplier", 1.0))
        tangent = algorithm_options.get("tangent", "current")
        if tangent not in {"current", "initial"}:
            raise ValueError(f"unsupported ExpressNewton tangent: {tangent}")
        factor_once = (
            " -factorOnce" if algorithm_options.get("factorOnce", False) else ""
        )
        return f"ExpressNewton {iterations} {multiplier} -{tangent}Tangent{factor_once}"
    if algorithm_name in {"NewtonHallM", "NewtonHall"}:
        if "initialFactor" not in algorithm_options:
            raise ValueError("NewtonHallM requires algorithm_options.initialFactor")
        initial = float(algorithm_options["initialFactor"])
        method = algorithm_options.get("method", "exp")
        alpha = float(algorithm_options.get("alpha", 0.01))
        c = float(algorithm_options.get("c", 100.0))
        if method == "exp":
            return f"NewtonHallM {initial} -exp {alpha}"
        if method == "sigmoid":
            return f"NewtonHallM {initial} -sigmoid {alpha} {c}"
        if method == "constant":
            return f"NewtonHallM {initial} -constant {c}"
        raise ValueError(f"unsupported NewtonHallM method: {method}")
    return algorithm_name


_NONLINEAR_ALGORITHMS = (
    "Newton",
    "ModifiedNewton",
    "ModifiedNewtonInitial",
    "KrylovNewton",
    "Broyden",
    "BFGS",
    "NewtonLineSearch",
    "SecantNewton",
    "RaphsonNewton",
    "PeriodicNewton",
    "ExpressNewton",
    "NewtonHallM",
    "NewtonHall",
)


def _validate_nonlinear_algorithm(algorithm_name, label):
    if algorithm_name not in _NONLINEAR_ALGORITHMS:
        raise ValueError(f"unsupported {label} algorithm: {algorithm_name}")


def _validate_static_nonlinear_algorithm(algorithm_name, label):
    _validate_nonlinear_algorithm(algorithm_name, label)


_NONLINEAR_TESTS = {
    "NormDispIncr",
    "NormUnbalance",
    "EnergyIncr",
    "RelativeNormDispIncr",
    "RelativeNormUnbalance",
    "RelativeEnergyIncr",
    "RelativeTotalNormDispIncr",
    "FixedNumIter",
    "NormDispAndUnbalance",
    "NormDispOrUnbalance",
    "MaxDispIncr",
}


def _validate_nonlinear_test_type(test_type, label):
    if test_type not in _NONLINEAR_TESTS:
        raise ValueError(f"unsupported {label} test_type: {test_type}")


def _validate_displacement_control_cutback(integrator, label):
    cutback = float(integrator.get("cutback", 0.5))
    max_cutbacks = int(integrator.get("max_cutbacks", 8))
    min_du = (
        1.0e-10
        if integrator.get("signed_bounds")
        else float(integrator.get("min_du", 1.0e-10))
    )
    if not (0.0 < cutback < 1.0):
        raise ValueError(f"{label} cutback must be in (0, 1)")
    if max_cutbacks < 0:
        raise ValueError(f"{label} max_cutbacks must be >= 0")
    if min_du < 0.0:
        raise ValueError(f"{label} min_du must be >= 0")
    return cutback, max_cutbacks, min_du


def _transient_integrator_command(options):
    kind = options.get("type", "Newmark")
    if kind in ("CentralDifferenceAlternative", "CentralDifferenceNoDamping"):
        return f"integrator {kind}"
    if kind in ("HHTGeneralizedExplicit", "HHTGeneralizedExplicit_TP"):
        if "rho_inf" in options:
            arguments = [options["rho_inf"], options["alpha_f"]]
        else:
            arguments = [
                options.get("alpha_m", 1.0),
                options.get("alpha_f", 1.0),
                options.get("beta", 0.25),
                options.get("gamma", 0.5),
            ]
        if kind == "HHTGeneralizedExplicit" and options.get(
            "update_element_disp", False
        ):
            arguments.append("-updateElemDisp")
        return f"integrator {kind} " + " ".join(map(str, arguments))
    generalized = ("AlphaOSGeneralized_TP", "HHTGeneralized", "HHTGeneralized_TP")
    if kind in (*generalized, "AlphaOS_TP", "HHT_TP"):
        if kind in generalized and "rho_inf" in options:
            arguments = [options["rho_inf"]]
        elif kind in generalized:
            arguments = [
                options.get("alpha_m", 1.0),
                options.get("alpha_f", 1.0),
                options.get("beta", 0.25),
                options.get("gamma", 0.5),
            ]
        else:
            arguments = [options.get("alpha_f", 1.0)]
            if "beta" in options or "gamma" in options:
                alpha = arguments[0]
                arguments += [
                    options.get("beta", 0.25 * (2.0 - alpha) ** 2),
                    options.get("gamma", 1.5 - alpha),
                ]
        if kind.startswith("AlphaOS") and options.get("update_element_disp", False):
            arguments.append("-updateElemDisp")
        return f"integrator {kind} " + " ".join(map(str, arguments))
    if kind == "Newmark":
        return f"integrator Newmark {options.get('gamma', 0.5)} {options.get('beta', 0.25)}"
    raise ValueError(f"unsupported transient integrator: {kind}")


def _test_command_line(
    test_type,
    tol,
    max_iters,
    print_flag=None,
    extra_args=None,
    unbalance_tol=None,
    max_incr=None,
):
    extras = list(extra_args or [])
    if test_type == "MaxDispIncr":
        test_type = "NormDispIncr"
        extras = [0, *extras[1:]]
    words = ["test", test_type]
    if test_type != "FixedNumIter":
        words.append(str(tol))
    if test_type in {"NormDispAndUnbalance", "NormDispOrUnbalance"}:
        words.append(str(tol if unbalance_tol is None else unbalance_tol))
        if max_incr is not None:
            if not extras:
                extras = [2]
            extras.append(max_incr)
    words.append(str(int(max_iters)))
    if print_flag is not None or extras:
        words.append(str(int(print_flag or 0)))
    words.extend(str(arg) for arg in extras)
    return " ".join(words)


def _normalize_nonlinear_solver_chain(
    analysis,
    *,
    analysis_label,
    default_algorithm,
    default_test_type,
    default_tol,
    default_max_iters,
):
    base_algorithm = analysis.get("algorithm", default_algorithm)
    base_test_type = analysis.get("test_type", default_test_type)
    base_tol = analysis.get("tol", default_tol)
    base_max_iters = analysis.get("max_iters", default_max_iters)
    if "rel_tol" in analysis:
        raise ValueError(
            f"{analysis_label} rel_tol is not representable in Tcl/OpenSees"
        )
    base_print_flag = analysis.get("test_print_flag")
    base_extra_args = analysis.get("test_extra_args")
    base_unbalance_tol = analysis.get("test_unbalance_tol")
    base_max_incr = analysis.get("test_max_incr")
    solver_chain = analysis.get("solver_chain")
    attempts = []

    if solver_chain is not None:
        if not isinstance(solver_chain, list) or len(solver_chain) == 0:
            raise ValueError(f"{analysis_label} solver_chain must be a non-empty list")
        for index, attempt in enumerate(solver_chain):
            if not isinstance(attempt, dict):
                raise ValueError(
                    f"{analysis_label} solver_chain[{index}] must be an object"
                )
            algorithm = attempt.get("algorithm", base_algorithm)
            _validate_nonlinear_algorithm(
                algorithm, f"{analysis_label} solver_chain[{index}]"
            )
            test_type = attempt.get("test_type", base_test_type)
            _validate_nonlinear_test_type(
                test_type, f"{analysis_label} solver_chain[{index}]"
            )
            tol = attempt.get("tol", base_tol)
            max_iters = attempt.get("max_iters", base_max_iters)
            if "rel_tol" in attempt:
                raise ValueError(
                    f"{analysis_label} solver_chain[{index}] rel_tol is not representable in Tcl/OpenSees"
                )
            print_flag = attempt.get("test_print_flag", base_print_flag)
            extra_args = attempt.get("test_extra_args", base_extra_args)
            attempts.append(
                {
                    "algorithm": algorithm,
                    "algorithm_cmd": _algorithm_cmd(algorithm, attempt),
                    "test_type": test_type,
                    "tcl_test_type": test_type,
                    "tol": tol,
                    "max_iters": max_iters,
                    "test_print_flag": print_flag,
                    "test_extra_args": extra_args,
                    "test_unbalance_tol": attempt.get(
                        "test_unbalance_tol", base_unbalance_tol
                    ),
                    "test_max_incr": attempt.get("test_max_incr", base_max_incr),
                }
            )
        return attempts

    _validate_nonlinear_algorithm(base_algorithm, analysis_label)
    _validate_nonlinear_test_type(base_test_type, analysis_label)
    attempts.append(
        {
            "algorithm": base_algorithm,
            "algorithm_cmd": _algorithm_cmd(base_algorithm, analysis),
            "test_type": base_test_type,
            "tcl_test_type": base_test_type,
            "tol": base_tol,
            "max_iters": base_max_iters,
            "test_print_flag": base_print_flag,
            "test_extra_args": base_extra_args,
            "test_unbalance_tol": base_unbalance_tol,
            "test_max_incr": base_max_incr,
        }
    )
    return attempts


def _emit_solver_chain_retries(
    f, ok_var, analyze_cmd, solver_chain, retry_integrator=None
):
    if len(solver_chain) == 1:
        return

    def set_solver(attempt):
        f.command(
            _test_command_line(
                attempt["tcl_test_type"],
                attempt["tol"],
                attempt["max_iters"],
                attempt.get("test_print_flag"),
                attempt.get("test_extra_args"),
                attempt.get("test_unbalance_tol"),
                attempt.get("test_max_incr"),
            )
        )
        f.command(f"algorithm {attempt['algorithm_cmd']}")

    for attempt in solver_chain[1:]:
        f.condition(f"${ok_var} != 0", f"{ok_var} != 0")
        set_solver(attempt)
        if retry_integrator is not None:
            f.command(retry_integrator)
        f.command(analyze_cmd, result=ok_var)
        f.end()
    set_solver(solver_chain[0])


def _emit_retry_loop(f, kind, steps, dt, solver_chain):
    ok = f"strut_{kind}_ok"
    analyze_cmd = "analyze 1" if dt is None else f"analyze 1 {dt}"
    f.assign(ok, "0", "0")
    f.steps(f"strut_{kind}_step", steps, ok)
    f.command(analyze_cmd, result=ok)
    _emit_solver_chain_retries(f, ok, analyze_cmd, solver_chain)
    f.end()
    f.fail_if(ok)


def _emit_displacement_control(
    f,
    node,
    dof,
    integrator_line,
    targets,
    cutback,
    max_cutbacks,
    min_du,
    solver_chain,
    *,
    relative=False,
    displacement_limit=None,
    zero_increment=False,
):
    node, dof = int(node), int(dof)
    values = [float(target) for target in targets]
    f.assign("strut_dc_targets", "{" + " ".join(map(str, values)) + "}", repr(values))
    if relative:
        f.call("nodeDisp", node, dof, result="strut_dc_start")
    else:
        f.assign("strut_dc_start", "0.0", "0.0")
    for name, value in (
        ("strut_dc_cutback", cutback),
        ("strut_dc_max_cutbacks", max_cutbacks),
        ("strut_dc_min_du", min_du),
    ):
        f.assign(name, str(value), repr(value))
    f.foreach("strut_dc_targ", "strut_dc_targets")
    if displacement_limit is not None:
        operator = ">=" if values[0] > 0.0 else "<="
        limit = float(displacement_limit)
        f.break_if(
            f"[nodeDisp {node} {dof}] {operator} {limit}",
            f"ops.nodeDisp({node}, {dof}) {operator} {limit!r}",
            inline=True,
        )
    f.while_true()
    f.call("nodeDisp", node, dof, result="strut_dc_curr")
    f.assign(
        "strut_dc_remaining",
        "[expr {$strut_dc_start + $strut_dc_targ - $strut_dc_curr}]",
        "strut_dc_start + strut_dc_targ - strut_dc_curr",
    )
    if zero_increment:
        f.assign("strut_dc_try_du", "0.0", "0.0")
    else:
        f.break_if(
            "[expr abs($strut_dc_remaining)] <= $strut_dc_min_du",
            "abs(strut_dc_remaining) <= strut_dc_min_du",
        )
        f.assign("strut_dc_try_du", "$strut_dc_remaining", "strut_dc_remaining")
    f.assign("strut_dc_ok", "1", "1")
    f.cutbacks("strut_dc_cut", "strut_dc_max_cutbacks")
    f.command(integrator_line)
    f.call("analyze", 1, result="strut_dc_ok")
    _emit_solver_chain_retries(
        f, "strut_dc_ok", "analyze 1", solver_chain, integrator_line
    )
    f.break_if("$strut_dc_ok == 0", "strut_dc_ok == 0")
    f.assign(
        "strut_dc_try_du",
        "[expr {$strut_dc_try_du * $strut_dc_cutback}]",
        "strut_dc_try_du * strut_dc_cutback",
    )
    f.break_if(
        "[expr abs($strut_dc_try_du)] <= $strut_dc_min_du",
        "abs(strut_dc_try_du) <= strut_dc_min_du",
    )
    f.end()
    f.fail_if("strut_dc_ok")
    if zero_increment:
        f.line("break")
    f.end()
    f.end()


def _emit_grouped_tcl_recorders(f, recorders):
    """Restore raw Model1 recorder grouping from canonical per-node entries."""
    groups = {}
    for rec in recorders:
        groups.setdefault(rec["raw_path"], []).append(rec)

    for path, group in groups.items():
        if not re.fullmatch(r"[A-Za-z0-9_-]+[.]txt", path):
            raise ValueError(f"invalid grouped recorder filename: {path}")
        first = group[0]
        options = ("type", "include_time", "dofs", "dof", "perp_dirn")
        if any(rec.get(key) != first.get(key) for rec in group for key in options):
            raise ValueError(f"incompatible recorder settings for {path}")
        time_flag = "-time " if first.get("include_time") else ""
        rec_type = first["type"]
        if rec_type in ("node_reaction", "node_displacement"):
            nodes = " ".join(str(node) for rec in group for node in rec["nodes"])
            dofs = " ".join(str(dof) for dof in first["dofs"])
            response = "reaction" if rec_type == "node_reaction" else "disp"
            f.write(
                f"recorder Node -file {path} {time_flag}-node {nodes} -dof {dofs} {response}\n"
            )
        elif rec_type == "drift":
            i_nodes = " ".join(str(rec["i_node"]) for rec in group)
            j_nodes = " ".join(str(rec["j_node"]) for rec in group)
            f.write(
                f"recorder Drift -file {path} {time_flag}-iNode {i_nodes} "
                f"-jNode {j_nodes} -dof {first['dof']} -perpDirn {first['perp_dirn']}\n"
            )
        else:
            raise ValueError(f"unsupported grouped Tcl recorder: {rec_type}")


def _emit_recorders(
    f,
    recorders,
    node_by_id,
    ndf,
    direct_material_recorders,
    ssp_quad_tags,
    shell_section_recorder_tags,
    wall3d_tags,
    *,
    group_tcl_recorders=False,
):
    if group_tcl_recorders:
        _emit_grouped_tcl_recorders(f, recorders)
        return
    for rec in recorders:
        rec_type = rec["type"]
        # Direct Tcl imports emit canonical recorder files with values only.
        time_flag = (
            "-time " if rec.get("include_time") and not rec.get("raw_path") else ""
        )
        sampling = f"-dT {rec['delta_t']} " if "delta_t" in rec else ""
        precision_flag = (
            f"-precision {int(rec['precision'])} " if "precision" in rec else ""
        )
        if rec_type == "node_displacement":
            dofs = rec["dofs"]
            output = rec.get("output", "node_disp")
            for node_id in rec["nodes"]:
                filename = f"{output}_node{node_id}.out"
                f.write(
                    f"recorder Node {precision_flag}-file {filename} {sampling}-node {node_id} -dof {' '.join(str(d) for d in dofs)} disp\n"
                )
        elif rec_type in {"node_acceleration", "node_velocity"}:
            dofs = rec["dofs"]
            acceleration = rec_type == "node_acceleration"
            output = rec.get(
                "output", "node_accel" if acceleration else "node_velocity"
            )
            response = "accel" if acceleration else "vel"
            time_series_flag = ""
            if "time_series" in rec:
                time_series_flag = f"-timeSeries {int(rec['time_series'])} "
            for node_id in rec["nodes"]:
                filename = f"{output}_node{node_id}.out"
                f.write(
                    f"recorder Node {precision_flag}-file {filename} {time_flag}{sampling}{time_series_flag}-node {node_id} -dof {' '.join(str(d) for d in dofs)} {response}\n"
                )
        elif rec_type == "element_force":
            output = rec.get("output", "element_force")
            dof_flag = ""
            if rec.get("dofs"):
                dof_flag = f"-dof {' '.join(str(d) for d in rec['dofs'])} "
            for elem_id in rec["elements"]:
                filename = f"{output}_ele{elem_id}.out"
                response = "forceG" if elem_id in wall3d_tags else "force"
                f.write(
                    f"recorder Element {precision_flag}-file {filename} {sampling}-ele {elem_id} {dof_flag}{response}\n"
                )
        elif rec_type in {"quad_stress", "quad_strain", "quad_state", "quad_pressure"}:
            output = rec.get("output", rec_type)
            point = rec.get("integration_point", 1)
            response = rec.get("response", rec_type.removeprefix("quad_"))
            suffix = (
                f" {rec['stress_components']}" if "stress_components" in rec else ""
            )
            if rec.get("average"):
                suffix = " -avg"
            if rec.get("response_args"):
                prefix = (
                    " -lchRef" if response in {"crackStrain", "crushStrain"} else ""
                )
                suffix = prefix + " " + " ".join(map(str, rec["response_args"]))
            for elem_id in rec["elements"]:
                filename = f"{output}_ele{elem_id}.out"
                material_prefix = (
                    "" if elem_id in direct_material_recorders else f"material {point} "
                )
                command = f"{material_prefix}{response}{suffix}"
                if (
                    ssp_quad_tags.get(elem_id) == "SSPquadUP"
                    and response == "stress"
                    and point == 1
                    and suffix == " 3"
                ):
                    command = "stress2D3"
                if rec.get("shell_fiber"):
                    command = f"section {point} fiber {rec['shell_fiber']} {response}"
                elif elem_id in shell_section_recorder_tags and point == 0:
                    command = "stresses" if response == "stress" else "strains"
                elif elem_id in shell_section_recorder_tags:
                    response_name = "forces" if response == "stress" else "deformations"
                    command = f"section {point} {response_name}"
                f.write(
                    f"recorder Element {precision_flag}-file {filename} {sampling}"
                    f"-ele {elem_id} {command}\n"
                )
        elif rec_type == "continuum_response":
            output = rec.get("output", "continuum_response")
            response = rec["response"]
            if "material_response" in rec:
                if response == "spring":
                    response += " " + str(rec["component"])
                response += " " + rec["material_response"]
                if rec["response"] == "material" and "stress_components" in rec:
                    response += " " + str(rec["stress_components"])
            for elem_id in rec["elements"]:
                f.write(
                    f"recorder Element {precision_flag}-file {output}_ele{elem_id}.out "
                    f"{sampling}-ele {elem_id} {response}\n"
                )
        elif rec_type == "asd_response":
            output = rec.get("output", rec_type)
            for elem_id in rec["elements"]:
                f.write(
                    f"recorder Element {precision_flag}-file {output}_ele{elem_id}.out "
                    f"{sampling}-ele {elem_id} {rec['response']}\n"
                )
        elif rec_type in {"sfi_wall_response", "mvlem_wall_response"}:
            output = rec.get("output", rec_type)
            response = rec["response"]
            if rec_type == "sfi_wall_response" and response not in {
                "sheardef",
                "curvature",
            }:
                response = {
                    "strain_stress_steelx": "strain_stress_steelX",
                    "strain_stress_steely": "strain_stress_steelY",
                }.get(response, response)
                response = f"RCPanel {rec.get('panel', 1)} {response}"
            for elem_id in rec["elements"]:
                f.write(
                    f"recorder Element {precision_flag}-file {output}_ele{elem_id}.out "
                    f"{sampling}-ele {elem_id} {response}\n"
                )
        elif rec_type == "element_local_force":
            output = rec.get("output", "element_local_force")
            dof_flag = ""
            if rec.get("dofs"):
                dof_flag = f"-dof {' '.join(str(d) for d in rec['dofs'])} "
            for elem_id in rec["elements"]:
                filename = f"{output}_ele{elem_id}.out"
                if "response" in rec:
                    f.write(
                        f"recorder Element {precision_flag}-file {filename} {sampling}-ele {elem_id} {dof_flag}{rec['response']}\n"
                    )
                else:
                    f.write(
                        f"recorder Element -file {filename} -ele {elem_id} {dof_flag}localForce\n"
                    )
        elif rec_type == "element_basic_force":
            output = rec.get("output", "element_basic_force")
            dof_flag = ""
            if rec.get("dofs"):
                dof_flag = f"-dof {' '.join(str(d) for d in rec['dofs'])} "
            response = {"material": "material stress", "axialForce": "axialForce"}.get(
                rec.get("truss_response"), "basicForce"
            )
            for elem_id in rec["elements"]:
                filename = f"{output}_ele{elem_id}.out"
                f.write(
                    f"recorder Element -file {filename} -ele {elem_id} {dof_flag}{response}\n"
                )
        elif rec_type == "element_deformation":
            output = rec.get("output", "element_deformation")
            dof_flag = ""
            if rec.get("dofs"):
                dof_flag = f"-dof {' '.join(str(d) for d in rec['dofs'])} "
            for elem_id in rec["elements"]:
                filename = f"{output}_ele{elem_id}.out"
                f.write(
                    f"recorder Element -file {filename} -ele {elem_id} {dof_flag}deformation\n"
                )
        elif rec_type == "node_reaction":
            dofs = rec["dofs"]
            output = rec.get("output", "reaction")
            for node_id in rec["nodes"]:
                filename = f"{output}_node{node_id}.out"
                f.write(
                    f"recorder Node {precision_flag}-file {filename} {sampling}-node {node_id} -dof {' '.join(str(d) for d in dofs)} reaction\n"
                )
        elif rec_type == "drift":
            i_node = rec["i_node"]
            j_node = rec["j_node"]
            dof = rec["dof"]
            perp_dirn = rec["perp_dirn"]
            output = rec.get("output", "drift")
            filename = f"{output}_i{i_node}_j{j_node}.out"
            f.drift(filename, i_node, j_node, dof, perp_dirn, node_by_id)
        elif rec_type == "envelope_element_force":
            output = rec.get("output", "envelope_element_force")
            for elem_id in rec["elements"]:
                filename = f"{output}_ele{elem_id}.out"
                response = "forcesG" if elem_id in wall3d_tags else "forces"
                f.write(
                    f"recorder EnvelopeElement {time_flag}-file {filename} -ele {elem_id} {response}\n"
                )
        elif rec_type == "envelope_element_local_force":
            output = rec.get("output", "envelope_element_local_force")
            for elem_id in rec["elements"]:
                filename = f"{output}_ele{elem_id}.out"
                f.write(
                    f"recorder EnvelopeElement {time_flag}-file {filename} -ele {elem_id} localForce\n"
                )
        elif rec_type == "envelope_node_displacement":
            dofs = rec["dofs"]
            output = rec.get("output", "envelope_node_displacement")
            for node_id in rec["nodes"]:
                filename = f"{output}_node{node_id}.out"
                f.write(
                    f"recorder EnvelopeNode {time_flag}-file {filename} -node {node_id} -dof {' '.join(str(d) for d in dofs)} disp\n"
                )
        elif rec_type == "envelope_node_acceleration":
            dofs = rec["dofs"]
            output = rec.get("output", "envelope_node_acceleration")
            time_series_flag = ""
            if "time_series" in rec:
                time_series_flag = f"-timeSeries {int(rec['time_series'])} "
            for node_id in rec["nodes"]:
                filename = f"{output}_node{node_id}.out"
                f.write(
                    f"recorder EnvelopeNode {time_flag}-file {filename} {time_series_flag}-node {node_id} -dof {' '.join(str(d) for d in dofs)} accel\n"
                )
        elif rec_type in {
            "section_force",
            "section_deformation",
            "section_fiber_stress_strain",
        }:
            output = rec.get("output", rec_type)
            if rec_type == "section_fiber_stress_strain":
                response = f"fiber {rec['fiber_y']} {rec.get('fiber_z', 0)} {rec['fiber_material']} stressStrain"
            else:
                response = "force" if rec_type == "section_force" else "deformation"
            sections = rec.get("sections")
            if sections is None:
                if "section" not in rec:
                    raise ValueError(
                        f"{rec_type} recorder requires section or sections"
                    )
                sections = [rec["section"]]
            if not isinstance(sections, list) or len(sections) == 0:
                raise ValueError(f"{rec_type} recorder requires non-empty sections")
            for elem_id in rec["elements"]:
                for sec_no in sections:
                    sec_idx = int(sec_no)
                    filename = f"{output}_ele{elem_id}_sec{sec_idx}.out"
                    f.write(
                        f"recorder Element -file {filename} -ele {elem_id} section {sec_idx} {response}\n"
                    )
        elif rec_type == "modal_eigen":
            # Modal outputs are emitted explicitly after `eigen`, not through recorder commands.
            pass
        else:
            raise ValueError(f"unsupported recorder type: {rec_type}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("json_file")
    parser.add_argument("tcl_out")
    parser.add_argument(
        "--compute-only", action="store_true", help="Emit analysis without recorders."
    )
    args = parser.parse_args()

    emit_case(Path(args.json_file), Path(args.tcl_out), compute_only=args.compute_only)


def emit_case(json_path, output_path, writer=TclWriter, *, compute_only=False):
    data = json.loads(json_path.read_text())
    case_dir = json_path.parent
    schema_version = data.get("schema_version", "1.0")
    if schema_version != "1.0":
        raise ValueError(f"unsupported schema_version: {schema_version}")

    model = _require_field(data, "model")
    ndm = _require_field(model, "ndm")
    ndf = _require_field(model, "ndf")

    nodes = _require_field(data, "nodes")
    elements = _require_field(data, "elements")
    wall3d_tags = {
        element["id"] for element in elements if element["type"] == "MVLEM_3D"
    }
    shell_section_recorder_tags = {
        element["id"]
        for element in elements
        if element["type"]
        in {
            "shell",
            "ShellMITC9",
            "ShellDKGT",
            "ShellDKGQ",
            "ShellNLDKGT",
            "ShellNLDKGQ",
            "ShellNLDKGQThermal",
            "ShellNLDKGTThermal",
            "ASDShellT3",
            "ASDShellQ4",
        }
    }
    direct_material_recorders = {
        element["id"]
        for element in elements
        if element["type"] in {"SSPquad", "SSPbrick", "SSPbrickUP", "SSPquadUP"}
    }
    ssp_quad_tags = {
        element["id"]: element["type"]
        for element in elements
        if element["type"] in {"SSPquad", "SSPquadUP"}
    }
    parameterized_quad_up_tags = {
        element["id"]
        for element in elements
        if element["type"] in {"SSPquadUP", "bbarQuadUP"}
    }
    brick_up_tags = {
        element["id"]
        for element in elements
        if element["type"] in {"brickUP", "bbarBrickUP", "20_8_BrickUP"}
    }
    sections = {sec["id"]: sec for sec in data.get("sections", [])}
    materials = {mat["id"]: mat for mat in data.get("materials", [])}
    porous_atmospheric = next(
        (
            mat.get("params", {}).get("atmPressure", 101.0)
            for mat in reversed(materials.values())
            if mat["type"] == "FluidSolidPorous"
        ),
        101.0,
    )
    node_by_id = {node["id"]: node for node in nodes}
    # The OpenSees quad factory and the load command consult the builder's
    # default width. Explicit node widths retain the auxiliary PML DOFs.
    builder_ndf = ndf
    if any(elem["type"].startswith("PML") for elem in elements) and any(
        node.get("ndf", ndf) == ndm for node in nodes
    ):
        builder_ndf = ndm

    recorders = [] if compute_only else data.get("recorders", [])
    group_tcl_recorders = writer is TclWriter and data.get("group_tcl_recorders", False)

    with open_script(output_path, writer) as f:
        f.header()
        f.call("model", "BasicBuilder", "-ndm", ndm, "-ndf", builder_ndf)

        for node in nodes:
            node_id = node["id"]
            node_ndf = node.get("ndf", ndf)
            ndf_option = ("-ndf", node_ndf) if node_ndf != builder_ndf else ()
            if ndm not in (1, 2, 3):
                raise ValueError("ndm must be 1, 2, or 3")
            if ndm == 3 and "z" not in node:
                raise ValueError(f"ndm=3 node {node_id} missing z coordinate")
            coordinates = (node[axis] for axis in "xyz"[:ndm])
            thermal_option = (
                ("-temp", node["temperature"]) if "temperature" in node else ()
            )
            f.call("node", node_id, *coordinates, *ndf_option, *thermal_option)

            fix = _constraints_to_fix(node_ndf, node.get("constraints"))
            if fix is not None:
                f.call("fix", node_id, *fix)

        mp_constraints = data.get("mp_constraints", [])
        for mpc in mp_constraints:
            mpc_type = mpc.get("type")
            retained = mpc.get("retained_node")
            constrained_node = mpc.get("constrained_node")
            if retained not in node_by_id:
                raise ValueError(f"{mpc_type} retained_node {retained} not found")
            if constrained_node not in node_by_id:
                raise ValueError(
                    f"{mpc_type} constrained_node {constrained_node} not found"
                )
            if mpc_type == "equalDOF":
                dofs = mpc.get("dofs", [])
                if not isinstance(dofs, list) or not dofs:
                    raise ValueError("equalDOF requires non-empty dofs list")
                dof_vals = []
                for dof in dofs:
                    if not isinstance(dof, int) or dof < 1 or dof > ndf:
                        raise ValueError(f"equalDOF dof {dof} out of range 1..{ndf}")
                    dof_vals.append(dof)
                f.call("equalDOF", retained, constrained_node, *dof_vals)
                continue
            if mpc_type == "equalDOF_Mixed":
                dofs = mpc.get("dofs", [])
                retained_dofs = mpc.get("retained_dofs", [])
                if not dofs or len(dofs) != len(retained_dofs):
                    raise ValueError(
                        "equalDOF_Mixed requires one retained DOF per constrained DOF"
                    )
                pairs = [dof for pair in zip(retained_dofs, dofs) for dof in pair]
                f.call("equalDOF_Mixed", retained, constrained_node, len(dofs), *pairs)
                continue
            if mpc_type == "rigidDiaphragm":
                perp_dirn = mpc.get("perp_dirn")
                if not isinstance(perp_dirn, int) or perp_dirn < 1 or perp_dirn > 3:
                    raise ValueError("rigidDiaphragm requires perp_dirn in 1..3")
                f.call("rigidDiaphragm", perp_dirn, retained, constrained_node)
                continue
            raise ValueError(f"unsupported mp constraint type: {mpc_type}")

        # Nodal masses (lumped)
        masses = data.get("masses", [])
        if masses:
            mass_map = {}
            for entry in masses:
                node_id = entry["node"]
                dof = entry["dof"]
                value = entry["value"]
                node_ndf = node_by_id.get(node_id, {}).get("ndf", ndf)
                if not 1 <= dof <= node_ndf:
                    raise ValueError(f"mass dof {dof} out of range 1..{node_ndf}")
                vec = mass_map.setdefault(node_id, [0.0] * node_ndf)
                vec[dof - 1] += value
            for node_id, vec in mass_map.items():
                if node_id not in node_by_id:
                    raise ValueError(f"mass node {node_id} not found")
                f.call("mass", node_id, *vec)

        ts_list = _normalize_time_series(data.get("time_series"))
        effective_stress_tags = {
            mat["params"]["timeSeries"]
            for mat in materials.values()
            if mat["type"] in {"PyLiq1", "TzLiq1"} and "timeSeries" in mat["params"]
        }
        early_ts_tags = set()
        if effective_stress_tags:
            analysis_cfg = data.get("analysis", {})
            material_series = ts_list + [
                ts
                for stage in analysis_cfg.get("stages", [])
                for ts in _normalize_time_series(stage.get("time_series"))
            ]
            for ts in material_series:
                tag = ts["tag"]
                if tag in effective_stress_tags and tag not in early_ts_tags:
                    _emit_time_series(f, ts, case_dir, data)
                    early_ts_tags.add(tag)
            if effective_stress_tags - early_ts_tags:
                raise ValueError(
                    "liquefied spring effective stress time series was not found"
                )

        # Materials (Elastic/Steel01/Steel02/Concrete01/Concrete02 uniaxial or ElasticIsotropic)
        reserved_damage_tags = {
            int(tag)
            for element in data["elements"]
            for tag in element.get("joint_damage_tags", [])
        }
        snap_damage_tags = (
            tag for tag in range(-1, -2147483648, -1) if tag not in reserved_damage_tags
        )
        oo_tags = iter(range(-1, -2147483648, -1))
        calibrated_pinching = {}
        for mat in _ordered_materials(materials):
            params = mat["params"]
            if mat["type"] == "Elastic":
                values = [params["E"]]
                if "eta" in params or "Eneg" in params:
                    values.append(params.get("eta", 0.0))
                if "Eneg" in params:
                    values.append(params["Eneg"])
                f.write(
                    f"uniaxialMaterial Elastic {mat['id']} {' '.join(map(str, values))}\n"
                )
            elif mat["type"] in {"HystereticSmooth", "HystereticAsym"}:
                keys = (
                    ("ka", "kb", "fbar", "beta")
                    if mat["type"] == "HystereticSmooth"
                    else ("ka", "kb", "fbar", "beta1", "beta2", "gamma")
                )
                values = " ".join(
                    str(_require_field(mat["params"], key)) for key in keys
                )
                f.write(f"uniaxialMaterial {mat['type']} {mat['id']} {values}\n")
            elif mat["type"] == "ENT":
                f.write(
                    f"uniaxialMaterial ENT {mat['id']} {params['E']} "
                    f"{params.get('a', 0.0)} {params.get('b', 1.0)}\n"
                )
            elif mat["type"] == "ElasticPP":
                E, positive = params["E"], params["epsyP"]
                negative, offset = (
                    params.get("epsyN", -positive),
                    params.get("eps0", 0.0),
                )
                f.write(
                    f"uniaxialMaterial ElasticPP {mat['id']} {E} {positive} {negative} {offset}\n"
                )
            elif mat["type"] == "ElasticMultiLinear":
                damping = f" {params['eta']}" if "eta" in params else ""
                strains = " ".join(map(str, params["strains"]))
                stresses = " ".join(map(str, params["stresses"]))
                f.write(
                    f"uniaxialMaterial ElasticMultiLinear {mat['id']}{damping} "
                    f"-strain {strains} -stress {stresses}\n"
                )
            elif mat["type"] == "MultiLinear":
                pairs = zip(params["strains"], params["stresses"], strict=True)
                points = " ".join(f"{strain} {stress}" for strain, stress in pairs)
                f.write(f"uniaxialMaterial MultiLinear {mat['id']} {points}\n")
            elif mat["type"] == "ElasticPPGap":
                options = []
                if "eta" in params or "damage" in params:
                    options.append(str(params.get("eta", 0.0)))
                if "damage" in params:
                    options.append("damage" if params["damage"] else "noDamage")
                suffix = " " + " ".join(options) if options else ""
                f.write(
                    f"uniaxialMaterial ElasticPPGap {mat['id']} {params['E']} "
                    f"{params['Fy']} {params['gap']}{suffix}\n"
                )
            elif mat["type"] == "ElasticBilin":
                positive = [params[key] for key in ("E1P", "E2P", "eps2P")]
                keys = ("E1N", "E2N", "eps2N")
                if any(key in params for key in keys):
                    positive.extend(params[key] for key in keys)
                f.write(
                    f"uniaxialMaterial ElasticBilin {mat['id']} "
                    + " ".join(map(str, positive))
                    + "\n"
                )
            elif mat["type"] == "Ratchet":
                values = [
                    params[key]
                    for key in ("E", "freeTravel", "freeTravelInitial", "RatType")
                ]
                f.write(
                    f"uniaxialMaterial Ratchet {mat['id']} "
                    + " ".join(map(str, values))
                    + "\n"
                )
            elif mat["type"] == "TensionOnly":
                f.write(
                    f"uniaxialMaterial TensionOnly {mat['id']} {params['material']}\n"
                )
            elif mat["type"] == "DuctileFracture":
                flags = "".join(
                    f" -{key} {params.get(key, 0.0)}"
                    for key in (
                        "c_mono",
                        "c_cycl",
                        "c_symm",
                        "E_s",
                        "esu",
                        "k1",
                        "k2",
                        "db",
                        "b1",
                        "b2",
                        "FImax",
                        "c_dete",
                        "minStrain",
                        "maxStrain",
                    )
                    if key in params or key in ("c_mono", "c_cycl", "c_symm")
                )
                f.write(
                    f"uniaxialMaterial DuctileFracture {mat['id']} {params['material']}{flags}\n"
                )
            elif mat["type"] == "MinMax":
                flags = "".join(
                    f" -{key} {params[key]}" for key in ("min", "max") if key in params
                )
                f.write(
                    f"uniaxialMaterial MinMax {mat['id']} {params['material']}{flags}\n"
                )
            elif mat["type"] == "Parallel":
                children = params["materials"]
                if not children or any(child not in materials for child in children):
                    raise ValueError("Parallel requires existing child materials")
                factors = params.get("factors")
                suffix = ""
                if factors is not None:
                    if len(factors) != len(children):
                        raise ValueError("Parallel requires one factor per material")
                    suffix = " -factors " + " ".join(map(str, factors))
                f.write(
                    f"uniaxialMaterial Parallel {mat['id']} "
                    + " ".join(map(str, children))
                    + suffix
                    + "\n"
                )
            elif mat["type"] == "Series":
                children = params["materials"]
                if not children or any(child not in materials for child in children):
                    raise ValueError("Series requires existing child materials")
                suffix = ""
                if "maxIterations" in params or "tolerance" in params:
                    suffix = (
                        f" -iter {params.get('maxIterations', 1)} "
                        f"{params.get('tolerance', 1e-10)}"
                    )
                f.write(
                    f"uniaxialMaterial Series {mat['id']} "
                    + " ".join(map(str, children))
                    + suffix
                    + "\n"
                )
            elif mat["type"] == "ReinforcingSteel":
                values = params["values"]
                tokens = list(map(str, values[:6]))
                if len(values) == 19:
                    if values[6] == 1:
                        tokens += ["-GABuck", *map(str, values[7:11])]
                    elif values[6] == 2:
                        tokens += ["-DMBuck", *map(str, values[7:9])]
                    elif values[6] != 0:
                        raise ValueError(
                            "ReinforcingSteel buckling model must be 0, 1 or 2"
                        )
                    tokens += ["-CMFatigue", *map(str, values[11:14])]
                    tokens += ["-MPCurveParams", *map(str, values[14:17])]
                    tokens += ["-IsoHard", *map(str, values[17:19])]
                elif len(values) != 6:
                    raise ValueError(
                        "ReinforcingSteel expects six base values or 19 normalized values"
                    )
                f.write(
                    f"uniaxialMaterial ReinforcingSteel {mat['id']} {' '.join(tokens)}\n"
                )
            elif mat["type"] == "Concrete04":
                values = [params[key] for key in ("fpc", "epsc0", "epscu", "Ec")]
                if any(key in params for key in ("ft", "etu", "beta")):
                    values.extend((params["ft"], params["etu"]))
                    if "beta" in params:
                        values.append(params["beta"])
                f.write(
                    f"uniaxialMaterial Concrete04 {mat['id']} {' '.join(map(str, values))}\n"
                )
            elif mat["type"] == "Concrete06":
                keys = ("fc", "eo", "r", "k", "alphaC", "fcr", "ecr", "b", "alphaT")
                values = [params[key] for key in keys if key in params]
                f.write(
                    f"uniaxialMaterial Concrete06 {mat['id']} {' '.join(map(str, values))}\n"
                )
            elif mat["type"] == "Steel4":
                values = params["values"]
                if len(values) != 25:
                    raise ValueError("Steel4 expects 25 normalized parameters")
                tokens = [
                    *map(str, values[:2]),
                    "-asym",
                    "-kin",
                    *map(str, values[2:10]),
                    "-iso",
                    *map(str, values[10:19]),
                    "-ult",
                    *map(str, values[19:23]),
                    "-mem",
                    str(int(values[23])),
                    "-init",
                    str(values[24]),
                ]
                f.write(f"uniaxialMaterial Steel4 {mat['id']} {' '.join(tokens)}\n")
            elif mat["type"] == "BilinearOilDamper":
                values = [params["K"], params["C"]]
                numerical = {"NM": 1, "RelTol": 1e-6, "AbsTol": 1e-10, "MaxHalf": 15}
                if params.keys() & ({"Fr", "p", "LGap"} | numerical.keys()):
                    values.extend((params.get("Fr", 1.0), params.get("p", 1.0)))
                if "LGap" in params or params.keys() & numerical.keys():
                    values.append(params.get("LGap", 0.0))
                if params.keys() & numerical.keys():
                    values.extend(
                        params.get(key, default) for key, default in numerical.items()
                    )
                f.write(
                    f"uniaxialMaterial BilinearOilDamper {mat['id']} {_format_list(values)}\n"
                )
            elif mat["type"] in {"Maxwell", "MaxwellMaterial"}:
                values = [params[key] for key in ("K", "C", "alpha", "L")]
                option = " -returnD" if params.get("returnD") else ""
                f.write(
                    f"uniaxialMaterial Maxwell {mat['id']} {_format_list(values)}{option}\n"
                )
            elif mat["type"] in {"Hertzdamp", "HertzDamp"}:
                values = [params[key] for key in ("Kh", "xiNorm", "gap")]
                if "n" in params:
                    values.append(params["n"])
                f.write(
                    f"uniaxialMaterial Hertzdamp {mat['id']} {_format_list(values)}\n"
                )
            elif mat["type"] == "CoulombDamper":
                values = [params["Tangent"], params["FrictionForce"]]
                options = [
                    f"-{key} {params[key]}"
                    for key in ("tol", "numFlipped")
                    if key in params
                ]
                method = params.get("method", 1)
                if method == 3:
                    options.append(
                        f"-dampOutTangent {params.get('dampOutTangent', 1.0)}"
                    )
                elif method == 2:
                    options.append("-reduceFc")
                suffix = " " + " ".join(options) if options else ""
                f.write(
                    f"uniaxialMaterial CoulombDamper {mat['id']} {_format_list(values)}{suffix}\n"
                )
            elif mat["type"] in {"Damper", "DamperMaterial"}:
                f.write(f"uniaxialMaterial Damper {mat['id']} {params['material']}\n")
            elif mat["type"] == "ViscoelasticGap":
                values = [params[key] for key in ("K", "C", "gap")]
                f.write(
                    f"uniaxialMaterial ViscoelasticGap {mat['id']} {_format_list(values)}\n"
                )
            elif mat["type"] == "BarSlip":
                tokens = [
                    *map(str, params["values"]),
                    params["bond"],
                    params["location"],
                ]
                if "unit" in params:
                    tokens.extend((params.get("damage", "damage1"), params["unit"]))
                f.write(f"uniaxialMaterial BarSlip {mat['id']} {' '.join(tokens)}\n")
            elif mat["type"] == "Concrete07":
                keys = ("fpc", "epsc0", "Ec", "fpt", "epst0", "xcrp", "xcrn", "r")
                values = [params[key] for key in keys]
                f.write(
                    f"uniaxialMaterial Concrete07 {mat['id']} {_format_list(values)}\n"
                )
            elif mat["type"] == "ConfinedConcrete01":
                args = params["args"]
                tokens = " ".join(
                    str(int(value))
                    if i and args[i - 1] == "-maxNumIter"
                    else str(value)
                    for i, value in enumerate(args)
                )
                f.write(f"uniaxialMaterial ConfinedConcrete01 {mat['id']} {tokens}\n")
            elif mat["type"] == "SteelBRB":
                keys = (
                    "E",
                    "sigmaY0",
                    "sigmaY_T",
                    "alpha_T",
                    "beta_T",
                    "delta_T",
                    "sigmaY_C",
                    "alpha_C",
                    "beta_C",
                    "delta_C",
                )
                values = [params[key] for key in keys]
                if "Tol" in params:
                    values.append(params["Tol"])
                f.write(
                    f"uniaxialMaterial SteelBRB {mat['id']} {_format_list(values)}\n"
                )
            elif mat["type"] == "SteelMP":
                values = [params[key] for key in ("Fy", "E0", "b")]
                optional = {"R0": 20.0, "cR1": 18.5, "cR2": 0.15, "a1": 0.0, "a2": 0.0}
                if optional.keys() & params.keys():
                    values.extend(
                        params.get(key, default) for key, default in optional.items()
                    )
                f.write(
                    f"uniaxialMaterial SteelMP {mat['id']} {_format_list(values)}\n"
                )
            elif mat["type"] == "BoucWen":
                keys = (
                    "alpha",
                    "k0",
                    "n",
                    "gamma",
                    "beta",
                    "A0",
                    "deltaA",
                    "deltaNu",
                    "deltaEta",
                )
                values = [params[key] for key in keys]
                if "tolerance" in params or "maxIterations" in params:
                    values.append(params.get("tolerance", 1e-8))
                if "maxIterations" in params:
                    values.append(params["maxIterations"])
                f.write(
                    f"uniaxialMaterial BoucWen {mat['id']} {' '.join(map(str, values))}\n"
                )
            elif mat["type"] == "SelfCentering":
                values = [params[key] for key in ("k1", "k2", "ActF", "beta")]
                values.extend(
                    params.get(key, 0.0) for key in ("SlipDef", "BearDef", "rBear")
                )
                f.write(
                    f"uniaxialMaterial SelfCentering {mat['id']} {' '.join(map(str, values))}\n"
                )
            elif mat["type"] == "HystereticSM":
                values = params["values"]
                if len(values) != 37:
                    raise ValueError("HystereticSM expects 37 normalized parameters")
                tokens = [
                    "-posEnv",
                    *map(str, values[:14]),
                    "-negEnv",
                    *(str(-value) for value in values[14:28]),
                    "-pinch",
                    *map(str, values[28:30]),
                    "-damage",
                    *map(str, values[30:32]),
                    "-beta",
                    str(values[32]),
                    "-degEnv",
                    *map(str, values[33:35]),
                    "-rotY",
                    str(values[35]),
                    str(-values[36]),
                ]
                for key in ("defoLimitStates", "forceLimitStates"):
                    if params.get(key):
                        tokens.extend([f"-{key}", *map(str, params[key])])
                f.write(
                    f"uniaxialMaterial HystereticSM {mat['id']} {' '.join(tokens)}\n"
                )
            elif mat["type"] in {"pyUCLA", "PYUCLA"}:
                values = [
                    mat["id"],
                    params.get("soilType", 1),
                    params["pult"],
                    params["y50"],
                    params["Cd"],
                ]
                f.write(f"uniaxialMaterial {mat['type']} {_format_list(values)}\n")
            elif mat["type"] == "FRPConfinedConcrete02":
                values = params["values"]
                flags = {6: "", 8: "-Ultimate ", 10: "-JacketC "}
                if len(values) not in flags:
                    raise ValueError(
                        "FRPConfinedConcrete02 expects six unconfined, eight ultimate or ten jacket values"
                    )
                first = _format_list(values[:3])
                last = _format_list(values[3:])
                f.write(
                    f"uniaxialMaterial FRPConfinedConcrete02 {mat['id']} {first} {flags[len(values)]}{last}\n"
                )
            elif mat["type"] == "DowelType":
                values = params["values"]
                envelope = params["envelope"]
                if envelope not in {"-exponential", "-bezier", "-piecewise"}:
                    raise ValueError(f"unknown DowelType envelope {envelope}")
                first = _format_list(values[:11])
                last = _format_list(values[11:])
                f.write(
                    f"uniaxialMaterial DowelType {mat['id']} {first} {envelope} {last}\n"
                )
            elif mat["type"] == "OOHysteretic":
                tags = []
                for key in ("positive", "negative"):
                    if key not in params:
                        continue
                    side = params[key]
                    bb = side["backbone"]
                    if bb.get("multiplier", 1) != 1:
                        raise ValueError("OOHysteretic requires an unscaled backbone")
                    bb_tag = next(oo_tags)
                    tags.append(bb_tag)
                    f.write(
                        f"hystereticBackbone {bb['backbone']} {bb_tag} {_format_list(bb['values'])}\n"
                    )
                    for command, prop in (
                        ("unloadingRule", "unloading"),
                        ("stiffnessDegradation", "stiffness"),
                        ("strengthDegradation", "strength"),
                    ):
                        rule = side[prop]
                        tag = next(oo_tags)
                        tags.append(tag)
                        f.write(
                            f"{command} {rule['type']} {tag} {_format_list(rule['values'])}\n"
                        )
                args = _format_list(
                    [*tags, params.get("pinchX", 0), params.get("pinchY", 1)]
                )
                f.write(f"uniaxialMaterial OOHysteretic {mat['id']} {args}\n")
            elif mat["type"] == "GMG_CyclicReinforcedConcrete":
                f.write(
                    f"uniaxialMaterial GMG_CyclicReinforcedConcrete {mat['id']} "
                    + _format_list(params["values"])
                    + "\n"
                )
            elif mat["type"] == "ASDSteel1D":
                args = [str(params[key]) for key in ("E", "sy", "su", "eu")]
                if params.get("implex"):
                    args.append("-implex")
                if (
                    "implexErrorTolerance" in params
                    or "implexTimeReductionLimit" in params
                ):
                    args.extend(
                        (
                            "-implexControl",
                            str(params.get("implexErrorTolerance", 0.05)),
                            str(params.get("implexTimeReductionLimit", 0.01)),
                        )
                    )
                if params.get("auto_regularization"):
                    args.append("-auto_regularization")
                for key in ("K_alpha", "max_iter", "tolU", "tolR"):
                    if key in params:
                        args.extend((f"-{key}", str(params[key])))
                if params.get("fracture"):
                    args.append("-fracture")
                    if "radius" in params:
                        args.append(str(params["radius"]))
                if "slip" in params:
                    args.extend(("-slip", str(params["slip"])))
                    if not params.get("fracture"):
                        args.append(str(params["radius"]))
                if "buckling" in params:
                    args.extend(("-buckling", str(params["buckling"])))
                    if not params.get("fracture"):
                        args.append(str(params["radius"]))
                f.write(
                    f"uniaxialMaterial ASDSteel1D {mat['id']} " + " ".join(args) + "\n"
                )
            elif (
                mat["type"] in {"LimitState", "PinchingLimitState"}
                and "rotationShear" in params
            ):
                curve = params["rotationShear"]
                tag = mat["id"]
                column = int(curve[8])
                rotation = [
                    column,
                    *map(int, curve[11:14]),
                    curve[0],
                    curve[7],
                    curve[6],
                ]
                if curve[2] == 0:
                    rotation.append(curve[1])
                else:
                    rotation.extend([int(curve[2]), *curve[15:29]])
                curve_line = (
                    f"limitCurve RotationShearCurve {tag} "
                    + _format_list(rotation)
                    + "\n"
                )
                if mat["type"] == "LimitState":
                    fields = [*params["values"], tag, 2]
                    if params.get("degrade"):
                        fields.append(1)
                else:
                    fields = [
                        params["nodeT"],
                        params["nodeB"],
                        params["driftAxis"],
                        params["Kelas"],
                        2,
                        tag,
                    ]
                    if "column" in params:
                        fields.append(params["column"])
                        calibrated_pinching.setdefault(params["column"], [])
                    fields.extend(params["values"])
                material_line = (
                    f"uniaxialMaterial {mat['type']} {tag} "
                    + _format_list(fields)
                    + "\n"
                )
                calibrated_pinching.setdefault(column, []).extend(
                    [curve_line, material_line]
                )
            elif mat["type"] == "PinchingLimitState":
                shear = "shear" in params
                curve = params["shear"] if shear else params["threePoint"]
                curve_kind = "Shear" if shear else "ThreePoint"
                curve_tag = mat["id"]
                mode_arguments = curve[9:11] if curve[9] == 1 else curve[9:15]
                args = [
                    int(curve[8]),
                    *curve[:8],
                    *(int(value) for value in mode_arguments),
                ]
                if shear and curve[9] == 2:
                    args.append(curve[15])
                f.write(
                    f"limitCurve {curve_kind} {curve_tag} " + _format_list(args) + "\n"
                )
                if "column" in params:
                    fields = [
                        params["nodeT"],
                        params["nodeB"],
                        params["driftAxis"],
                        params["Kelas"],
                        2,
                        curve_tag,
                        params["column"],
                        *params["values"],
                    ]
                    line = (
                        f"uniaxialMaterial PinchingLimitState {mat['id']} "
                        + _format_list(fields)
                        + "\n"
                    )
                    calibrated_pinching.setdefault(params["column"], []).append(line)
                    continue
                fields = [
                    params["nodeT"],
                    params["nodeB"],
                    params["driftAxis"],
                    params["Kelas"],
                    2,
                    curve_tag,
                    *params["values"],
                ]
                f.write(
                    f"uniaxialMaterial PinchingLimitState {mat['id']} "
                    + _format_list(fields)
                    + "\n"
                )
            elif mat["type"] == "LimitState":
                if "axial" in params:
                    curve = params["axial"]
                    curve_tag = mat["id"]
                    args = [
                        int(curve[8]),
                        curve[0],
                        curve[6],
                        curve[7],
                        int(curve[9]),
                        int(curve[10]),
                    ]
                    if curve[9] == 2:
                        args.extend((*map(int, curve[11:15]), curve[15]))
                    f.write(
                        f"limitCurve Axial {curve_tag} " + _format_list(args) + "\n"
                    )
                    options = [curve_tag, 1]
                    if params.get("degrade"):
                        options.append(1)
                    f.write(
                        f"uniaxialMaterial LimitState {mat['id']} "
                        + _format_list([*params["values"], *options])
                        + "\n"
                    )
                    continue
                shear = "shear" in params
                curve = params["shear"] if shear else params["threePoint"]
                curve_kind = "Shear" if shear else "ThreePoint"
                curve_tag = mat["id"]
                mode_arguments = curve[9:11] if curve[9] == 1 else curve[9:15]
                args = [
                    int(curve[8]),
                    *curve[:8],
                    *(int(value) for value in mode_arguments),
                ]
                if shear and curve[9] == 2:
                    args.append(curve[15])
                f.write(
                    f"limitCurve {curve_kind} {curve_tag} " + _format_list(args) + "\n"
                )
                options = [curve_tag, 2]
                if params.get("degrade"):
                    options.append(1)
                f.write(
                    f"uniaxialMaterial LimitState {mat['id']} "
                    + _format_list([*params["values"], *options])
                    + "\n"
                )
            elif mat["type"] == "ASDConcrete1D":
                args = [str(params["E"])]
                for key in ("fc", "ft", "eta", "implexAlpha"):
                    if key in params:
                        args.extend((f"-{key}", str(params[key])))
                for key in ("implex", "tangent"):
                    if params.get(key):
                        args.append(f"-{key}")
                for key in ("Te", "Ts", "Td", "Ce", "Cs", "Cd"):
                    if key in params:
                        args.extend((f"-{key}", "{" + _format_list(params[key]) + "}"))
                if "lch_ref" in params:
                    args.extend(("-autoRegularization", str(params["lch_ref"])))
                if (
                    "implexErrorTolerance" in params
                    or "implexTimeReductionLimit" in params
                ):
                    args.extend(
                        (
                            "-implexControl",
                            str(params.get("implexErrorTolerance", 0.05)),
                            str(params.get("implexTimeReductionLimit", 0.01)),
                        )
                    )
                f.write(
                    f"uniaxialMaterial ASDConcrete1D {mat['id']} "
                    + " ".join(args)
                    + "\n"
                )
            elif mat["type"] == "SteelDRC":
                values = params["values"]
                if len(values) not in {5, 15}:
                    raise ValueError(
                        "SteelDRC expects five backbone values or fifteen normalized properties"
                    )
                args = _format_list(values[:5])
                if len(values) == 15:
                    args += (
                        f" -Psh {values[5]} -shPoint {values[6]} {values[7]}"
                        f" -fractStrain {values[8]} -omegaFac {values[9]}"
                        f" -bausch {int(values[10])} -stiffOutput {int(values[11])}"
                        f" -viscousDamper {values[12]} {values[13]} -Dfu {values[14]}"
                    )
                f.write(f"uniaxialMaterial SteelDRC {mat['id']} {args}\n")
            elif mat["type"] in {
                "ECC01",
                "Cast",
                "CastFuse",
                "ConcreteSakaiKawashima",
                "FRCC",
                "SLModel",
                "Masonry",
                "Masonryt",
                "DoddRestr",
                "Dodd_Restrepo",
                "DoddRestrepo",
                "Restrepo",
                "SmoothPSConcrete",
                "SAWS",
                "SAWSMaterial",
                "Bond_SP01",
                "Bond",
                "BoucWenInfill",
                "ConcreteECThermal",
                "Concrete02Thermal",
                "ConcreteZBH_original",
                "ConcreteZBH_smoothed",
                "ConcreteZBH_fitted",
                "IMKBilin",
                "IMKPeakOriented",
                "IMKPinching",
                "Steel2",
                "Steel03",
                "SteelZ01",
                "SteelZ01Material",
                "ConcreteZ01",
                "ConcreteZ01Material",
                "ConcreteL01",
                "ConcreteL01Material",
                "TendonL01",
                "TendonL01Material",
                "TDConcrete",
                "TDConcreteEXP",
                "TDConcreteNL",
                "TDConcreteMC10",
                "TDConcreteMC10NL",
            }:
                values = params["values"]
                if mat["type"] == "BoucWenInfill":
                    max_iterations = int(values[-1])
                    if max_iterations != values[-1]:
                        raise ValueError("BoucWenInfill maxNumIter must be an integer")
                    values = [*values[:-1], max_iterations]
                f.write(
                    f"uniaxialMaterial {mat['type']} {mat['id']} {_format_list(values)}\n"
                )
            elif mat["type"] == "ShearPanel":
                values = params["values"]
                if len(values) not in {28, 39}:
                    raise ValueError("ShearPanel expects 28 or 39 numeric properties")
                f.write(
                    f"uniaxialMaterial ShearPanel {mat['id']} {_format_list(values)}\n"
                )
            elif mat["type"] == "Pinching4":
                values = " ".join(map(str, params["values"]))
                f.write(
                    f"uniaxialMaterial Pinching4 {mat['id']} {values} {params['damage']}\n"
                )
            elif mat["type"] in {"InitStrainMaterial", "InitStressMaterial"}:
                key = "epsInit" if mat["type"] == "InitStrainMaterial" else "sigInit"
                f.write(
                    f"uniaxialMaterial {mat['type']} {mat['id']} "
                    f"{params['material']} {params[key]}\n"
                )
            elif mat["type"] in {"Steel01", "Steel01Thermal"}:
                fy = params["Fy"]
                E0 = params["E0"]
                b = params["b"]
                iso = ("a1", "a2", "a3", "a4")
                suffix = ""
                if mat["type"] == "Steel01" and any(name in params for name in iso):
                    suffix = " " + " ".join(
                        str(params.get(name, default))
                        for name, default in zip(iso, (0.0, 1.0, 0.0, 1.0))
                    )
                f.write(
                    f"uniaxialMaterial {mat['type']} {mat['id']} {fy} {E0} {b}{suffix}\n"
                )
            elif mat["type"] == "TzSandCPT":
                values = [
                    params[name]
                    for name in ("qc", "sigma", "D", "t", "h", "dz", "dcpt", "pa")
                ]
                if "delta_f" in params:
                    values.append(params["delta_f"])
                f.write(
                    f"uniaxialMaterial TzSandCPT {mat['id']} {' '.join(map(str, values))}\n"
                )
            elif mat["type"] == "QbSandCPT":
                values = [params[name] for name in ("qp", "D", "t", "dcpt")]
                f.write(
                    f"uniaxialMaterial QbSandCPT {mat['id']} {' '.join(map(str, values))}\n"
                )
            elif mat["type"] in {"PyLiq1", "TzLiq1"}:
                names = (
                    ("soilType", "pult", "y50", "Cd", "c", "pRes")
                    if mat["type"] == "PyLiq1"
                    else ("tzType", "tult", "z50", "c")
                )
                values = [params[name] for name in names]
                if "timeSeries" in params:
                    values.extend(("-timeSeries", params["timeSeries"]))
                else:
                    values.extend((params["solidElem1"], params["solidElem2"]))
                f.write(
                    f"uniaxialMaterial {mat['type']} {mat['id']} {' '.join(map(str, values))}\n"
                )
            elif mat["type"] == "PySimple3":
                values = [params[name] for name in ("pult", "pyield", "ke", "C")]
                if "dashpot" in params:
                    values.append(params["dashpot"])
                f.write(
                    f"uniaxialMaterial PySimple3 {mat['id']} {' '.join(map(str, values))}\n"
                )
            elif mat["type"] in {"PySimple1", "PySimple2", "TzSimple1", "QzSimple1"}:
                required, optional = {
                    "PySimple1": (("soilType", "pult", "y50", "Cd"), ("c",)),
                    "PySimple2": (("soilType", "pult", "y50", "Cd"), ("c",)),
                    "TzSimple1": (("tzType", "tult", "z50"), ("c",)),
                    "QzSimple1": (("qzType", "qult", "z50"), ("suction", "c")),
                }[mat["type"]]
                values = [params[name] for name in required]
                values.extend(params.get(name, 0.0) for name in optional)
                f.write(
                    f"uniaxialMaterial {mat['type']} {mat['id']} {_format_list(values)}\n"
                )
            elif mat["type"] in {"Hardening", "Hardening02"}:
                values = [params[key] for key in ("E", "sigmaY", "Hiso", "Hkin")]
                if "eta" in params:
                    values.append(params["eta"])
                f.write(
                    f"uniaxialMaterial {mat['type']} {mat['id']} {_format_list(values)}\n"
                )
            elif mat["type"] in {
                "Steel02Thermal",
                "SteelECThermal",
                "StainlessECThermal",
            }:
                grade = (
                    params.get("grade", "") if mat["type"] != "Steel02Thermal" else ""
                )
                values = [grade, *params["values"]] if grade else params["values"]
                f.write(
                    f"uniaxialMaterial {mat['type']} {mat['id']} {_format_list(values)}\n"
                )
            elif mat["type"] in {"KikuchiAikenHDR", "KikuchiAikenLRB"}:
                hdr = mat["type"] == "KikuchiAikenHDR"
                required = 3 if hdr else 8
                values = params["values"]
                args = [int(values[0]), *values[1:required]]
                if len(values) == required + 5:
                    if hdr:
                        args.extend(["-coGHU", *values[3:6], "-coMSS", *values[6:8]])
                    else:
                        args.extend(
                            [
                                "-T",
                                values[8],
                                "-coKQ",
                                *values[9:11],
                                "-coMSS",
                                *values[11:13],
                            ]
                        )
                elif len(values) != required:
                    raise ValueError(
                        f"{mat['type']} has an invalid number of parameters"
                    )
                f.write(
                    f"uniaxialMaterial {mat['type']} {mat['id']} {_format_list(args)}\n"
                )
            elif mat["type"] in {
                "Bilinear",
                "Clough",
                "clough",
                "CloughHenry",
                "CloughDamage",
                "Clough_Damage",
                "Pinching",
                "pinching",
                "PinchingDamage",
                "Pinching_Damage",
                "pinchingDamage",
                "pinching_Damage",
            }:
                name = mat["type"]
                slots = (
                    3 if name == "Bilinear" else 4 if "damage" in name.lower() else 0
                )
                models = params.get("damage", [None] * slots)
                if len(models) != slots:
                    raise ValueError(
                        f"{name} damage list does not match the constructor slots"
                    )
                tags = []
                for model in models:
                    if model is None:
                        tags.append(0)
                        continue
                    tag = next(snap_damage_tags)
                    tags.append(tag)
                    values = list(model["parameters"])
                    name = model["model"]
                    if name == "NormalizedPeak":
                        values.append(
                            "plasticDefo"
                            if model["measure"] == "plastic"
                            else model["measure"]
                        )
                    elif name == "Kratzig":
                        values.extend([0, 0])
                    f.write(
                        f"damageModel {name} {tag} " + " ".join(map(str, values)) + "\n"
                    )
                args = [*params["values"], *tags]
                f.write(
                    f"uniaxialMaterial {mat['type']} {mat['id']} {_format_list(args)}\n"
                )
            elif mat["type"] == "SPSW02":
                values = params["values"]
                count = len(values)
                if count not in {12, 14}:
                    raise ValueError(
                        "SPSW02 expects twelve geometry or fourteen direct properties"
                    )
                end = count - 6
                flag = "-geom" if count == 12 else "-params"
                args = [
                    *values[:2],
                    flag,
                    *values[2:end],
                    "-R",
                    values[end],
                    "-Damage",
                    *values[end + 1 :],
                ]
                f.write(f"uniaxialMaterial SPSW02 {mat['id']} {_format_list(args)}\n")
            elif mat["type"] == "Steel02":
                fy = params["Fy"]
                E0 = params["E0"]
                b = params["b"]
                has_r = all(k in params for k in ("R0", "cR1", "cR2"))
                has_r_any = any(k in params for k in ("R0", "cR1", "cR2"))
                has_a = all(k in params for k in ("a1", "a2", "a3", "a4"))
                has_a_any = any(k in params for k in ("a1", "a2", "a3", "a4"))
                has_siginit = "sigInit" in params
                if has_r_any and not has_r:
                    raise ValueError("Steel02 requires R0, cR1, cR2 together")
                if has_a_any and not has_a:
                    raise ValueError("Steel02 requires a1, a2, a3, a4 together")
                if has_a and not has_r:
                    raise ValueError("Steel02 a1-a4 require R0/cR1/cR2")
                if has_siginit and not has_a:
                    raise ValueError("Steel02 sigInit requires a1-a4 and R0/cR1/cR2")
                if has_siginit:
                    f.write(
                        "uniaxialMaterial Steel02 "
                        f"{mat['id']} {fy} {E0} {b} "
                        f"{params['R0']} {params['cR1']} {params['cR2']} "
                        f"{params['a1']} {params['a2']} {params['a3']} {params['a4']} "
                        f"{params['sigInit']}\n"
                    )
                elif has_a:
                    f.write(
                        "uniaxialMaterial Steel02 "
                        f"{mat['id']} {fy} {E0} {b} "
                        f"{params['R0']} {params['cR1']} {params['cR2']} "
                        f"{params['a1']} {params['a2']} {params['a3']} {params['a4']}\n"
                    )
                elif has_r:
                    f.write(
                        "uniaxialMaterial Steel02 "
                        f"{mat['id']} {fy} {E0} {b} "
                        f"{params['R0']} {params['cR1']} {params['cR2']}\n"
                    )
                else:
                    f.write(f"uniaxialMaterial Steel02 {mat['id']} {fy} {E0} {b}\n")
            elif mat["type"] == "SteelMPF":
                required = ("fyp", "fyn", "E0", "bp", "bn", "R0", "cR1", "cR2")
                optional = {"a1": 0.0, "a2": 1.0, "a3": 0.0, "a4": 1.0}
                values = [params[key] for key in required]
                if any(key in params for key in optional):
                    values.extend(
                        params.get(key, default) for key, default in optional.items()
                    )
                f.write(
                    f"uniaxialMaterial SteelMPF {mat['id']} {_format_list(values)}\n"
                )
            elif mat["type"] == "FSAM":
                values = [
                    params[key]
                    for key in (
                        "rho",
                        "steel_x",
                        "steel_y",
                        "concrete",
                        "rho_x",
                        "rho_y",
                        "friction",
                        "dowel",
                    )
                ]
                f.write(f"nDMaterial FSAM {mat['id']} {_format_list(values)}\n")
            elif mat["type"] == "ConcreteCM":
                required = (
                    "fpcc",
                    "epcc",
                    "Ec",
                    "rc",
                    "xcrn",
                    "ft",
                    "et",
                    "rt",
                    "xcrp",
                )
                values = _format_list(params[key] for key in required)
                gap = int(params.get("gap_close", 0))
                monotonic = int(params.get("monotonic", 0))
                if gap and monotonic:
                    raise ValueError(
                        "OpenSees ConcreteCM accepts either monotonic mode or -GapClose"
                    )
                if gap:
                    values += f" -GapClose {gap}"
                if monotonic:
                    values += f" {monotonic}"
                f.write(f"uniaxialMaterial ConcreteCM {mat['id']} {values}\n")
            elif mat["type"] == "Concrete01":
                fpc = params["fpc"]
                epsc0 = params["epsc0"]
                fpcu = params["fpcu"]
                epscu = params["epscu"]
                f.write(
                    f"uniaxialMaterial Concrete01 {mat['id']} {fpc} {epsc0} {fpcu} {epscu}\n"
                )
            elif mat["type"] == "Concrete02":
                fpc = params["fpc"]
                epsc0 = params["epsc0"]
                fpcu = params["fpcu"]
                epscu = params["epscu"]
                has_rat = "rat" in params
                has_ft = "ft" in params
                has_ets = "Ets" in params
                if has_rat != has_ft or has_rat != has_ets:
                    raise ValueError("Concrete02 requires rat, ft, Ets together")
                if has_rat:
                    f.write(
                        "uniaxialMaterial Concrete02 "
                        f"{mat['id']} {fpc} {epsc0} {fpcu} {epscu} "
                        f"{params['rat']} {params['ft']} {params['Ets']}\n"
                    )
                else:
                    f.write(
                        f"uniaxialMaterial Concrete02 {mat['id']} {fpc} {epsc0} {fpcu} {epscu}\n"
                    )
            elif mat["type"] in {
                "Bilin",
                "Steel02Fatigue",
                "Bilin02",
                "Hysteretic",
                "ModIMKPinching",
                "ModIMKPeakOriented",
            }:
                values = " ".join(map(str, params["values"]))
                f.write(f"uniaxialMaterial {mat['type']} {mat['id']} {values}\n")
            elif mat["type"] == "Continuum":
                f.write(
                    f"uniaxialMaterial Continuum {mat['id']} {params['material']}\n"
                )
            elif mat["type"] == "Fatigue":
                options = "".join(
                    f" -{key} {params[key]}"
                    for key in ("Dmax", "E0", "m", "min", "max")
                    if key in params
                )
                f.write(
                    f"uniaxialMaterial Fatigue {mat['id']} {params['material']}{options}\n"
                )
            elif mat["type"] == "Viscous":
                min_vel = f" {params['minVel']}" if "minVel" in params else ""
                f.write(
                    f"uniaxialMaterial Viscous {mat['id']} {params['C']} "
                    f"{params.get('alpha', 1.0)}{min_vel}\n"
                )
            elif mat["type"] == "ViscousDamper":
                K = params["K"]
                C = params["C"]
                alpha = params.get("alpha", params.get("Alpha", 1.0))
                if any(key in params for key in ("NM", "RelTol", "AbsTol", "MaxHalf")):
                    lgap = params.get("LGap", 0.0)
                    nm = params.get("NM", 1.0)
                    reltol = params.get("RelTol", 1.0e-6)
                    abstol = params.get("AbsTol", 1.0e-10)
                    maxhalf = params.get("MaxHalf", 15.0)
                    f.write(
                        f"uniaxialMaterial ViscousDamper {mat['id']} {K} {C} {alpha} "
                        f"{lgap} {nm} {reltol} {abstol} {maxhalf}\n"
                    )
                elif "LGap" in params:
                    f.write(
                        f"uniaxialMaterial ViscousDamper {mat['id']} {K} {C} {alpha} {params['LGap']}\n"
                    )
                else:
                    f.write(
                        f"uniaxialMaterial ViscousDamper {mat['id']} {K} {C} {alpha}\n"
                    )
            elif mat["type"] == "InitialStateAnalysisWrapper":
                f.write(
                    f"nDMaterial InitialStateAnalysisWrapper {mat['id']} "
                    f"{params['material']} {params.get('nd', 2)}\n"
                )
            elif mat["type"] in {
                "PressureDependMultiYield",
                "PressureDependMultiYield02",
            }:
                variant_02 = mat["type"].endswith("02")
                prefix = (
                    ("nd", 2),
                    ("rho", 0.0),
                    ("G", 0.0),
                    ("K", 0.0),
                    ("friction_angle", 0.0),
                    ("peak_shear_strain", 0.0),
                    ("reference_pressure", 100.0),
                    ("pressure_exponent", 0.0),
                    ("phase_angle", 0.0),
                    ("contraction", 0.0),
                )
                if variant_02:
                    prefix += (
                        ("contraction3", 0.0),
                        ("dilate1", 0.0),
                        ("dilate3", 0.0),
                    )
                    suffix = (
                        ("contraction2", 5.0),
                        ("dilate2", 3.0),
                        ("liquefy1", 1.0),
                        ("liquefy2", 0.0),
                    )
                else:
                    prefix += (
                        ("dilate1", 0.0),
                        ("dilate2", 0.0),
                        ("liquefy_pressure", 0.0),
                        ("liquefy_size", 0.0),
                        ("liquefy_translation", 0.0),
                    )
                    suffix = ()
                suffix += (
                    ("void_ratio", 0.6),
                    ("vol_limit1", 0.9),
                    ("vol_limit2", 0.02),
                    ("vol_limit3", 0.7),
                    ("atmospheric_pressure", 101.0),
                    ("cohesion", 0.1 if variant_02 else 0.3),
                    ("hv", 0.0),
                    ("pv", 1.0),
                )
                values = [params.get(key, default) for key, default in prefix]
                curve = params.get("reduction_curve", [])
                if len(curve) % 2:
                    raise ValueError("soil reduction curves require pairs of values")
                values.append(
                    -(len(curve) // 2) if curve else params.get("yield_surfaces", 20)
                )
                values.extend(curve)
                values.extend(params.get(key, default) for key, default in suffix)
                f.write(
                    f"nDMaterial {mat['type']} {mat['id']} {_format_list(values)}\n"
                )
            elif mat["type"] == "Simplified3DJ2":
                values = _format_list(
                    [params[key] for key in ("G", "K", "sig0", "H_kin", "H_iso")]
                )
                f.write(f"nDMaterial Simplified3DJ2 {mat['id']} {values}\n")
            elif mat["type"] == "FluidSolidPorous":
                values = [params[name] for name in ("nd", "material", "bulkModulus")]
                if "atmPressure" in params:
                    values.append(params["atmPressure"])
                f.write(
                    f"nDMaterial FluidSolidPorous {mat['id']} {' '.join(map(str, values))}\n"
                )
            elif mat["type"] == "ElasticIsotropic":
                E = params["E"]
                nu = params["nu"]
                rho = params.get("rho", 0.0)
                f.write(f"nDMaterial ElasticIsotropic {mat['id']} {E} {nu} {rho}\n")
            elif mat["type"] == "ASDConcrete3D":
                words = [
                    "nDMaterial",
                    "ASDConcrete3D",
                    str(mat["id"]),
                    str(params["E"]),
                    str(params["nu"]),
                ]
                for key in ("fc", "ft", "rho", "Kc", "eta", "cdf", "implexAlpha"):
                    if key in params:
                        words.extend([f"-{key}", str(params[key])])
                for key in ("Te", "Ts", "Td", "Ce", "Cs", "Cd"):
                    if key in params:
                        words.extend(
                            [f"-{key}", "{" + " ".join(map(str, params[key])) + "}"]
                        )
                for key in ("tangent", "implex"):
                    if params.get(key):
                        words.append(f"-{key}")
                if "lch_ref" in params:
                    words.extend(["-autoRegularization", str(params["lch_ref"])])
                if "nct" in params or "ncc" in params:
                    words.extend(
                        [
                            "-crackPlanes",
                            str(params.get("nct", 0)),
                            str(params.get("ncc", 0)),
                            str(params.get("smoothingAngle", 45)),
                        ]
                    )
                if (
                    "implexErrorTolerance" in params
                    or "implexTimeReductionLimit" in params
                ):
                    words.extend(
                        [
                            "-implexControl",
                            str(params.get("implexErrorTolerance", 0.05)),
                            str(params.get("implexTimeReductionLimit", 0.01)),
                        ]
                    )
                f.write(" ".join(words) + "\n")
            elif mat["type"] in {
                "PlasticDamageConcrete3d",
                "PlasticDamageConcretePlaneStress",
            }:
                keys = ("E", "nu", "ft", "fc")
                values = [params[key] for key in keys]
                values.extend(
                    params.get(key, default)
                    for key, default in (
                        ("beta", 0.6),
                        ("Ap", 0.5),
                        ("An", 2.0),
                        ("Bn", 0.75),
                    )
                )
                f.write(
                    f"nDMaterial {mat['type']} {mat['id']} {' '.join(map(str, values))}\n"
                )
            elif mat["type"] in {"J2Plasticity", "J2PlasticityThermal", "J2Thermal"}:
                params = mat["params"]
                values = " ".join(
                    str(params[key])
                    for key in ("K", "G", "sig0", "sigInf", "delta", "H")
                )
                f.write(
                    f"nDMaterial {mat['type']} {mat['id']} {values} {params.get('eta', 0)}\n"
                )
            elif mat["type"] == "FluidSolidPorous":
                values = [
                    params["nd"],
                    params["material"],
                    params["bulkModulus"],
                    porous_atmospheric,
                ]
                f.write(
                    f"nDMaterial FluidSolidPorous {mat['id']} {_format_list(values)}\n"
                )
            elif mat["type"] == "CycLiqCP":
                keys = (
                    "G0",
                    "kappa",
                    "h",
                    "Mfc",
                    "dre1",
                    "Mdc",
                    "dre2",
                    "rdr",
                    "eta",
                    "dir",
                    "ein",
                )
                values = _format_list(
                    [params[key] for key in keys] + [params.get("rho", 0.0)]
                )
                f.write(f"nDMaterial CycLiqCP {mat['id']} {values}\n")
            elif mat["type"] == "CycLiqCPSP":
                keys = (
                    "G0",
                    "kappa",
                    "h",
                    "Mfc",
                    "dre1",
                    "dre2",
                    "rdr",
                    "eta",
                    "dir",
                    "lamdac",
                    "ksi",
                    "e0",
                    "nb",
                    "nd",
                    "ein",
                )
                values = _format_list(
                    [params[key] for key in keys] + [params.get("rho", 0.0)]
                )
                f.write(f"nDMaterial CycLiqCPSP {mat['id']} {values}\n")
            elif mat["type"] == "PressureDependentElastic3D":
                values = [
                    params["E"],
                    params["nu"],
                    params.get("rho", 0.0),
                    params.get("pressure_exponent", 0.6),
                    params.get("reference_pressure", 100.0),
                    params.get("cutoff_pressure", 0.5),
                ]
                f.write(
                    f"nDMaterial PressureDependentElastic3D {mat['id']} {_format_list(values)}\n"
                )
            elif mat["type"] == "J2CyclicBoundingSurface":
                keys = ("G", "K", "su", "rho", "h", "m", "h0", "chi", "beta")
                values = _format_list([params[key] for key in keys])
                f.write(f"nDMaterial J2CyclicBoundingSurface {mat['id']} {values}\n")
            elif mat["type"] == "BoundingCamClay":
                keys = ("rho", "C", "bulk", "OCR", "mu_o", "alpha", "lambda", "h", "m")
                values = _format_list([params[key] for key in keys])
                f.write(f"nDMaterial BoundingCamClay {mat['id']} {values}\n")
            elif mat["type"] in {"PressureIndependMultiYield", "MultiYieldSurfaceClay"}:
                values = [
                    params.get("nd", 2),
                    params.get("rho", 0.0),
                    params["G"],
                    params["K"],
                    params.get("cohesion", 0.0),
                    params["peak_shear_strain"],
                    params.get("friction_angle", 0.0),
                    params.get("reference_pressure", 100.0),
                    params.get("pressure_exponent", 0.0),
                ]
                curve = params.get("reduction_curve", [])
                values.append(
                    -(len(curve) // 2) if curve else params.get("yield_surfaces", 20)
                )
                f.write(
                    f"nDMaterial {mat['type']} {mat['id']} {_format_list(values + curve)}\n"
                )
            elif mat["type"] in {
                "PressureDependMultiYield",
                "PressureDependMultiYield02",
            }:
                variant_02 = mat["type"].endswith("02")
                common = (
                    "rho",
                    "G",
                    "K",
                    "friction_angle",
                    "peak_shear_strain",
                    "reference_pressure",
                    "pressure_exponent",
                    "phase_angle",
                    "contraction",
                )
                required = (
                    ("contraction3", "dilate1", "dilate3")
                    if variant_02
                    else (
                        "dilate1",
                        "dilate2",
                        "liquefy_pressure",
                        "liquefy_size",
                        "liquefy_translation",
                    )
                )
                values = [params.get("nd", 2)]
                values.extend(
                    params.get(key, 100.0 if key == "reference_pressure" else 0.0)
                    for key in common + required
                )
                curve = params.get("reduction_curve", [])
                values.append(
                    -(len(curve) // 2) if curve else params.get("yield_surfaces", 20)
                )
                values.extend(curve)
                optional = (
                    (
                        ("contraction2", 5.0),
                        ("dilate2", 3.0),
                        ("liquefy1", 1.0),
                        ("liquefy2", 0.0),
                    )
                    if variant_02
                    else ()
                )
                optional += (
                    ("void_ratio", 0.6),
                    ("vol_limit1", 0.9),
                    ("vol_limit2", 0.02),
                    ("vol_limit3", 0.7),
                    ("atmospheric_pressure", 101.0),
                    ("cohesion", 0.1 if variant_02 else 0.3),
                    ("hv", 0.0),
                    ("pv", 1.0),
                )
                values.extend(params.get(name, default) for name, default in optional)
                f.write(
                    f"nDMaterial {mat['type']} {mat['id']} {_format_list(values)}\n"
                )
            elif mat["type"] == "PressureDependMultiYield03":
                keys = (
                    "nd",
                    "rho",
                    "G",
                    "K",
                    "friction_angle",
                    "peak_shear_strain",
                    "reference_pressure",
                    "pressure_exponent",
                    "phase_angle",
                    "stress_path",
                    "contraction",
                    "contraction2",
                    "contraction3",
                    "contraction4",
                    "contraction5",
                    "dilate1",
                    "dilate2",
                    "dilate3",
                )
                values = [params[key] for key in keys]
                values[0] = int(values[0])
                curve = params.get("reduction_curve", [])
                values.append(
                    -len(curve) // 2 if curve else int(params.get("yield_surfaces", 20))
                )
                values.extend(curve)
                values.extend(
                    params.get(key, default)
                    for key, default in (
                        ("liquefy1", 1.0),
                        ("liquefy2", 0.0),
                        ("atmospheric_pressure", 101.0),
                        ("cohesion", 1.73),
                    )
                )
                f.write(
                    f"nDMaterial {mat['type']} {mat['id']} {_format_list(values)}\n"
                )
            elif mat["type"] in {
                "PM4Sand",
                "PM4Silt",
                "ManzariDafalias",
                "ManzariDafaliasRO",
                "SAniSandMS",
                "stressDensity",
                "StressDensity",
            }:
                values = list(params["values"])
                if mat["type"] in {"ManzariDafalias", "SAniSandMS"}:
                    optional = 19 if mat["type"] == "SAniSandMS" else 18
                    for index in range(optional, min(optional + 3, len(values))):
                        values[index] = int(values[index])
                f.write(
                    f"nDMaterial {mat['type']} {mat['id']} {_format_list(values)}\n"
                )
            elif mat["type"] in {
                "ConcreteMcftNonLinear5",
                "ConcreteMcftNonlinear5",
                "ConcreteMcftNonLinear7",
                "ConcreteMcftNonlinear7",
            }:
                values = [
                    params[key]
                    for key in (
                        "fcu",
                        "ecu",
                        "Ec",
                        "fcr",
                        "Esv",
                        "fyv",
                        "alphaV",
                        "RoV",
                    )
                ]
                f.write(
                    f"nDMaterial {mat['type']} {mat['id']} {_format_list(values)}\n"
                )
            elif mat["type"] in {
                "ReinforcedConcretePlaneStress",
                "ReinforceConcretePlaneStress",
                "FAReinforcedConcretePlaneStress",
                "FAReinforceConcretePlaneStress",
                "RAFourSteelRCPlaneStress",
                "FAFourSteelRCPlaneStress",
                "PrestressedConcretePlaneStress",
                "FAPrestressedConcretePlaneStress",
                "RAFourSteelPCPlaneStress",
                "FAFourSteelPCPlaneStress",
            }:
                kind = mat["type"]
                four = "FourSteel" in kind
                prestressed = "Prestressed" in kind or "SteelPC" in kind
                indices = range(1, 5 if four else 3)
                values = [
                    params.get("rho", 0.0),
                    *(int(params[f"steel{i}"]) for i in indices),
                    int(params["concrete1"]),
                    int(params["concrete2"]),
                ]
                if kind == "PrestressedConcretePlaneStress":
                    values.extend([0, 0])
                values.extend(params[f"angle{i}"] for i in indices)
                values.extend(params[f"ratio{i}"] for i in indices)
                if prestressed:
                    values.append(params["pstrain1"])
                    if four:
                        values.append(params["pstrain2"])
                    values.extend(params[name] for name in ("fpc", "fy1", "fy2"))
                else:
                    values.extend(params[name] for name in ("fpc", "fy"))
                values.extend(params[name] for name in ("E0", "epsc0"))
                f.write(f"nDMaterial {kind} {mat['id']} {_format_list(values)}\n")
            elif mat["type"] == "VonPapaDamage":
                f.write(
                    f"nDMaterial VonPapaDamage {mat['id']} {_format_list(params['values'])}\n"
                )
            elif mat["type"] in {"MultiaxialCyclicPlasticity", "MCP"}:
                values = [
                    params.get("rho", 0.0),
                    *(
                        params[name]
                        for name in ("K", "G", "Su", "Ho", "h", "m", "beta", "K0")
                    ),
                    params.get("eta", 0.0),
                ]
                f.write(f"nDMaterial MCP {mat['id']} {_format_list(values)}\n")
            elif mat["type"] in {"ASDPlasticMaterial3D", "ASDPlasticMaterial"}:
                yield_type = params.get(
                    "yield_function",
                    "MohrCoulomb_YF"
                    if "MC_phi" in params
                    else (
                        "DruckerPrager_YF"
                        if "DP_xi_c" in params or "DP_eta" in params
                        else "VonMises_YF"
                    ),
                )
                mohr_yield = yield_type == "MohrCoulomb_YF"
                dp_yield = yield_type == "DruckerPrager_YF"
                flow_type = params.get(
                    "plastic_flow",
                    "DruckerPrager_PF"
                    if "DP_etabar" in params
                    else ("MohrCoulomb_PF" if mohr_yield else "VonMises_PF"),
                )
                mohr_flow = flow_type == "MohrCoulomb_PF"
                dp_flow = flow_type == "DruckerPrager_PF"
                if yield_type not in {
                    "MohrCoulomb_YF",
                    "DruckerPrager_YF",
                    "VonMises_YF",
                }:
                    raise ValueError(
                        f"Unsupported ASDPlasticMaterial3D yield function {yield_type}"
                    )
                if flow_type not in {
                    "MohrCoulomb_PF",
                    "DruckerPrager_PF",
                    "VonMises_PF",
                }:
                    raise ValueError(
                        f"Unsupported ASDPlasticMaterial3D plastic flow {flow_type}"
                    )
                null = "NullHardeningTensorFunction"
                linear = "TensorLinearHardeningFunction"
                af = "ArmstrongFrederickHardeningFunction"
                default = af if "AF_ha" in params or "AF_cr" in params else linear
                yield_policy = params.get(
                    "yield_backstress", null if mohr_yield else default
                )
                flow_policy = params.get(
                    "flow_backstress",
                    null
                    if mohr_flow
                    else (default if dp_flow and mohr_yield else yield_policy),
                )
                if (
                    yield_policy not in {null, linear, af}
                    or flow_policy not in {null, linear, af}
                    or (yield_policy == null) != mohr_yield
                    or (mohr_flow and flow_policy != null)
                    or (dp_flow and flow_policy == null)
                ):
                    raise ValueError(
                        "Unsupported ASDPlasticMaterial3D backstress policies"
                    )
                spec = f"BackStress({yield_policy}):"
                internal = ""
                if not mohr_yield:
                    scalar = "DP_cohesion" if dp_yield else "YieldStress"
                    spec += f"{scalar}(ScalarLinearHardeningFunction):"
                    initial = params.get(scalar, 0.0) if dp_yield else params[scalar]
                    internal += f"{scalar} {initial} "
                if flow_policy != yield_policy:
                    spec += f"BackStress({flow_policy}):"
                if dp_flow and not dp_yield:
                    spec += "DP_cohesion(ScalarLinearHardeningFunction):"
                    internal += f"DP_cohesion {params.get('DP_cohesion', 0.0)} "
                model = []
                if linear in {yield_policy, flow_policy}:
                    model.append("TensorLinearHardeningParameter")
                if af in {yield_policy, flow_policy}:
                    model.extend(("AF_ha", "AF_cr"))
                if dp_yield:
                    model.extend(("DP_xi_c", "DP_eta"))
                if dp_flow:
                    model.append("DP_etabar")
                if mohr_yield or mohr_flow:
                    model.extend(("MC_phi", "MC_c", "MC_ds"))
                if mohr_flow:
                    model.append("MC_psi")
                model_params = " ".join(
                    f"{key} {params.get(key, 0.0)}" for key in model
                )
                backstress = _format_list(params.get("BackStress", [0.0] * 6))
                method = params.get(
                    "integration_method",
                    "Forward_Euler"
                    if params.get("forward_euler", 0)
                    else "Runge_Kutta_45_Error_Control",
                )
                return_mode = {
                    0: "Disabled",
                    1: "One_Step_Return",
                    2: "Iterative_Return",
                }[params.get("return_to_yield_surface", 1)]
                f.write(
                    f"nDMaterial ASDPlasticMaterial3D {mat['id']} "
                    f"{yield_type} {flow_type} LinearIsotropic3D_EL "
                    f"{{{spec}}} "
                    f"Begin_Internal_Variables BackStress {backstress} "
                    f"{internal}End_Internal_Variables "
                    "Begin_Model_Parameters "
                    f"YoungsModulus {params['YoungsModulus']} "
                    f"PoissonsRatio {params['PoissonsRatio']} "
                    f"MassDensity {params.get('rho', 0.0)} "
                    f"InitialP0 {params.get('InitialP0', 0.0)} {model_params} "
                    f"ScalarLinearHardeningParameter {params.get('ScalarLinearHardeningParameter', 0.0)} "
                    "End_Model_Parameters Begin_Integration_Options "
                    f"integration_method {method} tangent_type {params.get('tangent_type', 'Elastic')} "
                    f"return_to_yield_surface {return_mode} "
                    f"n_max_iterations {params.get('n_max_iterations', 100)} "
                    f"f_absolute_tol {params.get('f_absolute_tol', 1e-6)} "
                    f"stress_absolute_tol {params.get('stress_absolute_tol', 1e-6)} "
                    f"rk45_dT_min {params.get('rk45_dT_min', 0.01)} "
                    f"rk45_niter_max {params.get('rk45_niter_max', 110)} "
                    "End_Integration_Options\n"
                )
            elif mat["type"] == "CapPlasticity":
                values = [
                    int(params.get("ndm", 3)),
                    params.get("rho", 0.0),
                    params["G"],
                    params["K"],
                ]
                optional = {
                    "X": 1.1032e8,
                    "D": 4.6412e-10,
                    "W": 0.42,
                    "R": 4.43,
                    "lambda": 7.9979e6,
                    "theta": 0.11,
                    "beta": 6.3816e-8,
                    "alpha": 2.6614e7,
                    "T": -2.0684e6,
                    "tol": 1.0e-10,
                }
                if params.keys() & optional.keys():
                    values.extend(
                        params.get(key, default) for key, default in optional.items()
                    )
                f.write(
                    f"nDMaterial CapPlasticity {mat['id']} {_format_list(values)}\n"
                )
            elif mat["type"] in {"DruckerPrager", "DruckerPragerThermal"}:
                keys = (
                    "bulk",
                    "shear",
                    "yield_stress",
                    "friction",
                    "dilation",
                    "saturation",
                    "initial_hardening",
                    "saturation_rate",
                    "tension_rate",
                    "hardening",
                    "isotropic_fraction",
                )
                values = " ".join(str(params[key]) for key in keys)
                density = params.get("rho", 0.0)
                pressure = params.get("atmospheric_pressure", 101.0)
                f.write(
                    f"nDMaterial {mat['type']} {mat['id']} {values} {density} {pressure}\n"
                )
            elif mat["type"] == "ConcreteS":
                values = " ".join(
                    str(params[key]) for key in ("E", "nu", "fc", "ft", "Es")
                )
                f.write(f"nDMaterial ConcreteS {mat['id']} {values}\n")
            elif mat["type"] == "ElasticOrthotropic":
                keys = ("Ex", "Ey", "Ez", "vxy", "vyz", "vzx", "Gxy", "Gyz", "Gzx")
                values = " ".join(str(params[key]) for key in keys)
                f.write(
                    f"nDMaterial ElasticOrthotropic {mat['id']} {values} {params.get('rho', 0)}\n"
                )
            elif mat["type"] in {"BeamFiber", "BeamFiber2d"}:
                f.write(
                    f"nDMaterial {mat['type']} {mat['id']} {int(params['material'])}\n"
                )
            elif mat["type"] == "PlaneStress":
                f.write(
                    f"nDMaterial PlaneStress {mat['id']} {int(params['material'])}\n"
                )
            elif mat["type"] == "PlateFiber":
                material = int(params["material"])
                f.write(f"nDMaterial PlateFiber {mat['id']} {material}\n")
            elif mat["type"] == "PlateFromPlaneStress":
                material = params["material"]
                gmod = params["gmod"]
                f.write(
                    f"nDMaterial PlateFromPlaneStress {mat['id']} {material} {gmod}\n"
                )
            elif mat["type"] == "PlateRebar":
                material = params["material"]
                angle = params["angle"]
                f.write(f"nDMaterial PlateRebar {mat['id']} {material} {angle}\n")
            else:
                raise ValueError(f"unsupported material type: {mat['type']}")

        # Reconstruct both torsion responses from the flattened beam section.
        # Sliced models may contain only the resulting section and its fibers.
        emitted_sections = []
        next_section_tag = max(sections, default=0) + 1
        next_material_tag = max(materials, default=0) + 1
        for sec in sections.values():
            params = sec["params"]
            added = params.get("added_torsional_rigidity", 0.0)
            if added > 0.0:
                f.write(f"uniaxialMaterial Elastic {next_material_tag} {added}\n")
                materials[next_material_tag] = {
                    "id": next_material_tag,
                    "type": "Elastic",
                    "params": {"E": added},
                }
                emitted_sections.append(
                    {
                        **sec,
                        "id": next_section_tag,
                        "params": {
                            **params,
                            "G": params["base_torsional_rigidity"],
                            "J": 1.0,
                        },
                    }
                )
                emitted_sections.append(
                    {
                        "id": sec["id"],
                        "type": "AggregatorSection3d",
                        "params": {
                            "torsion_material": next_material_tag,
                            "base_section": next_section_tag,
                        },
                    }
                )
                next_section_tag += 1
                next_material_tag += 1
            else:
                emitted_sections.append(sec)
        for sec in emitted_sections:
            params = sec["params"]
            if sec["type"] == "ElasticSection2d":
                E = params["E"]
                A = params["A"]
                I = params["I"]
                shear = ""
                if params.get("shear_rigidity_y", 0.0) != 0.0:
                    G = params.get("G", 1.0)
                    shear = f" {G} {params['shear_rigidity_y'] / (G * A)}"
                f.write(f"section Elastic {sec['id']} {E} {A} {I}{shear}\n")
            elif sec["type"] == "ElasticSection3d":
                E = params["E"]
                A = params["A"]
                Iz = params["Iz"]
                Iy = params["Iy"]
                G = params["G"]
                J = params["J"]
                shear = ""
                if "shear_rigidity_y" in params and "shear_rigidity_z" in params:
                    shear = (
                        f" {params['shear_rigidity_y'] / (G * A)}"
                        f" {params['shear_rigidity_z'] / (G * A)}"
                    )
                f.write(
                    f"section Elastic {sec['id']} {E} {A} {Iz} {Iy} {G} {J}{shear}\n"
                )
            elif sec["type"] == "PlateFiber":
                material = int(params["material"])
                h = float(params["h"])
                integration = params.get("integration", "Lobatto")
                f.write(
                    f"section PlateFiber {sec['id']} {material} {h} {integration}\n"
                )
            elif sec["type"] == "ElasticMembranePlateSection":
                E = params["E"]
                nu = params["nu"]
                h = params["h"]
                rho = params.get("rho", 0.0)
                plate_mod = f" {params['Ep_mod']}" if "Ep_mod" in params else ""
                f.write(
                    f"section ElasticMembranePlateSection {sec['id']} {E} {nu} {h} {rho}{plate_mod}\n"
                )
            elif sec["type"] == "LayeredShellSection":
                layers = params.get("layers", [])
                if len(layers) < 1:
                    raise ValueError("LayeredShellSection requires at least one layer")
                tokens = [f"section LayeredShell {sec['id']} {len(layers)}"]
                for layer in layers:
                    tokens.append(str(layer["material"]))
                    tokens.append(str(layer["thickness"]))
                f.write(" ".join(tokens) + "\n")
            elif sec["type"] in ("AggregatorSection2d", "AggregatorSection3d"):
                sec_type = sec["type"]
                response_order = (
                    ("axial_material", "P"),
                    ("flexural_material", "Mz"),
                    ("moment_y_material", "My"),
                    ("torsion_material", "T"),
                    ("shear_y_material", "Vy"),
                    ("shear_z_material", "Vz"),
                )
                tokens = []
                for material_key, response_name in response_order:
                    material_id = int(params.get(material_key, -1))
                    if material_id < 0:
                        continue
                    if material_id not in materials:
                        raise ValueError(f"{sec_type} material {material_id} not found")
                    if materials[material_id]["type"] == "ElasticIsotropic":
                        raise ValueError(f"{sec_type} requires uniaxial materials")
                    tokens.extend((str(material_id), response_name))
                base_section = int(params.get("base_section", -1))
                if base_section >= 0:
                    tokens.extend(("-section", str(base_section)))
                if not tokens:
                    raise ValueError(
                        f"{sec_type} requires at least one uniaxial response"
                    )
                f.write(f"section Aggregator {sec['id']} {' '.join(tokens)}\n")
            elif sec["type"] == "Iso2spring":
                keys = ("tol", "k1", "Fy", "k2", "kv", "hb", "Pe")
                values = " ".join(str(params[key]) for key in keys)
                f.write(
                    f"section Iso2spring {sec['id']} {values} {params.get('Po', 0)}\n"
                )
            elif sec["type"] == "Elliptical2":
                keys = ("E1", "E2", "sigY1", "sigY2", "Hiso", "Hkin1", "Hkin2")
                values = " ".join(str(params[key]) for key in keys)
                codes = f"{params.get('code1', 'Mz')} {params.get('code2', 'Vy')}"
                f.write(f"section Elliptical2 {sec['id']} {values} {codes}\n")
            elif sec["type"] == "RCSection2d":
                keys = (
                    "core",
                    "cover_material",
                    "steel",
                    "h",
                    "b",
                    "cover",
                    "Atop",
                    "Abottom",
                    "Aside",
                )
                values = " ".join(str(params[key]) for key in keys)
                counts = f"{params.get('nfcore', 1)} {params.get('nfcover', 1)} {params.get('nfs', 2)}"
                f.write(f"section RCSection2d {sec['id']} {values} {counts}\n")
            elif sec["type"] == "WFSection2d":
                keys = ("material", "d", "tw", "bf", "tf", "nfdw", "nftf")
                values = " ".join(str(params[key]) for key in keys)
                counts = f" {params.get('nfbf', 1)} {params.get('nftw', 1)}"
                flags = f" -nd {params['alpha']}" if "alpha" in params else ""
                if "GJ" in params:
                    flags += f" -GJ {params['GJ']}"
                if params.get("warping"):
                    flags += " -warping"
                f.write(f"section WFSection2d {sec['id']} {values}{counts}{flags}\n")
            elif sec["type"] in (
                "FiberSection2d",
                "FiberSection3d",
                "NDFiberSection2d",
                "NDFiberSection3d",
            ):
                if params.get("mixed_sections"):
                    continue
                sec_type = sec["type"]
                patches = params.get("patches", [])
                layers = params.get("layers", [])
                fibers = params.get("fibers", [])
                if not patches and not layers and not fibers:
                    raise ValueError(
                        f"{sec_type} requires at least one patch, layer, or fiber"
                    )
                nd_fiber = sec_type.startswith("ND")
                if nd_fiber:
                    flags = " -noCentroid" if params.get("no_centroid") else ""
                    if sec_type.endswith("3d"):
                        flags += f" -GJ {params.get('GJ', 1.0)}"
                    f.group(f"section NDFiber {sec['id']}{flags}")
                elif sec_type == "FiberSection3d":
                    G = params.get("G", 0.0)
                    J = params.get("J", 0.0)
                    if G > 0.0 and J > 0.0:
                        f.group(f"section Fiber {sec['id']} -GJ {G * J}")
                    else:
                        f.group(f"section Fiber {sec['id']}")
                else:
                    kind = "FiberThermal" if params.get("thermal") else "Fiber"
                    f.group(f"section {kind} {sec['id']}")
                for patch in patches:
                    patch_type = patch.get("type")
                    if patch_type == "quad":
                        patch_type = "quadr"
                    mat = patch["material"]
                    if mat not in materials:
                        raise ValueError(f"{sec_type} patch material {mat} not found")
                    if not nd_fiber and materials[mat]["type"] == "ElasticIsotropic":
                        raise ValueError(
                            f"{sec_type} patch requires uniaxial material (not ElasticIsotropic)"
                        )
                    if patch_type == "circ":
                        n_circ = patch["num_subdiv_circ"]
                        n_rad = patch["num_subdiv_rad"]
                        if n_circ <= 0 or n_rad <= 0:
                            raise ValueError(
                                f"{sec_type} patch circ requires num_subdiv_circ and num_subdiv_rad > 0"
                            )
                        yc = patch["y_center"]
                        zc = patch["z_center"]
                        int_rad = patch["int_rad"]
                        ext_rad = patch["ext_rad"]
                        start_ang = patch.get("start_ang", 0.0)
                        end_ang = patch.get("end_ang", 360.0)
                        f.write(
                            "  patch circ "
                            f"{mat} {n_circ} {n_rad} "
                            f"{yc} {zc} {int_rad} {ext_rad} {start_ang} {end_ang}\n"
                        )
                        continue
                    ny = patch["num_subdiv_y"]
                    nz = patch["num_subdiv_z"]
                    if ny <= 0 or nz <= 0:
                        raise ValueError(
                            f"{sec_type} patch requires num_subdiv_y and num_subdiv_z > 0"
                        )
                    if patch_type == "rect":
                        yi = patch["y_i"]
                        zi = patch["z_i"]
                        yj = patch["y_j"]
                        zj = patch["z_j"]
                        f.write(f"  patch rect {mat} {ny} {nz} {yi} {zi} {yj} {zj}\n")
                    elif patch_type == "quadr":
                        yi = patch["y_i"]
                        zi = patch["z_i"]
                        yj = patch["y_j"]
                        zj = patch["z_j"]
                        yk = patch["y_k"]
                        zk = patch["z_k"]
                        yl = patch["y_l"]
                        zl = patch["z_l"]
                        f.write(
                            "  patch quadr "
                            f"{mat} {ny} {nz} "
                            f"{yi} {zi} {yj} {zj} {yk} {zk} {yl} {zl}\n"
                        )
                    else:
                        raise ValueError(
                            f"unsupported {sec_type} patch type: {patch_type}"
                        )
                for layer in layers:
                    layer_type = layer.get("type")
                    if layer_type not in ("straight", "circ"):
                        raise ValueError(
                            f"unsupported {sec_type} layer type: {layer_type}"
                        )
                    mat = layer["material"]
                    if mat not in materials:
                        raise ValueError(f"{sec_type} layer material {mat} not found")
                    if not nd_fiber and materials[mat]["type"] == "ElasticIsotropic":
                        raise ValueError(
                            f"{sec_type} layer requires uniaxial material (not ElasticIsotropic)"
                        )
                    num_bars = layer["num_bars"]
                    bar_area = layer["bar_area"]
                    if num_bars <= 0:
                        raise ValueError(
                            f"{sec_type} layer {layer_type} requires num_bars > 0"
                        )
                    if bar_area <= 0:
                        raise ValueError(
                            f"{sec_type} layer {layer_type} requires bar_area > 0"
                        )
                    if layer_type == "circ":
                        yc = layer["y_center"]
                        zc = layer["z_center"]
                        radius = layer["radius"]
                        if "start_ang" in layer and "end_ang" in layer:
                            f.write(
                                "  layer circ "
                                f"{mat} {num_bars} {bar_area} "
                                f"{yc} {zc} {radius} {layer['start_ang']} {layer['end_ang']}\n"
                            )
                        else:
                            f.write(
                                "  layer circ "
                                f"{mat} {num_bars} {bar_area} "
                                f"{yc} {zc} {radius}\n"
                            )
                    else:
                        y_start = layer["y_start"]
                        z_start = layer["z_start"]
                        y_end = layer["y_end"]
                        z_end = layer["z_end"]
                        f.write(
                            "  layer straight "
                            f"{mat} {num_bars} {bar_area} "
                            f"{y_start} {z_start} {y_end} {z_end}\n"
                        )
                for fiber in fibers:
                    mat = fiber["material"]
                    if mat not in materials:
                        raise ValueError(f"{sec_type} fiber material {mat} not found")
                    if not nd_fiber and materials[mat]["type"] == "ElasticIsotropic":
                        raise ValueError(
                            f"{sec_type} fiber requires uniaxial material (not ElasticIsotropic)"
                        )
                    area = fiber["area"]
                    if area <= 0:
                        raise ValueError(f"{sec_type} fiber area must be > 0")
                    f.call("fiber", fiber["y"], fiber["z"], area, mat, indent="  ")
                f.end_group()
            elif sec["type"] != "HingeRadauSection2d":
                raise ValueError(f"unsupported section type: {sec['type']}")

        # Geometric transformations shared by beam and pile toe elements
        transf_tags = {}
        next_tag = 1
        for elem in elements:
            if elem["type"] not in (
                "elasticBeamColumn2d",
                "elasticBeamColumn3d",
                "AxEqDispBeamColumn2d",
                "forceBeamColumn2d",
                "dispBeamColumn2d",
                "timoshenkoBeamColumn2d",
                "dispBeamColumnNL2d",
                "forceBeamColumn3d",
                "dispBeamColumn3d",
                "timoshenkoBeamColumn3d",
                "dispBeamColumnNL3d",
                "PileToe3D",
                "PileToe3d",
                "RockingBC",
                "BeamGT",
                "WheelRail",
                "componentElement2d",
                "componentElement",
            ):
                continue
            name = elem.get("geomTransf", "Linear")
            if elem["type"] in {"PileToe3D", "PileToe3d"}:
                vecxz = _element_vecxz({**elem, "nodes": elem["nodes"][1:]}, node_by_id)
                key = (name, vecxz)
            elif elem["type"] in (
                "elasticBeamColumn3d",
                "forceBeamColumn3d",
                "dispBeamColumn3d",
                "timoshenkoBeamColumn3d",
                "dispBeamColumnNL3d",
            ):
                vecxz = _element_vecxz(elem, node_by_id)
                key = (name, vecxz)
            elif (
                elem["type"] in {"componentElement2d", "componentElement"}
                and "joint_offsets" in elem
            ):
                key = (name, tuple(elem["joint_offsets"]))
            else:
                key = (name, None)
            if key not in transf_tags:
                transf_tags[key] = next_tag
                if key[1] is None:
                    f.write(f"geomTransf {name} {next_tag}\n")
                elif len(key[1]) == 4:
                    f.write(
                        f"geomTransf {name} {next_tag} -jntOffset {_format_list(key[1])}\n"
                    )
                else:
                    vx, vy, vz = key[1]
                    f.write(f"geomTransf {name} {next_tag} {vx} {vy} {vz}\n")
                next_tag += 1

        # Beam integrations (force/disp beam-column)
        integration_tags = {}
        next_int_tag = 1
        for elem in elements:
            elem_type = elem["type"]
            if elem_type not in (
                "forceBeamColumn2d",
                "dispBeamColumn2d",
                "timoshenkoBeamColumn2d",
                "dispBeamColumnNL2d",
                "forceBeamColumn3d",
                "dispBeamColumn3d",
                "timoshenkoBeamColumn3d",
                "dispBeamColumnNL3d",
            ):
                continue
            sec = sections[elem["section"]]
            if sec["type"] == "HingeRadauSection2d":
                continue
            is_3d = elem_type in (
                "forceBeamColumn3d",
                "dispBeamColumn3d",
                "timoshenkoBeamColumn3d",
                "dispBeamColumnNL3d",
            )
            if is_3d:
                if sec["type"] not in (
                    "ElasticSection3d",
                    "FiberSection3d",
                    "NDFiberSection3d",
                    "AggregatorSection3d",
                ):
                    raise ValueError(
                        f"{elem_type} requires ElasticSection3d, FiberSection3d, or AggregatorSection3d"
                    )
            elif sec["type"] not in (
                "FiberSection2d",
                "NDFiberSection2d",
                "WFSection2d",
                "RCSection2d",
                "ElasticSection2d",
                "AggregatorSection2d",
            ):
                raise ValueError(
                    f"{elem_type} requires FiberSection2d, ElasticSection2d, or AggregatorSection2d"
                )
            geom = elem.get("geomTransf", "Linear")
            if is_3d:
                if geom not in ("Linear", "PDelta", "Corotational"):
                    raise ValueError(
                        f"{elem_type} supports geomTransf Linear, PDelta, or Corotational"
                    )
            elif geom not in ("Linear", "PDelta", "Corotational"):
                raise ValueError(
                    f"{elem_type} supports geomTransf Linear, PDelta, or Corotational"
                )
            integration = elem.get("integration", "Lobatto")
            num_int_pts = int(elem.get("num_int_pts", 3))
            if integration != "Custom":
                _validate_beam_integration(elem_type, integration, num_int_pts)
            key = (integration, elem["section"], num_int_pts)
            if key in integration_tags:
                continue
            integration_tags[key] = next_int_tag
            tcl_rule = "NewtoCotes" if integration == "NewtonCotes" else integration
            if integration == "Custom":
                fields = sec["params"].get("mixed_quadrature_tcl")
                if not fields or fields[0] not in CUSTOM_BEAM_RULES:
                    raise ValueError("Custom integration requires mixed_quadrature_tcl")
                values = " ".join(format(float(field), ".17g") for field in fields[1:])
                f.write(f"beamIntegration {fields[0]} {next_int_tag} {values}\n")
                next_int_tag += 1
                continue
            point_sections = sec["params"].get("mixed_sections")
            if point_sections:
                if len(point_sections) != num_int_pts:
                    raise ValueError(
                        "mixedBeamColumn section count must match num_int_pts"
                    )
                arguments = " ".join(map(str, (num_int_pts, *point_sections)))
            else:
                arguments = f"{elem['section']} {num_int_pts}"
            f.write(f"beamIntegration {tcl_rule} {next_int_tag} {arguments}\n")
            next_int_tag += 1

        ts_tags = set(early_ts_tags)
        for ts in ts_list:
            if ts["tag"] not in early_ts_tags:
                _emit_time_series(f, ts, case_dir, data)
                ts_tags.add(ts["tag"])

        for damping in _normalize_dampings(data.get("dampings")):
            _emit_damping(f, damping)

        # Elements (elasticBeamColumn2d, truss, zeroLength, zeroLengthSection, twoNodeLink, fourNodeQuad/bbarQuad, shell)
        emitted_joint_damage = set()
        calibration_ids = set(calibrated_pinching)
        missing_columns = calibration_ids.difference(elem["id"] for elem in elements)
        if missing_columns:
            raise ValueError(
                f"unknown limit curve reference columns {sorted(missing_columns)}"
            )
        # The pinned command resolves the calibration column at construction.
        for elem in sorted(
            elements, key=lambda item: item["id"] not in calibration_ids
        ):
            if elem["id"] not in calibration_ids and calibrated_pinching:
                for commands in calibrated_pinching.values():
                    for command in commands:
                        f.write(command)
                calibrated_pinching.clear()
            if elem["type"] == "AxEqDispBeamColumn2d":
                n1, n2 = elem["nodes"]
                tag = transf_tags[(elem.get("geomTransf", "Linear"), None)]
                f.write(
                    f"element AxEqDispBeamColumn2d {elem['id']} {n1} {n2} "
                    f"{elem.get('num_int_pts', 3)} {elem['section']} {tag} {elem['axial_tolerance']} "
                    f"-integration {elem.get('integration', 'Legendre')} "
                    f"-iter {elem.get('axial_max_iters', 20)}\n"
                )
                continue
            if elem["type"] == "QuadBeamEmbedContact":
                values = [
                    elem["id"],
                    *elem["nodes"],
                    elem["radius"],
                    elem["mu"],
                    elem["Kn"],
                ]
                if "Kt" in elem:
                    values.append(elem["Kt"])
                f.write(
                    "element QuadBeamEmbedContact " + " ".join(map(str, values)) + "\n"
                )
                continue
            if elem["type"] == "ASDEmbeddedNodeElement":
                cmd = f"element ASDEmbeddedNodeElement {elem['id']} {_format_list(elem['nodes'])}"
                if elem.get("rot"):
                    cmd += " -rot"
                if elem.get("p"):
                    cmd += " -p"
                for key in ("K", "KP"):
                    if key in elem:
                        cmd += f" -{key} {elem[key]}"
                f.write(cmd + "\n")
                continue
            if elem["type"] in {"PileToe3D", "PileToe3d"}:
                name = elem.get("geomTransf", "Linear")
                vecxz = _element_vecxz({**elem, "nodes": elem["nodes"][1:]}, node_by_id)
                tf = transf_tags[(name, vecxz)]
                f.write(
                    f"element PileToe3D {elem['id']} {_format_list(elem['nodes'])} "
                    f"{elem['radius']} {elem['k']} {tf}\n"
                )
                continue
            if elem["type"] == "zeroLengthContactASDimplex":
                cmd = (
                    f"element zeroLengthContactASDimplex {elem['id']} {_format_list(elem['nodes'])} "
                    f"{elem['Kn']} {elem['Kt']} {elem['mu']}"
                )
                if "orient" in elem:
                    cmd += f" -orient {_format_list(elem['orient'])}"
                if "intType" in elem:
                    cmd += f" -intType {elem['intType']}"
                f.write(cmd + "\n")
                continue
            if elem["type"] in {"zeroLengthContactNTS2D", "zeroLengthInterface2D"}:
                secondary = elem["secondary_count"]
                primary = len(elem["nodes"]) - secondary
                dofs = ""
                if elem["type"] == "zeroLengthInterface2D":
                    dofs = f" -dof {elem['secondary_dof']} {elem['primary_dof']}"
                f.write(
                    f"element {elem['type']} {elem['id']} -sNdNum {secondary} "
                    f"-pNdNum {primary}{dofs} -Nodes {_format_list(elem['nodes'])} "
                    f"{elem['Kn']} {elem['Kt']} {elem['phi']}\n"
                )
                continue
            if elem["type"] in {"BeamEndContact3D", "BeamEndContact3Dp"}:
                beam, *secondary_and_multiplier = elem["nodes"]
                args = [
                    elem["id"],
                    beam,
                    elem["reference_node"],
                    *secondary_and_multiplier,
                    elem["radius"],
                ]
                if elem["type"] == "BeamEndContact3Dp":
                    args.append(elem["penalty"])
                else:
                    args.extend((elem["gap_tolerance"], elem["force_tolerance"]))
                args.append(elem.get("cFlag", 0))
                f.write(f"element {elem['type']} {_format_list(args)}\n")
                continue
            if elem["type"] == "zeroLengthRocking":
                arguments = [
                    elem["id"],
                    *elem["nodes"],
                    elem["kr"],
                    elem["radius"],
                    elem["theta0"],
                    elem["kappa"],
                ]
                for key in ("xi", "dTol", "vTol"):
                    if key in elem:
                        arguments.extend((f"-{key}", elem[key]))
                f.write(f"element zeroLengthRocking {_format_list(arguments)}\n")
                continue
            if elem["type"] == "zeroLengthImpact3D":
                arguments = [
                    elem["id"],
                    *elem["nodes"],
                    elem.get("direction", 0),
                    elem["initGap"],
                    elem["friction"],
                    elem["Kt"],
                    elem["Kn"],
                    elem["Kn2"],
                    elem["Delta_y"],
                    elem["cohesion"],
                ]
                f.write(f"element zeroLengthImpact3D {_format_list(arguments)}\n")
                continue
            if elem["type"] == "zeroLengthContact3D":
                nodes_text = _format_list(elem["nodes"])
                direction = elem.get("direction", 0)
                origin = (
                    " " + _format_list(elem["origin"])
                    if direction == 0 and "origin" in elem
                    else ""
                )
                f.write(
                    f"element zeroLengthContact3D {elem['id']} {nodes_text} "
                    f"{elem['Kn']} {elem['Kt']} {elem['friction']} {elem['cohesion']} {direction}{origin}\n"
                )
                continue
            if elem["type"] == "zeroLengthContact2D":
                nodes_text = _format_list(elem["nodes"])
                normal = _format_list(elem["normal"])
                f.write(
                    f"element zeroLengthContact2D {elem['id']} {nodes_text} "
                    f"{elem['Kn']} {elem['Kt']} {elem['friction']} -normal {normal}\n"
                )
                continue
            if elem["type"] in ("elasticBeamColumn2d", "elasticBeamColumn3d") and (
                params := sections[elem["section"]]["params"]
            ).get("timoshenko"):
                n1, n2 = elem["nodes"]
                is_3d = elem["type"] == "elasticBeamColumn3d"
                vecxz = _element_vecxz(elem, node_by_id) if is_3d else None
                transf = transf_tags[(elem.get("geomTransf", "Linear"), vecxz)]
                values = [params[key] for key in ("E", "G", "A")]
                values.extend(
                    params[key] for key in (("J", "Iy", "Iz") if is_3d else ("I",))
                )
                values.append(params["shear_rigidity_y"] / params["G"])
                if is_3d:
                    values.append(params["shear_rigidity_z"] / params["G"])
                properties = " ".join(map(str, values))
                nonlinear = (
                    " -geomNonlinear" if params.get("timoshenko_geom_nonlinear") else ""
                )
                f.write(
                    f"element ElasticTimoshenkoBeam {elem['id']} {n1} {n2} "
                    f"{properties} {transf}{_element_mass_option(elem)}{nonlinear}\n"
                )
            elif (
                elem["type"] == "forceBeamColumn2d"
                and elem.get("integration") == "HingeRadau"
            ):
                params = sections[elem["section"]]["params"]
                n1, n2 = elem["nodes"]
                transf = transf_tags[(elem.get("geomTransf", "Linear"), None)]
                f.write(
                    f"element beamWithHinges {elem['id']} {n1} {n2} "
                    f"{params['section_i']} {params['length_i']} "
                    f"{params['section_j']} {params['length_j']} "
                    f"{params['E']} {params['A']} {params['I']} {transf}"
                    f"{_element_mass_option(elem)} "
                    f"-iter {params.get('max_iters', 10)} {params.get('tol', 1.0e-10)}\n"
                )
            elif elem["type"] == "elasticBeamColumn2d":
                sec = sections[elem["section"]]
                if sec["type"] == "FiberSection2d":
                    raise ValueError(
                        "elasticBeamColumn2d with FiberSection2d requires "
                        "forceBeamColumn2d or dispBeamColumn2d"
                    )
                if sec["type"] != "ElasticSection2d":
                    raise ValueError("elasticBeamColumn2d requires ElasticSection2d")
                params = sec["params"]
                A = params["A"]
                E = params["E"]
                I = params["I"]
                n1, n2 = elem["nodes"]
                transf_tag = transf_tags[(elem.get("geomTransf", "Linear"), None)]
                f.write(
                    f"element elasticBeamColumn {elem['id']} {n1} {n2} {A} {E} {I} {transf_tag}"
                    f"{_element_mass_option(elem)}\n"
                )
            elif elem["type"] in (
                "forceBeamColumn2d",
                "dispBeamColumn2d",
                "timoshenkoBeamColumn2d",
                "dispBeamColumnNL2d",
                "forceBeamColumn3d",
                "dispBeamColumn3d",
                "timoshenkoBeamColumn3d",
                "dispBeamColumnNL3d",
            ):
                elem_type = elem["type"]
                sec = sections[elem["section"]]
                is_3d = elem_type in (
                    "forceBeamColumn3d",
                    "dispBeamColumn3d",
                    "timoshenkoBeamColumn3d",
                    "dispBeamColumnNL3d",
                )
                if is_3d:
                    if sec["type"] not in (
                        "ElasticSection3d",
                        "FiberSection3d",
                        "NDFiberSection3d",
                        "AggregatorSection3d",
                    ):
                        raise ValueError(
                            f"{elem_type} requires ElasticSection3d or FiberSection3d"
                        )
                elif sec["type"] not in (
                    "FiberSection2d",
                    "NDFiberSection2d",
                    "WFSection2d",
                    "RCSection2d",
                    "ElasticSection2d",
                    "AggregatorSection2d",
                ):
                    raise ValueError(
                        f"{elem_type} requires FiberSection2d, ElasticSection2d, or AggregatorSection2d"
                    )
                integration = elem.get("integration", "Lobatto")
                num_int_pts = int(elem.get("num_int_pts", 3))
                key = (integration, elem["section"], num_int_pts)
                if key not in integration_tags:
                    raise ValueError(f"{elem_type} integration definition missing")
                n1, n2 = elem["nodes"]
                if is_3d:
                    vecxz = _element_vecxz(elem, node_by_id)
                    transf_tag = transf_tags[(elem.get("geomTransf", "Linear"), vecxz)]
                else:
                    transf_tag = transf_tags[(elem.get("geomTransf", "Linear"), None)]
                int_tag = integration_tags[key]
                element_cmd = "forceBeamColumn"
                if elem_type in ("dispBeamColumn2d", "dispBeamColumn3d"):
                    element_cmd = (
                        "dispBeamColumnWithSensitivity"
                        if elem.get("with_sensitivity")
                        else "dispBeamColumn"
                    )
                if elem_type in ("timoshenkoBeamColumn2d", "timoshenkoBeamColumn3d"):
                    element_cmd = "timoshenkoBeamColumn"
                if elem_type in ("dispBeamColumnNL2d", "dispBeamColumnNL3d"):
                    if elem_type == "dispBeamColumnNL3d" and writer is TclWriter:
                        raise ValueError(
                            "Tcl selects ForceBeamColumn3d for spatial dispBeamColumnNL. "
                            "Use the OpenSeesPy exporter for this formulation."
                        )
                    element_cmd = "dispBeamColumnNL"
                if elem.get("thermal"):
                    element_cmd = (
                        "forceBeamColumnThermal"
                        if elem_type in ("forceBeamColumn2d", "forceBeamColumn3d")
                        else "dispBeamColumnThermal"
                    )
                if sec["params"].get("elastic_force"):
                    element_cmd = "elasticForceBeamColumn"
                if sec["params"].get("mixed_elastic") or sec["params"].get(
                    "mixed_fiber"
                ):
                    element_cmd = "mixedBeamColumn"
                if elem.get("cbdi"):
                    element_cmd = "forceBeamColumnCBDI"
                if elem.get("csbdi"):
                    element_cmd = "forceBeamColumnCSBDI"
                geometry_option = (
                    " -geomNonlinear"
                    if sec["params"].get("mixed_geom_nonlinear")
                    else ""
                )
                damping_option = ""
                if element_cmd == "mixedBeamColumn" and not elem.get(
                    "doRayleigh", True
                ):
                    damping_option = " -doRayleigh 0"
                f.write(
                    f"element {element_cmd} {elem['id']} {n1} {n2} {transf_tag} {int_tag}"
                    f"{_element_mass_option(elem)}{geometry_option}{damping_option}\n"
                )
            elif elem["type"] == "elasticBeamColumn3d":
                sec = sections[elem["section"]]
                n1, n2 = elem["nodes"]
                vecxz = _element_vecxz(elem, node_by_id)
                transf_tag = transf_tags[(elem.get("geomTransf", "Linear"), vecxz)]
                if sec["type"] == "ElasticSection3d":
                    params = sec["params"]
                    A = params["A"]
                    E = params["E"]
                    G = params["G"]
                    J = params["J"]
                    Iy = params["Iy"]
                    Iz = params["Iz"]
                    f.write(
                        "element elasticBeamColumn "
                        f"{elem['id']} {n1} {n2} {A} {E} {G} {J} {Iy} {Iz} {transf_tag}"
                        f"{_element_mass_option(elem)}\n"
                    )
                else:
                    f.write(
                        f"element elasticBeamColumn {elem['id']} {n1} {n2} {elem['section']} {transf_tag}"
                        f"{_element_mass_option(elem)}\n"
                    )
            elif elem["type"] in {"actuator", "corotActuator"}:
                flags = []
                if elem.get("udp"):
                    flags.append("-udp")
                if elem.get("doRayleigh"):
                    flags.append("-doRayleigh")
                if elem.get("rho"):
                    flags.extend(["-rho", elem["rho"]])
                output = [
                    "element",
                    elem["type"],
                    elem["id"],
                    *elem["nodes"],
                    elem["EA"],
                    elem["port"],
                    *flags,
                ]
                f.write(" ".join(map(str, output)) + "\n")
            elif elem["type"] in {"truss", "corotTruss"}:
                n1, n2 = elem["nodes"]
                area = elem["area"]
                mat_id = elem["material"]
                # OpenSees leaves a truss out of Rayleigh damping unless told otherwise.
                do_rayleigh = " -doRayleigh 1" if elem.get("doRayleigh") else ""
                f.write(
                    f"element {elem['type']} {elem['id']} {n1} {n2} {area} {mat_id}{do_rayleigh}\n"
                )
            elif elem["type"] == "CoupledZeroLength":
                values = [
                    elem["id"],
                    *elem["nodes"],
                    *elem["dirs"],
                    *elem["materials"],
                    int(elem.get("doRayleigh", False)),
                ]
                f.write(
                    "element CoupledZeroLength " + " ".join(map(str, values)) + "\n"
                )
            elif elem["type"] == "Joint3D":
                f.call(
                    "element",
                    "Joint3D",
                    elem["id"],
                    *elem["nodes"],
                    elem["center_node"],
                    *elem["joint_materials"],
                    elem.get("large_displacement", 0),
                )
                center_fixities = int(elem.get("center_fixities", 0))
                if center_fixities:
                    f.call(
                        "fix",
                        elem["center_node"],
                        *((center_fixities >> i) & 1 for i in range(9)),
                    )
            elif elem["type"] == "Inno3DPnPJoint":
                f.call(
                    "element",
                    elem["type"],
                    elem["id"],
                    *elem["nodes"],
                    *elem["joint_materials"],
                )
            elif elem["type"] == "RockingBC":
                f.call(
                    "element",
                    "RockingBC",
                    elem["id"],
                    *elem["nodes"],
                    elem.get("points", 9),
                    elem["E"],
                    elem["nu"],
                    elem["sy"],
                    elem["B"],
                    elem["width"],
                    elem["mu"],
                    "-convlim",
                    elem.get("convlim", 1.0e-14),
                    "-maxtries",
                    elem.get("maxtries", 100),
                    "-blevery",
                    elem.get("blevery", 1),
                )
            elif elem["type"] == "BeamGT":
                f.call(
                    "element",
                    "BeamGT",
                    elem["id"],
                    *elem["nodes"],
                    *elem["materials"],
                    elem["Lp1"],
                    elem["Lp2"],
                    elem["Lr"],
                    elem["fc"],
                )
            elif elem["type"] == "WheelRail":
                f.call(
                    "element",
                    "WheelRail",
                    elem["id"],
                    elem["travel_dt"],
                    elem["velocity"],
                    elem["initial_location"],
                    elem["nodes"][0],
                    elem["wheel_radius"],
                    elem["I"],
                    elem["E"],
                    elem["A"],
                    transf_tags[(elem.get("geomTransf", "Linear"), None)],
                    elem.get("stationary_steps", 0),
                    "-NodeList",
                    ListArgument(elem["nodes"][1:]),
                    "-DeltaYList",
                    ListArgument(elem["irregularities"]),
                    "-LocationList",
                    ListArgument(elem["profile_locations"]),
                )
            elif elem["type"] == "Joint2D":
                tags = elem.get("joint_damage_tags", [])
                for tag, args in elem.get("joint_damage_tcl", {}).items():
                    if tag not in emitted_joint_damage:
                        f.write("damageModel " + " ".join(args) + "\n")
                        emitted_joint_damage.add(tag)
                material_tags = elem["joint_materials"]
                if len(tags) == 1:
                    material_tags = material_tags[-1:]
                values = [
                    elem["id"],
                    *elem["nodes"],
                    elem["center_node"],
                    *material_tags,
                    elem.get("large_displacement", 0),
                ]
                if tags:
                    values.extend(["-damage", *tags])
                f.write("element Joint2D " + " ".join(map(str, values)) + "\n")
                if any(elem.get("center_fix", ())):
                    f.write(
                        f"fix {elem['center_node']} "
                        + " ".join(map(str, elem["center_fix"]))
                        + "\n"
                    )
            elif elem["type"] in {"MasonPan12", "MasonPan3D"}:
                values = [
                    elem["id"],
                    *elem["nodes"],
                    elem["central_material"],
                    elem["side_material"],
                    elem["thickness"],
                    elem["width_ratio"],
                    elem["central_fraction"],
                ]
                f.write(
                    "element " + elem["type"] + " " + " ".join(map(str, values)) + "\n"
                )
            elif elem["type"] == "beamColumnJoint":
                values = [elem["id"], *elem["nodes"], *elem["joint_materials"]]
                if "height_factor" in elem or "width_factor" in elem:
                    values.extend(
                        (elem.get("height_factor", 1), elem.get("width_factor", 1))
                    )
                f.write("element beamColumnJoint " + " ".join(map(str, values)) + "\n")
            elif elem["type"] == "TPB1D":
                values = [elem["id"], *elem["nodes"], elem["direction"]]
                for key in (
                    "friction_coefficients",
                    "radii",
                    "heights",
                    "outside_diameters",
                    "inside_diameters",
                ):
                    values.extend(elem[key])
                values.append(elem["weight"])
                f.write(f"element TPB1D {_format_list(values)}\n")
            elif elem["type"] == "zeroLengthND":
                n1, n2 = elem["nodes"]
                values = [elem["id"], n1, n2, elem["material"]]
                if "uniaxial_material" in elem:
                    values.append(elem["uniaxial_material"])
                orient = elem.get("orient")
                if orient:
                    values.extend(
                        (
                            "-orient",
                            *orient.get("x", (1, 0, 0)),
                            *orient.get("y", (0, 1, 0)),
                        )
                    )
                f.write("element zeroLengthND " + " ".join(map(str, values)) + "\n")
            elif elem["type"] in {"zeroLength", "ZeroLengthVG_HG"}:
                n1, n2 = elem["nodes"]
                mats = " ".join(str(mid) for mid in elem["materials"])
                dirs = " ".join(str(d) for d in elem["dirs"])
                gate = (
                    f" {elem['gate_node']}" if elem["type"] == "ZeroLengthVG_HG" else ""
                )
                line = f"element {elem['type']} {elem['id']} {n1} {n2}{gate} -mat {mats} -dir {dirs}"
                if gate and "tolerance" in elem:
                    line += f" -tol {elem['tolerance']}"
                line += _format_link_orient(elem, ndm)
                damp_mats = elem.get("dampMats")
                if damp_mats:
                    line += f" -dampMats {_format_list(damp_mats)}"
                if "damp" in elem:
                    line += f" -damp {elem['damp']}"
                if elem.get("doRayleigh", False):
                    line += " -doRayleigh 1"
                f.write(line + "\n")
            elif elem["type"] == "zeroLengthSection":
                n1, n2 = elem["nodes"]
                sec_id = elem["section"]
                if sec_id not in sections:
                    raise ValueError("zeroLengthSection section not found")
                sec_type = sections[sec_id]["type"]
                if ndm == 2 and ndf == 3:
                    allowed_sec_types = (
                        "FiberSection2d",
                        "WFSection2d",
                        "RCSection2d",
                        "Elliptical2",
                        "Iso2spring",
                        "ElasticSection2d",
                        "AggregatorSection2d",
                    )
                elif ndm == 3 and ndf == 6:
                    allowed_sec_types = (
                        "FiberSection3d",
                        "Elliptical2",
                        "Iso2spring",
                        "ElasticSection3d",
                        "AggregatorSection3d",
                    )
                else:
                    raise ValueError(
                        "zeroLengthSection requires (ndm=2, ndf=3) or (ndm=3, ndf=6)"
                    )
                if sec_type not in allowed_sec_types:
                    raise ValueError(
                        f"zeroLengthSection requires one of {', '.join(allowed_sec_types)}"
                    )
                line = f"element zeroLengthSection {elem['id']} {n1} {n2} {sec_id}"
                orient = elem.get("orient", {})
                if orient:
                    x = orient.get("x", (1.0, 0.0, 0.0))
                    y = orient.get(
                        "y", (-x[1], x[0], 0.0) if ndm == 2 else _choose_ref_y_from_x(x)
                    )
                    line += f" -orient {_format_list(x)} {_format_list(y)}"
                if "doRayleigh" in elem:
                    line += f" -doRayleigh {int(elem['doRayleigh'])}"
                f.write(line + "\n")
            elif elem["type"] in {"componentElement2d", "componentElement"}:
                n1, n2 = elem["nodes"]
                name = elem.get("geomTransf", "Linear")
                offsets = (
                    tuple(elem["joint_offsets"]) if "joint_offsets" in elem else None
                )
                transf = transf_tags[(name, offsets)]
                command = f"element {elem['type']} {elem['id']} {n1} {n2}"
                command += f" {elem['A']} {elem['E']} {elem['I']} {transf}"
                if "hinge_stiffness" in elem:
                    command += " -k " + _format_list(elem["hinge_stiffness"])
                else:
                    command += " " + _format_list(elem["hinge_materials"])
                if "rho" in elem:
                    command += f" -rho {elem['rho']}"
                if elem.get("cMass", False):
                    command += " -cMass"
                f.write(command + "\n")
            elif elem["type"] == "FPBearingPTV":
                values = [
                    elem["id"],
                    *elem["nodes"],
                    elem["mu"],
                    int(elem.get("pressure_dependent", True)),
                    elem["reference_pressure"],
                    int(elem.get("temperature_dependent", True)),
                    elem["diffusivity"],
                    elem["conductivity"],
                    int(elem.get("velocity_dependent", True)),
                    elem["rate"],
                    elem["radius"],
                    elem["contact_radius"],
                    elem["kInit"],
                    *elem["materials"],
                    *elem.get("orient", [1, 0, 0, 0, 1, 0]),
                    (elem.get("shearDist") or [0.5])[0],
                    int(elem.get("doRayleigh", False)),
                    elem.get("mass", 0),
                    elem.get("maxIter", 30),
                    elem.get("tol", 1e-12),
                    elem.get("unit", 1),
                ]
                f.write("element FPBearingPTV " + " ".join(map(str, values)) + "\n")
            elif elem["type"] == "TripleFrictionPendulumX":
                values = [
                    elem["id"],
                    *elem["nodes"],
                    elem.get("partition", 1),
                    elem.get("plate_model", 1),
                    *elem["materials"],
                    *(
                        int(elem.get(f"{kind}_dependent", False))
                        for kind in ("pressure", "temperature", "velocity")
                    ),
                    *elem["friction_coefficients"],
                    *elem["effective_lengths"],
                    *elem["displacement_limits"],
                    *elem["diameters"],
                    *elem["plate_thicknesses"],
                    elem["weight"],
                    elem["uy"],
                    elem["kvt"],
                    elem["minFv"],
                    elem["tol"],
                    *elem["reference_pressures"],
                    elem["diffusivity"],
                    elem["conductivity"],
                    elem["initial_temperature"],
                    elem["rate"],
                    elem["temperature_model"],
                    elem.get("unit", 1),
                ]
                f.write(
                    "element TripleFrictionPendulumX " + _format_list(values) + "\n"
                )
            elif elem["type"] == "TFPbearing":
                values = [
                    elem["id"],
                    *elem["nodes"],
                    *elem["radii"],
                    *elem["outside_diameters"],
                    *elem["inside_diameters"],
                    *elem["friction_coefficients"],
                    *elem["heights"],
                    elem["initial_height"],
                    elem.get("preload", 10.0),
                    elem.get("yield_displacement", 1.0e12),
                    elem.get("vertical_stiffness", 1.0e12),
                ]
                f.write("element TFPbearing " + " ".join(map(str, values)) + "\n")
            elif elem["type"] in {"adapter", "genericClient"}:
                args = ["element", elem["type"], elem["id"], "-node", *elem["nodes"]]
                for directions in elem["directions"]:
                    args.extend(["-dof", *directions])
                if elem["type"] == "genericClient":
                    args.extend(
                        ["-server", elem["port"], elem.get("address", "127.0.0.1")]
                    )
                    if "data_size" in elem:
                        args.extend(["-dataSize", elem["data_size"]])
                    if not elem.get("doRayleigh", True):
                        args.append("-noRayleigh")
                else:
                    args.extend(["-stif", *elem["stiffness"], elem["port"]])
                if elem.get("udp"):
                    args.append("-udp")
                if elem.get("doRayleigh"):
                    args.append("-doRayleigh")
                if elem.get("mass_matrix"):
                    args.extend(["-mass", *elem["mass_matrix"]])
                f.call(*args)
            elif elem["type"] == "genericCopy":
                f.call(
                    "element",
                    "genericCopy",
                    elem["id"],
                    "-node",
                    *elem["nodes"],
                    "-src",
                    elem["source_element"],
                )
            elif elem["type"] == "elastomericBearingBoucWenMod":
                n1, n2 = elem["nodes"]
                keys = (
                    "kInit",
                    "fy",
                    "Gr",
                    "Kbulk",
                    "D1",
                    "D2",
                    "ts",
                    "tr",
                    "n",
                    "alpha1",
                    "alpha2",
                    "mu",
                    "eta",
                    "beta",
                    "gamma",
                )
                values = _format_list(elem[key] for key in keys)
                line = f"element elastomericBearingBoucWenMod {elem['id']} {n1} {n2} {values}"
                for key in ("PMod", "TMod"):
                    if key in elem:
                        line += f" -{key} " + _format_list(elem[key])
                for key in ("shearDist", "mass"):
                    if key in elem:
                        line += f" -{key} {elem[key]}"
                if elem.get("doRayleigh"):
                    line += " -doRayleigh"
                if "maxIter" in elem or "tol" in elem:
                    line += f" -iter {elem.get('maxIter', 25)} {elem.get('tol', 1e-12)}"
                if "orient" in elem:
                    orient = elem["orient"]
                    if "x" in orient:
                        line += " -orient " + _format_list(orient["x"] + orient["y"])
                    else:
                        line += " -orient " + _format_list(orient["y"])
                f.write(line + "\n")
            elif elem["type"] in {"element2dGNL", "elastic2dGNL"}:
                n1, n2 = elem["nodes"]
                values = _format_list(elem[key] for key in ("A", "E", "Iz"))
                f.write(
                    f"element {elem['type']} {elem['id']} {n1} {n2} {values} {int(elem.get('linear', False))}\n"
                )
            elif elem["type"] in {"pyMacro2D", "PY_Macro2D"}:
                n1, n2 = elem["nodes"]
                keys = (
                    "K",
                    "py",
                    "a",
                    "b",
                    "g",
                    "m1",
                    "m2",
                    "w1",
                    "p1",
                    "S1",
                    "beta",
                    "s1",
                    "tolerance",
                    "maxNumIter",
                )
                values = _format_list(elem["params"][key] for key in keys)
                f.write(f"element {elem['type']} {elem['id']} {n1} {n2} {values}\n")
            elif elem["type"] == "CatenaryCable":
                n1, n2 = elem["nodes"]
                keys = (
                    "weight",
                    "E",
                    "A",
                    "L0",
                    "alpha",
                    "temperature_change",
                    "rho",
                    "error_tol",
                    "substeps",
                    "mass_type",
                )
                values = _format_list(elem[key] for key in keys)
                f.write(f"element CatenaryCable {elem['id']} {n1} {n2} {values}\n")
            elif elem["type"] in {
                "SFI_MVLEM",
                "E_SFI",
                "SFI_MVLEM_3D",
                "E_SFI_MVLEM_3D",
            }:
                spatial = elem["type"] in {"SFI_MVLEM_3D", "E_SFI_MVLEM_3D"}
                nodes = _format_list(elem["nodes"])
                panels = elem["panels"]
                line = f"element {elem['type']} {elem['id']} {nodes} {len(panels)}"
                if not spatial:
                    line += f" {elem['c']}"
                for flag, key in (
                    ("-thick", "thickness"),
                    ("-width", "width"),
                    ("-mat", "material"),
                ):
                    line += f" {flag} {_format_list(panel[key] for panel in panels)}"
                if spatial:
                    for flag, key in (
                        ("CoR", "c"),
                        ("ThickMod", "thickness_modifier"),
                        ("Poisson", "poisson"),
                        ("Density", "density"),
                        ("Eave", "elastic_modulus"),
                    ):
                        if key in elem:
                            line += f" -{flag} {elem[key]}"
                f.write(line + "\n")
            elif elem["type"] in {"MVLEM", "MVLEM_3D"}:
                fibers = elem["fibers"]
                spatial = elem["type"] == "MVLEM_3D"
                nodes = _format_list(elem["nodes"])
                if spatial:
                    line = f"element MVLEM_3D {elem['id']} {nodes} {len(fibers)}"
                else:
                    line = f"element MVLEM {elem['id']} {elem['density']} {nodes} {len(fibers)} {elem['c']}"
                for flag, key in (
                    ("thick", "thickness"),
                    ("width", "width"),
                    ("rho", "rho"),
                    ("matConcrete", "concrete"),
                    ("matSteel", "steel"),
                ):
                    line += f" -{flag} {_format_list(fiber[key] for fiber in fibers)}"
                line += f" -matShear {elem['shear_material']}"
                if spatial:
                    for flag, key in (
                        ("CoR", "c"),
                        ("ThickMod", "thickness_modifier"),
                        ("Poisson", "poisson"),
                        ("Density", "density"),
                    ):
                        if key in elem:
                            line += f" -{flag} {elem[key]}"
                f.write(line + "\n")
            elif elem["type"] == "twoNodeLink":
                n1, n2 = elem["nodes"]
                mats = " ".join(str(mid) for mid in elem["materials"])
                dirs = " ".join(str(d) for d in elem["dirs"])
                line = f"element twoNodeLink {elem['id']} {n1} {n2} -mat {mats} -dir {dirs}"
                line += _format_link_orient(elem, ndm)
                p_delta = elem.get("pDelta")
                if p_delta:
                    p_delta_vals = p_delta
                    if ndm == 2 and len(p_delta) >= 4:
                        p_delta_vals = p_delta[2:4]
                    line += f" -pDelta {_format_list(p_delta_vals)}"
                shear_dist = elem.get("shearDist")
                if shear_dist:
                    line += f" -shearDist {_format_list(shear_dist)}"
                if elem.get("doRayleigh", False):
                    line += " -doRayleigh"
                mass = float(elem.get("mass", 0.0))
                if mass != 0.0:
                    line += f" -mass {mass}"
                f.write(line + "\n")
            elif elem["type"] in {"quadUP", "9_4_QuadUP", "SSPbrickUP"}:
                kind = elem["type"]
                values = [elem["id"], *elem["nodes"]]
                if kind != "SSPbrickUP":
                    values.append(elem["thickness"])
                values.extend(
                    [
                        elem["material"],
                        elem["fluid_bulk"],
                        elem["fluid_density"],
                        elem["perm_x"],
                        elem["perm_y"],
                    ]
                )
                if kind == "SSPbrickUP":
                    values.extend(
                        [elem["perm_z"], elem["void_ratio"], elem["stabilization"]]
                    )
                values.extend([elem.get("body_x", 0.0), elem.get("body_y", 0.0)])
                if kind == "SSPbrickUP":
                    values.append(elem.get("body_z", 0.0))
                elif kind == "quadUP" and "pressure" in elem:
                    values.append(elem["pressure"])
                f.write(f"element {kind} {_format_list(values)}\n")
            elif elem["type"] in {"brickUP", "bbarBrickUP", "20_8_BrickUP"}:
                fields = ("fluid_bulk", "fluid_density", "perm_x", "perm_y", "perm_z")
                values = [elem[key] for key in fields]
                values.extend(
                    elem.get(key, 0.0) for key in ("body_x", "body_y", "body_z")
                )
                lumped = " -lumped" if elem.get("lumped_mass") else ""
                f.write(
                    f"element {elem['type']} {elem['id']} {_format_list(elem['nodes'])} "
                    f"{elem['material']} {_format_list(values)}{lumped}\n"
                )
            elif elem["type"] in {"PML3D", "PML3DVISCOUS"}:
                mesh = elem.get("mesh", "General")
                line = (
                    f"element PML {elem['id']} {_format_list(elem['nodes'])} "
                    f"{elem['material']} {elem['thickness']} {mesh} {_format_list(elem['geometry'])}"
                )
                for key, flag in (
                    ("newmark", "-Newmark"),
                    ("wave_speed", "-Cp"),
                    ("exponent", "-m"),
                    ("reflection", "-R"),
                    ("stretch", "-alphabeta"),
                ):
                    if key in elem:
                        values = (
                            elem[key] if isinstance(elem[key], list) else [elem[key]]
                        )
                        line += f" {flag} {_format_list(values)}"
                f.write(line + "\n")
            elif elem["type"] == "PML2DVISCOUS":
                f.write(
                    f"element PMLVISCOUS {elem['id']} {_format_list(elem['nodes'])} "
                    f"{_format_list(elem['newmark'])} {_format_list(elem['properties'])}\n"
                )
            elif elem["type"] in {"PML2D", "PML2D_12", "PML2D_3", "PML2D_5"}:
                command = "PML" if elem["type"] == "PML2D" else elem["type"]
                f.write(
                    f"element {command} {elem['id']} {_format_list(elem['nodes'])} "
                    f"{_format_list(elem['properties'])}\n"
                )
            elif elem["type"] in {"ASDAbsorbingBoundary2D", "ASDAbsorbingBoundary3D"}:
                values = [elem[key] for key in ("G", "v", "rho")]
                if elem["type"] == "ASDAbsorbingBoundary2D":
                    values.append(elem["thickness"])
                values.append(elem["boundary"])
                flags = "".join(
                    f" -{key} {elem[key]}" for key in ("fx", "fy", "fz") if key in elem
                )
                f.write(
                    f"element {elem['type']} {elem['id']} {_format_list(elem['nodes'])} "
                    f"{_format_list(values)}{flags}\n"
                )
            elif elem["type"] == "LysmerTriangle":
                values = [elem[key] for key in ("rho", "vp", "vs")]
                values.extend((elem.get("length", 0.0), elem.get("stage", 0)))
                f.write(
                    f"element LysmerTriangle {elem['id']} {_format_list(elem['nodes'])} "
                    f"{_format_list(values)}\n"
                )
            elif elem["type"] == "bbarQuadUP":
                fields = ("fluid_bulk", "fluid_density", "perm_x", "perm_y")
                values = [elem[key] for key in fields]
                values.extend(
                    elem.get(key, 0.0) for key in ("body_x", "body_y", "pressure")
                )
                f.write(
                    f"element bbarQuadUP {elem['id']} {_format_list(elem['nodes'])} "
                    f"{elem['thickness']} {elem['material']} {_format_list(values)}\n"
                )
            elif elem["type"] == "SSPquadUP":
                fields = (
                    "thickness",
                    "fluid_bulk",
                    "fluid_density",
                    "perm_x",
                    "perm_y",
                    "void_ratio",
                    "stabilization",
                )
                options = (
                    "body_x",
                    "body_y",
                    "pressure_upper",
                    "pressure_lower",
                    "pressure_left",
                    "pressure_right",
                )
                values = [elem[key] for key in fields]
                values.extend(elem.get(key, 0.0) for key in options)
                f.write(
                    f"element SSPquadUP {elem['id']} {_format_list(elem['nodes'])} "
                    f"{elem['material']} {_format_list(values)}\n"
                )
            elif elem["type"] in {
                "tri6n",
                "FourNodeTetrahedron",
                "TenNodeTetrahedron",
                "stdBrick",
                "bbarBrick",
                "SSPbrick",
                "SSPquad",
                "fourNodeQuad",
                "enhancedQuad",
                "bbarQuad",
                "quad3d",
                "quad8n",
                "quad9n",
            }:
                kind = elem["type"]
                command = "quad" if kind == "fourNodeQuad" else kind
                nodes = _format_list(elem["nodes"])
                material = elem["material"]
                body = _format_list([elem.get("body_x", 0.0), elem.get("body_y", 0.0)])
                if kind in {"stdBrick", "bbarBrick", "SSPbrick"}:
                    options = f"{material} {body} {elem.get('body_z', 0.0)}"
                elif kind in {"FourNodeTetrahedron", "TenNodeTetrahedron"}:
                    options = f"{material} {body} {elem.get('body_z', 0.0)}"
                    if elem.get("do_init_disp"):
                        options += " -doInitDisp 1"
                elif kind == "bbarQuad":
                    options = f"{elem['thickness']} {material}"
                else:
                    thickness = elem["thickness"]
                    formulation = elem.get("formulation", "PlaneStress")
                    if kind == "SSPquad":
                        options = f"{material} {formulation} {thickness} {body}"
                    else:
                        options = f"{thickness} {formulation} {material}"
                        if kind != "enhancedQuad":
                            options += f" {elem.get('pressure', 0.0)} {elem.get('rho', 0.0)} {body}"
                f.write(f"element {command} {elem['id']} {nodes} {options}\n")
            elif elem["type"] == "tri31":
                nodes = _format_list(elem["nodes"])
                formulation = elem.get("formulation", "PlaneStress")
                f.write(
                    f'element tri31 {elem["id"]} {nodes} {elem["thickness"]} "{formulation}" {elem["material"]}\n'
                )
            elif elem["type"] in {
                "shell",
                "ShellDKGT",
                "ShellDKGQ",
                "ShellNLDKGQ",
                "ShellNLDKGQThermal",
                "ShellNLDKGTThermal",
                "ShellNLDKGT",
                "ShellMITC9",
                "ASDShellT3",
                "ASDShellQ4",
            }:
                shell_type = "ShellMITC4" if elem["type"] == "shell" else elem["type"]
                shell_nodes = " ".join(str(node) for node in elem["nodes"])
                options = ""
                if shell_type == "ASDShellQ4":
                    if elem.get("geomTransf") == "Corotational":
                        options += " -corotational"
                    if not elem.get("eas", True):
                        options += " -noeas"
                    if "drilling_stab" in elem:
                        options += f" -drillingStab {elem['drilling_stab']}"
                if shell_type == "ASDShellT3":
                    if elem.get("geomTransf") == "Corotational":
                        options += " -corotational"
                    if elem.get("reduced_integration"):
                        options += " -reducedIntegration"
                    if elem.get("nonlinear_drilling"):
                        options += " -drillingNL"
                    if "local_x" in elem:
                        options += " -local " + " ".join(map(str, elem["local_x"]))
                    if "damp" in elem:
                        options += f" -damp {elem['damp']}"
                f.write(
                    f"element {shell_type} {elem['id']} {shell_nodes} {elem['section']}{options}\n"
                )
            else:
                raise ValueError(f"unsupported element type: {elem['type']}")

        for commands in calibrated_pinching.values():
            for command in commands:
                f.write(command)

        # Loads / patterns (Plain or UniformExcitation)
        loads = data.get("loads", [])
        element_loads = data.get("element_loads", [])
        pattern = data.get("pattern")
        analysis = data.get("analysis", {"type": "static_linear", "steps": 1})
        analysis_type = analysis.get("type", "static_linear")
        emit_top_level_pattern = analysis_type != "staged"
        if emit_top_level_pattern and (loads or element_loads or pattern is not None):
            if ts_list:
                if pattern is None:
                    if len(ts_list) == 1:
                        pattern = {
                            "type": "Plain",
                            "tag": 1,
                            "time_series": ts_list[0]["tag"],
                        }
                    else:
                        raise ValueError(
                            "pattern required when multiple time_series are defined"
                        )
            else:
                pattern_type = (
                    pattern.get("type", "Plain") if pattern is not None else "Plain"
                )
                if pattern_type == "UniformExcitation":
                    raise ValueError(
                        "UniformExcitation pattern requires time_series definitions"
                    )
                if loads or element_loads:
                    _emit_time_series(
                        f, {"type": "Linear", "tag": 1, "factor": 1.0}, case_dir, data
                    )
                    ts_tags = {1}
                    if pattern is None:
                        pattern = {"type": "Plain", "tag": 1, "time_series": 1}

            if pattern is None:
                raise ValueError("pattern required when loads are present")
            pattern_type = pattern.get("type", "Plain")
            if pattern_type == "Plain":
                pattern_tag = pattern.get("tag", 1)
                ts_tag = pattern.get("time_series")
                if ts_tag is None:
                    raise ValueError("pattern missing time_series tag")
                if ts_tag not in ts_tags:
                    raise ValueError(f"pattern time_series tag {ts_tag} not found")
                f.group(f"pattern Plain {pattern_tag} {ts_tag}")
                _emit_plain_nodal_loads(f, loads, node_by_id, ndm, ndf, builder_ndf)
                for elem_load in element_loads:
                    _emit_element_load(f, elem_load, ndm)
                for sp in pattern.get("sp_constraints", []):
                    f.write(f"  sp {sp['node']} {sp['dof']} {sp['value']}\n")
                f.end_group()
            elif pattern_type == "UniformExcitation":
                if loads or element_loads:
                    raise ValueError(
                        "UniformExcitation does not support nodal/element loads"
                    )
                _emit_uniform_excitations(f, pattern, ndm, ts_tags)
            else:
                raise ValueError(f"unsupported pattern type: {pattern_type}")
        rayleigh = data.get("rayleigh")
        if rayleigh is not None:
            _emit_rayleigh(f, rayleigh)

        # Analysis setup
        steps = analysis.get("steps", 1)
        constraints_handler = analysis.get("constraints", "Plain")
        dt = None
        static_nl_post = None
        transient_nonlinear_emits_analyze = True

        if analysis_type == "staged":
            stages = analysis.get("stages", [])
            if not isinstance(stages, list) or len(stages) == 0:
                raise ValueError("staged analysis requires non-empty analysis.stages")
            if constraints_handler not in (
                "Plain",
                "Transformation",
                "Lagrange",
                "Penalty",
            ):
                raise ValueError(
                    f"unsupported constraints handler: {constraints_handler}"
                )
            if mp_constraints and constraints_handler not in (
                "Transformation",
                "Lagrange",
                "Penalty",
            ):
                raise ValueError(
                    "mp_constraints require Transformation, Lagrange, or Penalty"
                )

            used_pattern_tags = {
                int(excitation.get("tag", 1))
                for stage in stages
                for staged_pattern in [stage.get("pattern") or pattern or {}]
                for excitation in [
                    staged_pattern,
                    *staged_pattern.get("excitations", []),
                ]
            }
            next_constant_tag = max(used_pattern_tags, default=0) + 1
            support_pattern_tag = next_constant_tag
            next_constant_tag += 1
            active_support_motions = []
            active_constant_tag = None
            previous_stage_constants = ([], [])
            previous_plain_pattern = None
            next_parameter_tag = 1
            material_stages = {}
            creep_enabled = False
            live_analysis_kind = None
            emitted_constraints_line = None
            emitted_numberer_line = None
            for stage_idx, stage in enumerate(stages):
                for update in stage.get("material_stages", []):
                    f.write(
                        f"updateMaterialStage -material {update['material']} -stage {update['stage']}\n"
                    )
                for update in stage.get("nd_material_parameters", []):
                    if update["name"] in {
                        "calculateNJUMP",
                        "advanceDamageState",
                        "resetMaxStress",
                    }:
                        selector = update.get("selector", "material")
                        point = (
                            f'{selector} "{update["point"]}" '
                            if update.get("point", 0)
                            else ""
                        )
                        f.write(
                            f"setParameter -val {update['value']} -ele {update['element']} "
                            f"{point}{update['name']}\n"
                        )
                        continue
                    if update["name"] == "updateMaterialStage":
                        f.write(
                            f"updateMaterialStage -material {update['material']} -stage {int(update['value'])}\n"
                        )
                        continue
                    point = (
                        f"material {update['point']} " if update.get("point", 0) else ""
                    )
                    f.write(
                        f"setParameter -value {update['value']} -ele {update['element']} "
                        f"{point}{update['name']} {update['material']}\n"
                    )
                _emit_recorders(
                    f,
                    [
                        rec
                        for rec in recorders
                        if rec.get("start_stage", 0) == stage_idx
                    ],
                    node_by_id,
                    ndf,
                    direct_material_recorders,
                    ssp_quad_tags,
                    shell_section_recorder_tags,
                    wall3d_tags,
                    group_tcl_recorders=group_tcl_recorders,
                )
                if not isinstance(stage, dict):
                    raise ValueError("analysis.stages entries must be objects")
                for update in stage.get("material_stages", []):
                    f.write(
                        f"updateMaterialStage -material {update['material']} -stage {update['stage']}\n"
                    )
                if "cyc_liq_cp_stage" in stage:
                    for elem in elements:
                        mat = materials.get(elem.get("material"), {})
                        if mat.get("type") == "CycLiqCP":
                            f.write(
                                f"updateMaterialStage -material {mat['id']} -stage {stage['cyc_liq_cp_stage']}\n"
                            )
                            break
                if "cyc_liq_cpsp_stage" in stage:
                    for elem in elements:
                        mat = materials.get(elem.get("material"), {})
                        if mat.get("type") == "CycLiqCPSP":
                            f.write(
                                f"updateMaterialStage -material {mat['id']} -stage {stage['cyc_liq_cpsp_stage']}\n"
                            )
                            break
                if "j2_cyclic_bounding_surface_stage" in stage:
                    for elem in elements:
                        mat = materials.get(elem.get("material"), {})
                        if mat.get("type") == "J2CyclicBoundingSurface":
                            f.write(
                                f"updateMaterialStage -material {mat['id']} "
                                f"-stage {stage['j2_cyclic_bounding_surface_stage']}\n"
                            )
                            break
                if "bounding_cam_clay_stage" in stage:
                    for elem in elements:
                        mat = materials.get(elem.get("material"), {})
                        if mat.get("type") == "BoundingCamClay":
                            prefix = (
                                "material 1 "
                                if elem["type"] in {"fourNodeQuad", "stdBrick"}
                                else ""
                            )
                            f.write(
                                f"setParameter -value {stage['bounding_cam_clay_stage']} "
                                f"-ele {elem['id']} {prefix}materialState\n"
                            )
                            break
                for update in stage.get("soil_parameter_updates", []):
                    point = update.get("point", 0)
                    prefix = f"material {point} " if point else ""
                    suffix = ""
                    if update["name"] == "combinedBulkModulus":
                        target = next(
                            elem for elem in elements if elem["id"] == update["element"]
                        )
                        suffix = f" {target['material']}"
                    f.write(
                        f"setParameter -value {update['value']} -ele {update['element']} "
                        f"{prefix}{update['name']}{suffix}\n"
                    )
                stage_analysis = stage.get("analysis", stage)
                if not isinstance(stage_analysis, dict):
                    raise ValueError("analysis.stages[].analysis must be an object")
                stage_type = stage_analysis.get("type")
                if stage_type is None:
                    raise ValueError("analysis.stages[].analysis missing type")

                preserve_newmark = stage.get(
                    "preserve_newmark_on_initial_state_reset", False
                )
                if "initial_state_reset" in stage:
                    if stage_idx == 0 and stage["initial_state_reset"]:
                        f.write("InitialStateAnalysis on\nremove parameter 0\n")
                    f.write("InitialStateAnalysis off\nremove parameter 0\n")
                if stage_idx + 1 < len(stages) and stages[stage_idx + 1].get(
                    "initial_state_reset", False
                ):
                    f.write("InitialStateAnalysis on\nremove parameter 0\n")

                for update in stage.get("material_stages", []):
                    material, value = update["material"], update["stage"]
                    if material_stages.get(material) != value:
                        f.write(
                            f"updateMaterialStage -material {material} -stage {value}\n"
                        )
                        material_stages[material] = value
                for update in stage.get("permeability_updates", []):
                    element = update["element"]
                    if (
                        element in parameterized_quad_up_tags
                        or element in brick_up_tags
                    ):
                        params = {"x": "hPerm", "y": "vPerm"}
                        if element in brick_up_tags:
                            params = {"x": "hPerm", "y": "yPerm", "yz": "vPerm"}
                        axis = params[update["axis"]]
                        f.write(
                            f"parameter {next_parameter_tag} element {element} {axis}\n"
                        )
                        f.write(
                            f"updateParameter {next_parameter_tag} {update['value']}\n"
                        )
                        next_parameter_tag += 1
                for update in stage.get(
                    "quad_up_parameter_updates", stage.get("ssp_quad_up_updates", [])
                ):
                    element = update["element"]
                    name = update["parameter"]
                    f.write(
                        f"parameter {next_parameter_tag} element {element} {name}\n"
                    )
                    f.write(f"updateParameter {next_parameter_tag} {update['value']}\n")
                    next_parameter_tag += 1
                for update in (
                    *stage.get("asd_boundary_updates", ()),
                    *stage.get("lysmer_updates", ()),
                    *stage.get("rocking_updates", ()),
                ):
                    f.write(
                        f"parameter {next_parameter_tag} element {update['element']} "
                        f"{update['parameter']}\n"
                    )
                    f.write(f"updateParameter {next_parameter_tag} {update['value']}\n")
                    next_parameter_tag += 1
                stage_ts_list = _normalize_time_series(stage.get("time_series"))
                for ts in stage_ts_list:
                    if ts["tag"] not in early_ts_tags:
                        _emit_time_series(f, ts, case_dir, data)
                        ts_tags.add(ts["tag"])

                support_motions = stage_analysis.get("support_motions", [])
                support_motion_eigen = stage_analysis.get("support_motion_eigen", [])
                deferred_support_motions = False
                if support_motions != active_support_motions:
                    if active_support_motions:
                        f.write(f"remove loadPattern {support_pattern_tag}\n")
                    deferred_support_motions = bool(
                        support_motions and support_motion_eigen
                    )
                    if not deferred_support_motions:
                        _emit_support_motions(
                            f, support_pattern_tag, support_motions, ts_tags
                        )
                    active_support_motions = support_motions

                for update in stage.get("material_stages", []):
                    f.write(
                        f"updateMaterialStage -material {update['material']} -stage {update['stage']}\n"
                    )

                stage_pattern = stage.get(
                    "pattern", pattern if stage_idx == 0 else None
                )
                stage_loads = stage.get("loads", loads if stage_idx == 0 else [])
                stage_element_loads = stage.get(
                    "element_loads",
                    element_loads if stage_idx == 0 else [],
                )
                # Successive Tcl analyses can reuse the same active Plain pattern.
                # OpenSees rejects a second definition with the same tag.
                pattern_snapshot = (stage_pattern, stage_loads, stage_element_loads)
                if (
                    stage_pattern is not None
                    and pattern_snapshot != previous_plain_pattern
                ):
                    stage_pattern_type = stage_pattern.get("type", "Plain")
                    if previous_plain_pattern is not None:
                        previous_pattern = previous_plain_pattern[0]
                        if previous_pattern.get("sp_constraints"):
                            # Each stage supplies its complete active prescribed displacement set.
                            f.write(
                                f"remove loadPattern {previous_pattern.get('tag', 1)}\n"
                            )
                    previous_plain_pattern = (
                        pattern_snapshot if stage_pattern_type == "Plain" else None
                    )
                    if stage_pattern_type in {None, "None"}:
                        if stage_loads or stage_element_loads:
                            raise ValueError(
                                "pattern type None does not support nodal/element loads"
                            )
                    elif stage_pattern_type == "Plain":
                        pattern_tag = stage_pattern.get("tag", 1)
                        ts_tag = stage_pattern.get("time_series")
                        if ts_tag is None:
                            raise ValueError("pattern missing time_series tag")
                        if ts_tag not in ts_tags:
                            raise ValueError(
                                f"pattern time_series tag {ts_tag} not found"
                            )
                        f.group(f"pattern Plain {pattern_tag} {ts_tag}")
                        _emit_plain_nodal_loads(
                            f, stage_loads, node_by_id, ndm, ndf, builder_ndf
                        )
                        for elem_load in stage_element_loads:
                            _emit_element_load(f, elem_load, ndm)
                        for sp in stage_pattern.get("sp_constraints", []):
                            f.write(f"  sp {sp['node']} {sp['dof']} {sp['value']}\n")
                        f.end_group()
                    elif stage_pattern_type == "UniformExcitation":
                        if stage_loads or stage_element_loads:
                            raise ValueError(
                                "UniformExcitation does not support nodal/element loads"
                            )
                        _emit_uniform_excitations(f, stage_pattern, ndm, ts_tags)
                    else:
                        raise ValueError(
                            f"unsupported staged pattern type: {stage_pattern_type}"
                        )
                elif (
                    stage_pattern is None
                    and stage_idx > 0
                    and (stage_loads or stage_element_loads)
                ):
                    raise ValueError(
                        "staged analysis stage loads require an explicit stage pattern"
                    )

                stage_constants = (
                    stage.get("constant_loads", []),
                    stage.get("constant_element_loads", []),
                )
                if stage_constants != previous_stage_constants:
                    if active_constant_tag is not None:
                        f.write(f"remove loadPattern {active_constant_tag}\n")
                        active_constant_tag = None
                    if any(stage_constants):
                        active_constant_tag = next_constant_tag
                        next_constant_tag += 1
                        f.constant_pattern(
                            active_constant_tag, ts_tags | early_ts_tags, stages
                        )
                        _emit_plain_nodal_loads(
                            f, stage_constants[0], node_by_id, ndm, ndf, builder_ndf
                        )
                        for element_load in stage_constants[1]:
                            _emit_element_load(f, element_load, ndm)
                        f.end_group()
                    previous_stage_constants = stage_constants

                stage_rayleigh = stage.get("rayleigh")
                if stage_rayleigh is not None:
                    _emit_rayleigh(f, stage_rayleigh)

                stage_constraints = stage_analysis.get(
                    "constraints", constraints_handler
                )
                stage_numberer = _analysis_numberer(
                    stage_analysis,
                    analysis.get("numberer", "RCM"),
                )
                stage_system_line = _analysis_system_line(
                    stage_analysis,
                    analysis.get("system", "BandGeneral"),
                    analysis.get("system_options", []),
                )
                stage_constraints_line = _constraints_line(
                    stage_analysis, stage_constraints
                )
                stage_numberer_line = f"numberer {stage_numberer}"
                if bool(stage.get("initialize", False)):
                    f.write("initialize\n")
                resume_modified_newton = stage_idx > 0 and stage.get(
                    "resume_modified_newton", False
                )
                # A retained algorithm keeps the analysis object only while the
                # analysis kind stays the same. A new kind needs a new analysis.
                stage_analysis_kind = _analysis_kind(stage_type)
                create_analysis = (
                    not resume_modified_newton
                    or stage_analysis_kind != live_analysis_kind
                )
                if stage_analysis_kind is not None:
                    live_analysis_kind = stage_analysis_kind
                if resume_modified_newton:
                    reset_system = stage.get("reset_modified_newton_system", False)
                    # Tcl keeps a new handler and numberer for the next analysis
                    # object, so the factored tangent survives them. OpenSeesPy
                    # gives a numberer to the current analysis, which resizes its
                    # SOE, so a Python script changes them only with a new system.
                    if reset_system or not f.numberer_resizes_analysis:
                        if stage_constraints_line != emitted_constraints_line:
                            f.write(stage_constraints_line + "\n")
                            emitted_constraints_line = stage_constraints_line
                        if stage_numberer_line != emitted_numberer_line:
                            f.write(stage_numberer_line + "\n")
                            emitted_numberer_line = stage_numberer_line
                    if reset_system:
                        f.write(stage_system_line + "\n")
                elif not preserve_newmark:
                    if stage_idx and not (
                        stage.get("resume_load_control")
                        or stage.get("resume_static_path")
                    ):
                        f.reset_stage_analysis()
                    f.write(stage_constraints_line + "\n")
                    f.write(stage_numberer_line + "\n")
                    f.write(stage_system_line + "\n")
                    emitted_constraints_line = stage_constraints_line
                    emitted_numberer_line = stage_numberer_line

                stage_steps = int(stage_analysis.get("steps", 1))
                next_creep_enabled = bool(stage_analysis.get("creep_enabled", False))
                if next_creep_enabled != creep_enabled:
                    f.write(f"setCreep {int(next_creep_enabled)}\n")
                    creep_enabled = next_creep_enabled
                if "start_time" in stage_analysis:
                    f.write(f"setTime {stage_analysis['start_time']}\n")
                explicit_samples = stage.get("sample_before", [])
                if explicit_samples and not compute_only:
                    active_displacements = [
                        index
                        for index, recorder in enumerate(recorders)
                        if recorder["type"] == "node_displacement"
                        and recorder.get("start_stage", 0) <= stage_idx
                    ]
                    if not active_displacements:
                        raise ValueError(
                            "explicit record requires active displacement recorders"
                        )
                    sample_count, extra = divmod(
                        len(explicit_samples), len(active_displacements)
                    )
                    if extra or explicit_samples != active_displacements * sample_count:
                        raise ValueError(
                            "Tcl record samples all active displacement recorders"
                        )
                    f.write("record\n" * sample_count)

                if stage_steps < 1:
                    raise ValueError("analysis steps must be >= 1")
                stage_dt = None
                stage_static_nl_post = None
                stage_transient_nl_emits_analyze = True
                if preserve_newmark:
                    stage_dt = float(stage_analysis["dt"])
                elif stage_type == "static_linear":
                    f.write("test NormUnbalance 1.0e-12 10\n")
                    f.write("algorithm Linear\n")
                    f.write("integrator LoadControl 1.0\n")
                    f.write("analysis Static\n")
                elif stage_type == "static_nonlinear":
                    solver_chain = _normalize_nonlinear_solver_chain(
                        stage_analysis,
                        analysis_label="static_nonlinear",
                        default_algorithm="Newton",
                        default_test_type="NormUnbalance",
                        default_tol=1.0e-10,
                        default_max_iters=20,
                    )
                    primary_attempt = solver_chain[0]
                    f.write(
                        _test_command_line(
                            primary_attempt["tcl_test_type"],
                            primary_attempt["tol"],
                            primary_attempt["max_iters"],
                            primary_attempt.get("test_print_flag"),
                            primary_attempt.get("test_extra_args"),
                            primary_attempt.get("test_unbalance_tol"),
                            primary_attempt.get("test_max_incr"),
                        )
                        + "\n"
                    )
                    if not resume_modified_newton:
                        f.write(f"algorithm {primary_attempt['algorithm_cmd']}\n")
                    integrator = stage_analysis.get(
                        "integrator", {"type": "LoadControl"}
                    )
                    integrator_type = integrator.get("type", "LoadControl")
                    if stage.get("resume_static_path"):
                        pass
                    elif integrator_type == "LoadControl":
                        if not stage.get("resume_load_control", False):
                            f.write(
                                _load_control_integrator_line(
                                    integrator, 1.0 / stage_steps
                                )
                                + "\n"
                            )
                        if create_analysis:
                            f.write("analysis Static\n")
                        if len(solver_chain) > 1:
                            stage_static_nl_post = partial(
                                _emit_retry_loop,
                                f,
                                kind="nl",
                                steps=stage_steps,
                                dt=None,
                                solver_chain=solver_chain,
                            )
                    elif integrator_type == "EQPath":
                        f.write(
                            f"integrator EQPath {integrator['arc_length']} {integrator['method']}\n"
                        )
                        if create_analysis:
                            f.write("analysis Static\n")
                    elif integrator_type == "MinUnbalDispNorm":
                        f.write(_min_unbal_disp_norm_integrator_line(integrator) + "\n")
                        if create_analysis:
                            f.write("analysis Static\n")
                    elif integrator_type in {"ArcLength", "ArcLength1"}:
                        arc = integrator["arc_length"]
                        alpha = integrator.get("alpha", 1.0)
                        f.write(f"integrator {integrator_type} {arc} {alpha}\n")
                        if create_analysis:
                            f.write("analysis Static\n")
                    elif integrator_type == "HSConstraint":
                        arc = integrator["arc_length"]
                        psi_u = integrator.get("psi_u", 1.0)
                        psi_f = integrator.get("psi_f", 1.0)
                        u_ref = integrator.get("u_ref", 1.0)
                        f.write(
                            f"integrator HSConstraint {arc} {psi_u} {psi_f} {u_ref}\n"
                        )
                        if create_analysis:
                            f.write("analysis Static\n")
                    elif integrator_type == "DisplacementControl":
                        node = integrator.get("node")
                        dof = integrator.get("dof")
                        if node is None or dof is None:
                            raise ValueError(
                                "DisplacementControl requires node and dof"
                            )
                        cutback, max_cutbacks, min_du = (
                            _validate_displacement_control_cutback(
                                integrator, "DisplacementControl"
                            )
                        )
                        if create_analysis:
                            f.write("analysis Static\n")
                        dc_integrator_line = _displacement_control_integrator_line(
                            integrator,
                            node,
                            dof,
                            "$strut_dc_try_du",
                        )
                        targets = integrator.get("targets")
                        if targets is not None:
                            if not isinstance(targets, list) or len(targets) == 0:
                                raise ValueError(
                                    "DisplacementControl targets must be a non-empty list"
                                )
                            stage_static_nl_post = partial(
                                _emit_displacement_control,
                                f,
                                node,
                                dof,
                                dc_integrator_line,
                                targets,
                                cutback,
                                max_cutbacks,
                                min_du,
                                solver_chain,
                            )
                        else:
                            du = integrator.get("du")
                            if du is None:
                                raise ValueError(
                                    "DisplacementControl requires du when targets are omitted"
                                )
                            step_targets = [
                                float(du) * float(i + 1) for i in range(stage_steps)
                            ]
                            stage_static_nl_post = partial(
                                _emit_displacement_control,
                                f,
                                node,
                                dof,
                                dc_integrator_line,
                                step_targets,
                                cutback,
                                max_cutbacks,
                                min_du,
                                solver_chain,
                                relative=True,
                                displacement_limit=integrator.get("displacement_limit"),
                                zero_increment=float(du) == 0.0,
                            )
                    else:
                        raise ValueError(
                            f"unsupported static_nonlinear integrator: {integrator_type}"
                        )
                elif stage_type == "transient_linear":
                    stage_dt = stage_analysis.get("dt")
                    if stage_dt is None or stage_dt <= 0.0:
                        raise ValueError("transient_linear requires dt > 0")
                    integrator = stage_analysis.get("integrator", {"type": "Newmark"})
                    integrator_command = _transient_integrator_command(integrator)
                    f.write("test NormUnbalance 1.0e-12 10\n")
                    f.write("algorithm Linear\n")
                    f.write(integrator_command + "\n")
                    f.write("analysis Transient\n")
                    if deferred_support_motions:
                        f.write(f"eigen {_format_list(support_motion_eigen)}\n")
                        _emit_support_motions(
                            f, support_pattern_tag, support_motions, ts_tags
                        )
                elif stage_type == "transient_nonlinear":
                    stage_dt = stage_analysis.get("dt")
                    if stage_dt is None or stage_dt <= 0.0:
                        raise ValueError("transient_nonlinear requires dt > 0")
                    solver_chain = _normalize_nonlinear_solver_chain(
                        stage_analysis,
                        analysis_label="transient_nonlinear",
                        default_algorithm="Newton",
                        default_test_type="NormUnbalance",
                        default_tol=1.0e-10,
                        default_max_iters=20,
                    )
                    integrator = stage_analysis.get("integrator", {"type": "Newmark"})
                    integrator_command = _transient_integrator_command(integrator)
                    primary_attempt = solver_chain[0]
                    f.write(
                        _test_command_line(
                            primary_attempt["tcl_test_type"],
                            primary_attempt["tol"],
                            primary_attempt["max_iters"],
                            primary_attempt.get("test_print_flag"),
                            primary_attempt.get("test_extra_args"),
                            primary_attempt.get("test_unbalance_tol"),
                            primary_attempt.get("test_max_incr"),
                        )
                        + "\n"
                    )
                    if not resume_modified_newton:
                        f.write(f"algorithm {primary_attempt['algorithm_cmd']}\n")
                    f.write(integrator_command + "\n")
                    if create_analysis:
                        f.write("analysis Transient\n")
                    if deferred_support_motions:
                        f.write(f"eigen {_format_list(support_motion_eigen)}\n")
                        _emit_support_motions(
                            f, support_pattern_tag, support_motions, ts_tags
                        )
                    if len(solver_chain) > 1:
                        _emit_retry_loop(f, "tr", stage_steps, stage_dt, solver_chain)
                        stage_transient_nl_emits_analyze = False
                elif stage_type == "modal_eigen":
                    num_modes = int(stage_analysis.get("num_modes", 0))
                    if num_modes < 1:
                        raise ValueError("modal_eigen requires num_modes >= 1")
                else:
                    raise ValueError(f"unsupported staged analysis type: {stage_type}")

                if stage_type == "transient_linear" or (
                    stage_type == "transient_nonlinear"
                    and stage_transient_nl_emits_analyze
                ):
                    f.write(f"analyze {stage_steps} {stage_dt}\n")
                elif stage_type == "modal_eigen":
                    num_modes = int(stage_analysis.get("num_modes", 0))
                    standard = (
                        "-standard -symmBandLapack "
                        if stage_analysis.get("standard_eigen")
                        else ""
                    )
                    f.command(
                        f"eigen {standard}{num_modes}", result="strut_modal_lambda"
                    )
                elif stage_type == "static_nonlinear":
                    integrator = stage_analysis.get(
                        "integrator", {"type": "LoadControl"}
                    )
                    if stage_static_nl_post is not None:
                        stage_static_nl_post()
                    elif integrator.get("type", "LoadControl") == "LoadControl":
                        f.call("analyze", stage_steps, result="strut_nl_ok")
                        f.fail_if("strut_nl_ok")
                elif stage_type == "transient_nonlinear":
                    # The staged transient_nonlinear branch above either emitted a single
                    # `analyze` or a per-step fallback loop.
                    pass
                else:
                    f.write(f"analyze {stage_steps}\n")

                _emit_print_commands(f, stage)

                load_const = stage.get("load_const")
                if load_const is not None and load_const is not False:
                    if isinstance(load_const, dict):
                        lc_time = float(load_const.get("time", 0.0))
                    elif isinstance(load_const, bool):
                        lc_time = 0.0
                    else:
                        lc_time = float(load_const)
                    f.write(f"loadConst -time {lc_time}\n")
                    active_constant_tag = None
                    previous_stage_constants = ([], [])
            return

        if analysis.get("creep_enabled", False):
            f.write("setCreep 1\n")
        if steps < 1:
            raise ValueError("analysis steps must be >= 1")
        if mp_constraints and constraints_handler not in (
            "Transformation",
            "Lagrange",
            "Penalty",
        ):
            raise ValueError(
                "mp_constraints require Transformation, Lagrange, or Penalty"
            )
        numberer = _analysis_numberer(analysis)
        support_pattern_tag = (
            max(
                (
                    int(excitation.get("tag", 1))
                    for excitation in [
                        pattern or {},
                        *(pattern or {}).get("excitations", []),
                    ]
                ),
                default=0,
            )
            + 1
        )
        _emit_support_motions(
            f, support_pattern_tag, analysis.get("support_motions", []), ts_tags
        )
        system_line = _analysis_system_line(analysis)
        if bool(data.get("initialize", False)):
            f.write("initialize\n")
        f.write(_constraints_line(analysis, constraints_handler) + "\n")
        f.write(f"numberer {numberer}\n")
        f.write(system_line + "\n")
        if analysis_type == "static_linear":
            f.write("test NormUnbalance 1.0e-12 10\n")
            f.write("algorithm Linear\n")
            f.write("integrator LoadControl 1.0\n")
            f.write("analysis Static\n")
        elif analysis_type == "static_nonlinear":
            solver_chain = _normalize_nonlinear_solver_chain(
                analysis,
                analysis_label="static_nonlinear",
                default_algorithm="Newton",
                default_test_type="NormUnbalance",
                default_tol=1.0e-10,
                default_max_iters=20,
            )
            primary_attempt = solver_chain[0]
            f.write(
                _test_command_line(
                    primary_attempt["tcl_test_type"],
                    primary_attempt["tol"],
                    primary_attempt["max_iters"],
                    primary_attempt.get("test_print_flag"),
                    primary_attempt.get("test_extra_args"),
                    primary_attempt.get("test_unbalance_tol"),
                    primary_attempt.get("test_max_incr"),
                )
                + "\n"
            )
            f.write(f"algorithm {primary_attempt['algorithm_cmd']}\n")
            integrator = analysis.get("integrator", {"type": "LoadControl"})
            integrator_type = integrator.get("type", "LoadControl")
            if integrator_type == "LoadControl":
                f.write(_load_control_integrator_line(integrator, 1.0 / steps) + "\n")
                f.write("analysis Static\n")
                if len(solver_chain) > 1:
                    static_nl_post = partial(
                        _emit_retry_loop,
                        f,
                        kind="nl",
                        steps=int(steps),
                        dt=None,
                        solver_chain=solver_chain,
                    )
            elif integrator_type == "EQPath":
                f.write(
                    f"integrator EQPath {integrator['arc_length']} {integrator['method']}\n"
                )
                f.write("analysis Static\n")
            elif integrator_type == "MinUnbalDispNorm":
                f.write(_min_unbal_disp_norm_integrator_line(integrator) + "\n")
                f.write("analysis Static\n")
            elif integrator_type in {"ArcLength", "ArcLength1"}:
                arc = integrator["arc_length"]
                alpha = integrator.get("alpha", 1.0)
                f.write(f"integrator {integrator_type} {arc} {alpha}\n")
                f.write("analysis Static\n")
            elif integrator_type == "HSConstraint":
                arc = integrator["arc_length"]
                psi_u = integrator.get("psi_u", 1.0)
                psi_f = integrator.get("psi_f", 1.0)
                u_ref = integrator.get("u_ref", 1.0)
                f.write(f"integrator HSConstraint {arc} {psi_u} {psi_f} {u_ref}\n")
                f.write("analysis Static\n")
            elif integrator_type == "DisplacementControl":
                node = integrator.get("node")
                dof = integrator.get("dof")
                if node is None or dof is None:
                    raise ValueError("DisplacementControl requires node and dof")
                cutback, max_cutbacks, min_du = _validate_displacement_control_cutback(
                    integrator, "DisplacementControl"
                )
                f.write("analysis Static\n")
                dc_integrator_line = _displacement_control_integrator_line(
                    integrator,
                    node,
                    dof,
                    "$strut_dc_try_du",
                )
                targets = integrator.get("targets")
                if targets is not None:
                    if not isinstance(targets, list) or len(targets) == 0:
                        raise ValueError(
                            "DisplacementControl targets must be a non-empty list"
                        )
                    static_nl_post = partial(
                        _emit_displacement_control,
                        f,
                        node,
                        dof,
                        dc_integrator_line,
                        targets,
                        cutback,
                        max_cutbacks,
                        min_du,
                        solver_chain,
                    )
                else:
                    du = integrator.get("du")
                    if du is None:
                        raise ValueError(
                            "DisplacementControl requires du when targets are omitted"
                        )
                    step_targets = [float(du) * float(i + 1) for i in range(steps)]
                    static_nl_post = partial(
                        _emit_displacement_control,
                        f,
                        node,
                        dof,
                        dc_integrator_line,
                        step_targets,
                        cutback,
                        max_cutbacks,
                        min_du,
                        solver_chain,
                        relative=True,
                        zero_increment=float(du) == 0.0,
                    )
            else:
                raise ValueError(
                    f"unsupported static_nonlinear integrator: {integrator_type}"
                )
        elif analysis_type == "transient_linear":
            dt = analysis.get("dt")
            if dt is None or dt <= 0.0:
                raise ValueError("transient_linear requires dt > 0")
            integrator = analysis.get("integrator", {"type": "Newmark"})
            integrator_command = _transient_integrator_command(integrator)
            f.write("test NormUnbalance 1.0e-12 10\n")
            f.write("algorithm Linear\n")
            f.write(integrator_command + "\n")
            f.write("analysis Transient\n")
        elif analysis_type == "transient_nonlinear":
            dt = analysis.get("dt")
            if dt is None or dt <= 0.0:
                raise ValueError("transient_nonlinear requires dt > 0")
            solver_chain = _normalize_nonlinear_solver_chain(
                analysis,
                analysis_label="transient_nonlinear",
                default_algorithm="Newton",
                default_test_type="NormUnbalance",
                default_tol=1.0e-10,
                default_max_iters=20,
            )
            integrator = analysis.get("integrator", {"type": "Newmark"})
            integrator_command = _transient_integrator_command(integrator)
            primary_attempt = solver_chain[0]
            f.write(
                _test_command_line(
                    primary_attempt["tcl_test_type"],
                    primary_attempt["tol"],
                    primary_attempt["max_iters"],
                    primary_attempt.get("test_print_flag"),
                    primary_attempt.get("test_extra_args"),
                    primary_attempt.get("test_unbalance_tol"),
                    primary_attempt.get("test_max_incr"),
                )
                + "\n"
            )
            f.write(f"algorithm {primary_attempt['algorithm_cmd']}\n")
            f.write(integrator_command + "\n")
            f.write("analysis Transient\n")
            if len(solver_chain) > 1:
                _emit_retry_loop(f, "tr", int(steps), dt, solver_chain)
                transient_nonlinear_emits_analyze = False
        elif analysis_type == "modal_eigen":
            num_modes = int(analysis.get("num_modes", 0))
            if num_modes < 1:
                raise ValueError("modal_eigen requires num_modes >= 1")
        else:
            raise ValueError(f"unsupported analysis type: {analysis_type}")

        # Recorders
        _emit_recorders(
            f,
            recorders,
            node_by_id,
            ndf,
            direct_material_recorders,
            ssp_quad_tags,
            shell_section_recorder_tags,
            wall3d_tags,
            group_tcl_recorders=group_tcl_recorders,
        )

        if analysis_type == "transient_linear" or (
            analysis_type == "transient_nonlinear" and transient_nonlinear_emits_analyze
        ):
            f.write(f"analyze {steps} {dt}\n")
        elif analysis_type == "modal_eigen":
            num_modes = int(analysis.get("num_modes", 0))
            standard = (
                "-standard -symmBandLapack " if analysis.get("standard_eigen") else ""
            )
            f.command(f"eigen {standard}{num_modes}", result="strut_modal_lambda")
            modal_outputs = {}
            for rec in recorders:
                if rec.get("type") != "modal_eigen":
                    continue
                output = rec.get("output", "modal")
                if output not in modal_outputs:
                    modal_outputs[output] = rec
                    f.eigenvalues(f"{output}_eigenvalues.out", "strut_modal_lambda")

                modes = rec.get("modes", [])
                if not isinstance(modes, list) or len(modes) == 0:
                    raise ValueError("modal_eigen recorder requires non-empty modes")
                nodes_out = rec.get("nodes", [])
                dofs = rec.get("dofs", [])
                if not isinstance(nodes_out, list) or len(nodes_out) == 0:
                    raise ValueError("modal_eigen recorder requires non-empty nodes")
                if not isinstance(dofs, list) or len(dofs) == 0:
                    raise ValueError("modal_eigen recorder requires non-empty dofs")
                for mode in modes:
                    mode_no = int(mode)
                    if mode_no < 1 or mode_no > num_modes:
                        raise ValueError("modal_eigen recorder mode out of range")
                    for node_id in nodes_out:
                        if node_id not in node_by_id:
                            raise ValueError(
                                f"modal_eigen recorder node {node_id} not found"
                            )

                        for dof in dofs:
                            if dof < 1 or dof > ndf:
                                raise ValueError(
                                    f"modal_eigen dof {dof} out of range 1..{ndf}"
                                )
                        f.mode_shape(
                            f"{output}_mode{mode_no}_node{int(node_id)}.out",
                            int(node_id),
                            mode_no,
                            list(map(int, dofs)),
                        )
        elif analysis_type == "static_nonlinear":
            integrator = analysis.get("integrator", {"type": "LoadControl"})
            if "start_time" in analysis:
                f.write(f"setTime {analysis['start_time']}\n")
            if static_nl_post is not None:
                static_nl_post()
            elif integrator.get("type", "LoadControl") == "LoadControl":
                f.call("analyze", steps, result="strut_nl_ok")
                f.fail_if("strut_nl_ok")
        else:
            f.write(f"analyze {steps}\n")

        _emit_print_commands(f, analysis)


if __name__ == "__main__":
    main()
