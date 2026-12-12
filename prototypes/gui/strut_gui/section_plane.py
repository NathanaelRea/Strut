"""Geometry and positive-side equilibrium for arbitrary section planes."""

from dataclasses import dataclass
from math import dist, hypot, isclose, isfinite

from .domain import BEAMS, TRUSSES


def difference(a, b):
    return tuple(x - y for x, y in zip(a, b, strict=True))


def cross(a, b):
    x, y, z = a
    u, v, w = b
    return (y * w - z * v, z * u - x * w, x * v - y * u)


def plane_geometry(plane, tolerance):
    def vector(key):
        values = plane.get(key)
        if (
            not isinstance(values, (list, tuple))
            or len(values) != 3
            or not all(type(v) in (int, float) and isfinite(v) for v in values)
        ):
            raise ValueError(f"Plane {key} must contain three finite coordinates")
        return values

    if not isinstance(plane, dict) or not {"normal", "point"} <= plane.keys():
        raise ValueError("Pass a plane with a normal and point")
    if type(tolerance) not in (int, float) or not isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be finite and nonnegative")
    normal, point = vector("normal"), vector("point")
    scale = max(map(abs, normal))
    if not scale:
        raise ValueError("Plane normal must be nonzero")
    scaled = [v / scale for v in normal]
    length = hypot(*scaled)
    normal = [v / length for v in scaled]
    return normal, point


@dataclass(frozen=True)
class MemberCut:
    tag: int
    ends: tuple
    point: tuple
    ratio: float
    positive: int
    terms: tuple
    beam: bool
    transform: dict


def plane_terms(run, model, field, tags, plane, tolerance, cut_nodes):
    normal, point = plane_geometry(plane, tolerance)
    if "elements" in plane:
        scope = plane["elements"]
        if (
            not isinstance(scope, list)
            or not scope
            or any(type(tag) is not int or tag not in tags for tag in scope)
        ):
            raise ValueError(
                "Plane scope requires known element tags in the selected group"
            )
        tags = set(scope)
    nodal, members = [], []
    transforms = {
        str(transform["tag"]): transform
        for transform in getattr(model, "properties", {}).get("transforms", [])
    }
    for tag in sorted(tags):
        element = model.elements[tag]
        nodes = element["nodes"]
        ends = tuple(model.nodes[node]["coords"] for node in nodes)
        distances = [
            sum(n * v for n, v in zip(normal, difference(end, point), strict=True))
            for end in ends
        ]
        if not distances or max(distances) <= tolerance or min(distances) > tolerance:
            continue
        if tag not in field.entities:
            raise ValueError(f"Element {tag} lacks global force capture")
        if min(distances) >= -tolerance:
            boundary = {
                node for node, d in zip(nodes, distances, strict=True) if d <= tolerance
            }
            nodal.extend(
                run.cut_terms(model, field, {tag}, boundary, (0, 0, 0), cut_nodes)
            )
            continue
        kind = element["type"].lower()
        if len(nodes) != 2 or kind not in BEAMS | TRUSSES:
            raise ValueError(f"Plane cuts through unsupported element {tag} ({kind})")
        if getattr(model, "transient", False):
            raise ValueError(f"Element {tag} interior cut requires static results")
        transform = transforms.get(
            str(element.get("props", {}).get("crdTransformation")), {}
        )
        if any(any(transform.get(key, ())) for key in ("iOffset", "jOffset")):
            raise ValueError(f"Element {tag} has unsupported member offsets")
        a, b = distances
        ratio = a / (a - b)
        chord = difference(ends[1], ends[0])
        intersection = tuple(
            x + ratio * dx for x, dx in zip(ends[0], chord, strict=True)
        )
        terms = []
        for node in nodes:
            end_terms = run.cut_terms(model, field, {tag}, {node}, (0, 0, 0))
            if len(end_terms) != 1:
                raise ValueError(f"Element {tag} lacks global end forces")
            terms.append(end_terms[0][1])
        members.append(
            MemberCut(
                tag,
                ends,
                intersection,
                ratio,
                int(b > 0),
                tuple(terms),
                kind in BEAMS,
                transform,
            )
        )
    return nodal, members


def load_factor(stage, load, time, tag):
    pattern = load["pattern"]
    series = load["series"].lower()
    final = stage.get("memberLoadFactors", {})
    if series not in {"linear", "constant"} or pattern not in final:
        raise ValueError(f"Element {tag} lacks supported member load factors")
    factor = final[pattern]
    if series == "constant" or time == stage["memberLoadTime"]:
        return factor
    initial_time = stage["initialTime"]
    initial = stage["initialFactors"].get(pattern)
    final_time = stage["memberLoadTime"]
    if initial is None or initial_time is None:
        raise ValueError(f"Element {tag} lacks initial member load factors")
    if final_time:
        slope = factor / final_time
    elif initial_time:
        slope = initial / initial_time
    else:
        raise ValueError(f"Element {tag} has ambiguous member load factors")
    if not isclose(
        initial, slope * initial_time, rel_tol=1e-8, abs_tol=1e-12
    ) or not isclose(factor, slope * final_time, rel_tol=1e-8, abs_tol=1e-12):
        raise ValueError(f"Element {tag} has inconsistent member load factors")
    return time * slope


def member_loads(run, cut, stage, step, time, length):
    if stage is None:
        raise ValueError(f"Element {cut.tag} lacks member load metadata")
    ndm = run.details.geometry.ndm
    loads = []
    for load in stage["loads"]:
        parsed = run.parse_member_load(load["args"], cut.tag, 3 if ndm == 2 else 6)
        if parsed is False:
            continue
        if parsed is None or not cut.beam:
            raise ValueError(f"Element {cut.tag} has an unsupported member load")
        transverse, axial, position = parsed
        if not all(map(isfinite, (*transverse, axial))) or (
            position is not None and not 0 <= position <= 1
        ):
            raise ValueError(f"Element {cut.tag} has invalid member load data")
        factor = load_factor(stage, load, time, cut.tag)
        loads.append(((axial, *transverse), position, factor))
    if not loads:
        return [], False

    chord = difference(cut.ends[1], cut.ends[0])
    x = tuple(v / length for v in chord)
    used_axes = False
    if ndm == 2:
        axes = (x, (-x[1], x[0], 0))
    else:
        try:
            axes = tuple(
                run.field(f"memberAxes.{i}").entity_at_step(cut.tag, step)
                for i in range(1, 4)
            )
            used_axes = True
        except FileNotFoundError as exc:
            z = cut.transform.get("vecInLocXZPlane")
            if cut.transform.get("type") != "LinearCrdTransf3d" or not z:
                raise ValueError(
                    f"Element {cut.tag} lacks local axes at this frame"
                ) from exc
            y = cross(z, x)
            if not (length_y := hypot(*y)):
                raise ValueError(
                    f"Element {cut.tag} has unsupported member axes"
                ) from exc
            y = tuple(v / length_y for v in y)
            axes = (x, y, cross(x, y))
        if (
            dist(axes[0], x) > 1e-6
            or dist(cross(*axes[:2]), axes[2]) > 1e-6
            or any(abs(hypot(*axis) - 1) > 1e-6 for axis in axes)
        ):
            raise ValueError(f"Element {cut.tag} has unsupported member axes")

    return (
        [
            (
                tuple(
                    factor
                    * sum(v * axis[i] for v, axis in zip(local, axes, strict=True))
                    for i in range(3)
                ),
                position,
            )
            for local, position, factor in loads
        ],
        used_axes,
    )


def member_result(run, cut, values, stage, step, time, origin):
    length = dist(*cut.ends)
    loads, used_axes = member_loads(run, cut, stage, step, time, length)

    def end_action(end):
        wrench = [values[at] if at is not None else 0 for at in cut.terms[end]]
        return wrench[:3], wrench[3:]

    def load_actions(lo, hi):
        for vector, position in loads:
            if position is None:
                weight = (hi - lo) * length
                position = (lo + hi) / 2
            elif lo - 1e-14 <= position <= hi + 1e-14:
                weight = 1
            else:
                continue
            point = tuple(
                (1 - position) * a + position * b
                for a, b in zip(*cut.ends, strict=True)
            )
            yield point, tuple(weight * v for v in vector), (0, 0, 0)

    def resultant(actions, about):
        force, moment = [0.0] * 3, [0.0] * 3
        scale = 1.0
        for point, f, m in actions:
            lever = cross(difference(point, about), f)
            scale = max(scale, hypot(*f), hypot(*m) / length, hypot(*lever) / length)
            for i in range(3):
                force[i] += f[i]
                moment[i] += m[i] + lever[i]
        return force, moment, scale

    ends = [(point, *end_action(i)) for i, point in enumerate(cut.ends)]
    force, moment, scale = resultant((*ends, *load_actions(0, 1)), cut.point)
    if max(hypot(*force), hypot(*moment) / length) > 5e-6 * scale:
        raise ValueError(
            f"Element {cut.tag} end forces do not balance its member loads"
        )
    # Assign a point load on the cut to the positive free body.
    lo, hi = (cut.ratio, 1) if cut.positive else (0, cut.ratio)
    force, moment, _ = resultant((ends[cut.positive], *load_actions(lo, hi)), origin)
    return [-v for v in force], [-v for v in moment], used_axes
