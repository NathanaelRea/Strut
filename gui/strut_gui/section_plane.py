"""Geometry and positive-side equilibrium for arbitrary section planes.

Interior beam and truss cuts use the recorded global resisting end forces at
each frame, including transient frames. This is the element `forces` response.
The result does not reconstruct inertia or Rayleigh damping along the member.
Beam equilibrium includes recorded full-span uniform and point member loads
with resolvable Constant or Linear factors. Truss equilibrium uses end forces
alone. Each frame must balance in both force and moment on the model chord.
"""

from dataclasses import dataclass
from math import atan2, dist, hypot, isclose, isfinite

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
        if len(nodes) >= 3 and plane.get("continuum") == "mean":
            members.append(
                continuum_cut(
                    run, model, field, tag, kind, nodes, ends, normal, distances
                )
            )
            continue
        if len(nodes) != 2 or kind not in BEAMS | TRUSSES:
            raise ValueError(f"Plane cuts through unsupported element {tag} ({kind})")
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
    if isinstance(cut, ContinuumCut):
        return cut.result(values, origin)
    length = dist(*cut.ends)
    loads, used_axes = member_loads(run, cut, stage, step, time, length)

    def end_action(end):
        wrench = [values[at] if at is not None else 0 for at in cut.terms[end]]
        if not all(map(isfinite, wrench)):
            raise ValueError(f"Element {cut.tag} has nonfinite global end forces")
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
    if not all(map(isfinite, (*force, *moment, scale))) or (
        max(hypot(*force), hypot(*moment) / length) > 5e-6 * scale
    ):
        raise ValueError(
            f"Element {cut.tag} end forces do not balance its member loads"
        )
    # Assign a point load on the cut to the positive free body.
    lo, hi = (cut.ratio, 1) if cut.positive else (0, cut.ratio)
    force, moment, _ = resultant((ends[cut.positive], *load_actions(lo, hi)), origin)
    return [-v for v in force], [-v for v in moment], used_axes


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def mean(points):
    return tuple(sum(c) / len(points) for c in zip(*points, strict=True))


def normalized(v):
    length = hypot(*v)
    if not length:
        raise ValueError("Degenerate cut geometry")
    return tuple(x / length for x in v)


def polygon_section(points, normal):
    """Area and centroid of a convex planar section, triangulated about an interior point."""
    center = mean(points)
    u = normalized(difference(points[0], center))
    v = cross(normal, u)

    def angle(p):
        r = difference(p, center)
        return atan2(dot(v, r), dot(u, r))

    ring = sorted(points, key=angle)
    area = 0
    centroid = [0.0] * 3
    for a, b in zip(ring, ring[1:] + ring[:1], strict=True):
        weight = hypot(*cross(difference(a, center), difference(b, center))) / 2
        area += weight
        for i, x in enumerate(mean([center, a, b])):
            centroid[i] += x * weight
    if not area:
        raise ValueError("Degenerate solid section")
    return area, tuple(x / area for x in centroid)


@dataclass(frozen=True)
class ContinuumCut:
    """Constant-resultant recovery by virtual work on a linear displacement field.

    For nodal translations u_i = (x_i - center) dot n, internal work is
    measure * mean(stress) @ n. Use the section measure and the negative
    co-normal to get the force on the kept side. Apply the same first moment
    to shell nodal couples. This cannot resolve stress gradients.
    """

    tag: int
    point: tuple
    weights: tuple
    terms: tuple
    size: float

    def result(self, values, origin):
        wrench = [0.0] * 6
        total = [0.0] * 6
        scale = 0
        for w, (position, offsets) in zip(self.weights, self.terms, strict=True):
            f = [values[i] if i is not None else 0 for i in offsets]
            if not all(map(isfinite, f)):
                raise ValueError(f"Element {self.tag} has nonfinite nodal forces")
            arm = cross(difference(position, self.point), f[:3])
            scale = max(scale, hypot(*f[:3]), hypot(*f[3:]) / self.size)
            for j in range(6):
                total[j] += f[j] + (arm[j - 3] if j >= 3 else 0)
                wrench[j] += w * f[j]
        if max(hypot(*total[:3]), hypot(*total[3:]) / self.size) > max(
            1e-10, scale * 1e-5
        ):
            raise ValueError(
                f"Element {self.tag} is not self-equilibrated. Use a mesh-edge cut for applied element loads."
            )
        lever = cross(difference(self.point, origin), wrench[:3])
        return (
            wrench[:3],
            [m + t for m, t in zip(wrench[3:], lever, strict=True)],
            False,
        )


def continuum_cut(run, model, field, tag, kind, nodes, ends, normal, distances):
    n = len(nodes)
    size = max(dist(ends[0], p) for p in ends)
    eps = size * 1e-8
    if not size:
        raise ValueError(f"Element {tag} is degenerate")
    a, b, c = ends[:3]
    ab, ac = difference(b, a), difference(c, a)
    surface = n in (3, 4) and any(
        k in kind for k in ("shell", "quad", "mitc", "plate", "dkg")
    )
    if surface:
        axis = normalized(cross(ab, ac))
        edges = [(i, (i + 1) % n) for i in range(n)]
        if any(abs(dot(axis, difference(p, a))) > eps for p in ends):
            raise ValueError(f"Element {tag} must be planar")
        if any(
            dot(
                axis,
                cross(
                    difference(ends[j], ends[i]), difference(ends[(j + 1) % n], ends[j])
                ),
            )
            <= 0
            for i, j in edges
        ):
            raise ValueError(f"Element {tag} must be convex")
        measure, _ = polygon_section(ends, axis)
        normal = normalized(
            tuple(x - dot(normal, axis) * y for x, y in zip(normal, axis, strict=True))
        )
    elif n == 8 and "brick" in kind:
        # Restrict the volume and edge mapping to affine eight-node bricks.
        ad, ae = difference(ends[3], a), difference(ends[4], a)
        measure = abs(dot(cross(ab, ad), ae))
        for i, j, k in ((1, 3, 2), (1, 4, 5), (3, 4, 7), (2, 4, 6)):
            if dist(difference(ends[k], ends[i]), difference(ends[j], a)) > eps:
                raise ValueError(f"Element {tag} must be an affine brick")
        edges = [(i, i // 4 * 4 + (i + 1) % 4) for i in range(8)] + [
            (i, i + 4) for i in range(4)
        ]
    elif n == 4 and "tetra" in kind:
        measure = abs(dot(cross(ab, ac), difference(ends[3], a))) / 6
        edges = [(i, j) for i in range(4) for j in range(i)]
    else:
        raise ValueError(f"Plane cuts through unsupported element {tag} ({kind})")
    if measure <= 1e-12 * size ** (2 if surface else 3):
        raise ValueError(f"Element {tag} is degenerate")
    hits = []
    for i, j in edges:
        x, y = distances[i], distances[j]
        if x * y > 0 or x == y:
            continue
        t = x / (x - y)
        p = tuple(a + t * (b - a) for a, b in zip(ends[i], ends[j], strict=True))
        if all(dist(q, p) > eps for q in hits):
            hits.append(p)
    if (surface and len(hits) != 2) or (not surface and len(hits) < 3):
        raise ValueError(f"Element {tag} has an unresolved plane intersection")
    if surface:
        section, point = dist(*hits), mean(hits)
    else:
        section, point = polygon_section(hits, normal)
    center = mean(ends)
    weights = tuple(
        -dot(difference(p, center), normal) * section / measure for p in ends
    )
    terms = tuple(
        term
        for node in nodes
        for term in run.cut_terms(model, field, {tag}, {node}, (0, 0, 0))
    )
    if len(terms) != n or any(
        any(i is None for i in offsets[: model.geometry.ndm]) for _, offsets in terms
    ):
        raise ValueError(f"Element {tag} lacks complete nodal forces")
    return ContinuumCut(tag, point, weights, terms, size)
