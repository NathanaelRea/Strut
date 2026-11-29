import math
from itertools import pairwise


def fixed_points_weights(
    rule: str, positions: tuple[float, ...], prescribed: tuple[float, ...]
) -> tuple[float, ...]:
    count = len(positions)
    if rule == "UserDefined":
        if len(prescribed) != count:
            raise ValueError("UserDefined requires a weight for each point")
        return prescribed
    if rule == "MidDistance":
        if prescribed:
            raise ValueError("MidDistance takes section locations only")
        midpoints = tuple(0.5 * (a + b) for a, b in pairwise(positions))
        bounds = (0.0, *midpoints, 1.0)
        return tuple(b - a for a, b in pairwise(bounds))
    if rule == "FixedLocation" and prescribed:
        raise ValueError("FixedLocation takes section locations only")
    fixed = len(prescribed)
    if fixed > count:
        raise ValueError("LowOrder cannot have more fixed weights than points")
    free = count - fixed
    if not free:
        return prescribed
    moments = [
        1.0 / (degree + 1)
        - sum(math.pow(positions[i], degree) * prescribed[i] for i in range(fixed))
        for degree in range(free)
    ]
    powers = [
        [math.pow(position, degree) for position in positions[fixed:]]
        for degree in range(free)
    ]
    from numpy.linalg import solve

    return (*prescribed, *map(float, solve(powers, moments)))


CUSTOM_BEAM_RULES = frozenset(
    {
        "UserDefined",
        "FixedLocation",
        "LowOrder",
        "MidDistance",
        "UserHinge",
        "HingeRadau",
        "HingeRadauTwo",
        "HingeMidpoint",
        "HingeEndpoint",
        "ConcentratedPlasticity",
        "ConcentratedCurvature",
    }
)


def _section_stations(
    count: int, args: tuple[str, ...]
) -> tuple[tuple[int, ...], tuple[float, ...], tuple[float, ...]]:
    if count < 1 or len(args) < 2 * count:
        raise ValueError(
            "beam integration requires one section tag and station per point"
        )
    return (
        tuple(map(int, args[:count])),
        tuple(map(float, args[count : 2 * count])),
        tuple(map(float, args[2 * count :])),
    )


def _user_hinge(args: tuple[str, ...]):
    elastic, left_count = map(int, args[:2])
    right_count_pos = 2 + 3 * left_count
    right_count = int(args[right_count_pos])
    if len(args) != right_count_pos + 1 + 3 * right_count:
        raise ValueError(
            "UserHinge requires a section, location, and weight for each hinge point"
        )
    left, lx, lw = _section_stations(left_count, args[2:right_count_pos])
    right, rx, rw = _section_stations(right_count, args[right_count_pos + 1 :])
    lp_i, lp_j = sum(lw), sum(rw)
    alpha = 0.5 - 0.5 * (lp_i + lp_j)
    beta = 0.5 + 0.5 * (lp_i - lp_j)
    offset = alpha / math.sqrt(3.0)
    return (
        (*left, *right, elastic, elastic),
        (*lx, *rx, beta - offset, beta + offset),
        (*lw, *rw, alpha, alpha),
    )


def custom_beam_sections(rule: str, args: tuple[str, ...]) -> tuple[int, ...]:
    if rule in {"UserDefined", "FixedLocation", "LowOrder", "MidDistance"}:
        sections, _, _ = _section_stations(int(args[0]), args[1:])
        return sections
    if rule == "UserHinge":
        return _user_hinge(args)[0]
    if rule == "ConcentratedPlasticity":
        i, j, e = map(int, args)
        return (i, e, e, e, j)
    i, j, e = int(args[0]), int(args[2]), int(args[4])
    if rule == "ConcentratedCurvature":
        return (i, e, e, e, j)
    if rule == "HingeRadau":
        return (i, e, e, e, e, j)
    if rule == "HingeRadauTwo":
        return (i, i, e, e, j, j)
    return (i, e, e, j)


def custom_beam_quadrature(rule: str, args: tuple[str, ...], length: float):
    if rule in {"UserDefined", "FixedLocation", "LowOrder", "MidDistance"}:
        _, positions, prescribed = _section_stations(int(args[0]), args[1:])
        return (
            positions,
            (0.0,) * len(positions),
            fixed_points_weights(rule, positions, prescribed),
        )
    if rule == "UserHinge":
        _, positions, weights = _user_hinge(args)
        return positions, (0.0,) * len(positions), weights
    if rule in {"ConcentratedPlasticity", "ConcentratedCurvature"}:
        if rule == "ConcentratedPlasticity":
            li = lj = 1.0
            shifts = (0.0, 0.0, 0.0, 0.0, 0.0)
        else:
            li, lj = float(args[1]), float(args[3])
            shifts = (0.0, li, 0.5 * (li - lj), -lj, 0.0)
        base = (0.0, 0.0, 0.5, 1.0, 1.0)
        positions = tuple(x + shift / length for x, shift in zip(base, shifts))
        left, right, *inside = fixed_points_weights(
            "LowOrder", (0.0, 1.0, *positions[1:-1]), (li / length, lj / length)
        )
        return positions, shifts, (left, *inside, right)

    li, lj = float(args[1]), float(args[3])
    gauss = 1.0 / math.sqrt(3.0)
    radau = rule in {"HingeRadau", "HingeRadauTwo"}
    interior_scale = 2.0 if rule == "HingeRadau" else 0.5
    alpha_shift = -interior_scale * (li + lj)
    beta_shift = interior_scale * (li - lj)
    inner = (0.5 * (1.0 - gauss), 0.5 * (1.0 + gauss))
    inner_shifts = (beta_shift - gauss * alpha_shift, beta_shift + gauss * alpha_shift)
    inner_weight = 0.5 + alpha_shift / length
    if radau:
        base = (0.0, 0.0, *inner, 1.0, 1.0)
        ratio = 8.0 / 3.0 if rule == "HingeRadau" else 2.0 / 3.0
        shifts = (0.0, ratio * li, *inner_shifts, -ratio * lj, 0.0)
        outer_weight = 1.0 if rule == "HingeRadau" else 0.25
        hinge_weight = 3.0 * outer_weight
        weights = (
            outer_weight * li / length,
            hinge_weight * li / length,
            inner_weight,
            inner_weight,
            hinge_weight * lj / length,
            outer_weight * lj / length,
        )
    else:
        base = (0.0, *inner, 1.0)
        shifts = (
            0.5 * li if rule == "HingeMidpoint" else 0.0,
            *inner_shifts,
            -0.5 * lj if rule == "HingeMidpoint" else 0.0,
        )
        weights = (li / length, inner_weight, inner_weight, lj / length)
    positions = tuple(x + shift / length for x, shift in zip(base, shifts))
    return positions, shifts, weights
