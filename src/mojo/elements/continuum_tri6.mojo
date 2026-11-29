"""Shape functions and boundary pressure of OpenSees SixNodeTri."""

from std.collections import List


comptime _Point = SIMD[DType.float64, 4]


def tri6_shape(s: Float64, t: Float64, i: Int) -> _Point:
    var third = 1.0 - s - t
    if i == 0:
        return _Point(s * (2.0 * s - 1.0), 4.0 * s - 1.0, 0.0, 0.0)
    if i == 1:
        return _Point(t * (2.0 * t - 1.0), 0.0, 4.0 * t - 1.0, 0.0)
    if i == 2:
        return _Point(
            third * (1.0 - 2.0 * s - 2.0 * t),
            -3.0 + 4.0 * s + 4.0 * t,
            -3.0 + 4.0 * t + 4.0 * s,
            0.0,
        )
    if i == 3:
        return _Point(4.0 * s * t, 4.0 * t, 4.0 * s, 0.0)
    if i == 4:
        return _Point(4.0 * t * third, -4.0 * t, 4.0 - 4.0 * s - 8.0 * t, 0.0)
    return _Point(4.0 * s * third, 4.0 - 4.0 * t - 8.0 * s, -4.0 * s, 0.0)


def apply_tri6_pressure(mut force: List[Float64], coords: List[_Point], pressure: Float64):
    for a in range(3):
        var b = (a + 1) % 3
        var mid = a + 3
        var first = coords[mid] - coords[a]
        # The OpenSees closing segment uses node 4's coordinates at node 1.
        var last = coords[3 if a == 2 else b] - coords[mid]
        var corner_scale = pressure * (1.0 / 3.0)
        var mid_scale = pressure * (2.0 / 3.0)
        force[2 * a] += corner_scale * first[1]
        force[2 * a + 1] -= corner_scale * first[0]
        force[2 * mid] += mid_scale * first[1]
        force[2 * mid + 1] -= mid_scale * first[0]
        force[2 * mid] += mid_scale * last[1]
        force[2 * mid + 1] -= mid_scale * last[0]
        force[2 * b] += corner_scale * last[1]
        force[2 * b + 1] -= corner_scale * last[0]
