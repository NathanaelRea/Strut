from std.math import cos, pi
from std.os import abort


def _newton_cotes(count: Int, mut xis: List[Float64], mut weights: List[Float64]):
    if count == 2:
        xis = [-1.0, 1.0]
        weights = [1.0, 1.0]
    elif count == 3:
        xis = [-1.0, 0.0, 1.0]
        weights = [0.333333333333333, 1.333333333333333, 0.333333333333333]
    elif count == 4:
        xis = [-1.0, -0.3333333333, 0.3333333333, 1.0]
        weights = [0.25, 0.75, 0.75, 0.25]
    elif count == 5:
        xis = [-1.0, -0.5, 0.0, 0.5, 1.0]
        weights = [0.1555555556, 0.7111111111, 0.2666666667, 0.7111111111, 0.1555555556]
    elif count == 6:
        xis = [-1.0, -0.6, -0.2, 0.2, 0.6, 1.0]
        weights = [
            0.1319444444,
            0.5208333333,
            0.3472222222,
            0.3472222222,
            0.5208333333,
            0.1319444444,
        ]
    elif count == 7:
        xis = [-1.0, -0.6666666667, -0.3333333333, 0.0, 0.3333333333, 0.6666666667, 1.0]
        weights = [
            0.09761904762,
            0.5142857143,
            0.06428571429,
            0.6476190476,
            0.06428571429,
            0.5142857143,
            0.09761904762,
        ]
    elif count == 8:
        xis = [
            -1.0,
            -0.7142857143,
            -0.4285714286,
            -0.1428571429,
            0.1428571429,
            0.4285714286,
            0.7142857143,
            1.0,
        ]
        weights = [
            0.0869212963,
            0.4140046296,
            0.153125,
            0.3459490741,
            0.3459490741,
            0.153125,
            0.4140046296,
            0.0869212963,
        ]
    elif count == 9:
        xis = [-1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0]
        weights = [
            0.0697707231,
            0.4153791887,
            -0.06546737213,
            0.7404585538,
            -0.3202821869,
            0.7404585538,
            -0.06546737213,
            0.4153791887,
            0.0697707231,
        ]
    elif count == 10:
        xis = [
            -1.0,
            -0.7777777778,
            -0.5555555556,
            -0.3333333333,
            -0.1111111111,
            0.1111111111,
            0.3333333333,
            0.5555555556,
            0.77777777778,
            1.0,
        ]
        weights = [
            0.06377232143,
            0.3513616071,
            0.02410714286,
            0.4317857143,
            0.1289732143,
            0.1289732143,
            0.4317857143,
            0.02410714286,
            0.3513616071,
            0.06377232143,
        ]
    else:
        abort("NewtonCotes requires 2 to 10 points")


def regular_beam_quadrature(
    rule: String, count: Int, mut xis: List[Float64], mut weights: List[Float64]
):
    if rule == "NewtonCotes":
        _newton_cotes(count, xis, weights)
        return
    xis.resize(count, 0.0)
    weights.resize(count, 0.0)
    if rule == "Chebyshev":
        # The released factory constructs a first-kind rule in descending order.
        var angle = Float64(pi) / Float64(count)
        for i in range(count):
            xis[i] = cos(Float64(2 * i + 1) * Float64(pi) / Float64(2 * count))
            weights[i] = angle
        return
    var step = 2.0 / Float64(count - 1)
    if rule == "CompositeSimpson":
        # Preserve OpenSees' interval count and its resulting locations and weights.
        step = 2.0 / Float64((count + 1) // 2)
    xis[0] = -1.0
    xis[count - 1] = 1.0
    for i in range(1, count - 1):
        xis[i] = -1.0 + step * Float64(i)
    if rule == "Trapezoidal":
        weights[0] = 0.5 * step
        weights[count - 1] = weights[0]
        for i in range(1, count - 1):
            weights[i] = step
        return
    weights[0] = step / 3.0
    weights[count - 1] = weights[0]
    for i in range(1, count, 2):
        weights[i] = 4.0 * step / 3.0
    for i in range(2, count - 1, 2):
        weights[i] = 2.0 * step / 3.0
