from std.utils import StaticTuple
from elements.beam_quadrature import regular_beam_quadrature
from std.collections import List
from std.math import cos
from std.os import abort


struct BeamIntegrationCache(Copyable, Movable):
    var integration: String
    var num_int_pts: Int
    var is_valid: Bool
    var xis: List[Float64]
    var weights: List[Float64]

    def __init__(out self):
        self.integration = ""
        self.num_int_pts = 0
        self.is_valid = False
        self.xis = []
        self.weights = []


struct BeamPointQuadrature(ImplicitlyCopyable, Movable):
    var count: Int
    var locations: StaticTuple[Float64, 20]
    var shifts: StaticTuple[Float64, 20]
    var weights: StaticTuple[Float64, 20]

    def __init__(out self):
        self.count = 0
        self.locations = StaticTuple[Float64, 20](fill=0.0)
        self.shifts = StaticTuple[Float64, 20](fill=0.0)
        self.weights = StaticTuple[Float64, 20](fill=0.0)

    def fill_cache(self, mut cache: BeamIntegrationCache):
        cache.xis.resize(self.count, 0.0)
        cache.weights.resize(self.count, 0.0)
        for i in range(self.count):
            cache.xis[i] = self.locations[i]
            cache.weights[i] = self.weights[i]
        cache.integration = "Custom"
        cache.num_int_pts = self.count
        cache.is_valid = True

    def station(
        self, point: Int, reference: Float64, length: Float64, cache: BeamIntegrationCache
    ) -> Float64:
        return cache.xis[point] + self.shifts[point] * (1.0 / length - 1.0 / reference)


def _legendre_polynomial_and_derivative(n: Int, x: Float64) -> Tuple[Float64, Float64, Float64]:
    if n == 0:
        return (1.0, 0.0, 0.0)
    if n == 1:
        return (x, 1.0, 1.0)

    var pnm2 = 1.0
    var pnm1 = x
    for k in range(2, n + 1):
        var kf = Float64(k)
        var pk = ((2.0 * kf - 1.0) * x * pnm1 - (kf - 1.0) * pnm2) / kf
        pnm2 = pnm1
        pnm1 = pk

    var pn = pnm1
    var pn_minus_1 = pnm2
    var denom = x * x - 1.0
    if abs(denom) <= 1.0e-18:
        var x_off = x
        if x_off >= 0.0:
            x_off -= 1.0e-12
        else:
            x_off += 1.0e-12
        var alt = _legendre_polynomial_and_derivative(n, x_off)
        return (pn, pn_minus_1, alt[2])
    var dpn = Float64(n) * (x * pn - pn_minus_1) / denom
    return (pn, pn_minus_1, dpn)


def _sort_points(mut x: List[Float64], mut w: List[Float64]):
    var n = len(x)
    for i in range(1, n):
        var key_x = x[i]
        var key_w = w[i]
        var j = i - 1
        while j >= 0 and x[j] > key_x:
            x[j + 1] = x[j]
            w[j + 1] = w[j]
            j -= 1
        x[j + 1] = key_x
        w[j + 1] = key_w


def _fill_lobatto(num_int_pts: Int, mut x: List[Float64], mut w: List[Float64]):
    if num_int_pts < 2:
        abort("Lobatto integration requires num_int_pts >= 2")

    x.resize(num_int_pts, 0.0)
    w.resize(num_int_pts, 0.0)

    if num_int_pts == 3:
        x[0] = -1.0
        x[1] = 0.0
        x[2] = 1.0
        w[0] = 1.0 / 3.0
        w[1] = 4.0 / 3.0
        w[2] = 1.0 / 3.0
        return

    if num_int_pts == 5:
        x[0] = -1.0
        x[1] = -0.6546536707079772
        x[2] = 0.0
        x[3] = 0.6546536707079772
        x[4] = 1.0
        w[0] = 0.1
        w[1] = 0.5444444444444444
        w[2] = 0.7111111111111111
        w[3] = 0.5444444444444444
        w[4] = 0.1
        return

    var n = num_int_pts
    var m = n - 1
    var n_float = Float64(n)

    x[0] = -1.0
    x[n - 1] = 1.0
    w[0] = 2.0 / (n_float * (n_float - 1.0))
    w[n - 1] = w[0]

    var pi = 3.141592653589793
    for i in range(1, n - 1):
        var guess_angle = pi * Float64(i) / Float64(n - 1)
        var root = cos(guess_angle)

        for _ in range(80):
            var poly = _legendre_polynomial_and_derivative(m, root)
            var pm = poly[0]
            var dpm = poly[2]
            var denom = 1.0 - root * root
            if abs(denom) <= 1.0e-18:
                break
            var ddpm = (2.0 * root * dpm - Float64(m * (m + 1)) * pm) / denom
            if abs(ddpm) <= 1.0e-24:
                break
            var delta = dpm / ddpm
            root -= delta
            if abs(delta) <= 1.0e-14:
                break

        x[i] = root
        var pm_root = _legendre_polynomial_and_derivative(m, root)[0]
        var pm2 = pm_root * pm_root
        if pm2 <= 0.0:
            abort("failed to compute Lobatto integration weights")
        w[i] = 2.0 / (n_float * (n_float - 1.0) * pm2)

    _sort_points(x, w)


def _tabulated_lobatto(points: Int, mut x: List[Float64], mut w: List[Float64]):
    if points == 2:
        x = [-1.0, 1.0]
        w = [1.0, 1.0]
        return

    if points == 3:
        x = [-1.0, 0.0, 1.0]
        w = [0.333333333333333, 1.33333333333333, 0.333333333333334]
        return

    if points == 4:
        x = [-1.0, -0.447213595499958, 0.447213595499958, 1.0]
        w = [
            0.166666666666667,
            0.833333333333333,
            0.833333333333334,
            0.166666666666666,
        ]
        return

    if points == 5:
        x = [-1.0, -0.654653670707977, 0.0, 0.654653670707977, 1.0]
        w = [0.1, 0.544444444444445, 0.711111111111111, 0.544444444444444, 0.1]
        return

    if points == 6:
        x = [
            -1.0,
            -0.765055323929465,
            -0.285231516480645,
            0.285231516480645,
            0.765055323929465,
            1.0,
        ]
        w = [
            0.0666666666666666,
            0.378474956297848,
            0.554858377035486,
            0.554858377035487,
            0.378474956297848,
            0.0666666666666668,
        ]
        return

    if points == 7:
        x = [
            -1.0,
            -0.830223896278567,
            -0.468848793470714,
            0.0,
            0.468848793470714,
            0.830223896278567,
            1.0,
        ]
        w = [
            0.0476190476190473,
            0.276826047361566,
            0.431745381209863,
            0.487619047619048,
            0.431745381209863,
            0.276826047361567,
            0.047619047619048,
        ]
        return

    if points == 8:
        x = [
            -1.0,
            -0.871740148509606,
            -0.591700181433143,
            -0.209299217902479,
            0.209299217902479,
            0.591700181433143,
            0.871740148509607,
            1.0,
        ]
        w = [
            0.0357142857142856,
            0.210704227143506,
            0.341122692483505,
            0.412458794658704,
            0.412458794658703,
            0.341122692483505,
            0.210704227143506,
            0.0357142857142862,
        ]
        return

    if points == 9:
        x = [
            -1.0,
            -0.899757995411461,
            -0.677186279510738,
            -0.363117463826178,
            0.0,
            0.363117463826178,
            0.677186279510738,
            0.899757995411461,
            1.0,
        ]
        w = [
            0.0277777777777778,
            0.165495361560806,
            0.274538712500162,
            0.346428510973046,
            0.371519274376417,
            0.346428510973047,
            0.274538712500161,
            0.165495361560806,
            0.0277777777777781,
        ]
        return

    if points == 10:
        x = [
            -1.0,
            -0.919533908166459,
            -0.738773865105505,
            -0.477924949810445,
            -0.165278957666387,
            0.165278957666387,
            0.477924949810445,
            0.738773865105505,
            0.919533908166459,
            1.0,
        ]
        w = [
            0.0222222222222225,
            0.13330599085107,
            0.224889342063126,
            0.292042683679684,
            0.327539761183898,
            0.327539761183897,
            0.292042683679685,
            0.224889342063126,
            0.13330599085107,
            0.0222222222222225,
        ]
        return

    abort("tabulated Lobatto integration requires 2 to 10 points")


def tabulated_lobatto_cache_ensure(mut cache: BeamIntegrationCache, points: Int):
    if cache.is_valid and cache.integration == "LobattoTabulated" and cache.num_int_pts == points:
        return
    _tabulated_lobatto(points, cache.xis, cache.weights)
    for i in range(points):
        cache.xis[i] = 0.5 * (cache.xis[i] + 1.0)
        cache.weights[i] *= 0.5
    cache.integration = "LobattoTabulated"
    cache.num_int_pts = points
    cache.is_valid = True


def _tabulated_legendre(num_int_pts: Int, mut x: List[Float64], mut w: List[Float64]):
    # OpenSees uses rounded tabulated nodes and weights through order ten.
    if num_int_pts == 1:
        x = [0.0]
        w = [2.0]
        return
    if num_int_pts == 2:
        x = [-0.577350269189626, 0.577350269189626]
        w = [1.0, 1.0]
        return
    if num_int_pts == 3:
        x = [-0.774596669241483, 0.0, 0.774596669241483]
        w = [0.555555555555556, 0.888888888888889, 0.555555555555556]
        return
    if num_int_pts == 4:
        x = [-0.861136311594053, -0.339981043584856, 0.339981043584856, 0.861136311594053]
        w = [0.347854845137454, 0.652145154862546, 0.652145154862546, 0.347854845137454]
        return
    if num_int_pts == 5:
        x = [-0.906179845938664, -0.538469310105683, 0.0, 0.538469310105683, 0.906179845938664]
        w = [
            0.236926885056189,
            0.478628670499366,
            0.568888888888889,
            0.478628670499366,
            0.236926885056189,
        ]
        return
    if num_int_pts == 6:
        x = [
            -0.932469514203152,
            -0.661209386466265,
            -0.238619186083197,
            0.238619186083197,
            0.661209386466265,
            0.932469514203152,
        ]
        w = [
            0.171324492379170,
            0.360761573048139,
            0.467913934572691,
            0.467913934572691,
            0.360761573048139,
            0.171324492379170,
        ]
        return
    if num_int_pts == 7:
        x = [
            -0.949107912342759,
            -0.741531185599394,
            -0.405845151377397,
            0.0,
            0.405845151377397,
            0.741531185599394,
            0.949107912342759,
        ]
        w = [
            0.129484966168870,
            0.279705391489277,
            0.381830050505119,
            0.417959183673469,
            0.381830050505119,
            0.279705391489277,
            0.129484966168870,
        ]
        return
    if num_int_pts == 8:
        x = [
            -0.960289856497536,
            -0.796666477413627,
            -0.525532409916329,
            -0.183434642495650,
            0.183434642495650,
            0.525532409916329,
            0.796666477413627,
            0.960289856497536,
        ]
        w = [
            0.101228536290376,
            0.222381034453374,
            0.313706645877887,
            0.362683783378362,
            0.362683783378362,
            0.313706645877887,
            0.222381034453374,
            0.101228536290376,
        ]
        return
    if num_int_pts == 9:
        x = [
            -0.968160239507626,
            -0.836031107326636,
            -0.613371432700590,
            -0.324253423403809,
            0.0,
            0.324253423403809,
            0.613371432700590,
            0.836031107326636,
            0.968160239507626,
        ]
        w = [
            0.081274388361574,
            0.180648160694857,
            0.260610696402935,
            0.312347077040003,
            0.330239355001260,
            0.312347077040003,
            0.260610696402935,
            0.180648160694857,
            0.081274388361574,
        ]
        return
    if num_int_pts == 10:
        x = [
            -0.973906528517172,
            -0.865063366688985,
            -0.679409568299024,
            -0.433395394129247,
            -0.148874338981631,
            0.148874338981631,
            0.433395394129247,
            0.679409568299024,
            0.865063366688985,
            0.973906528517172,
        ]
        w = [
            0.066671344308688,
            0.149451349150581,
            0.219086362515982,
            0.269266719309996,
            0.295524224714753,
            0.295524224714753,
            0.269266719309996,
            0.219086362515982,
            0.149451349150581,
            0.066671344308688,
        ]
        return

    abort("tabulated Legendre integration requires 1 to 10 points")


def tabulated_legendre_rule(points: Int, mut xis: List[Float64], mut weights: List[Float64]):
    _tabulated_legendre(points, xis, weights)
    for i in range(points):
        xis[i] = 0.5 * (xis[i] + 1.0)
        weights[i] *= 0.5


def tabulated_legendre_cache_ensure(mut cache: BeamIntegrationCache, points: Int):
    # Keep the tabulated rule distinct from the computed Gauss rule when
    # the assembly scratch is reused for elements of different formulations.
    if cache.is_valid and cache.integration == "LegendreTabulated" and cache.num_int_pts == points:
        return
    tabulated_legendre_rule(points, cache.xis, cache.weights)
    cache.integration = "LegendreTabulated"
    cache.num_int_pts = points
    cache.is_valid = True


def _fill_legendre(num_int_pts: Int, mut x: List[Float64], mut w: List[Float64]):
    if num_int_pts < 1:
        abort("Legendre integration requires num_int_pts >= 1")

    x.resize(num_int_pts, 0.0)
    w.resize(num_int_pts, 0.0)

    if num_int_pts == 1:
        x[0] = 0.0
        w[0] = 2.0
        return

    var n = num_int_pts
    var m = (n + 1) // 2
    var pi = 3.141592653589793

    for i in range(m):
        var i_float = Float64(i)
        var n_float = Float64(n)
        var root = cos(pi * (i_float + 0.75) / (n_float + 0.5))
        var dpn = 0.0

        for _ in range(80):
            var poly = _legendre_polynomial_and_derivative(n, root)
            var pn = poly[0]
            dpn = poly[2]
            if abs(dpn) <= 1.0e-24:
                break
            var delta = pn / dpn
            root -= delta
            if abs(delta) <= 1.0e-14:
                break

        var one_minus = 1.0 - root * root
        if one_minus <= 1.0e-24:
            abort("failed to compute Legendre integration weights")
        var weight = 2.0 / (one_minus * dpn * dpn)

        var left = i
        var right = n - 1 - i
        x[left] = -root
        w[left] = weight
        x[right] = root
        w[right] = weight

    _sort_points(x, w)


def _fill_radau(num_int_pts: Int, mut x: List[Float64], mut w: List[Float64]):
    if num_int_pts < 1:
        abort("Radau integration requires num_int_pts >= 1")

    x.resize(num_int_pts, 0.0)
    w.resize(num_int_pts, 0.0)

    if num_int_pts == 1:
        x[0] = -1.0
        w[0] = 2.0
        return

    var n = num_int_pts
    var n_sq = Float64(n * n)
    x[0] = -1.0
    w[0] = 2.0 / n_sq

    var pi = 3.141592653589793
    for i in range(1, n):
        var angle = Float64(2 * i - 1) * pi / Float64(2 * n - 1)
        var root = cos(angle)

        for _ in range(100):
            var pn_data = _legendre_polynomial_and_derivative(n, root)
            var pnm1_data = _legendre_polynomial_and_derivative(n - 1, root)
            var f = pn_data[0] + pnm1_data[0]
            var fp = pn_data[2] + pnm1_data[2]
            if abs(fp) <= 1.0e-24:
                break
            var delta = f / fp
            root -= delta
            if abs(delta) <= 1.0e-14:
                break

        x[i] = root
        var pnm1 = _legendre_polynomial_and_derivative(n - 1, root)[0]
        var denom = n_sq * pnm1 * pnm1
        if denom <= 1.0e-24:
            abort("failed to compute Radau integration weights")
        w[i] = (1.0 - root) / denom

    _sort_points(x, w)


def beam_integration_rule(
    integration: String,
    num_int_pts: Int,
    mut xis: List[Float64],
    mut weights: List[Float64],
):
    if integration == "Lobatto":
        _fill_lobatto(num_int_pts, xis, weights)
    elif integration == "Legendre":
        _fill_legendre(num_int_pts, xis, weights)
    elif integration == "Radau":
        _fill_radau(num_int_pts, xis, weights)
    elif beam_integration_is_supported(integration, num_int_pts):
        regular_beam_quadrature(integration, num_int_pts, xis, weights)
    else:
        abort("unsupported beam integration: " + integration)

    for i in range(len(xis)):
        xis[i] = 0.5 * (xis[i] + 1.0)
        weights[i] *= 0.5


def beam_integration_cache_ensure(
    mut cache: BeamIntegrationCache, integration: String, num_int_pts: Int
):
    if cache.is_valid and cache.integration == integration and cache.num_int_pts == num_int_pts:
        return
    beam_integration_rule(integration, num_int_pts, cache.xis, cache.weights)
    cache.integration = integration
    cache.num_int_pts = num_int_pts
    cache.is_valid = True


def beam_integration_xi_weight(
    integration: String, num_int_pts: Int, ip: Int
) -> Tuple[Float64, Float64]:
    if ip < 0 or ip >= num_int_pts:
        abort("beam integration point index out of range")
    var xis: List[Float64] = []
    var weights: List[Float64] = []
    beam_integration_rule(integration, num_int_pts, xis, weights)
    return (xis[ip], weights[ip])


def beam_integration_is_supported(integration: String, num_int_pts: Int) -> Bool:
    if num_int_pts < 1:
        return False
    if integration == "Lobatto":
        return num_int_pts >= 2
    if integration == "Legendre":
        return num_int_pts >= 1
    if integration == "Radau":
        return num_int_pts >= 1
    if integration == "Trapezoidal":
        return num_int_pts >= 2
    if integration == "Chebyshev":
        return True
    if integration == "Simpson":
        return num_int_pts >= 2
    if integration == "CompositeSimpson":
        return num_int_pts >= 3 and num_int_pts % 2 == 1
    if integration == "NewtonCotes":
        return num_int_pts >= 2 and num_int_pts <= 10
    return False


def beam_integration_validate_or_abort(
    beam_col_type: String, integration: String, num_int_pts: Int
):
    if integration == "Custom" and 1 <= num_int_pts and num_int_pts <= 20:
        return
    if not beam_integration_is_supported(integration, num_int_pts):
        abort(beam_col_type + " unsupported beam integration rule or point count: " + integration)
