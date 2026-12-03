from std.math import abs, cos, pow, sin, sqrt, tan

comptime _Vector = SIMD[DType.float64, 2]
comptime _Tangent = SIMD[DType.float64, 4]


@fieldwise_init
struct ConcreteMcftDefinition(ImplicitlyCopyable, Movable):
    var incremental: Bool
    var compressive_stress: Float64
    var compressive_strain: Float64
    var elastic_modulus: Float64
    var cracking_stress: Float64
    var steel_modulus: Float64
    var steel_ratio: Float64

    def initial_tangent(self) -> _Tangent:
        return _Tangent(self.elastic_modulus, 0.0, 0.0, self.elastic_modulus / 2.0)

    def tension(self, strain: Float64) -> Tuple[Float64, Float64]:
        if strain <= self.cracking_stress / self.elastic_modulus:
            return (self.elastic_modulus * strain, self.elastic_modulus)
        var root = sqrt(500.0 * strain)
        var denominator = 1.0 + root
        return (
            self.cracking_stress / denominator,
            -250.0 * self.cracking_stress / (root * denominator * denominator),
        )

    def compression(self, strain: Float64) -> Tuple[Float64, Float64]:
        var ratio = strain / self.compressive_strain
        var exponent = self.elastic_modulus / (
            self.elastic_modulus - self.compressive_stress / self.compressive_strain
        )
        var power = pow(ratio, exponent)
        var denominator = exponent - 1.0 + power
        var scale = self.compressive_stress * exponent / denominator
        return (
            ratio * scale,
            scale / self.compressive_strain * (1.0 - exponent * power / denominator),
        )


@fieldwise_init
struct _ConcreteExtrema(ImplicitlyCopyable, Movable):
    var axial_min: Float64
    var axial_max: Float64
    var transverse_min: Float64
    var transverse_max: Float64
    var shear_max: Float64

    def __init__(out self):
        self.axial_min = 0.0
        self.axial_max = 0.0
        self.transverse_min = 0.0
        self.transverse_max = 0.0
        self.shear_max = 0.0

    def include(mut self, axial: Float64, transverse: Float64, shear: Float64):
        self.axial_min = min(self.axial_min, axial)
        self.axial_max = max(self.axial_max, axial)
        self.transverse_min = min(self.transverse_min, transverse)
        self.transverse_max = max(self.transverse_max, transverse)
        self.shear_max = max(self.shear_max, abs(shear))

    def principal(self, twice: Float64) -> _Vector:
        var ct = cos(twice)
        var st = sin(twice)
        return _Vector(
            (self.axial_max + self.transverse_max) / 2.0
            + (self.axial_max - self.transverse_max) / 2.0 * ct
            + self.shear_max / 2.0 * st,
            (self.axial_min + self.transverse_min) / 2.0
            - (self.axial_min - self.transverse_min) / 2.0 * ct
            + self.shear_max / 2.0 * st,
        )


@fieldwise_init
struct _ConcretePrincipal(ImplicitlyCopyable, Movable):
    var tension: Float64
    var compression: Float64
    var transverse: Float64
    var axial_stress: Float64
    var shear_stress: Float64
    var limits: _Vector

    def __init__(out self):
        self.tension = 0.0
        self.compression = 0.0
        self.transverse = 0.0
        self.axial_stress = 0.0
        self.shear_stress = 0.0
        self.limits = _Vector(0.0)


@fieldwise_init
struct _AngleSolution(ImplicitlyCopyable, Movable):
    var angle: Float64
    var point: _ConcretePrincipal


def _with_extrema(
    mat: ConcreteMcftDefinition,
    strain: Float64,
    limit: Float64,
    tension: Bool,
    unloading: Bool,
) -> Tuple[Float64, Float64]:
    if not unloading:
        return mat.tension(strain) if tension else mat.compression(strain)
    var boundary = 0.0
    if tension and limit > 0.0:
        boundary = mat.tension(limit)[0]
    elif not tension and limit < 0.0:
        boundary = mat.compression(limit)[0]
    var slope = boundary / limit
    return (boundary + slope * (strain - limit), slope)


def _angle_search(
    mat: ConcreteMcftDefinition, axial: Float64, shear: Float64, extremes: _ConcreteExtrema
) -> _AngleSolution:
    var lower = 0.000001 * (3.141592654 * 2.0 / 360.0)
    var upper = (90.0 - 0.000001) * (3.141592654 * 2.0 / 360.0)
    var step = (upper - lower) / 90.0
    var angle = lower
    var index = 0
    var last_residual = 1000.0
    var residual = 1.0
    var tolerance = 1.0e-4 if mat.incremental else 1.0e-6
    var point = _ConcretePrincipal()
    var previous = _ConcretePrincipal()
    for count in range(1, 181):
        var t = tan(angle)
        var e2 = axial - shear * t / 2.0
        if e2 >= 0.0:
            index += 1
            angle = lower + Float64(index) * step
            last_residual = residual
            continue
        var t2 = t * t
        var e1 = (axial - e2 + axial * t2) / t2
        var ey = e1 + e2 - axial
        var limits = extremes.principal(2.0 * angle)
        var f1 = _with_extrema(
            mat, e1, limits[0], True, not mat.incremental and 0.0 < e1 < limits[0]
        )[0]
        var f2 = _with_extrema(mat, e2, limits[1], False, not mat.incremental and e2 > limits[1])[0]
        var fxy = (f1 - f2) / 2.0 * sin(2.0 * angle)
        var fx = f2 + fxy * t
        var fy = f1 - fxy * t
        residual = mat.steel_modulus * mat.steel_ratio * ey + fy
        point = _ConcretePrincipal(e1, e2, ey, fx, fxy, limits)
        if count > 2 and residual * last_residual < 0.0:
            lower = angle - step
            upper = angle + step
            step = (upper - lower) / 10.0
            index = 0
        if count > 2 and last_residual < 0.0 and residual < last_residual:
            # The trial angle has already advanced when the earlier stresses are stored.
            point.tension = previous.tension
            point.compression = previous.compression
            point.transverse = previous.transverse
            point.axial_stress = previous.axial_stress
            point.shear_stress = previous.shear_stress
            break
        if count == 90 or abs(residual) <= tolerance:
            break
        index += 1
        angle = lower + Float64(index) * step
        last_residual = residual
        previous = point
    return _AngleSolution(angle, point)


def _coupled_tangent(
    mat: ConcreteMcftDefinition,
    axial: Float64,
    shear: Float64,
    angle: Float64,
    direction: Float64,
    point: _ConcretePrincipal,
    linear_tension: Bool = False,
) -> _Tangent:
    var t = tan(angle)
    var s2 = sin(2.0 * angle)
    var c2 = cos(2.0 * angle)
    var e2 = axial - shear * t / 2.0
    var cot = 1.0 / t
    var cosecant = 1.0 / sin(angle)
    var secant = 1.0 / cos(angle)
    var principal_numerator = shear * t / 2.0 + axial * (t * t)
    var e1 = (cot * cot) * principal_numerator if mat.incremental else (axial + shear / (2.0 * t))
    var tensile = _with_extrema(
        mat,
        e1,
        point.limits[0],
        True,
        not mat.incremental and 0.0 <= point.tension <= point.limits[0],
    )
    if linear_tension or (
        mat.incremental and point.tension <= mat.cracking_stress / mat.elastic_modulus
    ):
        tensile = (mat.elastic_modulus * e1, mat.elastic_modulus)
    if mat.incremental and point.tension > mat.cracking_stress / mat.elastic_modulus:
        var root = sqrt(500.0 * e1)
        var denominator = 1.0 + root
        tensile = (
            mat.cracking_stress / denominator,
            -250.0 * mat.cracking_stress / (root * denominator * denominator),
        )
    var compressive = _with_extrema(
        mat,
        e2,
        point.limits[1],
        False,
        not mat.incremental and point.compression > point.limits[1],
    )
    var rotated = (tensile[0] - compressive[0]) / 2.0
    var transverse_stiffness = mat.steel_modulus * mat.steel_ratio
    var ds = secant * secant if mat.incremental else 1.0 + t * t
    var e1_angle = -shear / 2.0 * ds / (t * t)
    if mat.incremental:
        e1_angle = (cot * cot) * (shear * ds / 2.0 + 2.0 * axial * ds * t) - (
            2.0 * cot * (cosecant * cosecant) * principal_numerator
        )
    var e2_angle = -shear / 2.0 * ds
    var f1_angle = tensile[1] * e1_angle
    var f2_angle = compressive[1] * e2_angle
    var shear_angle = (f1_angle - f2_angle) / 2.0 * s2 + 2.0 * rotated * c2
    var axial_angle = f2_angle + shear_angle * t + rotated * s2 * ds
    var residual_angle = (
        transverse_stiffness * (e1_angle + e2_angle)
        + f1_angle
        - (shear_angle * t + rotated * s2 * ds)
    )
    var result = _Tangent(0.0)
    for i in range(2):
        var e1_partial = 1.0 if i == 0 else direction / (2.0 * t)
        var e2_partial = 1.0 if i == 0 else -direction * t / 2.0
        var ey_partial = e1_partial + e2_partial - (1.0 if i == 0 else 0.0)
        var f1_partial = tensile[1] * e1_partial
        var f2_partial = compressive[1] * e2_partial
        var shear_partial = (f1_partial - f2_partial) / 2.0 * s2
        var residual_partial = transverse_stiffness * ey_partial + f1_partial - shear_partial * t
        var angle_partial = -residual_partial / residual_angle
        result[i] = f2_partial + shear_partial * t + axial_angle * angle_partial
        result[2 + i] = direction * (shear_partial + shear_angle * angle_partial)
    if mat.incremental and direction < 0.0:
        # c2tmd10 keeps the unsigned shear derivative. c2tmd11 changes the
        # unsigned derivative only when the actual shear strain is negative.
        result[2] = -result[2]
        if shear <= 0.0:
            result[3] = -result[3]
    return result


@fieldwise_init
struct ConcreteMcftPoint(ImplicitlyCopyable, Movable):
    var strain: _Vector
    var stress: _Vector
    var tangent: _Tangent
    var extremes: _ConcreteExtrema

    def __init__(out self):
        self.strain = _Vector(0.0)
        self.stress = _Vector(0.0)
        self.tangent = _Tangent(0.0)
        self.extremes = _ConcreteExtrema()

    def evaluate(
        mut self, mat: ConcreteMcftDefinition, committed: Self, axial: Float64, shear: Float64
    ):
        self = committed
        self.strain = _Vector(axial, shear)
        if (
            not mat.incremental
            and axial != 0.0
            and shear != 0.0
            and (axial == committed.strain[0] and shear == committed.strain[1])
        ):
            return
        self.tangent = mat.initial_tangent()
        self.stress = _Vector(0.0)
        var transverse = 0.0
        if axial == 0.0 and shear == 0.0:
            if not mat.incremental:
                self.tangent[1] = 1.0
                self.tangent[2] = 1.0
                return
        elif not mat.incremental and abs(axial) > 0.1:
            self.tangent = _Tangent(1.0e-4, 0.0, 0.0, 1.0e-4)
            self.stress = _Vector(
                -1.0e-7 if axial < 0.0 else 1.0e-8,
                -1.0e-7 if shear < 0.0 else 1.0e-8,
            )
            return
        elif shear != 0.0 and abs(shear / axial) > 0.01:
            var solution = _angle_search(mat, axial, abs(shear), committed.extremes)
            var direction = -1.0 if shear < 0.0 else 1.0
            self.stress = _Vector(
                solution.point.axial_stress, direction * solution.point.shear_stress
            )
            self.tangent = _coupled_tangent(
                mat, axial, abs(shear), solution.angle, direction, solution.point
            )
            if (
                not mat.incremental
                and shear > 0.0
                and 0.0 <= solution.point.tension <= solution.point.limits[0]
                and solution.point.tension < mat.cracking_stress / mat.elastic_modulus
            ):
                # The positive-shear d10 branch switches to the linear tensile law below cracking.
                self.tangent[2] = _coupled_tangent(
                    mat, axial, shear, solution.angle, direction, solution.point, True
                )[2]
            transverse = solution.point.transverse
        elif mat.incremental:
            var direction = -1.0 if axial < 0.0 else 1.0
            var angle = 0.001 if axial < 0.0 else 89.999
            var point = _ConcretePrincipal()
            point.tension = max(0.0, axial)
            point.compression = min(0.0, axial)
            self.tangent = _coupled_tangent(mat, axial, direction * shear, angle, direction, point)
        else:
            var in_tension = axial > 0.0
            var limit = committed.extremes.axial_max if in_tension else committed.extremes.axial_min
            var unloading = axial < limit if in_tension else axial > limit
            var principal = _with_extrema(mat, axial, limit, in_tension, unloading)
            self.stress = _Vector(principal[0], mat.elastic_modulus / 2.0 * shear)
            self.tangent[0] = principal[1]
            if in_tension and axial <= mat.cracking_stress / mat.elastic_modulus:
                self.tangent[0] = mat.elastic_modulus
        if mat.incremental:
            var increment = self.strain - committed.strain
            self.stress = committed.stress + _Vector(
                self.tangent[0] * increment[0] + self.tangent[1] * increment[1],
                self.tangent[2] * increment[0] + self.tangent[3] * increment[1],
            )
        else:
            self.extremes.include(axial, transverse, shear)
