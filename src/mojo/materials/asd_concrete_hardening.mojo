from std.math import sqrt
from std.os import abort


@fieldwise_init
struct ASDHardeningPoint(ImplicitlyCopyable, Movable):
    var x: Float64
    var stress: Float64
    var damage: Float64
    var effective: Float64

    def plastic_strain(self, modulus: Float64) -> Float64:
        return self.x - self.effective / modulus


struct ASDHardeningLaw(ImplicitlyCopyable, Movable):
    var points: List[ASDHardeningPoint]
    var strain_tolerance: Float64
    var stress_tolerance: Float64

    def __init__(
        out self, modulus: Float64, x: List[Float64], stress: List[Float64], damage: List[Float64]
    ):
        if len(x) == 0 or len(x) != len(stress) or (len(damage) != 0 and len(x) != len(damage)):
            abort("ASDConcrete3D requires matching equivalent strain, stress and damage lists")
        self.points = []
        var xmax = 0.0
        var ymax = 0.0
        if abs(x[0]) > 0.0 and abs(stress[0]) > 0.0:
            self.points.append(ASDHardeningPoint(0.0, 0.0, 0.0, 0.0))
        for i in range(len(x)):
            var y = abs(stress[i])
            var d = min(1.0, max(0.0, damage[i])) if len(damage) > 0 else 0.0
            xmax = max(xmax, abs(x[i]))
            ymax = max(ymax, y)
            self.points.append(ASDHardeningPoint(abs(x[i]), y, d, 0.0))
        if xmax == 0.0 or ymax == 0.0 or len(self.points) < 2:
            abort("ASDConcrete3D hardening laws require nonzero strain and stress")
        ref first = self.points[0]
        first.stress = 0.0 if first.x == 0.0 else modulus * first.x
        first.damage = 0.0
        self.points[1].stress = modulus * self.points[1].x
        var dx_min = xmax
        var dy_min = ymax
        for i in range(1, len(self.points)):
            var dx = abs(self.points[i].x - self.points[i - 1].x)
            var dy = abs(self.points[i].stress - self.points[i - 1].stress)
            if dx > 0.0:
                dx_min = min(dx_min, dx)
            if dy > 0.0:
                dy_min = min(dy_min, dy)
        self.strain_tolerance = 1.0e-6 * dx_min
        self.stress_tolerance = 1.0e-6 * dy_min
        self.adjust()

    def __init__(out self, *, copy: Self):
        self.points = copy.points.copy()
        self.strain_tolerance = copy.strain_tolerance
        self.stress_tolerance = copy.stress_tolerance

    def adjust(mut self):
        var modulus = self.points[1].stress / self.points[1].x
        for i in range(1, len(self.points)):
            var old = self.points[i - 1]
            ref p = self.points[i]
            if p.x <= old.x:
                p.x += self.strain_tolerance
            p.stress = max(p.stress, self.stress_tolerance)
            if (p.stress - old.stress) / (p.x - old.x) > modulus:
                p.stress = old.stress + (p.x - old.x) * modulus
            var old_plastic = old.x
            if old.damage < 1.0:
                old_plastic -= old.stress / ((1.0 - old.damage) * modulus)
            var plastic = -1.0
            if p.damage < 1.0:
                plastic = p.x - p.stress / ((1.0 - p.damage) * modulus)
            if plastic < old_plastic:
                p.damage = min(1.0, max(0.0, 1.0 - p.stress / modulus / (p.x - old_plastic)))
            p.damage = max(p.damage, old.damage)
            var damaged_modulus = (1.0 - p.damage) * modulus
            if (p.stress - old.stress) / (p.x - old.x) > damaged_modulus:
                p.stress = damaged_modulus * (p.x - old_plastic)
            p.effective = p.stress / (1.0 - p.damage)

    def evaluate(self, x: Float64) -> ASDHardeningPoint:
        var index = 1
        while index < len(self.points) and x > self.points[index].x + self.strain_tolerance:
            index += 1
        var left: ASDHardeningPoint
        var right: ASDHardeningPoint
        if index < len(self.points):
            left = self.points[index - 1]
            right = self.points[index]
        else:
            left = self.points[index - 1]
            var previous = self.points[index - 2]
            var dx = left.x - previous.x
            var slope = (left.stress - previous.stress) / dx
            var effective_slope = (left.effective - previous.effective) / dx
            right = ASDHardeningPoint(
                x,
                left.stress + max(slope, 0.0) * (x - left.x),
                0.0,
                left.effective + max(effective_slope, 0.0) * (x - left.x),
            )
        var ratio = (x - left.x) / (right.x - left.x) if right.x > left.x else 0.0
        var y = max(self.stress_tolerance, left.stress + (right.stress - left.stress) * ratio)
        var q = max(
            self.stress_tolerance, left.effective + (right.effective - left.effective) * ratio
        )
        return ASDHardeningPoint(x, y, 1.0 - y / q, q)

    def max_stress(self) -> Float64:
        var result = 0.0
        for p in self.points:
            result = max(result, p.stress)
        return result

    def fracture_energy(self) -> Tuple[Float64, Int]:
        var start = -1
        for i in range(1, len(self.points)):
            var left = self.points[i - 1]
            var right = self.points[i]
            if (right.stress - left.stress) / (right.x - left.x) < 0.0:
                start = i - 1
                break
        if start == -1:
            return (0.0, -1)
        var end = len(self.points) - 1
        var terminal = True
        for i in range(start + 1, len(self.points)):
            var left = self.points[i - 1]
            var right = self.points[i]
            if (right.stress - left.stress) / (right.x - left.x) >= 0.0:
                end = i - 1
                terminal = False
                break
        var peak = self.points[start]
        var modulus = self.points[1].stress / self.points[1].x
        var energy = peak.stress * peak.stress / ((1.0 - peak.damage) * modulus) / 2.0
        for i in range(start + 1, end + 1):
            var left = self.points[i - 1]
            var right = self.points[i]
            energy += (right.x - left.x) * (left.stress + right.stress) / 2.0
        if terminal and self.points[end].stress > 0.0:
            var left = self.points[end - 1]
            var right = self.points[end]
            var slope = (right.stress - left.stress) / (right.x - left.x)
            var zero = right.x - right.stress / slope
            energy += right.stress * (zero - right.x) / 2.0
        return (energy, start)

    def regularize(mut self, length: Float64, reference: Float64):
        var energy = self.fracture_energy()
        var ratio = reference / length if length > 0.0 else 0.0
        if energy[1] < 0 or ratio <= 0.0 or ratio == 1.0:
            return
        var peak = self.points[energy[1]]
        var target = max(energy[0] * ratio, (peak.stress * peak.x / 2.0) * 1.01)
        var modulus = self.points[1].stress / self.points[1].x
        var scale = target / energy[0]
        for _ in range(10):
            for i in range(energy[1] + 1, len(self.points)):
                ref p = self.points[i]
                var inelastic = max(p.x - p.stress / modulus, 0.0)
                var fraction = p.plastic_strain(modulus) / inelastic if inelastic > 0.0 else 0.0
                p.x = peak.x + (p.x - peak.x) * scale
                inelastic = max(p.x - p.stress / modulus, 0.0)
                p.effective = modulus * (p.x - inelastic * fraction)
                if p.effective > 0.0:
                    p.damage = 1.0 - p.stress / p.effective
            self.adjust()
            var current = self.fracture_energy()[0]
            if abs(current - target) < 1.0e-3 * target:
                break
            scale = target / current
        self.adjust()


def _bezier(
    x: Float64,
    x0: Float64,
    x1: Float64,
    x2: Float64,
    y0: Float64,
    y1: Float64,
    y2: Float64,
) -> Float64:
    var control = x1
    var a = x0 - 2.0 * control + x2
    if abs(a) < 1.0e-12:
        control += 1.0e-6 * (x2 - x0)
        a = x0 - 2.0 * control + x2
    if a == 0.0:
        return 0.0
    var b = 2.0 * (control - x0)
    var t = (sqrt(b * b - 4.0 * a * (x0 - x)) - b) / (2.0 * a)
    return (y0 - 2.0 * y1 + y2) * t * t + 2.0 * (y1 - y0) * t + y0


def asd_strength_laws(
    modulus: Float64, fc: Float64, ft: Float64, reference: Float64, user_length: Bool
) -> Tuple[ASDHardeningLaw, ASDHardeningLaw, Float64]:
    var peak = 2.0 * fc / modulus
    var tension_energy = 0.073 * (fc**0.18)
    var compression_energy = 2.0 * tension_energy * (fc * fc) / (ft * ft)
    var ec1 = fc / modulus
    var compression_plastic = (peak - ec1) * 0.4 + ec1
    var compression_min = 0.5 * fc * (peak - compression_plastic)
    var length = reference
    if not user_length:
        var tension_min = 0.5 * ft * (ft / modulus)
        length = min(
            0.01 * compression_energy / compression_min, 0.01 * tension_energy / tension_min
        )

    var ft0 = 0.9 * ft
    var et1 = 1.5 * ft / modulus
    var tensile_plastic = et1 - ft / modulus
    var ft2 = 0.2 * ft
    var ft3 = 1.0e-3 * ft
    var w2 = (tension_energy / length) / ft
    var et2 = w2 + ft2 / modulus + tensile_plastic
    if et2 <= et1:
        et2 = 1.001 * et1
    var et3 = 5.0 * w2 + ft3 / modulus + tensile_plastic
    if et3 <= et2:
        et3 = 1.001 * et2
    var te: List[Float64] = [0.0, ft0 / modulus, et1, et2, et3, 10.0 * et3]
    var ts: List[Float64] = [0.0, ft0, ft, ft2, ft3, ft3]
    var tp: List[Float64] = [0.0, 0.0, tensile_plastic, 0.9 * et2, 0.8 * et3, 0.8 * et3]
    var td: List[Float64] = [0.0, 0.0]
    for i in range(2, 6):
        var xpl = min(tp[i], te[i] - ts[i] / modulus)
        td.append(1.0 - ts[i] / ((te[i] - xpl) * modulus))

    var fc0 = 0.5 * fc
    var ec0 = fc0 / modulus
    var fcr = 0.1 * fc
    var gc2 = max(0.01 * compression_min, compression_energy / length - compression_min)
    var ecr = peak + 2.0 * gc2 / (fc + fcr)
    var ce: List[Float64] = [0.0, ec0]
    var cs: List[Float64] = [0.0, fc0]
    var cd: List[Float64] = [0.0, 0.0]
    var d_ec = (peak - ec0) / 9.0
    var cp = 0.0
    for i in range(2, 13):
        var x = ec0 + Float64(i - 1) * d_ec
        var y = fcr
        if i < 11:
            y = _bezier(x, ec0, ec1, peak, fc0, fc, fc)
        else:
            x = ecr if i == 11 else ecr + ec0
        if i < 12:
            cp += 0.7 * (x - cp)
        var bounded_cp = min(cp, x - y / modulus)
        ce.append(x)
        cs.append(y)
        cd.append(1.0 - y / ((x - bounded_cp) * modulus))

    return (ASDHardeningLaw(modulus, te, ts, td), ASDHardeningLaw(modulus, ce, cs, cd), length)
