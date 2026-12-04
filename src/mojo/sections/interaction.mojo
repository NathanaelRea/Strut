from std.math import atan, cos, pi, sin, sqrt, tan
from std.os import abort
from materials import (
    UniMaterialDef,
    UniMaterialState,
    uni_mat_initial_tangent,
    uniaxial_commit,
    uniaxial_revert_trial,
    uniaxial_set_trial_strain,
)
from tag_types import UniMaterialTypeTag

comptime _EPS = 2.220446049250313e-16
comptime StripVector = SIMD[DType.float64, 4]


@fieldwise_init
struct InteractionGeometry(Copyable, Movable):
    var thickness: List[Float64]
    var horizontal_tags: List[Int]
    var horizontal_areas: List[Float64]


@fieldwise_init
struct InteractionFiber(Copyable, Movable):
    var area: Float64
    var longitudinal: Bool
    var definition: UniMaterialDef
    var first: UniMaterialState
    var second: UniMaterialState

    def __init__(out self, area: Float64, longitudinal: Bool, definition: UniMaterialDef):
        self.area = area
        self.longitudinal = longitudinal
        self.definition = definition.copy()
        self.first = UniMaterialState(definition)
        self.second = UniMaterialState(definition)


def _softened(
    stress: Float64, stiffness: Float64, cross_strain: Float64, ec: Float64
) -> StripVector:
    var beta = 1.0 / (1.0 + 0.27 * (-cross_strain / ec - 0.37))
    if beta > 1.0 or cross_strain < 0.0 or stress > 0.0:
        return StripVector(stress, stiffness, 0.0, 0.0)
    return StripVector(beta * stress, beta * stiffness, 0.27 * beta * beta / ec * stress, 0.0)


@fieldwise_init
struct StripForces:
    # Principal concrete resultants and derivatives with respect to the two principal strains.
    var first: StripVector
    var second: StripVector
    var reinforcement: StripVector  # transverse force, axial force, transverse stiffness, axial stiffness

    def derivative(
        self, a: Float64, b: Float64, angle_gradient: Float64, cosine: Float64, sine: Float64
    ) -> StripVector:
        var f1 = self.first[1] * a + self.first[2] * b
        var f2 = self.second[2] * a + self.second[1] * b
        var mean = (f1 + f2) * 0.5
        var deviator = (f1 - f2) * 0.5
        var rotation = (self.first[0] - self.second[0]) * angle_gradient
        return StripVector(
            mean - deviator * cosine + rotation * sine,
            mean + deviator * cosine - rotation * sine,
            -deviator * sine - rotation * cosine,
            0.0,
        )


@fieldwise_init
struct InteractionStrip(Copyable, Movable):
    var y: Float64
    var thickness: Float64
    var area: Float64
    var fibers: List[InteractionFiber]
    var ex: Float64
    var committed_ex: Float64
    var outputs: SIMD[DType.float64, 16]

    def __init__(out self, y: Float64, thickness: Float64):
        self.y = y
        self.thickness = thickness
        self.area = 0
        self.fibers = []
        self.ex = 0
        self.committed_ex = 0
        self.outputs = SIMD[DType.float64, 16](0.0)

    def evaluate(
        mut self,
        ey: Float64,
        gamma: Float64,
        last_gamma: Float64,
        length: Float64,
        mut transverse: List[InteractionFiber],
        h_areas: List[Float64],
        index: Int,
    ) -> Tuple[StripVector, StripVector]:
        var ex = self.committed_ex
        var positive = -1.0
        var negative = -1.0
        var lower = -1.0
        var upper = 1.0
        var fy = 0.0
        var shear = 0.0
        var moduli = StripVector(0.0)
        for iteration in range(1, 201):
            var delta = ey - ex
            var radius = sqrt(delta * delta + gamma * gamma)
            var angle = 0.0
            var e1 = ey
            var e2 = ex
            if abs(gamma) <= _EPS:
                if delta * last_gamma > 0.0:
                    angle = pi / 2
                    e1 = ex
                    e2 = ey
            else:
                var ratio = delta / gamma
                angle = atan(ratio + sqrt(ratio * ratio + 1))
                if abs(angle - pi / 2) <= _EPS:
                    e1 = ex
                    e2 = ey
                else:
                    var projection = 0.5 * gamma * tan(angle)
                    e1 -= projection
                    e2 += projection
            var concrete_area = 0.0
            var longitudinal_area = 0.0
            var horizontal_area = 0.0
            var f = StripForces(StripVector(0), StripVector(0), StripVector(0))
            for i in range(len(self.fibers)):
                ref fiber = self.fibers[i]
                ref definition = fiber.definition
                if fiber.longitudinal:
                    longitudinal_area += fiber.area
                    uniaxial_set_trial_strain[True](definition, fiber.first, ey)
                    f.reinforcement[1] += fiber.area * fiber.first.sig_t
                    f.reinforcement[3] += fiber.area * fiber.first.tangent_t
                else:
                    concrete_area += fiber.area
                    uniaxial_set_trial_strain[True](definition, fiber.first, e1)
                    uniaxial_set_trial_strain[True](definition, fiber.second, e2)
                    var ec = 0.0
                    if definition.mat_type in [
                        UniMaterialTypeTag.Concrete01,
                        UniMaterialTypeTag.Concrete02,
                        UniMaterialTypeTag.Concrete02IS,
                        UniMaterialTypeTag.Concrete06,
                        UniMaterialTypeTag.ConfinedConcrete01,
                    ]:
                        ec = definition.p1
                    f.first += fiber.area * _softened(
                        fiber.first.sig_t, fiber.first.tangent_t, e2, ec
                    )
                    f.second += fiber.area * _softened(
                        fiber.second.sig_t, fiber.second.tangent_t, e1, ec
                    )
            for h in range(len(h_areas)):
                ref bar = transverse[h * len(h_areas) + index]
                uniaxial_set_trial_strain[True](bar.definition, bar.first, ex)
                horizontal_area += h_areas[h]
                var scale = h_areas[h] * self.area / (length * self.thickness)
                f.reinforcement[0] += bar.first.sig_t * scale
                f.reinforcement[2] += bar.first.tangent_t * scale
            var cosine = cos(2 * angle)
            var sine = sin(2 * angle)
            var mean = 0.5 * (f.first[0] + f.second[0])
            var deviator = 0.5 * (f.first[0] - f.second[0])
            var fx = mean - deviator * cosine + f.reinforcement[0]
            fy = mean + deviator * cosine + f.reinforcement[1]
            shear = -deviator * sine
            var sign = -1.0 if gamma < -_EPS else 1.0
            var a = (1.0 + sign * delta / radius) * 0.5
            var b = 1.0 - a
            var grad = f.derivative(a, b, -gamma / (2 * radius * radius), cosine, sine)
            grad[0] += f.reinforcement[2]
            if abs(fx) < 1e-8 or iteration == 200:
                self.outputs = SIMD[DType.float64, 16](
                    fy / self.area,
                    shear / self.area,
                    angle,
                    Float64(iteration),
                    ex,
                    ey,
                    e1,
                    e2,
                    f.reinforcement[0] / horizontal_area,
                    f.reinforcement[1] / longitudinal_area,
                    f.first[0] / concrete_area,
                    f.second[0] / concrete_area,
                    0,
                    0,
                    0,
                    0,
                )
                if abs(gamma) <= _EPS or abs(angle) <= _EPS or abs(angle - pi / 2) <= _EPS:
                    moduli[0] = (
                        f.second[1]
                        - f.first[2] * f.second[2] / (f.first[1] + f.reinforcement[2])
                        + f.reinforcement[3]
                    )
                    moduli[3] = -deviator / abs(ex - ey)
                else:
                    var axial = f.derivative(b, a, gamma / (2 * radius * radius), cosine, sine)
                    axial[1] += f.reinforcement[3]
                    var g = -sign * gamma / (2 * radius)
                    var sliding = f.derivative(g, -g, -delta / (2 * radius * radius), cosine, sine)
                    axial -= grad * (axial[0] / grad[0])
                    sliding -= grad * (sliding[0] / grad[0])
                    moduli = StripVector(axial[1], sliding[1], axial[2], sliding[2])
                break
            if fx > 0:
                positive = ex
            else:
                negative = ex
            if positive != -1 and negative != -1:
                lower = max(lower, min(positive, negative))
                upper = min(upper, max(positive, negative))
            if iteration > 50 and positive != -1 and negative != -1:
                ex = 0.5 * (upper + lower)
            else:
                ex -= fx / grad[0]
        self.ex = ex
        return (StripVector(fy, shear, 0, 0), moduli)


struct InteractionSection(Copyable, Movable):
    var strips: List[InteractionStrip]
    var transverse: List[InteractionFiber]
    var horizontal_areas: List[Float64]
    var initial: List[Float64]
    var tangent: List[Float64]
    var force: StripVector
    var strain: StripVector
    var committed_strain: StripVector

    def __init__(out self):
        self.strips = []
        self.transverse = []
        self.horizontal_areas = []
        self.initial = List[Float64](length=9, fill=0.0)
        self.tangent = self.initial.copy()
        self.force = StripVector(0)
        self.strain = StripVector(0)
        self.committed_strain = StripVector(0)

    def evaluate(mut self, deformation: StripVector, length: Float64):
        self.strain = deformation
        self.force = StripVector(0)
        var stiffness = List[Float64](length=9, fill=0.0)
        for i in range(len(self.strips)):
            ref strip = self.strips[i]
            var y = strip.y
            var ey = deformation[0] + y * deformation[1]
            if abs(ey) <= _EPS and abs(deformation[2]) <= _EPS:
                self.force = StripVector(0)
                self.tangent = self.initial.copy()
                return
            var (f, k) = strip.evaluate(
                ey,
                deformation[2],
                self.committed_strain[2],
                length,
                self.transverse,
                self.horizontal_areas,
                i,
            )
            self.force += StripVector(f[0], f[0] * y, f[1], 0.0)
            stiffness[0] += k[0]
            stiffness[1] += y * k[0]
            stiffness[3] += y * k[0]
            stiffness[4] += y * y * k[0]
            # FiberSection2dInt stores dT/dEy in column 3 and dSy/dGamma in row 3.
            stiffness[2] += k[2]
            stiffness[5] += y * k[2]
            stiffness[6] += k[1]
            stiffness[7] += y * k[1]
            stiffness[8] += k[3]
        self.tangent = stiffness^

    def finish_geometry(mut self):
        var q = 0.0
        var area = 0.0
        for strip in self.strips:
            area += strip.area
            q += strip.area * strip.y
        if area == 0.0:
            abort("FiberInt requires nonzero total fiber area")
        for j in range(len(self.strips)):
            ref strip = self.strips[j]
            strip.y -= q / area
            var y = strip.y
            for fiber in strip.fibers:
                var ea = uni_mat_initial_tangent(fiber.definition) * fiber.area
                self.initial[0] += ea
                self.initial[1] += ea * y
                self.initial[3] += ea * y
                self.initial[4] += ea * y * y
                if not fiber.longitudinal:
                    self.initial[8] += 0.5 * ea
        self.tangent = self.initial.copy()

    def commit(mut self):
        self.committed_strain = self.strain
        for i in range(len(self.strips)):
            ref strip = self.strips[i]
            strip.committed_ex = strip.ex
            for j in range(len(strip.fibers)):
                uniaxial_commit(strip.fibers[j].first)
                uniaxial_commit(strip.fibers[j].second)
            for j in range(len(self.horizontal_areas)):
                uniaxial_commit(self.transverse[j * len(self.horizontal_areas) + i].first)

    def revert(mut self, length: Float64):
        for i in range(len(self.strips)):
            ref strip = self.strips[i]
            for j in range(len(strip.fibers)):
                uniaxial_revert_trial(strip.fibers[j].first)
                uniaxial_revert_trial(strip.fibers[j].second)
        for i in range(len(self.transverse)):
            uniaxial_revert_trial(self.transverse[i].first)
        self.evaluate(self.committed_strain, length)
