from std.ffi import external_call
from std.math import exp, sqrt


def ductile_fracture_option_names() -> List[String]:
    return [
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
    ]


def ductile_fracture_option_defaults() -> List[Float64]:
    return [0.0, 0.0, 0.0, 29000.0, 1.0e16, 1.0, 0.0, 0.0, 0.0, 1000.0, 1.0, 0.0, -1.0e16, 1.0e16]


struct DuctileFractureHistory(ImplicitlyCopyable):
    var monotonic_coefficient: Float64
    var cyclic_coefficient: Float64
    var symmetry_coefficient: Float64
    var steel_modulus: Float64
    var necking_strain: Float64
    var strain_amplification: Float64
    var triaxiality_amplification: Float64
    var bar_diameter: Float64
    var buckle_imperfection: Float64
    var buckle_curvature: Float64
    var limit: Float64
    var deterioration: Float64
    var min_strain: Float64
    var max_strain: Float64
    var initial_tangent: Float64
    var requested_strain: Float64
    var child_stress: Float64
    var child_tangent: Float64
    var fracture_index: Float64
    var void_growth: Float64
    var void_coalescence: Float64
    var previous_plastic_strain: Float64
    var compressive_plastic_strain: Float64
    var minimum: Float64
    var maximum: Float64
    var failed: Bool

    def __init__(out self, properties: List[Float64], initial_tangent: Float64):
        self.monotonic_coefficient = properties[0]
        self.cyclic_coefficient = properties[1]
        self.symmetry_coefficient = properties[2]
        self.steel_modulus = properties[3]
        self.necking_strain = properties[4]
        self.strain_amplification = properties[5]
        self.triaxiality_amplification = properties[6]
        self.bar_diameter = properties[7]
        self.buckle_imperfection = properties[8]
        self.buckle_curvature = properties[9]
        self.limit = properties[10] if 0.0 <= properties[10] <= 10.0 else 1.0
        self.deterioration = properties[11]
        self.min_strain = properties[12]
        self.max_strain = properties[13]
        self.initial_tangent = initial_tangent
        self.requested_strain = 0.0
        self.child_stress = 0.0
        self.child_tangent = initial_tangent
        self.fracture_index = 0.0
        self.void_growth = 0.0
        self.void_coalescence = 0.0
        self.previous_plastic_strain = 0.0
        self.compressive_plastic_strain = 0.0
        self.minimum = 0.0
        self.maximum = 0.0
        self.failed = False

    def commit(mut self):
        if self.failed:
            return
        var strain = self.requested_strain
        if strain >= self.max_strain or strain <= self.min_strain:
            self.failed = True
            self.fracture_index = self.limit
            return
        if strain > self.maximum:
            self.maximum = strain
        if strain < self.minimum:
            self.minimum = strain
        var memory = abs(self.maximum - self.minimum) / 0.05
        if memory > 1.0:
            memory = 1.0
        var local_strain = strain
        var triaxiality = 0.33
        if strain > self.necking_strain:
            var necking_increment = strain - self.necking_strain
            local_strain = self.necking_strain + self.strain_amplification * necking_increment
            triaxiality += self.triaxiality_amplification * necking_increment
        local_strain -= (
            0.5
            * self.bar_diameter
            * (
                self.buckle_imperfection
                * external_call["sinh", Float64]((self.maximum - strain) / self.buckle_curvature)
            )
        )
        var plastic_strain = local_strain - self.child_stress / self.steel_modulus
        var increment = plastic_strain - self.previous_plastic_strain
        var symmetry = (self.symmetry_coefficient - 1.0) * memory + 1.0
        if increment > 0.0:
            self.void_growth += (
                self.monotonic_coefficient
                * (symmetry * exp(1.3 * triaxiality) - exp(-1.3 * triaxiality))
                * abs(increment)
            )
        elif increment < 0.0:
            self.void_growth += (
                self.monotonic_coefficient
                * (symmetry * exp(-1.3 * triaxiality) - exp(1.3 * triaxiality))
                * abs(increment)
            )
            if self.void_growth < 0.0:
                self.void_growth = 0.0
            self.compressive_plastic_strain += abs(increment)
        self.void_coalescence = exp(
            self.cyclic_coefficient * memory * self.compressive_plastic_strain
        )
        self.fracture_index = self.void_growth * self.void_coalescence
        self.failed = self.fracture_index >= self.limit
        self.previous_plastic_strain = plastic_strain

    def stress_tangent(self) -> Tuple[Float64, Float64]:
        if self.failed:
            return (self.child_stress * 1.0e-8, self.initial_tangent * 1.0e-8)
        var factor = 1.0
        if self.void_coalescence > 1.0:
            factor = 1.0 / sqrt(
                external_call["pow", Float64](self.void_coalescence, self.deterioration)
            )
        return (self.child_stress * factor, self.child_tangent * factor)

    def response(self, kind: String) -> List[Float64]:
        if kind == "damage":
            return [self.fracture_index]
        if kind == "failure":
            return [1.0 if self.failed else 0.0]
        if kind == "vgm":
            return [self.void_growth]
        if kind == "mvc":
            return [self.void_coalescence]
        return []
