from std.collections import Array, List
from std.math import log10, pow, round, sqrt

from materials.j2_plasticity import J2Tangent, J2Vector


@fieldwise_init
struct GGMaxDefinition(ImplicitlyCopyable, Movable):
    var shear: Float64
    var bulk_or_poisson: Float64
    var damping: Float64
    var curve_type: Int
    var curve_parameters: Array[Float64, 3]
    var user_strains: List[Float64]
    var user_ratios: List[Float64]

    def __init__(out self, *, copy: Self):
        self.shear = copy.shear
        self.bulk_or_poisson = copy.bulk_or_poisson
        self.damping = copy.damping
        self.curve_type = copy.curve_type
        self.curve_parameters = copy.curve_parameters.copy()
        self.user_strains = copy.user_strains.copy()
        self.user_ratios = copy.user_ratios.copy()

    def add_curve_point(mut self, strain: Float64, ratio: Float64):
        var index = len(self.user_strains)
        var next = strain
        if index == 0:
            next = next if next > 0.0 else 1.0e-12
        elif next <= self.user_strains[index - 1]:
            next = self.user_strains[index - 1] * 1.000000000001
        self.user_strains.append(next)
        self.user_ratios.append(min(1.0, ratio) if ratio > 0.0 else 1.0e-6)

    def tangent(self, ratio: Float64) -> J2Tangent:
        var modulus = max(0.0, self.shear * ratio)
        var second = self.bulk_or_poisson
        var lame = (
            2.0 * modulus * second / (1.0 - 2.0 * second) if -0.999
            < second
            < 0.5 else second - (2.0 / 3.0) * modulus
        )
        var result = J2Tangent(fill=0.0)
        for i in range(3):
            for j in range(3):
                result[6 * i + j] = lame
            result[7 * i] += 2.0 * modulus
            result[7 * (3 + i)] = modulus
        return result^

    def ratio(self, gamma: Float64) -> Float64:
        if self.curve_type == 1:
            var reference = self.curve_parameters[0]
            return 1.0 / (1.0 + gamma / (reference if reference > 0.0 else 1.0e-4))
        if self.curve_type == 2:
            var reference = 1.0e-4 * pow(10.0, -0.014 * max(0.0, self.curve_parameters[0]))
            return 1.0 / (1.0 + gamma / reference)
        if self.curve_type == 3:
            var plasticity = max(0.0, self.curve_parameters[0])
            var pressure = self.curve_parameters[1] if self.curve_parameters[1] > 0.0 else 100.0
            var ocr = self.curve_parameters[2] if self.curve_parameters[2] > 0.0 else 1.0
            var reference = (
                1.0e-4
                * pow(pressure / 100.0, 0.35)
                * pow(ocr, 0.12)
                * pow(10.0, -0.012 * plasticity)
            )
            var shape = (
                1.0
                + 0.006 * plasticity
                + 0.04 * (ocr - 1.0)
                + 0.02 * log10(max(1.0e-6, pressure / 100.0))
            )
            shape = max(0.8, min(1.6, shape))
            return max(1.0e-12, 1.0 / (1.0 + pow(gamma / max(1.0e-12, reference), shape)))
        if self.curve_type != 0 or len(self.user_strains) == 0:
            return 1.0
        if gamma <= self.user_strains[0]:
            return self.user_ratios[0]
        var last = len(self.user_strains) - 1
        if gamma >= self.user_strains[last]:
            var base_shear = max(1.0e-12, self.shear)
            var peak = base_shear * max(1.0e-12, self.user_ratios[last]) * self.user_strains[last]
            return max(1.0e-12, min(1.0, peak / (base_shear * gamma)))
        var upper = 1
        while gamma > self.user_strains[upper]:
            upper += 1
        var x1 = log10(self.user_strains[upper - 1])
        var x2 = log10(self.user_strains[upper])
        var y1 = log10(max(1.0e-12, self.user_ratios[upper - 1]))
        var y2 = log10(max(1.0e-12, self.user_ratios[upper]))
        var ratio = pow(10.0, y1 + (y2 - y1) * ((log10(gamma) - x1) / (x2 - x1)))
        return max(1.0e-12, min(1.0, ratio))


struct GGMaxPoint(ImplicitlyCopyable, Movable):
    var gamma_max: Float64
    var gamma_committed: Float64
    var strain: J2Vector
    var committed_strain: J2Vector
    var stress: J2Vector
    var ratio: Float64
    var damping: Float64
    var gamma_scale: Float64
    var stride: Int
    var trial_calls: Int
    var committed_steps: Int
    var last_update: Int
    var on_demand: Bool
    var update_armed: Bool
    var stride_by_step: Bool
    var damping_uses_initial: Bool

    def __init__(out self, damping: Float64):
        self.gamma_max = 0.0
        self.gamma_committed = 0.0
        self.strain = J2Vector(fill=0.0)
        self.committed_strain = J2Vector(fill=0.0)
        self.stress = J2Vector(fill=0.0)
        self.ratio = 1.0
        self.damping = damping
        self.gamma_scale = 1.0
        self.stride = 1
        self.trial_calls = 0
        self.committed_steps = 0
        self.last_update = -1
        self.on_demand = False
        self.update_armed = False
        self.stride_by_step = False
        self.damping_uses_initial = True

    def __init__(out self, *, copy: Self):
        self.gamma_max = copy.gamma_max
        self.gamma_committed = copy.gamma_committed
        self.strain = copy.strain.copy()
        self.committed_strain = copy.committed_strain.copy()
        self.stress = copy.stress.copy()
        self.ratio = copy.ratio
        self.damping = copy.damping
        self.gamma_scale = copy.gamma_scale
        self.stride = copy.stride
        self.trial_calls = copy.trial_calls
        self.committed_steps = copy.committed_steps
        self.last_update = copy.last_update
        self.on_demand = copy.on_demand
        self.update_armed = copy.update_armed
        self.stride_by_step = copy.stride_by_step
        self.damping_uses_initial = copy.damping_uses_initial

    def commit(mut self):
        self.gamma_committed = self.gamma_max
        self.committed_strain = self.strain.copy()
        self.committed_steps += 1

    def revert(mut self, definition: GGMaxDefinition, plane: Bool):
        self.strain = self.committed_strain.copy()
        self.gamma_max = self.gamma_committed
        self.update_gamma(self.committed_strain.copy(), plane)
        self.ratio = definition.ratio(self.gamma_max)
        _ = self.stress_and_tangent(definition, plane, 0.0)

    def set_parameter(mut self, name: String, value: Float64):
        if name == "updateStride":
            self.stride = max(1, Int(round(value)))
        elif name == "updateOnDemand":
            self.on_demand = round(value) != 0.0
        elif name == "requestUpdate":
            self.update_armed = True
        elif name in ["strideByStep", "updateStrideByStep"]:
            self.stride_by_step = round(value) != 0.0
        elif name in ["gammaScale", "equivLinearFactor"]:
            self.gamma_scale = value if value > 0.0 else 1.0
        elif name in ["chi", "dampingCoeff"]:
            self.damping = value
        elif name in ["dampUseInitial", "dampingUseInitial"]:
            self.damping_uses_initial = round(value) != 0.0

    def update_gamma(mut self, strain: J2Vector, plane: Bool):
        var mean = (
            (strain[0] + strain[1]) / 2.0 if plane else (strain[0] + strain[1] + strain[2]) / 3.0
        )
        var x = strain[0] - mean
        var y = strain[1] - mean
        var z = 0.0 if plane else strain[2] - mean
        var xy = 0.5 * strain[3]
        var yz = 0.0 if plane else 0.5 * strain[4]
        var zx = 0.0 if plane else 0.5 * strain[5]
        var gamma = 2.0 * sqrt(
            (2.0 / 3.0) * (x * x + y * y + z * z + 2.0 * (xy * xy + yz * yz + zx * zx))
        )
        self.gamma_max = max(self.gamma_max, self.gamma_scale * gamma)

    def evaluate(
        mut self, definition: GGMaxDefinition, strain: J2Vector, plane: Bool, dt: Float64
    ) -> J2Tangent:
        self.strain = strain.copy()
        self.update_gamma(strain, plane)
        var update: Bool
        if self.on_demand:
            update = self.update_armed
            if update:
                self.update_armed = False
                self.last_update = self.committed_steps
        elif self.stride_by_step:
            update = self.committed_steps != self.last_update and (
                self.stride <= 1
                or (self.committed_steps > 0 and self.committed_steps % self.stride == 0)
            )
            if update:
                self.last_update = self.committed_steps
        else:
            update = self.trial_calls % self.stride == 0
            self.trial_calls += 1
        if update:
            self.ratio = definition.ratio(self.gamma_max)
        return self.stress_and_tangent(definition, plane, dt)

    def stress_and_tangent(
        mut self, definition: GGMaxDefinition, plane: Bool, dt: Float64
    ) -> J2Tangent:
        var tangent = definition.tangent(self.ratio)
        var damping = definition.tangent(1.0) if self.damping_uses_initial else tangent.copy()
        self.stress = J2Vector(fill=0.0)
        var order = 3 if plane else 6
        var factor = self.damping / dt if dt > 0.0 else 0.0
        var trace = self.strain[0] + self.strain[1] + self.strain[2]
        var modulus = tangent[21]
        for i in range(order):
            var row = 3 if plane and i == 2 else i
            self.stress[row] = (
                tangent[1] * trace + 2.0 * modulus * self.strain[row] if row
                < 3 else modulus * self.strain[row]
            )
            for j in range(order):
                var col = 3 if plane and j == 2 else j
                # The default damping matrix in 2D reads the top-left 3x3
                # block of the fresh material's original 3D tangent.
                var entry = (
                    damping[6 * i + j] if plane
                    and self.damping_uses_initial else damping[6 * row + col]
                )
                var viscous = factor * entry
                self.stress[row] += viscous * (self.strain[col] - self.committed_strain[col])
                tangent[6 * row + col] += viscous
        return tangent^
