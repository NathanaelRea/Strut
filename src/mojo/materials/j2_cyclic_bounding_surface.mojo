from std.math import pow, sqrt

from materials.multi_yield import SoilTangent, SoilVector, _add_scaled, _deviator, _dot, _scaled


@fieldwise_init
struct J2CyclicBoundingSurfaceDef(ImplicitlyCopyable):
    var shear: Float64
    var bulk: Float64
    var strength: Float64
    var density: Float64
    var hardening: Float64
    var exponent: Float64
    var initial_hardening: Float64
    var viscosity: Float64
    var beta: Float64

    def modulus(self, kappa: Float64) -> Float64:
        if kappa < 0.0:
            return 1.0e-10
        return self.hardening * pow(kappa, self.exponent)

    def initial_tangent(self) -> SoilTangent:
        return self.tangent(self.shear)

    def tangent(self, diagonal: Float64) -> SoilTangent:
        # The reference implementation uses integer division in I4dev.
        var matrix = SoilTangent(fill=0.0)
        for i in range(3):
            for j in range(3):
                matrix[6 * i + j] = self.bulk
        for i in range(6):
            matrix[7 * i] += diagonal
        return matrix

    def elastic_increment(self, increment: SoilVector) -> SoilVector:
        var result = _scaled(increment, self.shear)
        var pressure = self.bulk * (increment[0] + increment[1] + increment[2])
        for i in range(3):
            result[i] += pressure
        return result


struct J2CyclicBoundingSurfaceState(ImplicitlyCopyable):
    var strain: SoilVector
    var stress: SoilVector
    var effective_stress: SoilVector
    var viscous_stress: SoilVector
    var reversal_stress: SoilVector
    var kappa: Float64
    var psi: Float64

    def __init__(out self, definition: J2CyclicBoundingSurfaceDef):
        var zero = SoilVector(fill=0.0)
        self.strain = zero
        self.stress = zero
        self.effective_stress = zero
        self.viscous_stress = zero
        self.reversal_stress = zero
        self.kappa = 1.0e10
        self.psi = 2.0 * definition.shear

    def tangent(
        self, definition: J2CyclicBoundingSurfaceDef, stage: Int, dt: Float64
    ) -> SoilTangent:
        var tangent = definition.tangent(0.5 * self.psi if stage == 1 else definition.shear)
        if dt > 0.0 and (stage == 1 or stage == 2):
            var elastic = definition.initial_tangent()
            for i in range(36):
                tangent[i] += definition.viscosity * elastic[i] / dt
        return tangent

    def set_trial_strain(
        mut self,
        definition: J2CyclicBoundingSurfaceDef,
        committed: J2CyclicBoundingSurfaceState,
        stage: Int,
        dt: Float64,
        strain: SoilVector,
    ):
        self.strain = strain
        var increment = _add_scaled(strain, committed.strain, -1.0)
        if stage == 0 or stage == 2:
            var stress_increment = definition.elastic_increment(increment)
            self.effective_stress = _add_scaled(committed.effective_stress, stress_increment, 1.0)
            self.stress = self.effective_stress
            if stage == 2:
                self._update_viscosity(definition, committed, dt, increment)
            return
        if stage != 1:
            return

        self.reversal_stress = committed.reversal_stress
        self.kappa = committed.kappa
        self.psi = committed.psi
        self.effective_stress = SoilVector(fill=0.0)
        var deviator = _deviator(committed.effective_stress)
        var reversal = _deviator(self.reversal_stress)
        var strain_deviator = _deviator(increment)
        var unloading_direction = _add_scaled(
            _scaled(reversal, self.kappa / (1.0 + self.kappa)), deviator, -1.0
        )
        var loading = 0.0
        for i in range(6):
            loading += unloading_direction[i] * strain_deviator[i]
        if loading > 0.0:
            self.reversal_stress = committed.effective_stress
            reversal = deviator
        var from_reversal = _add_scaled(deviator, reversal, -1.0)
        var stress_like = strain_deviator
        for i in range(3, 6):
            stress_like[i] *= 0.5
        var pressure = definition.bulk * (increment[0] + increment[1] + increment[2])
        if sqrt(_dot(stress_like, stress_like)) < 1.0e-10:
            self.effective_stress = _add_scaled(committed.effective_stress, stress_like, self.psi)
            for i in range(3):
                self.effective_stress[i] += pressure
            return

        var continuing = sqrt(_dot(from_reversal, from_reversal)) != 0.0
        var old_weight = 0.0
        if continuing:
            old_weight = (1.0 - definition.beta) / definition.modulus(committed.kappa)
        else:
            self.psi = 2.0 * definition.shear
            self.kappa = 1.0e10

        var radius = sqrt(8.0 / 3.0) * definition.strength
        var tolerance = 0.0
        for iteration in range(50):
            var hardening = definition.modulus(self.kappa)
            var jacobian_00 = (
                1.0 + 3.0 * definition.shear * (old_weight + definition.beta / hardening)
            ) / (2.0 * definition.shear)
            var direction = _add_scaled(
                _add_scaled(deviator, stress_like, (1.0 + self.kappa) * self.psi),
                from_reversal,
                self.kappa,
            )
            var norm = sqrt(_dot(direction, direction))
            var residual_0 = self.psi * jacobian_00 - 1.0
            var residual_1 = norm / radius - 1.0
            var error = sqrt(residual_0 * residual_0 + residual_1 * residual_1)
            if iteration == 0:
                tolerance = 1.0e-10 * error + 1.0e-10
            if error < tolerance:
                self.effective_stress = _add_scaled(
                    committed.effective_stress, stress_like, self.psi
                )
                for i in range(3):
                    self.effective_stress[i] += pressure
                break
            direction = _scaled(direction, 1.0 / norm)
            var jacobian_01 = (
                -3.0
                * definition.shear
                * self.psi
                * definition.beta
                * definition.exponent
                / definition.hardening
                / pow(self.kappa, definition.exponent + 1.0)
                / (2.0 * definition.shear)
            )
            var jacobian_10 = (1.0 + self.kappa) * _dot(direction, stress_like) / radius
            var jacobian_11 = (
                _dot(direction, _add_scaled(from_reversal, stress_like, self.psi)) / radius
            )
            var determinant = jacobian_00 * jacobian_11 - jacobian_01 * jacobian_10
            self.psi -= (residual_0 * jacobian_11 - jacobian_01 * residual_1) / determinant
            self.kappa -= (jacobian_00 * residual_1 - residual_0 * jacobian_10) / determinant
        self._update_viscosity(definition, committed, dt, increment)

    def _update_viscosity(
        mut self,
        definition: J2CyclicBoundingSurfaceDef,
        committed: J2CyclicBoundingSurfaceState,
        dt: Float64,
        increment: SoilVector,
    ):
        self.viscous_stress = committed.viscous_stress
        if dt > 0.0:
            self.viscous_stress = _scaled(
                definition.elastic_increment(increment), definition.viscosity / dt
            )
        self.stress = _add_scaled(self.effective_stress, self.viscous_stress, 1.0)
