from std.collections import Array
from std.math import pow
from materials.uniaxial.hysteretic import HystereticParameters


@fieldwise_init
struct TrilinWPEnvelope(ImplicitlyCopyable, Movable):
    var rotations: SIMD[DType.float64, 8]

    def __init__(out self, base: HystereticParameters):
        self.rotations = SIMD[DType.float64, 8](
            base.positive.strain1,
            base.positive.strain2,
            base.positive.strain3,
            -base.negative.strain1,
            -base.negative.strain2,
            -base.negative.strain3,
            0.0,
            0.0,
        )

    def response(
        mut self,
        base: HystereticParameters,
        kind: Int,
        tension: Float64,
        balance: Float64,
        axial_force: Float64,
    ) -> HystereticParameters:
        var forces = SIMD[DType.float64, 8](
            base.positive.force1,
            base.positive.force2,
            base.positive.force3,
            -base.negative.force1,
            -base.negative.force2,
            -base.negative.force3,
            0.0,
            0.0,
        )
        var n = axial_force
        if kind == 1:
            if n > tension:
                forces /= 100.0
            elif (0.0 < n < tension) or n < 0.0:
                var reduction = 1.0 - n * n / (balance * balance) - n / (1.2 * tension)
                forces[2] = max(0.0, base.positive.force3 * reduction)
                if n > 0.0:
                    forces[2] = min(forces[2], base.positive.force3)
                    forces[1] = min(
                        max(0.0, base.positive.force2 * reduction), base.positive.force2
                    )
                    forces[0] = forces[1] / 10.0
                elif n > balance / 3.0:
                    forces[1] = max(0.0, base.positive.force2 * reduction)
                    forces[0] = max(0.0, base.positive.force1 * reduction)
                elif n > balance / 2.0:
                    forces[1] = base.positive.force2 * forces[2] / base.positive.force3
                    forces[0] = 0.9 * forces[1]
                else:
                    forces[1] = 0.95 * forces[2]
                    forces[0] = 0.95 * forces[1]
                var yield_rotation = base.positive.strain2
                self.rotations[0] = forces[0] / base.positive.slope1
                if self.rotations[0] > yield_rotation:
                    self.rotations[0] = 0.9 * yield_rotation
                if n <= balance:
                    self.rotations[0] = 0.95 * yield_rotation
                self.rotations[1] = yield_rotation
                # Both pinned factories shadow the member ductility and use its observed zero value.
                self.rotations[2] = 0.0
            for i in range(3):
                forces[3 + i] = -forces[i]
                self.rotations[3 + i] = -self.rotations[i]
        elif kind == 2:
            if 0.0 < n < tension:
                forces *= 1.0 - pow(n / tension, 2.5)
            elif n > tension:
                forces /= 100.0
            elif n < 0.0 and n != balance:
                forces *= 1.0 + pow(n / balance, 2.0)
            var shear = base.positive.force2 / (base.positive.strain2 - base.positive.strain1)
            var multiplier = 1.0 - 1.4 * n / balance
            self.rotations[1] = forces[1] / shear * multiplier + self.rotations[0]
            self.rotations[4] = forces[4] / shear * multiplier + self.rotations[3]
            self.rotations[2] = 2.0 * self.rotations[1]
            self.rotations[5] = 2.0 * self.rotations[4]
        else:
            return base

        var values = Array[Float64, 24](fill=0.0)
        for i in range(6):
            values[2 * i] = forces[i]
            values[2 * i + 1] = self.rotations[i]
        values[12] = base.pinch_x
        values[13] = base.pinch_y
        values[14] = base.damage_ductility
        values[15] = base.damage_energy
        values[16] = base.beta
        var trial = HystereticParameters(values, validate=False)
        trial.envelope_energy = base.envelope_energy
        return trial
