from std.math import pow
from std.os import abort

from materials.multi_yield import SoilTangent, SoilVector


@fieldwise_init
struct PressureDependentElasticDef(ImplicitlyCopyable):
    var modulus: Float64
    var poisson: Float64
    var density: Float64
    var exponent: Float64
    var reference_pressure: Float64
    var cutoff_pressure: Float64

    def modulus_at_pressure(self, pressure: Float64) -> Float64:
        var confined_pressure = max(pressure, self.cutoff_pressure)
        return self.modulus * pow(confined_pressure / self.reference_pressure, self.exponent)

    def tangent(self, modulus: Float64) -> SoilTangent:
        var twice_shear = modulus / (1.0 + self.poisson)
        var lame = self.poisson * twice_shear / (1.0 - 2.0 * self.poisson)
        var result = SoilTangent(fill=0.0)
        for i in range(3):
            for j in range(3):
                result[6 * i + j] = twice_shear + lame if i == j else lame
            result[7 * (i + 3)] = 0.5 * twice_shear
        return result


struct PressureDependentElasticState(ImplicitlyCopyable):
    var definition: PressureDependentElasticDef
    var strain: SoilVector
    var trial_stress: SoilVector
    var committed_pressure: Float64

    def __init__(out self, definition: PressureDependentElasticDef):
        self.definition = definition
        self.strain = SoilVector(fill=0.0)
        self.trial_stress = SoilVector(fill=0.0)
        self.committed_pressure = 0.0

    def stress(self) -> SoilVector:
        var modulus = self.definition.modulus_at_pressure(self.committed_pressure)
        var twice_shear = modulus / (1.0 + self.definition.poisson)
        var lame = self.definition.poisson * twice_shear / (1.0 - 2.0 * self.definition.poisson)
        var normal = twice_shear + lame
        var shear = 0.5 * twice_shear
        return SoilVector(
            normal * self.strain[0] + lame * (self.strain[1] + self.strain[2]),
            normal * self.strain[1] + lame * (self.strain[2] + self.strain[0]),
            normal * self.strain[2] + lame * (self.strain[0] + self.strain[1]),
            shear * self.strain[3],
            shear * self.strain[4],
            shear * self.strain[5],
        )

    def tangent(self) -> SoilTangent:
        return self.definition.tangent(self.definition.modulus_at_pressure(self.committed_pressure))

    def set_trial_strain(mut self, strain: SoilVector):
        self.strain = strain
        self.trial_stress = self.stress()

    def commit(mut self):
        self.committed_pressure = (
            self.trial_stress[0] + self.trial_stress[1] + self.trial_stress[2]
        ) / 3.0

    def update_parameter(mut self, name: String, value: Float64):
        if name == "E":
            self.definition.modulus = value
        elif name == "nu" or name == "v":
            self.definition.poisson = value
        elif name == "rho":
            self.definition.density = value
        else:
            abort("unknown PressureDependentElastic3D parameter")
