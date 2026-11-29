from materials.multi_yield import SoilVector, SoilTangent


struct FluidSolidPorousPoint(ImplicitlyCopyable, Movable):
    var volume: Float64
    var volume_c: Float64
    var pressure: Float64
    var pressure_c: Float64
    var initial_min_normal_stress: Float64
    var has_initial_stress: Bool

    def __init__(out self):
        self.volume = 0.0
        self.volume_c = 0.0
        self.pressure = 0.0
        self.pressure_c = 0.0
        self.initial_min_normal_stress = 0.0
        self.has_initial_stress = False

    def update_pressure(
        mut self,
        strain: SoilVector,
        stress: SoilVector,
        bulk: Float64,
        atmospheric: Float64,
        stage: Int,
    ):
        self.volume = strain[0] + strain[1]
        if stage != 0:
            if not self.has_initial_stress:
                self.initial_min_normal_stress = min(stress[0], stress[1])
                self.has_initial_stress = True
            self.pressure = self.pressure_c + (self.volume - self.volume_c) * bulk
            self.pressure = min(self.pressure, atmospheric - self.initial_min_normal_stress)

    def commit(mut self, stage: Int):
        self.volume_c = self.volume
        self.pressure_c = self.pressure if stage != 0 else 0.0


def add_porous_plane_tangent(mut tangent: SoilTangent, bulk: Float64):
    tangent[0] += bulk
    tangent[1] += bulk
    tangent[6] += bulk
    tangent[7] += bulk
