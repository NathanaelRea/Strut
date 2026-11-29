from std.collections import List
from std.os import abort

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
        dimensions: Int = 2,
    ):
        self.volume = strain[0] + strain[1]
        if dimensions == 3:
            self.volume += strain[2]
        if stage != 0:
            if not self.has_initial_stress:
                self.initial_min_normal_stress = min(stress[0], stress[1])
                if dimensions == 3:
                    self.initial_min_normal_stress = min(self.initial_min_normal_stress, stress[2])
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


struct FluidSolidPorousPoints(Copyable, Movable):
    var tag: Int
    var dimensions: Int
    var bulk: Float64
    var atmospheric: Float64
    var stage: Int
    var points: List[FluidSolidPorousPoint]

    def __init__(
        out self,
        tag: Int = -1,
        dimensions: Int = 2,
        bulk: Float64 = 0.0,
        atmospheric: Float64 = 101.0,
        count: Int = 0,
    ):
        self.tag = tag
        self.dimensions = dimensions
        self.bulk = bulk
        self.atmospheric = atmospheric
        self.stage = 0
        self.points = []
        if tag >= 0:
            self.add_points(count)

    def add_points(mut self, count: Int):
        self.points.resize(count, FluidSolidPorousPoint())

    def add_tangent(self, mut tangent: SoilTangent):
        if self.stage != 0:
            if self.dimensions == 2:
                add_porous_plane_tangent(tangent, self.bulk)
            else:
                for i in range(3):
                    for j in range(3):
                        tangent[6 * i + j] += self.bulk

    def trial_pressure(
        mut self, point: Int, strain: SoilVector, effective_stress: SoilVector
    ) -> Float64:
        if self.tag < 0:
            return 0.0
        ref state = self.points[point]
        state.update_pressure(
            strain, effective_stress, self.bulk, self.atmospheric, self.stage, self.dimensions
        )
        return 0.0 if self.stage == 0 else state.pressure

    def commit(mut self):
        for i in range(len(self.points)):
            self.points[i].commit(self.stage)

    def record(self, point: Int) -> List[Float64]:
        if point < 0 or point >= len(self.points):
            abort("FluidSolidPorous recorder point out of range")
        ref state = self.points[point]
        return [state.pressure_c, state.pressure_c / state.initial_min_normal_stress]
