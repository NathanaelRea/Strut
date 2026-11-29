from std.collections import List
from std.os import abort

from materials.bounding_cam_clay import BoundingCamClayDef, BoundingCamClayState
from materials.j2_cyclic_bounding_surface import (
    J2CyclicBoundingSurfaceDef,
    J2CyclicBoundingSurfaceState,
)
from materials.multi_yield import SoilTangent, SoilVector
from materials.pressure_dependent_elastic import (
    PressureDependentElasticDef,
    PressureDependentElasticState,
)


struct SoilMaterialPoints(Copyable, Movable):
    var cam_definition: Optional[BoundingCamClayDef]
    var j2_definition: Optional[J2CyclicBoundingSurfaceDef]
    var pressure_elastic_definition: Optional[PressureDependentElasticDef]
    var pressure_elastic_points: List[PressureDependentElasticState]
    var stage: Int
    var dt: Float64
    var cam_points: List[BoundingCamClayState]
    var j2_points: List[J2CyclicBoundingSurfaceState]
    var j2_committed: List[J2CyclicBoundingSurfaceState]

    def __init__(
        out self,
        cam_definition: Optional[BoundingCamClayDef] = None,
        j2_definition: Optional[J2CyclicBoundingSurfaceDef] = None,
        count: Int = 0,
        pressure_elastic_definition: Optional[PressureDependentElasticDef] = None,
    ):
        self.cam_definition = cam_definition
        self.j2_definition = j2_definition
        self.pressure_elastic_definition = pressure_elastic_definition
        self.pressure_elastic_points = []
        self.stage = 1
        self.dt = 0.0
        self.cam_points = []
        self.j2_points = []
        self.j2_committed = []
        self.add_points(count)

    def active(self) -> Bool:
        return (
            Bool(self.cam_definition)
            or Bool(self.j2_definition)
            or Bool(self.pressure_elastic_definition)
        )

    def add_points(mut self, count: Int):
        if self.cam_definition:
            for _ in range(count):
                self.cam_points.append(BoundingCamClayState(self.cam_definition.value()))
        elif self.j2_definition:
            var state = J2CyclicBoundingSurfaceState(self.j2_definition.value())
            self.j2_points.resize(count, state)
            self.j2_committed.resize(count, state)
        elif self.pressure_elastic_definition:
            self.pressure_elastic_points.resize(
                count, PressureDependentElasticState(self.pressure_elastic_definition.value())
            )

    def step(mut self, point: Int, strain: SoilVector):
        if self.cam_definition:
            self.cam_points[point].set_trial_strain(self.cam_definition.value(), self.stage, strain)
        elif self.j2_definition:
            self.j2_points[point].set_trial_strain(
                self.j2_definition.value(), self.j2_committed[point], self.stage, self.dt, strain
            )
        else:
            self.pressure_elastic_points[point].set_trial_strain(strain)

    def stress(self, point: Int) -> SoilVector:
        if self.cam_definition:
            return self.cam_points[point].stress
        if self.j2_definition:
            return self.j2_points[point].stress
        return self.pressure_elastic_points[point].trial_stress

    def tangent(self, point: Int) -> SoilTangent:
        if self.cam_definition:
            return self.cam_points[point].tangent
        if self.j2_definition:
            return self.j2_points[point].tangent(self.j2_definition.value(), self.stage, self.dt)
        return self.pressure_elastic_points[point].tangent()

    def initial_tangent(self, point: Int) -> SoilTangent:
        if self.cam_definition:
            return self.cam_points[point].tangent
        if self.j2_definition:
            return self.j2_definition.value().initial_tangent()
        ref definition = self.pressure_elastic_points[point].definition
        return definition.tangent(definition.modulus)

    def commit(mut self):
        for i in range(len(self.cam_points)):
            self.cam_points[i].commit()
        for i in range(len(self.j2_points)):
            self.j2_committed[i] = self.j2_points[i]
        for i in range(len(self.pressure_elastic_points)):
            self.pressure_elastic_points[i].commit()

    def record(
        self, point: Int, stress: Bool, dimensions: Int, internal: Bool = False
    ) -> List[Float64]:
        var count = len(self.cam_points) + len(self.j2_points) + len(self.pressure_elastic_points)
        if point < 0 or point >= count:
            abort("soil material recorder point out of range")
        if internal:
            if not self.cam_definition:
                abort("material state recorder requires BoundingCamClay")
            var result: List[Float64] = []
            for i in range(7):
                result.append(self.cam_points[point].state[i])
            return result^
        var value: SoilVector
        if self.pressure_elastic_definition:
            ref state = self.pressure_elastic_points[point]
            value = state.stress() if stress else state.strain
        elif stress:
            value = self.stress(point)
        elif self.cam_definition:
            value = self.cam_points[point].strain
        else:
            value = self.j2_points[point].strain
        if dimensions == 2:
            return [value[0], value[1], value[3]]
        var result: List[Float64] = []
        for i in range(6):
            result.append(value[i])
        return result^
