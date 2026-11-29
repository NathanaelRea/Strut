from std.collections import List
from std.os import abort

from materials.cyc_liq_cp import CycLiqCPDef, CycLiqCPState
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
    var cyc_liq_cp_definition: Optional[CycLiqCPDef]
    var cyc_liq_cp_points: List[CycLiqCPState]
    var reuse_cyclic_trial: Bool
    var plane_strain: Bool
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
        cyc_liq_cp_definition: Optional[CycLiqCPDef] = None,
        plane_strain: Bool = False,
    ):
        self.cam_definition = cam_definition
        self.j2_definition = j2_definition
        self.pressure_elastic_definition = pressure_elastic_definition
        self.pressure_elastic_points = []
        self.cyc_liq_cp_definition = cyc_liq_cp_definition
        self.cyc_liq_cp_points = []
        self.reuse_cyclic_trial = False
        self.plane_strain = plane_strain
        self.stage = 0 if cyc_liq_cp_definition else 1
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
            or Bool(self.cyc_liq_cp_definition)
        )

    def update_cyc_liq_cp_stage(mut self, stage: Int):
        if self.cyc_liq_cp_definition:
            self.stage = stage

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
        elif self.cyc_liq_cp_definition:
            var state = CycLiqCPState(self.cyc_liq_cp_definition.value())
            self.cyc_liq_cp_points.resize(count, state)

    def step(mut self, point: Int, strain: SoilVector):
        if self.cam_definition:
            self.cam_points[point].set_trial_strain(self.cam_definition.value(), self.stage, strain)
        elif self.j2_definition:
            self.j2_points[point].set_trial_strain(
                self.j2_definition.value(), self.j2_committed[point], self.stage, self.dt, strain
            )
        elif self.pressure_elastic_definition:
            self.pressure_elastic_points[point].set_trial_strain(strain)
        elif not self.reuse_cyclic_trial:
            var material_strain = strain
            if self.plane_strain:
                # The pinned plane-strain material reads past the input vector's shear entry.
                material_strain[3] = 0.0
            self.cyc_liq_cp_points[point].set_trial_strain(
                self.cyc_liq_cp_definition.value(), self.stage, material_strain
            )

    def stress(self, point: Int) -> SoilVector:
        if self.cam_definition:
            return self.cam_points[point].stress
        if self.j2_definition:
            return self.j2_points[point].stress
        if self.pressure_elastic_definition:
            return self.pressure_elastic_points[point].trial_stress
        return self.cyc_liq_cp_points[point].trial.stress

    def tangent(self, point: Int) -> SoilTangent:
        if self.cam_definition:
            return self.cam_points[point].tangent
        if self.j2_definition:
            return self.j2_points[point].tangent(self.j2_definition.value(), self.stage, self.dt)
        if self.pressure_elastic_definition:
            return self.pressure_elastic_points[point].tangent()
        return self.cyc_liq_cp_points[point].tangent

    def initial_tangent(self, point: Int) -> SoilTangent:
        if self.cam_definition:
            return self.cam_points[point].tangent
        if self.j2_definition:
            return self.j2_definition.value().initial_tangent()
        if self.pressure_elastic_definition:
            ref definition = self.pressure_elastic_points[point].definition
            return definition.tangent(definition.modulus)
        return self.cyc_liq_cp_points[point].initial_tangent()

    def commit(mut self):
        for i in range(len(self.cam_points)):
            self.cam_points[i].commit()
        for i in range(len(self.j2_points)):
            self.j2_committed[i] = self.j2_points[i]
        for i in range(len(self.pressure_elastic_points)):
            self.pressure_elastic_points[i].commit()
        for i in range(len(self.cyc_liq_cp_points)):
            self.cyc_liq_cp_points[i].commit()

    def record(
        self, point: Int, stress: Bool, dimensions: Int, internal: Bool = False
    ) -> List[Float64]:
        var count = (
            len(self.cam_points)
            + len(self.j2_points)
            + len(self.pressure_elastic_points)
            + len(self.cyc_liq_cp_points)
        )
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
        elif self.j2_definition:
            value = self.j2_points[point].strain
        else:
            value = self.cyc_liq_cp_points[point].trial.strain
        if dimensions == 2:
            return [value[0], value[1], value[3]]
        var result: List[Float64] = []
        for i in range(6):
            result.append(value[i])
        return result^
