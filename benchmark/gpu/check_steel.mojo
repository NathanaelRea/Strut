"""Compare device Steel02 section sums with the host across reversals and rejected trials."""

from std.math import isfinite
from std.testing import assert_true
from materials import UniMaterialDef, UniMaterialState
from sections.fiber2d import FiberCell
from sections.fiber3d import (
    _build_fiber_section3d_def,
    fiber_section3d_runtime_alloc_instances,
    fiber_section3d_set_trial_instance,
    fiber_section3d_commit_from_offset,
)
from strut_fibers import FiberDevice
from tag_types import UniMaterialTypeTag


def main() raises:
    # Exercise padding, a partial last workgroup, initial stress and isotropic hardening.
    var params: List[Float64] = [66.8, 29000.0, 0.01, 18.0, 0.925, 0.15, 0.03, 1.0, 0.02, 1.0, 2.0]
    var materials: List[UniMaterialDef] = [
        UniMaterialDef(
            UniMaterialTypeTag.Steel02,
            params[0],
            params[1],
            params[2],
            params[3],
            params[4],
            params[5],
            params[6],
            params[7],
            params[8],
            params[9],
            params[10],
        )
    ]
    var fibers: List[FiberCell] = []
    for i in range(45):
        fibers.append(
            FiberCell(Float64(i % 9 - 4), Float64(i // 9 - 2), 1.0 + Float64(i) * 0.01, 0)
        )
    var host = _build_fiber_section3d_def(0, len(fibers), 0.0, 0.0, fibers, materials)
    var count = 19
    var base = fiber_section3d_runtime_alloc_instances(host, count)
    var stride = host.steel02_instance_stride
    var geometry: List[Float64] = []
    for j in range(stride):
        geometry.append(host.steel02_y_rel[j])
        geometry.append(host.steel02_z_rel[j])
        geometry.append(host.steel02_area[j])
    var groups = List[Int32](length=count, fill=0)
    var gpu = FiberDevice(count, stride, groups, params, geometry)
    var inputs = List[Float64](length=3 * count, fill=0.0)
    var states: List[UniMaterialState] = []
    var strains: List[Float64] = [0.0, -0.004, -0.001, 0.004, 0.001, -0.005, 0.003, -0.001]
    for step in range(len(strains)):
        for j in range(count):
            inputs[3 * j] = strains[step] * (1.0 + Float64(j) * 0.02)
            inputs[3 * j + 1] = Float64(j - 9) * 0.00003
            inputs[3 * j + 2] = Float64(step - 3) * 0.00013
        gpu.trial(inputs)
        gpu.finish()
        for j in range(count):
            var r = fiber_section3d_set_trial_instance(
                host, j, inputs[3 * j], inputs[3 * j + 1], inputs[3 * j + 2]
            )
            var expected: List[Float64] = [
                r.axial_force,
                r.moment_y,
                r.moment_z,
                r.k11,
                r.k12,
                r.k13,
                r.k22,
                r.k23,
                r.k33,
            ]
            for k in range(9):
                var value = gpu.output[9 * j + k]
                assert_true(
                    isfinite(value) and abs(value - expected[k]) < 1e-9 * max(1.0, abs(expected[k]))
                )
        if step != 2 and step != 5:
            gpu.commit()
            for j in range(count):
                fiber_section3d_commit_from_offset(
                    host, states, base + j * len(fibers), len(fibers)
                )
    print("Steel02 device and host responses agree")
