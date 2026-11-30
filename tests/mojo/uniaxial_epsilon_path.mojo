from std.sys.arg import argv

from materials import UniMaterialDef, UniMaterialState, uniaxial_commit, uniaxial_set_trial_strain
from sections.fiber2d import (
    FiberCell,
    _build_fiber_section2d_def,
    fiber_section2d_runtime_alloc_instances,
    fiber_section2d_set_trial_from_offset,
    fiber_section2d_commit_from_offset,
)
from sections.fiber3d import (
    FiberSection3dDef,
    _build_fiber_section3d_def,
    fiber_section3d_runtime_alloc_instances,
    fiber_section3d_set_trial_instance,
    fiber_section3d_commit_runtime_all,
)
from tag_types import UniMaterialTypeTag


def main() raises:
    var args = argv()
    var definition = UniMaterialDef(
        UniMaterialTypeTag.Steel01, 60.0, 30000.0, 0.025, 0.0
    ) if String(args[1]) == "Steel01" else UniMaterialDef(
        UniMaterialTypeTag.Concrete01, -30.0, -0.002, -6.0, -0.006
    )
    var state = UniMaterialState(definition)
    var definitions: List[UniMaterialDef] = [definition]
    var fibers: List[FiberCell] = [FiberCell(0.0, 0.0, 1.0, 0)]
    var section2d = _build_fiber_section2d_def(0, 1, 0.0, fibers, definitions)
    var sections3d: List[FiberSection3dDef] = [
        _build_fiber_section3d_def(0, 1, 0.0, 0.0, fibers, definitions)
    ]
    var states: List[UniMaterialState] = []
    var offset = fiber_section2d_runtime_alloc_instances(section2d, 1)
    _ = fiber_section3d_runtime_alloc_instances(sections3d[0], 1)
    for i in range(2, len(args)):
        var strain = Float64(String(args[i]))
        uniaxial_set_trial_strain(definition, state, strain)
        var response2d = fiber_section2d_set_trial_from_offset(
            section2d, states, offset, 1, strain, 0.0
        )
        var response3d = fiber_section3d_set_trial_instance(sections3d[0], 0, strain, 0.0, 0.0)
        print(
            "ROW",
            state.sig_t,
            state.tangent_t,
            response2d.axial_force,
            response2d.k11,
            response3d.axial_force,
            response3d.k11,
        )
        uniaxial_commit(state)
        fiber_section2d_commit_from_offset(section2d, states, offset, 1)
        fiber_section3d_commit_runtime_all(sections3d)
