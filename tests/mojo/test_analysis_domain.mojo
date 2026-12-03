from elements.corotational3d import Corotational3dState
from materials import UniMaterialDef, UniMaterialState
from sections.fiber2d import (
    FiberCell,
    _build_fiber_section2d_def,
    fiber_section2d_runtime_alloc_instances,
    fiber_section2d_set_trial_from_offset,
)
from sections.fiber3d import (
    _build_fiber_section3d_def,
    fiber_section3d_runtime_alloc_instances,
    fiber_section3d_set_trial_instance,
)
from sections.shell_layered import ShellNDLayer, ShellNDLayerState
from solver.assembly.context import ActiveElementLoadState
from solver.run_case.analysis_context import AnalysisDomain, AnalysisModel, AnalysisStepBase
from std.testing import assert_equal, assert_false
from tag_types import UniMaterialTypeTag


def set_trial(mut domain: AnalysisDomain, strain: Float64, offset2: Int):
    ref state = domain.assembly
    state.uniaxial_states[0].eps_t = strain
    state.shell_cache.shell.j2_states[0].out_of_plane_strain[0] = strain
    domain.frame3d_scratch.main.corotational_states[0].trial.spin_i[0] = strain
    _ = fiber_section2d_set_trial_from_offset(
        state.fiber_section_defs[0], state.uniaxial_states, offset2, 4, strain, 0.0
    )
    _ = fiber_section3d_set_trial_instance(state.fiber_section3d_defs[0], 0, strain, 0.0, 0.0)


def check_reverted(domain: AnalysisDomain, strain: Float64) raises:
    ref state = domain.assembly
    assert_equal(state.uniaxial_states[0].eps_t, strain)
    assert_equal(state.shell_cache.shell.j2_states[0].out_of_plane_strain[0], strain)
    assert_equal(domain.frame3d_scratch.main.corotational_states[0].trial.spin_i[0], strain)
    ref fiber2 = state.fiber_section_defs[0]
    ref fiber3 = state.fiber_section3d_defs[0]
    assert_false(fiber2.trial_response[0].valid)
    assert_equal(fiber2.runtime_c2_eps_t[0], strain)
    assert_false(fiber3.trial_response[0].valid)
    assert_false(fiber3.runtime_c2_has_trial[0])
    assert_equal(fiber3.runtime_c2_deformation_c[0][0], strain)


def main() raises:
    var domain = AnalysisDomain()
    var concrete = UniMaterialDef(
        UniMaterialTypeTag.Concrete02,
        -5.0,
        -0.002,
        -1.0,
        -0.006,
        0.1,
        0.5,
        280.0,
        0.0,
        0.0,
        0.0,
        0.0,
    )
    var materials: List[UniMaterialDef] = [concrete]
    var fibers: List[FiberCell] = [
        FiberCell(-1.0, -1.0, 1.0, 0),
        FiberCell(1.0, -1.0, 1.0, 0),
        FiberCell(-1.0, 1.0, 1.0, 0),
        FiberCell(1.0, 1.0, 1.0, 0),
    ]
    var sec2 = _build_fiber_section2d_def(0, 4, 0.0, fibers, materials)
    var sec3 = _build_fiber_section3d_def(0, 4, 0.0, 0.0, fibers, materials)
    var offset2 = fiber_section2d_runtime_alloc_instances(sec2, 1)
    _ = fiber_section3d_runtime_alloc_instances(sec3, 1)
    domain.assembly.fiber_section_defs.append(sec2^)
    domain.assembly.fiber_section3d_defs.append(sec3^)
    domain.assembly.uniaxial_states.append(UniMaterialState(concrete))
    domain.assembly.shell_cache.shell.j2_states.append(
        ShellNDLayerState(ShellNDLayer(None, 0.0, 1.0, False, False), 1.0)
    )
    domain.frame3d_scratch.main.corotational_states.append(Corotational3dState())
    domain.u = [1.0]
    domain.assembly.force_basic_q = [2.0]
    var active_ids: List[Int] = [0]
    var committed = -0.001
    set_trial(domain, committed, offset2)
    var model = AnalysisModel()
    model.assembly.elem_uniaxial_state_ids = active_ids.copy()
    domain.commit_static(model, ActiveElementLoadState())
    domain.revert_to_committed(active_ids)
    check_reverted(domain, committed)

    var base = AnalysisStepBase()
    domain.save_step_base(base)
    set_trial(domain, -0.002, offset2)
    domain.revert_to_committed(active_ids)
    check_reverted(domain, committed)
    set_trial(domain, -0.003, offset2)
    domain.u[0] = 3.0
    domain.assembly.force_basic_q[0] = 4.0
    domain.restore_step_base(base)
    domain.revert_element_trials()
    check_reverted(domain, committed)
    assert_equal(domain.u[0], 1.0)
    assert_equal(domain.assembly.force_basic_q[0], 2.0)
    assert_equal(domain.assembly.uniaxial_states[0].eps_t, committed)
