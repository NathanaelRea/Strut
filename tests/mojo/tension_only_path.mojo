from std.testing import assert_almost_equal

from materials import (
    UniMaterialDef,
    UniMaterialState,
    uniaxial_commit,
    uniaxial_revert_trial,
    uniaxial_set_trial_strain,
)
from materials.uniaxial.parallel import make_parallel_def, make_single_child_def
from tag_types import UniMaterialTypeTag


def main() raises:
    var child = UniMaterialDef(UniMaterialTypeTag.ElasticPP, 1000.0, 0.01, -0.01, 0.0)
    var wrapped = make_single_child_def(UniMaterialTypeTag.TensionOnly, child)
    var nested = make_parallel_def([wrapped], [1.0])
    var definitions: List[UniMaterialDef] = [wrapped, nested]
    # Tension yields at stress 10. Negative trial stress is scaled by 1e-4 and
    # leaves the child's plastic strain at the last nonnegative commit.
    var history: List[Tuple[Float64, Float64, Float64]] = [
        (0.02, 10.0, 0.0),
        (-0.04, -0.001, 0.0),
        (0.015, 5.0, 1000.0),
        (0.004, -0.0006, 0.1),
        (0.008, -0.0002, 0.1),
        (0.03, 10.0, 0.0),
        (0.019, -0.0001, 0.1),
        (0.023, 3.0, 1000.0),
    ]
    for j in range(len(definitions)):
        ref definition = definitions[j]
        var state = UniMaterialState(definition)
        for i in range(len(history)):
            var point = history[i]
            uniaxial_set_trial_strain(definition, state, point[0])
            assert_almost_equal(state.sig_t, point[1], atol=1.0e-12)
            assert_almost_equal(state.tangent_t, point[2])
            uniaxial_commit(state)

    var state = UniMaterialState(wrapped)
    uniaxial_set_trial_strain(wrapped, state, 0.02)
    uniaxial_commit(state)
    uniaxial_set_trial_strain(wrapped, state, -0.04)
    uniaxial_commit(state)
    uniaxial_revert_trial(state)
    assert_almost_equal(state.eps_t, 0.02)
    assert_almost_equal(state.sig_t, 10.0)
