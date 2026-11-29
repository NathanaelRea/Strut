from std.testing import assert_almost_equal

from materials import (
    UniMaterialDef,
    UniMaterialState,
    uniaxial_commit,
    uniaxial_revert_trial,
    uniaxial_set_trial_strain,
)
from tag_types import UniMaterialTypeTag


def main() raises:
    var definition = UniMaterialDef(UniMaterialTypeTag.RambergOsgoodSteel, 10.0, 1000.0, 0.01, 3.0)
    var state = UniMaterialState(definition)
    # At a strain change of 0.02, the curved branch has a stress change of 10
    # and tangent 250. Each unloading branch slopes at 1000 until the next
    # step after the committed stress reaches or crosses zero.
    var history: List[Tuple[Float64, Float64, Float64]] = [
        (0.0, 0.0, 1000.0),
        (0.02, 10.0, 250.0),
        (0.015, 5.0, 1000.0),
        (0.005, -5.0, 1000.0),
        (-0.015, -15.0, 250.0),
        (-0.010, -10.0, 1000.0),
        (0.001, 1.0, 1000.0),
        (0.021, 11.0, 250.0),
    ]
    for i in range(len(history)):
        var point = history[i]
        uniaxial_set_trial_strain(definition, state, point[0])
        assert_almost_equal(state.sig_t, point[1], atol=1.0e-9)
        assert_almost_equal(state.tangent_t, point[2], atol=1.0e-9)
        uniaxial_commit(state)

    uniaxial_set_trial_strain(definition, state, 0.0)
    uniaxial_revert_trial(state)
    assert_almost_equal(state.eps_t, 0.021)
    assert_almost_equal(state.sig_t, 11.0)
    assert_almost_equal(state.tangent_t, 250.0)
