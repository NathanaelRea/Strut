from elements.kikuchi_bearing import KikuchiBearing, KikuchiOptions
from materials import UniMaterialDef
from tag_types import UniMaterialTypeTag
from std.testing import assert_almost_equal


def main() raises:
    var normal = UniMaterialDef(UniMaterialTypeTag.Elastic, 1000.0, 0.0, 1000.0, 0.0)
    var shear = UniMaterialDef(UniMaterialTypeTag.Elastic, 100.0, 0.0, 100.0, 0.0)
    var bearing = KikuchiBearing(
        KikuchiOptions(True, 1.0, 0.2, 0.3, 8, 4, -1.0, -1.0, True, True, 0, -1.0, -1.0, 0.5, 0.5),
        shear,
        normal,
    )
    var u = List[Float64](length=12, fill=0.0)
    var tangent: List[Float64] = []
    _ = bearing.evaluate_global(u, True, tangent)
    # OpenSeesPy 3.8.0 FullGeneral tangent for a fixed first end and
    # translation-only second end, expressed in the bearing axes.
    var expected = [3926.5981571720017, 384.85625125516793, 384.85625125516793]
    for i in range(3):
        for j in range(3):
            assert_almost_equal(
                tangent[12 * (6 + i) + 6 + j],
                expected[i] if i == j else 0.0,
                atol=2e-9,
                rtol=1e-12,
            )
