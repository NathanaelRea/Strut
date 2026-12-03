from elements.beam_contact3d import (
    BeamContact3D,
    BeamContactPoint,
    BeamContactAxes,
    BeamContactDofs,
)
from std.testing import assert_almost_equal


def main() raises:
    var axes: BeamContactAxes = [
        BeamContactPoint(1.0, 0.0, 0.0, 0.0),
        BeamContactPoint(0.0, 1.0, 0.0, 0.0),
        BeamContactPoint(0.0, 0.0, 1.0, 0.0),
    ]
    var points: BeamContactAxes = [
        BeamContactPoint(0.0),
        BeamContactPoint(2.0, 0.0, 0.0, 0.0),
        BeamContactPoint(1.0, 0.1, 0.0, 0.0),
    ]
    var dofs = BeamContactDofs(fill=0)
    for i in range(18):
        dofs[i] = i

    for penalty in [True, False]:
        var normal: Optional[Float64] = 10000.0 if penalty else None
        var contact = BeamContact3D(
            dofs, points, axes, 0.1, 1e-9, 1e-9, True, [0.32, 120.0, 0.45, 0.0], normal
        )
        var u = List[Float64](length=18, fill=0.0)
        u[13] = -12.0 / 10200.0 if penalty else 0.0
        u[15] = 12.0
        var tangent: List[Float64] = []
        _ = contact.evaluate(u, True, True, tangent)
        var n = 3 if penalty else 4
        var count = 15 if penalty else 18
        # OpenSeesPy 3.8.0 printA -ret with the primary ends fixed and a
        # 200-unit spring on each secondary axis after applying 12 normal units.
        var reference: List[Float64] = [
            320.0,
            0.0,
            0.0,
            0.0,
            10200.0,
            0.0,
            0.0,
            0.0,
            320.0,
        ] if penalty else [
            320.0,
            0.0,
            0.0,
            0.0,
            0.0,
            200.0,
            0.0,
            -1.0,
            0.0,
            0.0,
            320.0,
            0.0,
            0.0,
            -1.0,
            0.0,
            0.0,
        ]
        for i in range(n):
            for j in range(n):
                var stiffness = tangent[(12 + i) * count + 12 + j]
                stiffness += 200.0 if i == j and i < 3 else 0.0
                assert_almost_equal(stiffness, reference[i * n + j], atol=1e-12, rtol=1e-12)
