"""Four-node SFI wall with one transverse displacement per FSAM panel."""

from std.collections import Array, List
from elements.mvlem import MVLEMGeometry
from elements.mvlem_3d import MVLEM3DGeometry, WALL3D_DOFS
from elements.sfi_mvlem import sfi_mvlem_recorded_force, sfi_mvlem_response
from materials import UniMaterialState


@fieldwise_init
struct SFIMVLEM3DResponse(Movable):
    var force: List[Float64]
    var tangent: List[Float64]


def sfi_mvlem_3d_in_plane(geometry: MVLEM3DGeometry, u: List[Float64]) -> List[Float64]:
    var local = geometry.wall_displacement(u)
    var result = List[Float64](capacity=6 + len(u) - WALL3D_DOFS)
    for i in range(6):
        result.append(local[i])
    for i in range(WALL3D_DOFS, len(u)):
        result.append(u[i])
    return result^


def _sfi_mvlem_3d_project_force(
    geometry: MVLEM3DGeometry, u: List[Float64], force: List[Float64], elastic: Bool
) -> List[Float64]:
    var result: List[Float64] = []
    result.resize(WALL3D_DOFS, 0.0)
    for i in range(WALL3D_DOFS):
        for a in range(6):
            result[i] += geometry.projection[a * WALL3D_DOFS + i] * force[a]
        if elastic:
            for j in range(WALL3D_DOFS):
                result[i] += geometry.elastic[i * WALL3D_DOFS + j] * u[j]
    for i in range(6, len(force)):
        result.append(force[i])
    return result^


def sfi_mvlem_3d_response(
    geometry: MVLEM3DGeometry,
    wall: MVLEMGeometry,
    u: List[Float64],
    offset: Int,
    state_ids: List[Int],
    mut states: List[UniMaterialState],
    initial_tangent: Bool,
    form_tangent: Bool,
    inertia: Bool,
    update_materials: Bool = True,
    converged_tangent: Bool = False,
) -> SFIMVLEM3DResponse:
    var response = sfi_mvlem_response(
        wall,
        sfi_mvlem_3d_in_plane(geometry, u),
        offset,
        state_ids,
        states,
        initial_tangent,
        update_materials,
        converged_tangent,
        closed_form=len(u) == WALL3D_DOFS,
        use_horizontal_ratio=geometry.use_horizontal_ratio,
    )
    var force = _sfi_mvlem_3d_project_force(geometry, u, response.force, True)
    if inertia and geometry.density != 0.0:
        for i in range(len(force)):
            force[i] *= 2.0
    var tangent: List[Float64] = []
    if form_tangent:
        var count = len(u)
        tangent.resize(count * count, 0.0)
        var right = Array[Float64, 6 * WALL3D_DOFS](fill=0.0)
        for a in range(6):
            for b in range(6):
                for j in range(WALL3D_DOFS):
                    right[a * WALL3D_DOFS + j] += (
                        response.tangent[a][b] * geometry.projection[b * WALL3D_DOFS + j]
                    )
        for i in range(WALL3D_DOFS):
            for j in range(WALL3D_DOFS):
                var value = geometry.elastic[i * WALL3D_DOFS + j]
                for a in range(6):
                    value += geometry.projection[a * WALL3D_DOFS + i] * right[a * WALL3D_DOFS + j]
                tangent[i * count + j] = value
        for i in range(WALL3D_DOFS, count):
            var panel_row = i - WALL3D_DOFS + 6
            tangent[i * count + i] = response.tangent[panel_row][panel_row]
    return SFIMVLEM3DResponse(force^, tangent^)


def sfi_mvlem_3d_recorded_force(
    geometry: MVLEM3DGeometry,
    wall: MVLEMGeometry,
    u: List[Float64],
    offset: Int,
    state_ids: List[Int],
    mut states: List[UniMaterialState],
    dof_count: Int,
    refresh_for_reaction: Bool = False,
    assembled_after_commit: Bool = False,
) -> List[Float64]:
    return _sfi_mvlem_3d_project_force(
        geometry,
        u,
        sfi_mvlem_recorded_force(
            wall,
            offset,
            state_ids,
            states,
            refresh_for_reaction,
            assembled_after_commit,
            include_panel_force=dof_count > WALL3D_DOFS,
        ),
        not refresh_for_reaction,
    )


def sfi_mvlem_3d_inertia_correction(geometry: MVLEM3DGeometry, count: Int) -> List[Float64]:
    """Difference between residual inertia and the ordinary element mass."""
    var result: List[Float64] = []
    result.resize(count * count, 0.0)
    var metric = geometry.mass_metric()
    var mass = geometry.node_mass
    for n in range(4):
        for i in range(3):
            for j in range(3):
                result[(6 * n + i) * count + 6 * n + j] = -mass * metric[3 * i + j]

    # Vector::addMatrixVector advances its column pointer by the output size
    # (24), while the stored transformation has one extra row per FSAM panel.
    for j in range(WALL3D_DOFS):
        for n in range(4):
            for a in range(3):
                var packed = WALL3D_DOFS * j + 6 * n + a
                var transform_row = packed % count
                var transform_col = packed // count
                if transform_row >= WALL3D_DOFS or transform_row // 3 != transform_col // 3:
                    continue
                var value = mass * geometry.axes[transform_row % 3][transform_col % 3]
                for i in range(3):
                    result[(6 * n + i) * count + j] += geometry.axes[a][i] * value
    return result^
