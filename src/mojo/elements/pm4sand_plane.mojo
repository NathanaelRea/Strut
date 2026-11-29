from elements.quad4 import PlaneMatrix
from materials.pm4sand import PM4SandState


def pm4sand_plane_tangent(state: PM4SandState, initial: Bool = False) -> PlaneMatrix:
    if state.density_model:
        ref response = state.density_model.value().tangent
        var tangent = PlaneMatrix(fill=0.0)
        tangent[0] = response.diagonal
        tangent[4] = response.diagonal
        tangent[1] = response.off_diagonal
        tangent[3] = response.off_diagonal
        tangent[8] = response.shear
        return tangent
    var elastic = initial or state.definition.tangent_type == 0
    var bulk = state.tangent_bulk if elastic else state.secondary_bulk
    var shear = state.tangent_shear if elastic else state.secondary_shear
    var tangent = PlaneMatrix(fill=0.0)
    tangent[0] = bulk + 4.0 * (1.0 / 3.0) * shear
    tangent[4] = tangent[0]
    tangent[1] = bulk - 2.0 * (1.0 / 3.0) * shear
    tangent[3] = tangent[1]
    tangent[8] = shear
    return tangent
