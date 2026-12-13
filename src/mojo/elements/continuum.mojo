from elements.embedded_beam_interface import InterfaceMaterialPoint
from elements.pfem2d import PFEMTriangle
from elements.inelastic_ys_beam2d import InelasticYSBeam2d
from elements.gradient_beam2d import GradientBeam
from elements.elastic_warping_beam2d import ElasticWarpingBeam2d
from elements.warping_beam3d import WarpingBeam3d
from materials.asd_plastic_von_mises import ASDVonMisesDefinition, ASDVonMisesPoint
from materials.multiaxial_cyclic_plasticity import MCPDefinition, MCPPoint
from elements.kikuchi_bearing import KikuchiBearing
from elements.beam_end_contact import BeamEndContact
from elements.zero_length_rocking import ZeroLengthRocking
from elements.interaction_beam import InteractionBeam
from elements.joint_material_response import joint_uniaxial_response, joint_uniaxial_commit_energy
from elements.joint2d import Joint2D
from elements.rocking_bc import RockingBC
from elements.beam_gt import BeamGT
from elements.wheel_rail import WheelRail
from elements.inno3d_joint import Inno3DJoint
from elements.joint3d import Joint3D
from elements.beam_column_joint import BeamColumnJoint
from elements.fiber_overlay import FiberOverlayPoint, FiberOverlayState
from elements.mefi import MefiState, prepare_mefi_state
from sections.membrane_section import MembraneSection, MembraneVector
from materials import UniMaterialDef, UniMaterialState, uniaxial_commit, uniaxial_set_trial_strain
from elements.continuum_tetrahedron import tetrahedron_quadrature
from elements.continuum_tri6 import tri6_shape, apply_tri6_pressure
from materials.manzari_dafalias import ManzariParameters, ManzariState
from elements.manzari_response import manzari_record, manzari_trial
from materials.pm4sand import PM4SandDefinition, PM4SandState, PM4SandTensor
from elements.pm4sand_plane import pm4sand_plane_tangent
from std.collections import Array, List
from dense_linalg import lu_factorize_into, lu_solve_into
from std.math import sqrt
from materials.asd_concrete_response import asd_material_response
from materials.asd_concrete_3d import (
    ASDConcrete3D,
    ASDConcreteHistory,
    ASDConcreteTrial,
    asd_concrete_trial,
    asd_concrete_commit,
    asd_trial_failed,
)
from materials.plastic_damage_plane_stress import plane_damage_initial_history, plane_damage_trial
from materials.plastic_damage_concrete import (
    PlasticDamageConcrete,
    ConcreteDamageHistory,
    ConcreteDamageTrial,
    concrete_damage_trial,
)
from dense_linalg import invert_section_matrix
from materials.initial_nd_state import InitialNDMaterialInput, InitialNDOffset
from materials.j2_plasticity import J2Vector
from materials.uvc_nd import UVCDefinition, UVCPoint
from materials.linear_cap import LinearCapDefinition, LinearCapPoint
from materials.cap_plasticity import CapPlasticityDefinition, CapPlasticityPoint
from materials.linear_elastic_ggmax import GGMaxDefinition, GGMaxPoint
from materials.j2_plasticity import (
    J2Definition,
    J2History,
    J2Trial,
    j2_plane_stress_trial,
    simplified_j2_plane_stress_trial,
    j2_trial,
)
from materials.fluid_solid_porous import FluidSolidPorousPoints
from materials.soil_material_points import SoilMaterialPoints
from materials.drucker_prager import (
    DruckerPragerDefinition,
    DruckerPragerHistory,
    DruckerPragerTrial,
    DruckerPragerVector,
    drucker_prager_trial,
)
from materials.pressure_depend_multi_yield import (
    PressureDependMultiYieldDef,
    PressureDependMultiYieldState,
)
from materials.pressure_independ_multi_yield import (
    PressureIndependMultiYieldDef,
    PressureIndependMultiYieldState,
)
from materials.multi_yield import SoilTangent, SoilVector
from std.os import abort

comptime ContinuumVector = SIMD[DType.float64, 4]
comptime ContinuumTangent = Array[Float64, 36]
comptime Jacobian = Array[Float64, 9]

comptime QUAD_R: Array[Int, 9] = [-1, 1, 1, -1, 0, 1, 0, -1, 0]
comptime QUAD_S: Array[Int, 9] = [-1, -1, 1, 1, -1, 0, 1, 0, 0]
comptime BRICK_R: Array[Int, 27] = [
    -1,
    1,
    1,
    -1,
    -1,
    1,
    1,
    -1,
    -1,
    1,
    1,
    -1,
    0,
    1,
    0,
    -1,
    0,
    1,
    0,
    -1,
    0,
    1,
    0,
    -1,
    0,
    0,
    0,
]
comptime BRICK_S: Array[Int, 27] = [
    -1,
    -1,
    1,
    1,
    -1,
    -1,
    1,
    1,
    -1,
    -1,
    1,
    1,
    -1,
    0,
    1,
    0,
    -1,
    0,
    1,
    0,
    -1,
    0,
    1,
    0,
    0,
    0,
    0,
]
comptime BRICK_T: Array[Int, 27] = [
    -1,
    -1,
    -1,
    -1,
    1,
    1,
    1,
    1,
    0,
    0,
    0,
    0,
    -1,
    -1,
    -1,
    -1,
    1,
    1,
    1,
    1,
    0,
    0,
    0,
    0,
    -1,
    1,
    0,
]
# The twenty-node bricks use a different edge-node order from BRICK_R/S/T.
comptime BRICK20_ORDER: Array[Int, 27] = [
    0,
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    12,
    13,
    14,
    15,
    16,
    17,
    18,
    19,
    8,
    9,
    10,
    11,
    21,
    22,
    25,
    23,
    20,
    24,
    26,
]
comptime BRICK20_CORNER_EDGES: Array[Int, 24] = [
    16,
    11,
    8,
    17,
    9,
    8,
    10,
    9,
    18,
    19,
    11,
    10,
    16,
    15,
    12,
    17,
    12,
    13,
    18,
    13,
    14,
    19,
    15,
    14,
]
comptime BRICK_EDGE_START: Array[Int, 12] = [0, 3, 4, 7, 1, 0, 5, 4, 0, 1, 2, 3]
comptime BRICK_EDGE_END: Array[Int, 12] = [1, 2, 5, 6, 2, 3, 6, 7, 4, 5, 6, 7]
comptime GAUSS_2 = 0.5773502691896258
comptime GAUSS_3 = 0.7745966692414834


def continuum_nodes(kind: String) -> Int:
    if kind in ["SurfaceLoad", "MEFI", "Quad4FiberOverlay"]:
        return 4
    if kind == "BeamEndContact3Dp":
        return 2
    if kind == "BeamEndContact3D":
        return 3
    if kind == "TriSurfaceLoad":
        return 3
    if kind in [
        "zeroLengthRocking",
        "KikuchiBearing",
        "dispBeamColumnInt",
        "zeroLengthND",
        "InertiaTruss",
        "elasticTubularJoint",
        "ElasticTubularJoint",
    ]:
        return 2
    if kind == "beamColumnJoint" or kind == "Joint2D":
        return 4
    if kind == "tri6n":
        return 6
    if kind == "FourNodeTetrahedron":
        return 4
    if kind == "TenNodeTetrahedron":
        return 10
    if kind == "Brick8FiberOverlay":
        return 8
    if (
        kind == "quad8n"
        or kind == "stdBrick"
        or kind in ["bbarBrick", "bbarBrickWithSensitivity"]
        or kind == "SSPbrick"
    ):
        return 8
    if kind == "quad9n" or kind == "nineNodeMixedQuad":
        return 9
    if kind == "20NodeBrick":
        return 20
    if kind == "quad3d" or kind == "enhancedQuad" or kind == "bbarQuad" or kind == "SSPquad":
        return 4
    return 0


def continuum_dimension(kind: String) -> Int:
    if kind == "KikuchiBearing":
        return 3
    if (
        kind == "stdBrick"
        or kind in ["bbarBrick", "bbarBrickWithSensitivity"]
        or kind == "SSPbrick"
        or kind == "FourNodeTetrahedron"
        or kind == "TenNodeTetrahedron"
        or kind == "quad3d"
        or kind == "brickUP"
        or kind == "bbarBrickUP"
        or kind == "20_8_BrickUP"
        or kind == "20NodeBrick"
        or kind == "SurfaceLoad"
        or kind == "TriSurfaceLoad"
        or kind == "Brick8FiberOverlay"
    ):
        return 3
    return 2


def isotropic_continuum_tangent(
    E: Float64, nu: Float64, components: Int, plane_strain: Bool
) -> ContinuumTangent:
    var tangent = ContinuumTangent(fill=0.0)
    var shear = E / (2.0 * (1.0 + nu))
    if components == 3 and not plane_strain:
        tangent[0] = E / (1.0 - nu * nu)
        tangent[7] = tangent[0]
        tangent[1] = nu * tangent[0]
        tangent[6] = tangent[1]
        tangent[14] = shear
        return tangent^
    var lame = 2.0 * shear * nu / (1.0 - 2.0 * nu)
    var normals = 3 if components == 6 else 2
    for i in range(normals):
        for j in range(normals):
            tangent[6 * i + j] = lame
        tangent[7 * i] += 2.0 * shear
    for i in range(normals, components):
        tangent[7 * i] = shear
    return tangent^


def _basis(x: Float64, sign: Int, quadratic: Bool) -> Tuple[Float64, Float64]:
    var s = Float64(sign)
    if not quadratic:
        return (0.5 * (1.0 + s * x), 0.5 * s)
    if sign == 0:
        return (1.0 - x * x, -2.0 * x)
    return (0.5 * x * (x + s), x + 0.5 * s)


def _quadrilateral_shape(r: Float64, s: Float64, a: Int, count: Int) -> ContinuumVector:
    var i = materialize[QUAD_R]()[a]
    var j = materialize[QUAD_S]()[a]
    if count == 8 and a < 4:
        var x = Float64(i)
        var y = Float64(j)
        var rx = 1.0 + x * r
        var sy = 1.0 + y * s
        var edge = x * r + y * s - 1.0
        return ContinuumVector(
            0.25 * rx * sy * edge, 0.25 * x * sy * (edge + rx), 0.25 * y * rx * (edge + sy), 0.0
        )
    var rx = _basis(r, i, count == 9 or i == 0)
    var sy = _basis(s, j, count == 9 or j == 0)
    return ContinuumVector(rx[0] * sy[0], rx[1] * sy[0], rx[0] * sy[1], 0.0)


def _brick20_provisional_shape(r: Float64, s: Float64, t: Float64, node: Int) -> ContinuumVector:
    var a = materialize[BRICK20_ORDER]()[node]
    var i = materialize[BRICK_R]()[a]
    var j = materialize[BRICK_S]()[a]
    var k = materialize[BRICK_T]()[a]
    var rx = _basis(r, i, i == 0)
    var sy = _basis(s, j, j == 0)
    var tz = _basis(t, k, k == 0)
    return ContinuumVector(
        rx[0] * sy[0] * tz[0], rx[1] * sy[0] * tz[0], rx[0] * sy[1] * tz[0], rx[0] * sy[0] * tz[1]
    )


def _brick_shape(r: Float64, s: Float64, t: Float64, a: Int, count: Int) -> ContinuumVector:
    if count == 20:
        var shape = _brick20_provisional_shape(r, s, t, a)
        if a < 8:
            var first = materialize[BRICK20_CORNER_EDGES]()[3 * a]
            var second = materialize[BRICK20_CORNER_EDGES]()[3 * a + 1]
            var third = materialize[BRICK20_CORNER_EDGES]()[3 * a + 2]
            shape -= 0.5 * (
                _brick20_provisional_shape(r, s, t, first)
                + _brick20_provisional_shape(r, s, t, second)
                + _brick20_provisional_shape(r, s, t, third)
            )
        return shape
    var rx = _basis(r, materialize[BRICK_R]()[a], False)
    var sy = _basis(s, materialize[BRICK_S]()[a], False)
    var tz = _basis(t, materialize[BRICK_T]()[a], False)
    return ContinuumVector(
        rx[0] * sy[0] * tz[0], rx[1] * sy[0] * tz[0], rx[0] * sy[1] * tz[0], rx[0] * sy[0] * tz[1]
    )


@fieldwise_init
struct ContinuumPoint(Copyable, Movable):
    var weight: Float64
    var shape: List[ContinuumVector]
    var jacobian: Jacobian
    var inverse: Jacobian
    var determinant: Float64
    var natural: ContinuumVector


def _point(
    coords: List[ContinuumVector],
    axes: Array[Int, 3],
    dim: Int,
    r: Float64,
    s: Float64,
    t: Float64,
    weight: Float64,
    membrane: Bool = False,
    standard_brick: Bool = False,
) -> ContinuumPoint:
    var shape: List[ContinuumVector] = []
    var jacobian = Jacobian(fill=0.0)
    var tri6 = dim == 2 and len(coords) == 6
    for a in range(len(coords)):
        var value: ContinuumVector
        if tri6:
            value = tri6_shape(r, s, a)
        elif standard_brick:
            var rx = 1.0 + Float64(materialize[BRICK_R]()[a]) * r
            var sy = 1.0 + Float64(materialize[BRICK_S]()[a]) * s
            var tz = 1.0 + Float64(materialize[BRICK_T]()[a]) * t
            value = ContinuumVector(
                0.125 * rx * sy * tz,
                0.125 * sy * tz * Float64(materialize[BRICK_R]()[a]),
                0.125 * rx * tz * Float64(materialize[BRICK_S]()[a]),
                0.125 * rx * sy * Float64(materialize[BRICK_T]()[a]),
            )
        elif dim == 3:
            value = _brick_shape(r, s, t, a, len(coords))
        else:
            value = _quadrilateral_shape(r, s, a, len(coords))
        shape.append(value)
        for i in range(0 if standard_brick else dim):
            var position = coords[a][axes[i]]
            if not tri6:
                position -= coords[0][axes[i]]
            for j in range(dim):
                jacobian[3 * i + j] += position * value[j + 1]
    if standard_brick:
        # shp3d forms the Jacobian from four edge differences in each direction.
        for i in range(3):
            for j in range(3):
                for edge in range(4 * j, 4 * j + 4):
                    var first = materialize[BRICK_EDGE_START]()[edge]
                    var last = materialize[BRICK_EDGE_END]()[edge]
                    jacobian[3 * i + j] += (coords[last][i] - coords[first][i]) * shape[last][j + 1]
    if membrane:
        # FourNodeQuad3d uses the second node's global x coordinate in J[0,1].
        jacobian[1] += 0.25 * (1.0 + r) * (coords[1][axes[0]] - coords[1][0])
    if dim == 2:
        jacobian[8] = 1.0
    var inverse = Jacobian(fill=0.0)
    for i in range(3):
        var j = (i + 1) % 3
        var k = (i + 2) % 3
        for d in range(3):
            var e = (d + 1) % 3
            var f = (d + 2) % 3
            inverse[3 * d + i] = (
                jacobian[3 * j + e] * jacobian[3 * k + f]
                - jacobian[3 * j + f] * jacobian[3 * k + e]
            )
    var det = jacobian[0] * inverse[0] + jacobian[1] * inverse[3] + jacobian[2] * inverse[6]
    if det == 0.0:
        abort("singular continuum element Jacobian")
    if standard_brick:
        var reciprocal = 1.0 / det
        for i in range(9):
            inverse[i] *= reciprocal
    else:
        for i in range(9):
            inverse[i] /= det
    for a in range(len(shape)):
        var value = shape[a]
        for i in range(dim):
            shape[a][i + 1] = 0.0
            for j in range(dim):
                shape[a][i + 1] += value[j + 1] * inverse[3 * j + i]
    return ContinuumPoint(
        weight * (det if tri6 or standard_brick else abs(det)),
        shape^,
        jacobian^,
        inverse^,
        det,
        ContinuumVector(r, s, t, 0.0),
    )


def brick20_integration_points(
    coords: List[ContinuumVector], point_count: Int, kind: String = "20_8_BrickUP"
) -> List[ContinuumPoint]:
    var points: List[ContinuumPoint] = []
    var axes: Array[Int, 3] = [0, 1, 2]
    var location = GAUSS_2 if point_count == 8 else GAUSS_3
    var edge_weight = 1.0 if point_count == 8 else 5.0 / 9.0
    for p in range(point_count):
        var a = materialize[BRICK20_ORDER]()[p]
        var i = materialize[BRICK_R]()[a]
        var j = materialize[BRICK_S]()[a]
        var k = materialize[BRICK_T]()[a]
        var weight = (
            (8.0 / 9.0 if i == 0 else edge_weight)
            * (8.0 / 9.0 if j == 0 else edge_weight)
            * (8.0 / 9.0 if k == 0 else edge_weight)
        )
        var point = _point(
            coords,
            axes,
            3,
            location * Float64(i),
            location * Float64(j),
            location * Float64(k),
            weight,
        )
        if point.determinant <= 0.0:
            abort(kind + " requires a positive Jacobian")
        points.append(point^)
    return points^


def _points(
    kind: String,
    coords: List[ContinuumVector],
    axes: Array[Int, 3],
    dim: Int,
    thickness: Float64,
    standard_brick: Bool = False,
) -> List[ContinuumPoint]:
    if kind == "20_8_BrickUP" or kind == "20NodeBrick":
        return brick20_integration_points(coords, 27, kind)
    var points: List[ContinuumPoint] = []
    if kind == "FourNodeTetrahedron" or kind == "TenNodeTetrahedron":
        var simplex = tetrahedron_quadrature(coords)
        for i in range(len(simplex)):
            ref p = simplex[i]
            points.append(
                ContinuumPoint(
                    p.weight,
                    p.shape.copy(),
                    Jacobian(fill=0.0),
                    Jacobian(fill=0.0),
                    p.determinant,
                    ContinuumVector(0.0),
                )
            )
        return points^
    if kind == "tri6n":
        var low = 1.0 / 6.0
        var high = 2.0 / 3.0
        for gp in range(3):
            points.append(
                _point(
                    coords,
                    axes,
                    dim,
                    high if gp == 0 else low,
                    high if gp == 1 else low,
                    0.0,
                    thickness * low,
                )
            )
        return points^
    if kind == "nineNodeMixedQuad":
        var gauss = [-GAUSS_3, 0.0, GAUSS_3]
        var weights = [5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0]
        for i in range(3):
            for j in range(3):
                var point = _point(coords, axes, 2, gauss[i], gauss[j], 0.0, 1.0)
                point.weight = point.determinant * weights[i] * weights[j]
                points.append(point^)
        return points^
    if dim == 2:
        var order = 9 if len(coords) > 4 else 4
        var g = GAUSS_3 if order == 9 else GAUSS_2
        for i in range(order):
            var r = g * Float64(materialize[QUAD_R]()[i])
            var s = g * Float64(materialize[QUAD_S]()[i])
            var weight = thickness
            if order == 9:
                weight *= (8.0 / 9.0 if r == 0.0 else 5.0 / 9.0) * (
                    8.0 / 9.0 if s == 0.0 else 5.0 / 9.0
                )
            points.append(_point(coords, axes, dim, r, s, 0.0, weight, kind == "quad3d"))
    else:
        var order = 3 if kind == "SSPbrick" else 2
        var gauss: List[Float64] = [-GAUSS_2, GAUSS_2] if order == 2 else [-GAUSS_3, 0.0, GAUSS_3]
        var weights: List[Float64] = [1.0, 1.0] if order == 2 else [5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0]
        for i in range(order):
            for j in range(order):
                for k in range(order):
                    var quadrature_weight = weights[i] * weights[j] * weights[k]
                    var point = _point(
                        coords,
                        axes,
                        dim,
                        gauss[i],
                        gauss[j],
                        gauss[k],
                        quadrature_weight,
                        standard_brick=standard_brick,
                    )
                    if kind == "brickUP" or kind == "bbarBrickUP":
                        point.weight = quadrature_weight * point.determinant
                    points.append(point^)
    return points^


def _strain_column(
    mut B: List[Float64],
    width: Int,
    column: Int,
    direction: Int,
    gradient: ContinuumVector,
    components: Int,
):
    B[direction * width + column] = gradient[direction + 1]
    if direction < 2:
        var shear_xy = 3 if components == 6 else 2
        B[shear_xy * width + column] = gradient[2 - direction]
    if components == 6:
        if direction > 0:
            B[4 * width + column] = gradient[4 - direction]
        if direction != 1:
            B[5 * width + column] = gradient[3 - direction]
    return


def _zeros(size: Int) -> List[Float64]:
    var values: List[Float64] = []
    values.resize(size, 0.0)
    return values^


def _add_energy(
    mut K: List[Float64],
    B: List[Float64],
    tangent: ContinuumTangent,
    width: Int,
    components: Int,
    weight: Float64,
):
    var cb = _zeros(width * components)
    for i in range(components):
        for j in range(components):
            var value = weight * tangent[6 * i + j]
            if value != 0.0:
                for a in range(width):
                    cb[i * width + a] += value * B[j * width + a]
    for i in range(components):
        for a in range(width):
            var value = B[i * width + a]
            if value != 0.0:
                for b in range(width):
                    K[a * width + b] += value * cb[i * width + b]


def _add_standard_brick_tangent(
    mut stiffness: List[Float64],
    strain: List[Float64],
    tangent: ContinuumTangent,
    weight: Float64,
):
    # Brick forms (B' * (D * dV)) * B at each Gauss point.
    for row in range(24):
        var left = Array[Float64, 6](fill=0.0)
        for i in range(6):
            for j in range(6):
                left[i] += strain[24 * j + row] * (weight * tangent[6 * j + i])
        for col in range(24):
            var value = 0.0
            for i in range(6):
                value += left[i] * strain[24 * i + col]
            stiffness[24 * row + col] += value


def _condensation(K: List[Float64], retained: Int, internal: Int) -> List[Float64]:
    var width = retained + internal
    var kee: List[List[Float64]] = []
    for i in range(retained, width):
        var row = _zeros(internal)
        for j in range(internal):
            row[j] = K[i * width + retained + j]
        kee.append(row^)
    var pivots: List[Int] = []
    lu_factorize_into(kee, pivots)
    var modes = _zeros(internal * retained)
    var work: List[Float64] = []
    var result: List[Float64] = []
    var rhs = _zeros(internal)
    for a in range(retained):
        for i in range(internal):
            rhs[i] = -K[(retained + i) * width + a]
        lu_solve_into(kee, pivots, rhs, work, result)
        for i in range(internal):
            modes[i * retained + a] = result[i]
    return modes^


def _project_quad_volume(points: List[ContinuumPoint]) -> List[ContinuumVector]:
    # Project the divergence onto the span of {1, r, s}.
    var gram: List[List[Float64]] = [_zeros(3), _zeros(3), _zeros(3)]
    var rhs: List[ContinuumVector] = []
    rhs.resize(18, ContinuumVector(0.0))
    for p in range(len(points)):
        ref point = points[p]
        var basis = ContinuumVector(1.0, point.natural[0], point.natural[1], 0.0)
        for i in range(3):
            for j in range(3):
                gram[i][j] += point.weight * basis[i] * basis[j]
        for a in range(9):
            for d in range(2):
                rhs[2 * a + d] += (point.weight * point.shape[a][d + 1]) * basis
    var pivots: List[Int] = []
    lu_factorize_into(gram, pivots)
    var work: List[Float64] = []
    var result: List[Float64] = []
    for i in range(len(rhs)):
        var values: List[Float64] = [rhs[i][0], rhs[i][1], rhs[i][2]]
        lu_solve_into(gram, pivots, values, work, result)
        rhs[i] = ContinuumVector(result[0], result[1], result[2], 0.0)
    return rhs^


@fieldwise_init
struct ContinuumSoil(Copyable, Movable):
    var material: Int
    var stage: Int
    var soil_points: SoilMaterialPoints
    var porous: FluidSolidPorousPoints
    var pimy: Optional[PressureIndependMultiYieldDef]
    var pdmy: Optional[PressureDependMultiYieldDef]
    var independent: List[PressureIndependMultiYieldState]
    var dependent: List[PressureDependMultiYieldState]
    var pm4sand_definition: Optional[PM4SandDefinition]
    var pm4sand: List[PM4SandState]
    var manzari_definition: Optional[ManzariParameters]
    var manzari: List[ManzariState]

    def commit(mut self):
        self.porous.commit()
        self.soil_points.commit()
        for i in range(len(self.manzari)):
            self.manzari[i].commit(self.stage == 0)
        for i in range(len(self.pm4sand)):
            self.pm4sand[i].commit(self.stage == 0)
        for i in range(len(self.independent)):
            self.independent[i].commit(self.stage)
        for i in range(len(self.dependent)):
            self.dependent[i].commit(self.stage)

    def record(self, point: Int, stress: Bool, dimensions: Int, components: Int) -> List[Float64]:
        if self.manzari_definition:
            return manzari_record(self.manzari[point], stress, dimensions == 2)
        if self.pm4sand_definition:
            ref state = self.pm4sand[point]
            var response = -(
                state.committed.stress + state.offset
            ) if stress else -state.committed_strain
            return [response[0], response[1], response[2]]
        var value: SoilVector
        var ratio = 0.0
        if self.pimy:
            ref state = self.independent[point]
            value = state.stress_c.vector() if stress else state.strain_c
            if stress:
                ratio = state.committed_stress_ratio(self.stage)
        else:
            ref state = self.dependent[point]
            value = state.stress_c.vector() if stress else state.strain_c.vector()
            if stress:
                ratio = state.committed_stress_ratio(self.pdmy.value(), self.stage)
            else:
                for j in range(3, 6):
                    value[j] *= 2.0
        if dimensions == 2:
            if (
                not stress
                or components == 3
                or self.porous.tag >= 0
                or (self.pimy and self.pimy.value().clay)
            ):
                return [value[0], value[1], value[3]]
            if components == 4:
                return [value[0], value[1], value[2], value[3]]
            return [value[0], value[1], value[2], value[3], ratio]
        var result: List[Float64] = []
        for j in range(6):
            result.append(value[j])
        if stress and components != 6 and self.porous.tag < 0:
            result.append(ratio)
        return result^


def pm4sand_continuum_tangent(state: PM4SandState) -> SoilTangent:
    var plane = pm4sand_plane_tangent(state)
    var tangent = SoilTangent(fill=0.0)
    for i in range(2):
        for j in range(2):
            tangent[6 * i + j] = plane[3 * i + j]
    tangent[21] = plane[8]
    return tangent


def continuum_soil_tangent(tangent: SoilTangent, components: Int) -> ContinuumTangent:
    var result = ContinuumTangent(fill=0.0)
    var plane = components == 3
    for i in range(components):
        var row = 3 if plane and i == 2 else i
        for j in range(components):
            var col = 3 if plane and j == 2 else j
            result[6 * i + j] = tangent[6 * row + col]
    return result^


def continuum_plane_tangent(tangent: ContinuumTangent) -> ContinuumTangent:
    var result = ContinuumTangent(fill=0.0)
    for i in range(3):
        var row = 3 if i == 2 else i
        for j in range(3):
            var col = 3 if j == 2 else j
            result[6 * i + j] = tangent[6 * row + col]
    return result^


@fieldwise_init
struct ContinuumPointSpring(Copyable, Movable):
    var definition: UniMaterialDef
    var state: UniMaterialState
    var initial_stiffness: List[Float64]
    var energy: Float64


@fieldwise_init
struct ContinuumElement(Copyable, Movable):
    var dofs: Int
    var components: Int
    var stiffness: List[Float64]
    var mass: List[Float64]
    var lumped_mass: List[Float64]
    var body_force: List[Float64]
    var strains: List[List[Float64]]
    var tangent: ContinuumTangent
    var weights: List[Float64]
    var asd: Optional[ASDConcrete3D]
    var asd_committed: List[ASDConcreteHistory]
    var asd_trials: List[ASDConcreteTrial]
    var concrete_damage: Optional[PlasticDamageConcrete]
    var concrete_damage_plane: Bool
    var concrete_damage_committed: List[ConcreteDamageHistory]
    var concrete_damage_trials: List[ConcreteDamageTrial]
    var j2_plane_stress: Bool
    var j2: Optional[J2Definition]
    var j2_committed: List[J2History]
    var j2_committed_thickness: List[Float64]
    var j2_trials: List[J2Trial]
    var drucker_prager: Optional[DruckerPragerDefinition]
    var committed: List[DruckerPragerHistory]
    var trial: List[DruckerPragerTrial]
    var trial_force: List[Float64]
    var soil: Optional[ContinuumSoil]
    var stabilization: List[Float64]
    var parallel_spring: Optional[ContinuumPointSpring]
    var beam_column_joint: Optional[BeamColumnJoint]
    var joint2d: Optional[Joint2D]
    var density_shapes: List[List[Float64]]
    var ggmax: Optional[GGMaxDefinition]
    var ggmax_points: List[GGMaxPoint]
    var mefi: Optional[MefiState]
    var membrane_points: List[MembraneSection]
    var overlay: Optional[FiberOverlayState]
    var initial_nd_offsets: List[InitialNDOffset]

    var uvc: Optional[UVCDefinition]
    var uvc_points: List[UVCPoint]

    var linear_cap: Optional[LinearCapDefinition]
    var linear_cap_points: List[LinearCapPoint]
    var interaction: Optional[InteractionBeam]
    var rocking: Optional[ZeroLengthRocking]
    var end_contact: Optional[BeamEndContact]
    var cap_plasticity: Optional[CapPlasticityDefinition]
    var cap_plasticity_points: List[CapPlasticityPoint]
    var kikuchi: Optional[KikuchiBearing]
    var mcp: Optional[MCPDefinition]
    var mcp_points: List[MCPPoint]

    var asd_plastic: Optional[ASDVonMisesDefinition]
    var asd_plastic_points: List[ASDVonMisesPoint]
    var elastic_warping_beam: Optional[ElasticWarpingBeam2d]
    var joint3d: Optional[Joint3D]

    var inno3d: Optional[Inno3DJoint]

    var rocking_bc: Optional[RockingBC]
    var beam_gt: Optional[BeamGT]
    var wheel_rail: Optional[WheelRail]
    var pfem: Optional[PFEMTriangle]
    var gradient_beam: Optional[GradientBeam]
    var inelastic_ys_beam: Optional[InelasticYSBeam2d]
    var warping_beam3d: Optional[WarpingBeam3d]
    var brick_body_force: List[List[Float64]]

    def isotropic_elastic_parameters(self) -> Tuple[Float64, Float64]:
        var mu = self.tangent[21]
        var lame = self.tangent[1]
        var nu = lame / (2.0 * (lame + mu))
        return 2.0 * mu * (1.0 + nu), nu

    def update_isotropic_density(mut self, density: Float64):
        self.mass = _zeros(self.dofs * self.dofs)
        for p in range(len(self.density_shapes)):
            ref shape = self.density_shapes[p]
            for a in range(len(shape)):
                for b in range(len(shape)):
                    var m = density * self.weights[p] * shape[a] * shape[b]
                    for d in range(3):
                        self.mass[(3 * a + d) * self.dofs + 3 * b + d] += m

    def update_isotropic_elastic_parameter(mut self, name: String, value: Float64):
        var (E, nu) = self.isotropic_elastic_parameters()
        if name == "E":
            E = value
        else:
            nu = value
        self.tangent = isotropic_continuum_tangent(E, nu, 6, False)
        for i in range(len(self.stiffness)):
            self.stiffness[i] = 0.0
        for p in range(len(self.strains)):
            _add_energy(
                self.stiffness, self.strains[p], self.tangent, self.dofs, 6, self.weights[p]
            )

    def is_nonlinear(self) -> Bool:
        return (
            Bool(self.asd)
            or Bool(self.concrete_damage)
            or Bool(self.j2)
            or Bool(self.drucker_prager)
            or Bool(self.ggmax)
            or Bool(self.linear_cap)
            or Bool(self.cap_plasticity)
            or Bool(self.asd_plastic)
            or Bool(self.mcp)
            or Bool(self.uvc)
            or Bool(self.mefi)
            or Bool(self.overlay)
            or Bool(self.interaction)
            or Bool(self.rocking)
            or Bool(self.kikuchi)
            or Bool(self.pfem)
            or Bool(self.inelastic_ys_beam)
            or Bool(self.gradient_beam)
            or Bool(self.elastic_warping_beam)
            or Bool(self.warping_beam3d)
            or Bool(self.end_contact)
            or len(self.membrane_points) > 0
            or len(self.initial_nd_offsets) > 0
            or Bool(self.soil)
            or Bool(self.parallel_spring)
            or Bool(self.beam_column_joint)
            or Bool(self.joint2d)
            or Bool(self.rocking_bc)
            or Bool(self.beam_gt)
            or Bool(self.wheel_rail)
            or Bool(self.inno3d)
            or Bool(self.joint3d)
        )

    def set_asd(mut self, var definition: ASDConcrete3D, length: Float64):
        definition.regularize_for_length(length)
        self.asd_committed.resize(len(self.strains), ASDConcreteHistory(definition))
        self.asd = definition^

    def asd_update_failed(self) -> Bool:
        if self.asd:
            ref definition = self.asd.value()
            if definition.implex_control:
                for trial in self.asd_trials:
                    if asd_trial_failed(definition, trial):
                        return True
        return False

    def set_concrete_damage(mut self, definition: PlasticDamageConcrete, plane: Bool):
        self.concrete_damage = definition
        self.concrete_damage_plane = plane
        var history = plane_damage_initial_history(definition) if plane else ConcreteDamageHistory(
            definition
        )
        self.concrete_damage_committed.resize(len(self.strains), history)

    def set_j2(mut self, definition: J2Definition, plane_stress: Bool):
        self.j2_plane_stress = self.components == 3 and plane_stress
        self.j2 = definition
        self.j2_committed.resize(len(self.strains), J2History())
        if self.j2_plane_stress:
            self.j2_committed_thickness.resize(len(self.strains), 0.0)

    def set_uvc(mut self, definition: UVCDefinition):
        self.uvc = definition
        self.uvc_points.resize(len(self.strains), UVCPoint())

    def set_mcp(mut self, definition: MCPDefinition):
        self.mcp = definition
        self.mcp_points.resize(len(self.strains), MCPPoint(definition))

    def set_asd_plastic(mut self, definition: ASDVonMisesDefinition):
        self.asd_plastic = definition
        self.asd_plastic_points.resize(len(self.strains), ASDVonMisesPoint(definition))

    def set_cap_plasticity(mut self, definition: CapPlasticityDefinition):
        self.cap_plasticity = definition
        self.cap_plasticity_points.resize(len(self.strains), CapPlasticityPoint(definition))

    def set_linear_cap(mut self, definition: LinearCapDefinition):
        self.linear_cap = definition
        self.linear_cap_points.resize(len(self.strains), LinearCapPoint())

    def set_ggmax(mut self, definition: GGMaxDefinition):
        self.ggmax = definition
        self.ggmax_points.resize(len(self.strains), GGMaxPoint(definition.damping))

    def update_ggmax_parameter(mut self, point: Int, name: String, value: Float64):
        if point < 0 or point > len(self.ggmax_points):
            abort("invalid LinearElasticGGmax parameter point")
        var start = 0 if point == 0 else point - 1
        var stop = len(self.ggmax_points) if point == 0 else point
        for index in range(start, stop):
            self.ggmax_points[index].set_parameter(name, value)

    def constitutive_probe(self) -> Self:
        var probe = self.copy()
        probe.dofs = self.components
        probe.strains.clear()
        var identity = _zeros(self.components * self.components)
        for i in range(self.components):
            identity[(self.components + 1) * i] = 1.0
        probe.strains.append(identity^)
        probe.weights = [1.0]
        probe.stiffness = _zeros(self.components * self.components)
        for i in range(self.components):
            for j in range(self.components):
                probe.stiffness[self.components * i + j] = probe.tangent[6 * i + j]
        probe.body_force = _zeros(self.components)
        probe.brick_body_force.clear()
        probe.stabilization.clear()
        probe.mass.clear()
        probe.lumped_mass.clear()
        probe.density_shapes.clear()
        return probe^

    def begin_composite_trial(self, u: List[Float64]) -> List[Float64]:
        var force = self.body_force.copy()
        for a in range(self.dofs):
            force[a] = -force[a]
            if len(self.stabilization) > 0:
                for b in range(self.dofs):
                    force[a] += self.stabilization[a * self.dofs + b] * u[b]
        return force^

    def reset_composite_stiffness(mut self):
        if len(self.stabilization) > 0:
            self.stiffness = self.stabilization.copy()
        else:
            for i in range(len(self.stiffness)):
                self.stiffness[i] = 0.0

    def composite_strain(self, point: Int, u: List[Float64]) -> J2Vector:
        var strain = J2Vector(fill=0.0)
        for i in range(self.components):
            var component = 3 if self.components == 3 and i == 2 else i
            for a in range(self.dofs):
                strain[component] += self.strains[point][i * self.dofs + a] * u[a]
        if len(self.initial_nd_offsets) > 0:
            for i in range(6):
                strain[i] += self.initial_nd_offsets[point].strain[i]
        return strain^

    def assemble_composite_point(
        mut self,
        point: Int,
        stress: J2Vector,
        tangent: ContinuumTangent,
        form_tangent: Bool,
        mut force: List[Float64],
    ):
        ref B = self.strains[point]
        var weight = self.weights[point]
        for i in range(self.components):
            var component = 3 if self.components == 3 and i == 2 else i
            for a in range(self.dofs):
                force[a] += weight * B[i * self.dofs + a] * stress[component]
        if form_tangent:
            var local = continuum_plane_tangent(tangent) if self.components == 3 else tangent.copy()
            _add_energy(self.stiffness, B, local, self.dofs, self.components, weight)

    def _initial_stress_offset(self, stress: Float64) -> J2Vector:
        # Evaluate the actual constitutive point through an identity strain
        # operator. The equilibrium solver and the bolt-on initial-stress
        # calibration then use exactly the same state and stress law.
        var probe = self.constitutive_probe()
        var offset = _zeros(6)
        var current = probe.evaluate_continuum(offset, True)
        var residual = J2Vector(fill=0.0)
        var correction = J2Vector(fill=0.0)
        var inverse = ContinuumTangent(fill=0.0)
        for _ in range(101):
            var tangent = ContinuumTangent(fill=0.0)
            var norm = 0.0
            for i in range(6):
                residual[i] = (stress if i < 3 else 0.0) - current[i]
                norm += residual[i] * residual[i]
                for j in range(6):
                    tangent[6 * i + j] = probe.stiffness[6 * i + j]
            if sqrt(norm) <= 1.0e-12:
                break
            if invert_section_matrix(tangent, 6, inverse):
                correction = J2Vector(fill=0.0)
                for i in range(6):
                    for j in range(6):
                        correction[i] += inverse[6 * i + j] * residual[j]
            for i in range(6):
                offset[i] += correction[i]
            current = probe.evaluate_continuum(offset, True)
            for i in range(6):
                correction[i] = current[i] - (stress if i < 3 else 0.0)
        var total = J2Vector(fill=0.0)
        for i in range(6):
            total[i] = offset[i]
        return total^

    def set_initial_nd(mut self, chain: List[InitialNDMaterialInput], copy_keeps_history: Bool):
        self.initial_nd_offsets.resize(len(self.strains), InitialNDOffset())
        var current = J2Vector(fill=0.0)
        var adjustable = J2Vector(fill=0.0)
        var initial_stiffness = self.stiffness.copy()
        for index in range(len(chain) - 1, -1, -1):
            ref definition = chain[index]
            if definition.stress:
                # The command calibrates and commits on the factory object.
                # Element construction repeats this on a material copy.
                for _ in range(2 if copy_keeps_history else 1):
                    for p in range(len(self.initial_nd_offsets)):
                        self.initial_nd_offsets[p].strain = current.copy()
                    var strain = self._initial_stress_offset(definition.stress.value())
                    for i in range(6):
                        strain[i] += current[i]
                    for p in range(len(self.initial_nd_offsets)):
                        self.initial_nd_offsets[p].strain = strain.copy()
                    _ = self.evaluate_continuum(_zeros(self.dofs), True)
                    self.commit()
                current = self.initial_nd_offsets[0].strain.copy()
            else:
                adjustable = definition.strain.copy()
                for i in range(6):
                    current[i] += adjustable[i]
        for p in range(len(self.initial_nd_offsets)):
            self.initial_nd_offsets[p].strain = current.copy()
            self.initial_nd_offsets[p].adjustable_strain = adjustable.copy()
        self.stiffness = initial_stiffness^

    def update_initial_nd_parameter(mut self, point: Int, name: String, value: Float64):
        if point < 0 or point > len(self.initial_nd_offsets):
            abort("invalid initial nD material parameter point")
        var component = -1
        var names = ["eps0_11", "eps0_22", "eps0_33", "eps0_12", "eps0_23", "eps0_13"]
        for i in range(6):
            if names[i] == name:
                component = i
        var start = 0 if point == 0 else point - 1
        var stop = len(self.initial_nd_offsets) if point == 0 else point
        for p in range(start, stop):
            self.initial_nd_offsets[p].set_parameter(component, value)

    def set_drucker_prager(mut self, definition: DruckerPragerDefinition):
        self.drucker_prager = definition
        self.committed.resize(len(self.strains), DruckerPragerHistory())

    def set_parallel_spring(mut self, definition: UniMaterialDef):
        self.parallel_spring = ContinuumPointSpring(
            definition.copy(), UniMaterialState(definition), self.stiffness.copy(), 0.0
        )

    def update_pressure_elastic_parameter(mut self, point: Int, name: String, value: Float64):
        ref points = self.soil.value().soil_points.pressure_elastic_points
        if point < 0 or point > len(points):
            abort("invalid PressureDependentElastic3D parameter point")
        var start = 0 if point == 0 else point - 1
        var stop = len(points) if point == 0 else point
        for p in range(start, stop):
            var previous_density = points[p].definition.density
            points[p].update_parameter(name, value)
            if name == "rho":
                if len(self.mass) == 0:
                    self.mass.resize(self.dofs * self.dofs, 0.0)
                ref shape = self.density_shapes[p]
                var delta = (value - previous_density) * self.weights[p]
                for a in range(len(shape)):
                    for b in range(len(shape)):
                        var entry = delta * shape[a] * shape[b]
                        for d in range(3):
                            self.mass[(3 * a + d) * self.dofs + 3 * b + d] += entry

    def commit(mut self):
        if self.pfem:
            self.pfem.value().commit()
        if self.inelastic_ys_beam:
            self.inelastic_ys_beam.value().commit()
        if self.gradient_beam:
            self.gradient_beam.value().commit()
        if self.elastic_warping_beam:
            self.elastic_warping_beam.value().commit()
        if self.warping_beam3d:
            self.warping_beam3d.value().commit()
        for i in range(len(self.membrane_points)):
            self.membrane_points[i].commit()
        if self.kikuchi:
            self.kikuchi.value().commit()
        if self.end_contact:
            self.end_contact.value().commit()
        if self.interaction:
            self.interaction.value().commit()
        if self.overlay:
            self.overlay.value().commit()
        if self.mefi:
            self.mefi.value().commit()
        if self.joint2d:
            self.joint2d.value().commit()
        if self.rocking_bc:
            self.rocking_bc.value().commit()
        if self.beam_gt:
            self.beam_gt.value().commit()
        if self.wheel_rail:
            self.wheel_rail.value().commit()
        if self.inno3d:
            self.inno3d.value().commit()
        if self.joint3d:
            self.joint3d.value().commit()
        if self.beam_column_joint:
            self.beam_column_joint.value().commit()
        if self.parallel_spring:
            ref spring = self.parallel_spring.value()
            spring.energy += joint_uniaxial_commit_energy(spring.definition, spring.state)
            uniaxial_commit(spring.state)
        if self.soil:
            self.soil.value().commit()
        for p in range(len(self.asd_trials)):
            ref trial = self.asd_trials[p]
            asd_concrete_commit(self.asd.value(), self.asd_committed[p], trial)
            self.asd_committed[p] = trial.history
        for p in range(len(self.concrete_damage_trials)):
            self.concrete_damage_committed[p] = self.concrete_damage_trials[p].history
        for p in range(len(self.j2_trials)):
            self.j2_committed[p] = self.j2_trials[p].history
            if self.j2_plane_stress:
                self.j2_committed_thickness[p] = self.j2_trials[p].strain[2]
        for p in range(len(self.trial)):
            self.committed[p] = self.trial[p].history
        for p in range(len(self.uvc_points)):
            self.uvc_points[p].commit()
        for p in range(len(self.mcp_points)):
            self.mcp_points[p].commit()
        for p in range(len(self.asd_plastic_points)):
            self.asd_plastic_points[p].commit()
        for p in range(len(self.cap_plasticity_points)):
            self.cap_plasticity_points[p].commit()
        for p in range(len(self.linear_cap_points)):
            self.linear_cap_points[p].commit()
        for p in range(len(self.ggmax_points)):
            self.ggmax_points[p].commit()

    def revert_trial(mut self):
        if self.rocking_bc:
            self.rocking_bc.value().revert()
        if self.beam_gt:
            self.beam_gt.value().revert_trial()
        if self.pfem:
            self.pfem.value().revert()
        if self.inelastic_ys_beam:
            self.inelastic_ys_beam.value().revert()
        if self.gradient_beam:
            self.gradient_beam.value().revert()
        if self.elastic_warping_beam:
            self.elastic_warping_beam.value().revert()
        if self.warping_beam3d:
            self.warping_beam3d.value().revert()
        for i in range(len(self.uvc_points)):
            self.uvc_points[i].revert()
        for i in range(len(self.membrane_points)):
            self.membrane_points[i].revert()
        if self.interaction:
            self.interaction.value().revert()
        if self.overlay:
            self.overlay.value().revert()
        if self.mefi:
            self.mefi.value().revert()
        if self.ggmax:
            for p in range(len(self.ggmax_points)):
                self.ggmax_points[p].revert(self.ggmax.value(), self.components == 3)
        if self.j2_plane_stress:
            for p in range(len(self.j2_trials)):
                self.j2_trials[p].strain[2] = self.j2_committed_thickness[p]

    def evaluate(mut self, u: List[Float64], tangent: Bool, dt: Float64 = 0.0) -> List[Float64]:
        if self.pfem:
            return self.pfem.value().evaluate(u, dt, tangent, self.stiffness)
        if self.end_contact:
            return self.end_contact.value().update(u, tangent, self.stiffness)
        if self.inelastic_ys_beam:
            return self.inelastic_ys_beam.value().evaluate(u, tangent, self.stiffness)
        if self.gradient_beam:
            return self.gradient_beam.value().evaluate(u, tangent, self.stiffness)
        if self.elastic_warping_beam:
            return self.elastic_warping_beam.value().evaluate(u, tangent, self.stiffness)
        if self.warping_beam3d:
            return self.warping_beam3d.value().evaluate(u, tangent, self.stiffness)
        if self.kikuchi:
            return self.kikuchi.value().evaluate_global(u, tangent, self.stiffness)
        if self.rocking:
            return self.rocking.value().evaluate(u, tangent, self.stiffness)
        if self.interaction:
            return self.interaction.value().evaluate(u, tangent, self.stiffness)
        if self.overlay:
            return self.overlay.value().evaluate(u, tangent, self.stiffness)
        if self.mefi:
            return self.mefi.value().evaluate(u, tangent, self.stiffness, dt)
        if self.joint3d:
            var force = self.joint3d.value().evaluate(u, tangent, self.stiffness)
            self.trial_force = force.copy()
            return force^
        if self.inno3d:
            var force = self.inno3d.value().evaluate(u, tangent, self.stiffness)
            self.trial_force = force.copy()
            return force^
        if self.rocking_bc:
            var force = self.rocking_bc.value().evaluate(u, tangent, self.stiffness)
            self.trial_force = force.copy()
            return force^
        if self.beam_gt:
            if tangent:
                self.beam_gt.value().write_tangent(False, self.stiffness)
            var force = self.beam_gt.value().global_force()
            self.trial_force = force.copy()
            return force^
        if self.wheel_rail:
            var force = self.wheel_rail.value().evaluate(u, tangent, self.stiffness)
            self.trial_force = force.copy()
            return force^
        if self.joint2d:
            var force = self.joint2d.value().evaluate(u, tangent, self.stiffness)
            self.trial_force = force.copy()
            return force^
        if self.beam_column_joint:
            var force = self.beam_column_joint.value().evaluate(u, tangent, self.stiffness)
            self.trial_force = force.copy()
            return force^
        if not self.parallel_spring:
            return self.evaluate_continuum(u, tangent, dt)
        ref spring = self.parallel_spring.value()
        var force: List[Float64]
        if self.soil or self.drucker_prager or self.j2 or self.concrete_damage or self.asd:
            force = self.evaluate_continuum(u, tangent, dt)
        else:
            force = _zeros(self.dofs)
            for i in range(self.dofs):
                for j in range(self.dofs):
                    force[i] += spring.initial_stiffness[i * self.dofs + j] * u[j]
            if tangent:
                self.stiffness = spring.initial_stiffness.copy()
        ref B = self.strains[0]
        var offset = 2 * self.dofs
        var deformation = 0.0
        for i in range(self.dofs):
            deformation += B[offset + i] * u[i]
        uniaxial_set_trial_strain(spring.definition, spring.state, deformation)
        for i in range(self.dofs):
            force[i] += B[offset + i] * spring.state.sig_t
            if tangent:
                for j in range(self.dofs):
                    self.stiffness[i * self.dofs + j] += (
                        B[offset + i] * spring.state.tangent_t * B[offset + j]
                    )
        self.trial_force = force.copy()
        return force^

    def read_drucker_prager_trial(mut self, u: List[Float64], tangent: Bool) -> List[Float64]:
        # Brick::formResidAndTangent reads the response left by Brick::update.
        # Reintegrating the committed plastic strain can select the elastic
        # branch on the yield surface and lose the accepted plastic tangent.
        if len(self.trial) != len(self.strains) or len(self.trial_force) != self.dofs:
            return self.evaluate_continuum(u, tangent)
        for p in range(len(self.trial)):
            ref B = self.strains[p]
            for i in range(6):
                var strain = 0.0
                for j in range(self.dofs):
                    strain += B[i * self.dofs + j] * u[j]
                if strain != self.trial[p].strain[i]:
                    return self.evaluate_continuum(u, tangent)
        if tangent:
            for i in range(len(self.stiffness)):
                self.stiffness[i] = 0.0
            for p in range(len(self.trial)):
                _add_energy(
                    self.stiffness,
                    self.strains[p],
                    self.trial[p].tangent,
                    self.dofs,
                    6,
                    self.weights[p],
                )
        return self.trial_force.copy()

    def evaluate_continuum(
        mut self, u: List[Float64], tangent: Bool, dt: Float64 = 0.0
    ) -> List[Float64]:
        if self.soil:
            return self.evaluate_soil(u, tangent)
        if (
            not self.drucker_prager
            and not self.j2
            and not self.concrete_damage
            and not self.asd
            and not self.ggmax
            and not self.linear_cap
            and not self.cap_plasticity
            and not self.asd_plastic
            and not self.mcp
            and not self.uvc
            and len(self.membrane_points) == 0
            and len(self.initial_nd_offsets) == 0
        ):
            return self.resisting_force(u)
        var force = self.body_force.copy()
        for i in range(self.dofs):
            force[i] = -force[i]
            if len(self.stabilization) > 0:
                for j in range(self.dofs):
                    force[i] += self.stabilization[i * self.dofs + j] * u[j]
        if tangent:
            if len(self.stabilization) > 0:
                self.stiffness = self.stabilization.copy()
            else:
                for i in range(len(self.stiffness)):
                    self.stiffness[i] = 0.0
        self.trial.clear()
        self.asd_trials.clear()
        self.concrete_damage_trials.clear()
        var plane = self.components == 3
        for p in range(len(self.strains)):
            ref B = self.strains[p]
            var strain = DruckerPragerVector(fill=0.0)
            for i in range(self.components):
                var component = 3 if plane and i == 2 else i
                for j in range(self.dofs):
                    strain[component] += B[i * self.dofs + j] * u[j]
            if len(self.initial_nd_offsets) > 0:
                for i in range(6):
                    strain[i] += self.initial_nd_offsets[p].strain[i]
            var stress: DruckerPragerVector
            var material_tangent: ContinuumTangent
            if self.asd:
                var asd_trial = asd_concrete_trial(
                    self.asd.value(), self.asd_committed[p], strain, dt
                )
                stress = asd_trial.stress.copy()
                material_tangent = asd_trial.tangent.copy()
                self.asd_trials.append(asd_trial^)
            elif self.concrete_damage:
                ref definition = self.concrete_damage.value()
                ref committed = self.concrete_damage_committed[p]
                var damage = plane_damage_trial(
                    definition, committed, strain
                ) if self.concrete_damage_plane else concrete_damage_trial(
                    definition, committed, strain
                )
                stress = damage.stress.copy()
                material_tangent = damage.tangent.copy()
                self.concrete_damage_trials.append(damage^)
            elif self.j2:
                ref definition = self.j2.value()
                var trial: J2Trial
                if self.j2_plane_stress and definition.kinematic:
                    strain[2] = self.j2_committed_thickness[p]
                    trial = simplified_j2_plane_stress_trial(
                        definition, self.j2_committed[p], strain
                    )
                elif self.j2_plane_stress:
                    if p < len(self.j2_trials):
                        strain[2] = self.j2_trials[p].strain[2]
                    trial = j2_plane_stress_trial(definition, self.j2_committed[p], strain, dt=dt)
                else:
                    trial = j2_trial(definition, self.j2_committed[p], strain, dt=dt)
                stress = trial.stress.copy()
                material_tangent = trial.tangent.copy()
                if p < len(self.j2_trials):
                    self.j2_trials[p] = trial^
                else:
                    self.j2_trials.append(trial^)
            elif len(self.membrane_points) > 0:
                ref point = self.membrane_points[p]
                var result = point.evaluate(
                    MembraneVector(strain[0], strain[1], strain[3], 0.0), dt
                )
                stress = DruckerPragerVector(fill=0.0)
                material_tangent = ContinuumTangent(fill=0.0)
                var components = [0, 1, 3]
                for a in range(3):
                    stress[components[a]] = result[0][a]
                    for b in range(3):
                        material_tangent[6 * components[a] + components[b]] = result[1][3 * a + b]
            elif self.uvc:
                ref point = self.uvc_points[p]
                if plane:
                    var local = J2Vector(fill=0.0)
                    local[0] = strain[0]
                    local[1] = strain[1]
                    local[2] = strain[3]
                    point.evaluate(self.uvc.value(), local)
                    stress = J2Vector(fill=0.0)
                    material_tangent = ContinuumTangent(fill=0.0)
                    var slots = [0, 1, 3]
                    for i in range(3):
                        stress[slots[i]] = point.stress[i]
                        for j in range(3):
                            material_tangent[6 * slots[i] + slots[j]] = point.tangent[6 * i + j]
                else:
                    point.evaluate(self.uvc.value(), strain)
                    stress = point.stress.copy()
                    material_tangent = point.tangent.copy()
            elif self.mcp:
                ref point = self.mcp_points[p]
                stress = point.evaluate(self.mcp.value(), strain)
                material_tangent = point.tangent.copy()
            elif self.asd_plastic:
                ref point = self.asd_plastic_points[p]
                stress = point.trial_stress(self.asd_plastic.value(), strain)
                material_tangent = point.tangent(self.asd_plastic.value())
            elif self.cap_plasticity:
                ref point = self.cap_plasticity_points[p]
                point.evaluate(self.cap_plasticity.value(), strain)
                stress = J2Vector(fill=0.0)
                for i in range(6):
                    stress[i] = -point.stress[i]
                material_tangent = point.tangent.copy()
            elif self.linear_cap:
                ref point = self.linear_cap_points[p]
                point.evaluate(self.linear_cap.value(), strain)
                stress = J2Vector(fill=0.0)
                for i in range(6):
                    stress[i] = -point.stress[i]
                material_tangent = point.tangent.copy()
            elif self.ggmax:
                ref point = self.ggmax_points[p]
                material_tangent = point.evaluate(self.ggmax.value(), strain, plane, dt)
                stress = point.stress.copy()
            elif self.drucker_prager:
                var trial = drucker_prager_trial(
                    self.drucker_prager.value(), self.committed[p], strain
                )
                stress = trial.stress.copy()
                material_tangent = trial.tangent.copy()
                self.trial.append(trial^)
            else:
                material_tangent = self.tangent.copy()
                stress = DruckerPragerVector(fill=0.0)
                for i in range(6):
                    for j in range(6):
                        stress[i] += material_tangent[6 * i + j] * strain[j]
            var weight = self.weights[p]
            for i in range(self.components):
                var component = 3 if plane and i == 2 else i
                for j in range(self.dofs):
                    force[j] += weight * B[i * self.dofs + j] * stress[component]
            if tangent:
                if plane:
                    material_tangent = continuum_plane_tangent(material_tangent)
                _add_energy(self.stiffness, B, material_tangent, self.dofs, self.components, weight)
        self.trial_force = force.copy()
        return force^

    def evaluate_soil(mut self, u: List[Float64], form_tangent: Bool) -> List[Float64]:
        ref soil = self.soil.value()
        var plane = self.components == 3
        var dimensions = 2 if plane else 3
        var standard_brick = len(self.brick_body_force) != 0
        var force = self.body_force.copy()
        for a in range(self.dofs):
            force[a] = 0.0 if standard_brick else -force[a]
            if len(self.stabilization) > 0:
                for b in range(self.dofs):
                    force[a] += self.stabilization[a * self.dofs + b] * u[b]
        if form_tangent:
            if len(self.stabilization) > 0:
                self.stiffness = self.stabilization.copy()
            else:
                for j in range(len(self.stiffness)):
                    self.stiffness[j] = 0.0
        for p in range(len(self.strains)):
            ref B = self.strains[p]
            var strain = SoilVector(fill=0.0)
            if standard_brick:
                # The Brick update groups the two shear terms at each node.
                for a in range(0, 24, 3):
                    var x = u[a]
                    var y = u[a + 1]
                    var z = u[a + 2]
                    strain[0] += B[a] * x
                    strain[1] += B[24 + a + 1] * y
                    strain[2] += B[48 + a + 2] * z
                    strain[3] += B[72 + a] * x + B[72 + a + 1] * y
                    strain[4] += B[96 + a + 1] * y + B[96 + a + 2] * z
                    strain[5] += B[120 + a] * x + B[120 + a + 2] * z
            else:
                for j in range(self.components):
                    var component = 3 if plane and j == 2 else j
                    for a in range(self.dofs):
                        strain[component] += B[j * self.dofs + a] * u[a]
            if len(self.initial_nd_offsets) > 0:
                for i in range(6):
                    strain[i] += self.initial_nd_offsets[p].strain[i]
            var stress = SoilVector(fill=0.0)
            var tangent = SoilTangent(fill=0.0)
            if soil.soil_points.active():
                soil.soil_points.step(p, strain)
                stress = soil.soil_points.stress(p)
                tangent = soil.soil_points.tangent(p)
            elif soil.manzari_definition:
                ref state = soil.manzari[p]
                stress = manzari_trial(state, strain, soil.stage)
                if form_tangent:
                    tangent = state.tangent()
            elif soil.pm4sand_definition:
                ref state = soil.pm4sand[p]
                state.set_trial(
                    PM4SandTensor(strain[0], strain[1], strain[3], 0.0), soil.stage == 0
                )
                var t = state.stress()
                stress[0] = t[0]
                stress[1] = t[1]
                stress[3] = t[2]
                if form_tangent:
                    tangent = pm4sand_continuum_tangent(state)
            elif soil.pimy:
                ref definition = soil.pimy.value()
                ref state = soil.independent[p]
                state.set_trial_strain(definition, soil.stage, strain)
                stress = state.stress_t.vector()
                if form_tangent:
                    tangent = state.tangent(definition, soil.stage)
            else:
                ref definition = soil.pdmy.value()
                ref state = soil.dependent[p]
                state.set_trial_strain(definition, soil.stage, strain)
                stress = state.stress_t.vector()
                if form_tangent:
                    tangent = state.tangent(definition, soil.stage, dimensions)
            var pressure = soil.porous.trial_pressure(p, strain, stress)
            for i in range(dimensions):
                stress[i] += pressure
            soil.porous.add_tangent(tangent)
            var weight = self.weights[p]
            if standard_brick:
                for j in range(6):
                    stress[j] *= weight
                for a in range(24):
                    var contribution = 0.0
                    for j in range(6):
                        contribution += B[j * 24 + a] * stress[j]
                    force[a] += contribution
                    force[a] -= self.brick_body_force[p][a]
                if form_tangent:
                    _add_standard_brick_tangent(
                        self.stiffness, B, continuum_soil_tangent(tangent, 6), weight
                    )
            else:
                for j in range(self.components):
                    var component = 3 if plane and j == 2 else j
                    for a in range(self.dofs):
                        force[a] += weight * B[j * self.dofs + a] * stress[component]
                if form_tangent:
                    _add_energy(
                        self.stiffness,
                        B,
                        continuum_soil_tangent(tangent, self.components),
                        self.dofs,
                        self.components,
                        weight,
                    )
        self.trial_force = force.copy()
        return force^

    def elastic_brick_resisting_force(self, u: List[Float64]) -> List[Float64]:
        var result = self.body_force.copy()
        for i in range(self.dofs):
            result[i] = -result[i]
        for p in range(len(self.strains)):
            ref b = self.strains[p]
            var strain = J2Vector(fill=0.0)
            for node in range(0, self.dofs, 3):
                for component in range(6):
                    var row = component * self.dofs + node
                    strain[component] += (
                        b[row] * (u[node] - u[0])
                        + b[row + 1] * (u[node + 1] - u[1])
                        + b[row + 2] * (u[node + 2] - u[2])
                    )
            var stress = J2Vector(fill=0.0)
            for i in range(6):
                for j in range(6):
                    stress[i] += self.tangent[6 * i + j] * strain[j]
                stress[i] *= self.weights[p]
            for dof in range(self.dofs):
                var contribution = 0.0
                for component in range(6):
                    contribution += b[component * self.dofs + dof] * stress[component]
                result[dof] += contribution
        return result^

    def resisting_force(self, u: List[Float64]) -> List[Float64]:
        if self.interaction:
            return self.interaction.value().force.copy()
        if self.overlay:
            return self.overlay.value().force(self.dofs)
        if self.mefi:
            return self.mefi.value().force()
        var result = self.body_force.copy()
        for i in range(self.dofs):
            result[i] = -result[i]
            for j in range(self.dofs):
                result[i] += self.stiffness[i * self.dofs + j] * u[j]
        return result^

    def asd_response(
        self, point: Int, name: String, average: Bool, args: Array[Float64, 3]
    ) -> List[Float64]:
        if not self.asd or point < 0 or point >= len(self.asd_trials):
            abort("ASDConcrete3D recorder has no trial response")
        return asd_material_response(self.asd.value(), self.asd_trials[point], name, average, args)

    def record_zero_length_nd(
        mut self, response: String, component: Int, u: List[Float64]
    ) -> List[Float64]:
        if response.startswith("material "):
            return self.record_point_material(String(response[byte=9:]), component, u)
        var stress = response == "basicForce"
        var values = self.response(u, 0, stress)
        if self.parallel_spring:
            ref spring = self.parallel_spring.value()
            values.append(spring.state.sig_t if stress else spring.state.eps_t)
            # ZeroLengthND allocates a three-entry response when a spring is present.
            values.resize(3, 0.0)
        return values^

    def record_simplified_j2(self, response: String, point: Int) -> List[Float64]:
        if not self.j2 or not self.j2.value().kinematic or not 0 <= point < len(self.strains):
            return []
        if response in ["strain33", "Strain33"]:
            if not self.j2_plane_stress:
                return []
            return [self.j2_trials[point].strain[2] if point < len(self.j2_trials) else 0.0]
        if self.j2_plane_stress:
            return []
        var plastic = self.j2_trials[point].history.plastic.copy() if point < len(
            self.j2_trials
        ) else (self.j2_committed[point].plastic.copy())
        var values: List[Float64] = []
        for i in range(6):
            values.append(plastic[i])
        return values^

    def record_point_material(
        mut self, response: String, component: Int, u: List[Float64]
    ) -> List[Float64]:
        if response == "stress" or response == "stresses":
            var count = self.components
            if self.soil:
                count = component if component >= 3 and component <= 7 else 0
            return self.response(u, 0, True, components=count)
        if response == "strain" or response == "strains":
            return self.response(u, 0, False)
        if response == "tangent":
            var constitutive = self.tangent.copy()
            if self.drucker_prager:
                constitutive = self.trial[0].tangent.copy()
            elif self.soil:
                ref soil = self.soil.value()
                var dimensions = 2 if self.components == 3 else 3
                constitutive = continuum_soil_tangent(
                    soil.independent[0]
                    .tangent(soil.pimy.value(), soil.stage) if soil.pimy else soil.dependent[0]
                    .tangent(soil.pdmy.value(), soil.stage, dimensions),
                    self.components,
                )
            var values: List[Float64] = []
            for i in range(self.components):
                for j in range(self.components):
                    values.append(constitutive[i * 6 + j])
            return values^
        if response == "TempAndElong":
            return [0.0]
        if self.parallel_spring:
            ref spring = self.parallel_spring.value()
            return joint_uniaxial_response(spring.definition, spring.state, response, spring.energy)
        return []

    def response(
        self, u: List[Float64], point: Int, stress: Bool, state: Bool = False, components: Int = 0
    ) -> List[Float64]:
        if point < 0 or point >= len(self.strains):
            abort("continuum material recorder integration point out of range")
        if self.asd and not state:
            if point >= len(self.asd_trials):
                abort("ASDConcrete3D recorder has no trial response")
            ref trial = self.asd_trials[point]
            var values: List[Float64] = []
            for i in range(6):
                values.append(trial.stress[i] if stress else trial.history.strain[i])
            return values^
        if self.concrete_damage and not state:
            if point >= len(self.concrete_damage_trials):
                abort("PlasticDamageConcrete recorder has no trial response")
            ref damage = self.concrete_damage_trials[point]
            var result: List[Float64] = []
            for i in range(self.components):
                var component = 3 if self.components == 3 and i == 2 else i
                result.append(
                    damage.stress[component] if stress else (
                        0.0 if self.concrete_damage_plane else damage.history.strain[component]
                    )
                )
            return result^
        if len(self.membrane_points) > 0 and not state:
            ref material = self.membrane_points[point]
            var values = material.trial_stress if stress else material.trial_strain
            return [values[0], values[1], values[2]]
        if self.uvc and not state:
            ref material = self.uvc_points[point]
            var result: List[Float64] = []
            for i in range(self.components):
                result.append(material.stress[i] if stress else material.strain[i])
            return result^
        if self.mcp and not state:
            return self.mcp_points[point].response(stress, self.components)
        if self.asd_plastic and not state:
            return self.asd_plastic_points[point].response(stress)
        if self.cap_plasticity and not state:
            ref material = self.cap_plasticity_points[point]
            var result: List[Float64] = []
            for i in range(6):
                result.append(material.stress[i] if stress else material.strain[i])
            return result^
        if self.linear_cap and not state:
            ref material = self.linear_cap_points[point]
            var result: List[Float64] = []
            for i in range(6):
                result.append(material.stress[i] if stress else material.strain[i])
            return result^
        if self.ggmax and not state:
            ref material = self.ggmax_points[point]
            var result: List[Float64] = []
            for i in range(self.components):
                var component = 3 if self.components == 3 and i == 2 else i
                result.append(material.stress[component] if stress else material.strain[component])
            if stress and self.components == 3:
                result.extend([0.0, 0.0, 0.0])
            return result^
        if self.j2 and not state:
            if point >= len(self.j2_trials):
                abort("J2Plasticity recorder has no trial response")
            ref trial = self.j2_trials[point]
            var result: List[Float64] = []
            for i in range(self.components):
                var component = 3 if self.components == 3 and i == 2 else i
                var strain = trial.strain[component]
                if self.components == 6 and self.j2.value().kinematic and component >= 3:
                    strain *= 0.5
                result.append(trial.stress[component] if stress else strain)
            return result^
        if self.drucker_prager:
            if point >= len(self.trial):
                abort("DruckerPrager recorder has no trial response")
            ref trial = self.trial[point]
            if state:
                return trial.state()
            var result: List[Float64] = []
            for i in range(6):
                result.append(trial.stress[i] if stress else trial.strain[i])
            return result^
        if state and self.soil and self.soil.value().porous.tag >= 0:
            return self.soil.value().porous.record(point)
        if self.soil and self.soil.value().soil_points.active():
            return self.soil.value().soil_points.record(
                point, stress, 2 if self.components == 3 else 3, state
            )
        if state:
            if self.soil and self.soil.value().manzari_definition:
                return manzari_record(
                    self.soil.value().manzari[point], stress, self.components == 3, True
                )
            abort("material state recorder requires a supported material")
        if self.soil:
            return self.soil.value().record(
                point, stress, 2 if self.components == 3 else 3, components
            )
        var strain = _zeros(self.components)
        for i in range(self.components):
            for j in range(self.dofs):
                strain[i] += self.strains[point][i * self.dofs + j] * u[j]
        if len(self.initial_nd_offsets) > 0:
            for i in range(6):
                strain[i] += self.initial_nd_offsets[point].strain[i]
        if not stress:
            return strain^
        var result = _zeros(self.components)
        for i in range(self.components):
            for j in range(self.components):
                result[i] += self.tangent[i * 6 + j] * strain[j]
        return result^


def _add_quad_stabilization(
    mut stiffness: List[Float64],
    coords: List[ContinuumVector],
    center: ContinuumPoint,
    tangent: ContinuumTangent,
    thickness: Float64,
):
    var hourglass = coords[0] - coords[1] + coords[2] - coords[3]
    var gamma = Array[Float64, 4](fill=0.0)
    for a in range(4):
        gamma[a] = 0.25 * (
            Float64(materialize[QUAD_R]()[a] * materialize[QUAD_S]()[a])
            - hourglass[0] * center.shape[a][1]
            - hourglass[1] * center.shape[a][2]
        )
    var j = center.jacobian.copy()
    var g1 = ContinuumVector(j[0], j[3], 0.0, 0.0) / sqrt(j[0] * j[0] + j[3] * j[3])
    var g2 = ContinuumVector(j[1], j[4], 0.0, 0.0) / sqrt(j[1] * j[1] + j[4] * j[4])
    var scale = thickness * center.determinant / 3.0
    var ixx = scale * (g1[0] * g1[0] + g2[0] * g2[0])
    var ixy = scale * (g1[0] * g1[1] + g2[0] * g2[1])
    var iyy = scale * (g1[1] * g1[1] + g2[1] * g2[1])
    var inv = center.inverse.copy()
    var hss = ixx * inv[3] * inv[3] + ixy * inv[0] * inv[3] + iyy * inv[0] * inv[0]
    var htt = ixx * inv[4] * inv[4] + ixy * inv[1] * inv[4] + iyy * inv[1] * inv[1]
    var hst = (
        ixx * inv[4] * inv[3] + ixy * (inv[3] * inv[1] + inv[4] * inv[0]) + iyy * inv[1] * inv[0]
    )
    var modulus = tangent[0] + tangent[7] - tangent[1] - tangent[6]
    var fcf: Array[Float64, 4] = [modulus * hss, -modulus * hst, -modulus * hst, modulus * htt]
    for a in range(4):
        for b in range(4):
            for i in range(2):
                for k in range(2):
                    stiffness[(2 * a + i) * 8 + 2 * b + k] += gamma[a] * fcf[2 * i + k] * gamma[b]


def _det(a: ContinuumVector, b: ContinuumVector, c: ContinuumVector) -> Float64:
    return (
        a[0] * (b[1] * c[2] - b[2] * c[1])
        + a[1] * (b[2] * c[0] - b[0] * c[2])
        + a[2] * (b[0] * c[1] - b[1] * c[0])
    )


def _ssp_brick_linear_jacobian(coords: List[ContinuumVector]) -> ContinuumVector:
    var map = Array[ContinuumVector, 7](fill=ContinuumVector(0.0))
    for a in range(8):
        var r = Float64(materialize[BRICK_R]()[a])
        var s = Float64(materialize[BRICK_S]()[a])
        var t = Float64(materialize[BRICK_T]()[a])
        var x = 0.125 * (coords[a] - coords[0])
        map[0] += r * x
        map[1] += s * x
        map[2] += t * x
        map[3] += s * t * x
        map[4] += r * t * x
        map[5] += r * s * x
    return ContinuumVector(
        _det(map[0], map[5], map[2]) + _det(map[0], map[1], map[4]),
        _det(map[5], map[1], map[2]) + _det(map[0], map[1], map[3]),
        _det(map[4], map[1], map[2]) + _det(map[0], map[3], map[2]),
        0.0,
    )


def _add_brick_stabilization(
    mut stiffness: List[Float64],
    coords: List[ContinuumVector],
    points: List[ContinuumPoint],
    center: ContinuumPoint,
    average: List[ContinuumVector],
    tangent: ContinuumTangent,
):
    # The four hourglass modes are rs, st, rt, rst. The last mode enters
    # stabilization through its shear components. Condense the nine enhanced
    # strain modes from the first three hourglass modes.
    var projection = _zeros(4 * 8)
    for mode in range(4):
        var projected_coords = ContinuumVector(0.0)
        for a in range(8):
            var r = materialize[BRICK_R]()[a]
            var s = materialize[BRICK_S]()[a]
            var t = materialize[BRICK_T]()[a]
            var signs: Array[Int, 4] = [r * s, s * t, r * t, r * s * t]
            projection[mode * 8 + a] = 0.125 * Float64(signs[mode])
            projected_coords += projection[mode * 8 + a] * (coords[a] - coords[0])
        for a in range(8):
            for d in range(3):
                projection[mode * 8 + a] -= projected_coords[d] * average[a][d + 1]
    var energy = _zeros(21 * 21)
    var removed_linear = _ssp_brick_linear_jacobian(coords)
    for i in range(len(points)):
        ref point = points[i]
        var r = point.natural[0]
        var s = point.natural[1]
        var t = point.natural[2]
        var derivatives: Array[ContinuumVector, 7] = [
            ContinuumVector(s, r, 0.0, 0.0),
            ContinuumVector(0.0, t, s, 0.0),
            ContinuumVector(t, 0.0, r, 0.0),
            ContinuumVector(s * t, r * t, r * s, 0.0),
            ContinuumVector(r, 0.0, 0.0, 0.0),
            ContinuumVector(0.0, s, 0.0, 0.0),
            ContinuumVector(0.0, 0.0, t, 0.0),
        ]
        var B = _zeros(6 * 21)
        for mode in range(7):
            var gradient = ContinuumVector(0.0)
            for d in range(3):
                for j in range(3):
                    gradient[d + 1] += derivatives[mode][j] * center.inverse[3 * j + d]
            for d in range(3):
                var col = 3 * mode + d
                _strain_column(B, 21, col, d, gradient, 6)
                if mode == 3:
                    B[d * 21 + col] = 0.0
        var weight = point.weight * (
            1.0
            - (r * removed_linear[0] + s * removed_linear[1] + t * removed_linear[2])
            / point.determinant
        )
        _add_energy(energy, B, tangent, 21, 6, weight)
    # OpenSees leaves the trilinear hourglass column uncoupled from the
    # enhanced modes in this condensation.
    for i in range(12, 21):
        for j in range(9, 12):
            energy[i * 21 + j] = 0.0
            energy[j * 21 + i] = 0.0
    var modes = _condensation(energy, 12, 9)
    for i in range(12):
        for j in range(12):
            var kij = energy[i * 21 + j]
            for k in range(9):
                kij += energy[i * 21 + 12 + k] * modes[k * 12 + j]
            for a in range(8):
                for b in range(8):
                    stiffness[(3 * a + i % 3) * 24 + 3 * b + j % 3] += (
                        kij * projection[(i // 3) * 8 + a] * projection[(j // 3) * 8 + b]
                    )


def _apply_quad_pressure(
    mut body_force: List[Float64],
    coords: List[ContinuumVector],
    axes: Array[Int, 3],
    ndf: Int,
    pressure: Float64,
):
    for a in range(4):
        var b = (a + 1) % 4
        var dx = coords[b][axes[0]] - coords[a][axes[0]]
        var dy = coords[b][axes[1]] - coords[a][axes[1]]
        if len(coords) == 4:
            for node in [a, b]:
                body_force[node * ndf + axes[0]] += 0.5 * pressure * dy
                body_force[node * ndf + axes[1]] -= 0.5 * pressure * dx
        else:
            var mid = a + 4
            var dx_am = coords[mid][axes[0]] - coords[a][axes[0]]
            var dy_am = coords[mid][axes[1]] - coords[a][axes[1]]
            body_force[a * ndf + axes[0]] += pressure * dy_am / 3.0
            body_force[a * ndf + axes[1]] -= pressure * dx_am / 3.0
            body_force[mid * ndf + axes[0]] += 2.0 * pressure * dy / 3.0
            body_force[mid * ndf + axes[1]] -= 2.0 * pressure * dx / 3.0
            body_force[b * ndf + axes[0]] += pressure * (dy - dy_am) / 3.0
            body_force[b * ndf + axes[1]] -= pressure * (dx - dx_am) / 3.0


def prepare_continuum(
    kind: String,
    coords: List[ContinuumVector],
    thickness: Float64,
    density: Float64,
    body: ContinuumVector,
    pressure: Float64,
    tangent: ContinuumTangent,
    var soil: Optional[ContinuumSoil] = None,
    stabilize_nonlinear: Bool = False,
    skip_stabilization: Bool = False,
) -> ContinuumElement:
    var ndf = continuum_dimension(kind)
    var axes: Array[Int, 3] = [0, 1, 2]
    var dim = ndf
    if kind == "quad3d":
        dim = 2
        var count = 0
        for d in range(3):
            var varies = False
            for a in range(1, len(coords)):
                varies = varies or coords[a][d] != coords[0][d]
            if varies:
                axes[count] = d
                count += 1
        if count != 2:
            abort("quad3d requires its nodes to lie in a coordinate plane")

    var count = len(coords)
    var dofs = ndf * count
    var mixed_quad = kind == "nineNodeMixedQuad"
    var mixed = (
        kind in ["bbarBrick", "bbarBrickWithSensitivity"]
        or kind == "bbarQuad"
        or kind == "bbarBrickUP"
        or mixed_quad
    )
    var components = 6 if dim == 3 or mixed else 3
    var enhanced = kind == "enhancedQuad"
    var ssp_quad = kind == "SSPquad"
    var ssp_brick = kind == "SSPbrick"
    var ssp = ssp_quad or ssp_brick
    var consistent = (dim == 3 and not ssp_brick) or enhanced or kind == "bbarQuad" or mixed_quad
    var dimensions = thickness if dim == 2 else 1.0
    var width = dofs + 4 if enhanced else dofs
    var K = _zeros(width * width)
    var mass: List[Float64] = []
    if consistent and density != 0.0:
        mass = _zeros(dofs * dofs)
    var lumped = _zeros(dofs)
    var force = _zeros(dofs)
    var strains: List[List[Float64]] = []
    var weights: List[Float64] = []
    # PDMY02 can switch yield surfaces on roundoff during a hold. Keep
    # Brick's operation order throughout this path, including the Jacobian.
    var standard_brick = False
    if kind == "stdBrick" and soil and soil.value().pdmy:
        standard_brick = soil.value().pdmy.value().variant_02.enabled
    var points = _points(kind, coords, axes, dim, dimensions, standard_brick)
    var brick_body_force: List[List[Float64]] = []
    var projected = _project_quad_volume(points) if mixed_quad else List[ContinuumVector]()
    var average: List[ContinuumVector] = []
    average.resize(count, ContinuumVector(0.0))
    var volume = 0.0
    for i in range(len(points)):
        ref point = points[i]
        volume += point.weight
        for a in range(count):
            average[a] += point.weight * point.shape[a]
    for a in range(count):
        average[a] /= volume
    var center: ContinuumPoint
    if kind == "FourNodeTetrahedron" or kind == "TenNodeTetrahedron" or kind == "tri6n":
        center = points[0].copy()
    else:
        center = _point(coords, axes, dim, 0.0, 0.0, 0.0, 1.0)
    if ssp_quad:
        volume = 4.0 * thickness * center.determinant
    var ssp_linear = _ssp_brick_linear_jacobian(coords) if ssp_brick else ContinuumVector(0.0)
    for i in range(0 if ssp_brick else len(points)):
        ref point = points[i]
        var point_body_force = _zeros(dofs) if standard_brick else List[Float64]()
        for a in range(count):
            var nodal_weight = point.shape[a][0] * point.weight
            if ssp_quad:
                # The OpenSees SSPquad diagonal uses the Jacobian sampled at the corner.
                nodal_weight = 0.0
                if i == a:
                    var corner = _point(
                        coords,
                        axes,
                        dim,
                        Float64(materialize[QUAD_R]()[a]),
                        Float64(materialize[QUAD_S]()[a]),
                        0.0,
                        thickness,
                    )
                    nodal_weight = corner.weight
            for d in range(dim):
                var row = a * ndf + axes[d]
                force[row] += nodal_weight * body[d]
                if len(point_body_force) > 0:
                    point_body_force[row] = point.weight * body[d] * point.shape[a][0]
                if len(mass) > 0:
                    for b in range(count):
                        var col = b * ndf + axes[d]
                        mass[row * dofs + col] += nodal_weight * point.shape[b][0] * density
                elif not consistent:
                    lumped[row] += nodal_weight * density
        if len(point_body_force) > 0:
            brick_body_force.append(point_body_force^)
    if ssp_brick:
        # OpenSees scales the odd Jacobian moments by the signed hourglass
        # coefficients (1/8) and multiplies the result by the center Jacobian.
        var average_det = volume / 8.0
        var nodal_moments = _zeros(count)
        for i in range(len(points)):
            ref point = points[i]
            var q = point.natural
            var linear = q[0] * ssp_linear[0] + q[1] * ssp_linear[1] + q[2] * ssp_linear[2]
            var weight = point.weight * (point.determinant - linear) / point.determinant
            for a in range(count):
                nodal_moments[a] += weight * point.shape[a][0]
        for a in range(count):
            var weight = center.determinant * (
                1.0 + average_det - center.determinant + (nodal_moments[a] - average_det) / 8.0
            )
            for d in range(dim):
                var row = a * ndf + axes[d]
                force[row] = weight * body[d]
                lumped[row] = weight * density
    if pressure != 0.0:
        if kind == "tri6n":
            apply_tri6_pressure(force, coords, pressure)
        else:
            _apply_quad_pressure(force, coords, axes, ndf, pressure)
    for i in range(1 if ssp else len(points)):
        var point = center.copy() if ssp else points[i].copy()
        var B = _zeros(components * width)
        for a in range(count):
            var grad = average[a] if ssp_brick else point.shape[a]
            for d in range(dim):
                var col = a * ndf + axes[d]
                _strain_column(B, width, col, d, grad, components)
                if mixed:
                    var volumetric = average[a][d + 1]
                    if mixed_quad:
                        var coefficients = projected[col]
                        volumetric = (
                            coefficients[0]
                            + coefficients[1] * point.natural[0]
                            + coefficients[2] * point.natural[1]
                        )
                    var correction = (volumetric - grad[d + 1]) / 3.0
                    for normal in range(3):
                        B[normal * width + col] += correction
        if enhanced:
            for mode in range(2):
                var scale = point.natural[mode] / point.determinant
                var gradient = ContinuumVector(
                    0.0, scale * center.inverse[3 * mode], scale * center.inverse[3 * mode + 1], 0.0
                )
                for d in range(2):
                    _strain_column(B, width, dofs + 2 * mode + d, d, gradient, components)
        var weight = volume if ssp else point.weight
        if standard_brick:
            _add_standard_brick_tangent(K, B, tangent, weight)
        else:
            _add_energy(K, B, tangent, width, components, weight)
        strains.append(B^)
        weights.append(weight)

    if enhanced:
        var modes = _condensation(K, dofs, 4)
        var condensed = _zeros(dofs * dofs)
        for a in range(dofs):
            for b in range(dofs):
                condensed[a * dofs + b] = K[a * width + b]
                for i in range(4):
                    condensed[a * dofs + b] += K[a * width + dofs + i] * modes[i * dofs + b]
        K = condensed^
        for point in range(len(strains)):
            var B = _zeros(components * dofs)
            for i in range(components):
                for a in range(dofs):
                    B[i * dofs + a] = strains[point][i * width + a]
                    for m in range(4):
                        B[i * dofs + a] += (
                            strains[point][i * width + dofs + m] * modes[m * dofs + a]
                        )
            strains[point] = B^

    var stabilization: List[Float64] = []
    if ssp_quad and not skip_stabilization:
        if soil or stabilize_nonlinear:
            stabilization = _zeros(width * width)
            _add_quad_stabilization(stabilization, coords, center, tangent, thickness)
            for j in range(len(K)):
                K[j] += stabilization[j]
        else:
            _add_quad_stabilization(K, coords, center, tangent, thickness)
    elif ssp_brick and not skip_stabilization:
        if stabilize_nonlinear:
            stabilization = _zeros(dofs * dofs)
            _add_brick_stabilization(stabilization, coords, points, center, average, tangent)
            for j in range(len(K)):
                K[j] += stabilization[j]
        else:
            _add_brick_stabilization(K, coords, points, center, average, tangent)
    if soil:
        _initialize_soil_points(soil.value(), len(strains))
    var density_shapes: List[List[Float64]] = []
    if kind == "bbarBrickWithSensitivity" or (
        soil and soil.value().soil_points.pressure_elastic_definition
    ):
        for i in range(len(points)):
            var shape: List[Float64] = []
            for a in range(count):
                shape.append(points[i].shape[a][0])
            density_shapes.append(shape^)
    return ContinuumElement(
        dofs,
        components,
        K^,
        mass^,
        lumped^,
        force^,
        strains^,
        tangent.copy(),
        weights^,
        None,
        [],
        [],
        None,
        False,
        [],
        [],
        False,
        None,
        [],
        [],
        [],
        None,
        [],
        [],
        [],
        soil^,
        stabilization^,
        None,
        None,
        None,
        density_shapes^,
        None,
        [],
        None,
        [],
        None,
        [],
        None,
        [],
        None,
        [],
        None,
        None,
        None,
        None,
        [],
        None,
        None,
        [],
        None,
        [],
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        brick_body_force^,
    )


def prepare_constitutive_point(
    dofs: Int,
    components: Int,
    var strain_operator: List[Float64],
    tangent: ContinuumTangent,
    var soil: Optional[ContinuumSoil],
) -> ContinuumElement:
    var stiffness = _zeros(dofs * dofs)
    _add_energy(stiffness, strain_operator, tangent, dofs, components, 1.0)
    if soil:
        ref material = soil.value()
        if material.pimy:
            material.independent.append(PressureIndependMultiYieldState(material.pimy.value()))
        else:
            material.dependent.append(PressureDependMultiYieldState(material.pdmy.value()))
    var strains: List[List[Float64]] = []
    strains.append(strain_operator^)
    return ContinuumElement(
        dofs,
        components,
        stiffness^,
        [],
        _zeros(dofs),
        _zeros(dofs),
        strains^,
        tangent.copy(),
        [1.0],
        None,
        [],
        [],
        None,
        False,
        [],
        [],
        False,
        None,
        [],
        [],
        [],
        None,
        [],
        [],
        [],
        soil^,
        [],
        None,
        None,
        None,
        [],
        None,
        [],
        None,
        [],
        None,
        [],
        None,
        [],
        None,
        [],
        None,
        None,
        None,
        None,
        [],
        None,
        None,
        [],
        None,
        [],
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        [],
    )


def _surface_normal(a: ContinuumVector, b: ContinuumVector) -> ContinuumVector:
    return ContinuumVector(
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
        0.0,
    )


def prepare_surface_pressure(
    coords: List[ContinuumVector], ndf: Int, pressure: Float64, density: Float64
) -> ContinuumElement:
    var count = len(coords)
    var dofs = count * ndf
    var force = _zeros(dofs)
    var mass = _zeros(dofs)
    if count == 3:
        var area_normal = 0.5 * _surface_normal(coords[1] - coords[0], coords[2] - coords[0])
        var area = sqrt(
            area_normal[0] * area_normal[0]
            + area_normal[1] * area_normal[1]
            + area_normal[2] * area_normal[2]
        )
        for a in range(count):
            for d in range(3):
                force[a * ndf + d] = pressure * area_normal[d] / 3.0
                mass[a * ndf + d] = density * area / 3.0
    else:
        for p in range(4):
            var r = GAUSS_2 * Float64(materialize[QUAD_R]()[p])
            var s = GAUSS_2 * Float64(materialize[QUAD_S]()[p])
            var first = ContinuumVector(0.0)
            var second = ContinuumVector(0.0)
            var shape = ContinuumVector(0.0)
            for a in range(count):
                var point = _quadrilateral_shape(r, s, a, count)
                shape[a] = point[0]
                first += point[1] * (coords[a] - coords[0])
                second += point[2] * (coords[a] - coords[0])
            var normal = _surface_normal(first, second)
            for a in range(count):
                for d in range(3):
                    force[a * ndf + d] += pressure * normal[d] * shape[a]

    return _unloaded_continuum(dofs, mass^, force^)


def _quad_overlay_end(beta: Float64) -> ContinuumVector:
    var edge = Int(beta)
    var first = 3 if edge == 0 else edge - 1
    var second = (first + 1) % 4
    var position = beta - Float64(edge)
    var r = materialize[QUAD_R]()
    var s = materialize[QUAD_S]()
    return ContinuumVector(
        Float64(r[first]) + position * Float64(r[second] - r[first]),
        Float64(s[first]) + position * Float64(s[second] - s[first]),
        0.0,
        0.0,
    )


def _overlay_physical_point(
    coords: List[ContinuumVector], natural: ContinuumVector, dimension: Int
) -> ContinuumVector:
    var point = ContinuumVector(0.0)
    for a in range(len(coords)):
        var shape = _quadrilateral_shape(natural[0], natural[1], a, 4) if dimension == 2 else (
            _brick_shape(natural[0], natural[1], natural[2], a, 8)
        )
        point += shape[0] * coords[a]
    return point


def _overlay_chord_length(vector: ContinuumVector) -> Float64:
    return sqrt(vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2])


def prepare_fiber_overlay(
    coords: List[ContinuumVector],
    betas: Array[Float64, 4],
    area: Float64,
    definition: UniMaterialDef,
) -> ContinuumElement:
    var dim = 2 if len(coords) == 4 else 3
    var start: ContinuumVector
    var end: ContinuumVector
    if dim == 2:
        for i in range(2):
            if betas[i] < 0.0 or betas[i] >= 5.0:
                abort("Quad4FiberOverlay beta is outside the edge range")
        if Int(betas[0]) % 4 == Int(betas[1]) % 4:
            abort("Quad4FiberOverlay requires different endpoint edges")
        start = _quad_overlay_end(betas[0])
        end = _quad_overlay_end(betas[1])
    else:
        start = ContinuumVector(2.0 * betas[0] - 1.0, -1.0, 2.0 * betas[1] - 1.0, 0.0)
        end = ContinuumVector(2.0 * betas[2] - 1.0, 1.0, 2.0 * betas[3] - 1.0, 0.0)
    var natural_chord = end - start
    var natural_length = _overlay_chord_length(natural_chord)
    var physical_chord = _overlay_physical_point(coords, end, dim) - _overlay_physical_point(
        coords, start, dim
    )
    var physical_length = _overlay_chord_length(physical_chord)
    if natural_length == 0.0 or physical_length == 0.0:
        abort("fiber overlay requires a nonzero chord length")
    var natural_direction = natural_chord / natural_length
    # OpenSees Quad4FiberOverlay uses a natural-coordinate direction even after
    # it transforms the shape derivatives into physical coordinates.
    var direction = natural_direction if dim == 2 else physical_chord / physical_length
    var locations: List[ContinuumVector] = []
    if dim == 2:
        locations.append(0.5 * (start + end))
    else:
        # The brick overlay offsets a fixed distance along the normalized
        # chord from each endpoint.
        var offset = (1.0 - GAUSS_2) * natural_direction
        locations.append(start + offset)
        locations.append(end - offset)

    var dofs = dim * len(coords)
    var axes: Array[Int, 3] = [0, 1, 2]
    var element = _unloaded_continuum(dofs, _zeros(dofs), _zeros(dofs))
    var points: List[FiberOverlayPoint] = []
    for location in locations:
        var shape = _point(coords, axes, dim, location[0], location[1], location[2], 1.0)
        var strain_operator = _zeros(dofs)
        for a in range(len(coords)):
            var gradient = 0.0
            for d in range(dim):
                gradient += direction[d] * shape.shape[a][d + 1]
            for d in range(dim):
                strain_operator[dim * a + d] = direction[d] * gradient
        var point = FiberOverlayPoint(
            strain_operator^,
            area * physical_length / Float64(len(locations)),
            UniMaterialState(definition),
        )
        point.add_tangent(element.stiffness)
        points.append(point^)
    element.overlay = FiberOverlayState(definition.copy(), area, points^)
    return element^


def prepare_massless_link(dofs: Int) -> ContinuumElement:
    return _unloaded_continuum(dofs, _zeros(dofs), _zeros(dofs))


def prepare_mefi(
    coords: List[ContinuumVector], widths: List[Float64], sections: List[MembraneSection]
) -> ContinuumElement:
    var element = _unloaded_continuum(12, _zeros(12), _zeros(12))
    element.mefi = prepare_mefi_state(
        coords, widths, sections, element.stiffness, element.lumped_mass
    )
    return element^


def _unloaded_continuum(
    dofs: Int, var lumped: List[Float64], var force: List[Float64]
) -> ContinuumElement:
    return ContinuumElement(
        dofs,
        0,
        _zeros(dofs * dofs),
        [],
        lumped^,
        force^,
        [],
        ContinuumTangent(fill=0.0),
        [],
        None,
        [],
        [],
        None,
        False,
        [],
        [],
        False,
        None,
        [],
        [],
        [],
        None,
        [],
        [],
        _zeros(dofs),
        None,
        [],
        None,
        None,
        None,
        [],
        None,
        [],
        None,
        [],
        None,
        [],
        None,
        [],
        None,
        [],
        None,
        None,
        None,
        None,
        [],
        None,
        None,
        [],
        None,
        [],
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        [],
    )


def prepare_joint_element(dofs: Int, var joint: BeamColumnJoint) -> ContinuumElement:
    return ContinuumElement(
        dofs,
        0,
        _zeros(dofs * dofs),
        [],
        _zeros(dofs),
        _zeros(dofs),
        [],
        ContinuumTangent(fill=0.0),
        [],
        None,
        [],
        [],
        None,
        False,
        [],
        [],
        False,
        None,
        [],
        [],
        [],
        None,
        [],
        [],
        _zeros(dofs),
        None,
        [],
        None,
        joint^,
        None,
        [],
        None,
        [],
        None,
        [],
        None,
        [],
        None,
        [],
        None,
        [],
        None,
        None,
        None,
        None,
        [],
        None,
        None,
        [],
        None,
        [],
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        [],
    )


def prepare_joint2d_element(dofs: Int, var joint: Joint2D) -> ContinuumElement:
    return ContinuumElement(
        dofs,
        0,
        _zeros(dofs * dofs),
        [],
        _zeros(dofs),
        _zeros(dofs),
        [],
        ContinuumTangent(fill=0.0),
        [],
        None,
        [],
        [],
        None,
        False,
        [],
        [],
        False,
        None,
        [],
        [],
        [],
        None,
        [],
        [],
        _zeros(dofs),
        None,
        [],
        None,
        None,
        joint^,
        [],
        None,
        [],
        None,
        [],
        None,
        [],
        None,
        [],
        None,
        [],
        None,
        None,
        None,
        None,
        [],
        None,
        None,
        [],
        None,
        [],
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        [],
    )


def _initialize_soil_points(mut material: ContinuumSoil, count: Int):
    if material.porous.tag >= 0:
        material.porous.add_points(count)
    if material.soil_points.active():
        material.soil_points.add_points(count)
    else:
        for _ in range(count):
            if material.manzari_definition:
                material.manzari.append(ManzariState(material.manzari_definition.value()))
            elif material.pm4sand_definition:
                material.pm4sand.append(PM4SandState(material.pm4sand_definition.value()))
            elif material.pimy:
                material.independent.append(PressureIndependMultiYieldState(material.pimy.value()))
            else:
                material.dependent.append(PressureDependMultiYieldState(material.pdmy.value()))


def prepare_interface_material(
    dofs: Int,
    points: List[InterfaceMaterialPoint],
    tangent: ContinuumTangent,
    var soil: Optional[ContinuumSoil],
) -> ContinuumElement:
    var element = prepare_massless_link(dofs)
    element.components = 6
    element.tangent = tangent.copy()
    for point in points:
        element.strains.append(point.strain.copy())
        element.weights.append(point.weight)
        _add_energy(element.stiffness, point.strain, tangent, dofs, 6, point.weight)
    if soil:
        _initialize_soil_points(soil.value(), len(points))
    element.soil = soil^
    return element^
