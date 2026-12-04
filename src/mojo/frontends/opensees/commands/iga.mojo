from std.math import isfinite
from elements.iga_shell import IGALayer, prepare_iga_shell
from engine_api.builder.elements import append_element, set_element_nodes
from engine_api.builder.nodes import add_node
from engine_api.case_builder import CaseBuilder
from frontends.opensees.args import CommandArgs, expect
from frontends.opensees.reply import Reply
from materials.elastic_orthotropic import elastic_orthotropic_plane_stress_tangent
from solver.run_case.input_types import ElementInput, MaterialInput

comptime _Vector = SIMD[DType.float64, 4]


@fieldwise_init
struct IGAPatch(Copyable, Movable):
    var order: List[Float64]
    var u_knots: List[Float64]
    var v_knots: List[Float64]

    def response(self, name: String) -> Reply:
        if name == "IGAOrder":
            return Reply(self.order.copy())
        if name == "IGAKnot1P":
            return Reply(self.u_knots.copy())
        if name == "IGAKnot2P":
            return Reply(self.v_knots.copy())
        return Reply(List[Float64]())


def _spans(knots: List[Float64], count: Int, order: Int) raises -> List[Int]:
    expect(len(knots) == count + order + 1, "IGA knot vector length does not match its order")
    var spans: List[Int] = []
    for i in range(len(knots)):
        expect(isfinite(knots[i]), "IGA knot values must be finite")
        if i:
            expect(knots[i - 1] <= knots[i], "IGA knots must be in ascending order")
        if order <= i < count and knots[i] < knots[i + 1]:
            spans.append(i)
    expect(len(spans) > 0, "IGA knot vector has no positive span")
    return spans^


def _layer(mat: MaterialInput, angle: Float64, thickness: Float64) raises -> IGALayer:
    expect(thickness > 0.0 and isfinite(thickness) and isfinite(angle), "invalid IGA layer")
    var rows = Array[_Vector, 3](fill=_Vector(0.0))
    if mat.type == "ElasticOrthotropicPlaneStress":
        var tangent = elastic_orthotropic_plane_stress_tangent(mat.orthotropic)
        for i in range(3):
            for j in range(3):
                var row = 3 if i == 2 else i
                var col = 3 if j == 2 else j
                rows[i][j] = tangent[6 * row + col]
    else:
        expect(
            mat.type in ["ElasticPlaneStress", "ElasticIsotropic"],
            "IGA KLShell requires an elastic plane-stress material",
        )
        var direct = mat.E / (1.0 - mat.nu * mat.nu)
        rows[0][0] = direct
        rows[0][1] = direct * mat.nu
        rows[1][0] = rows[0][1]
        rows[1][1] = direct
        rows[2][2] = mat.E / (2.0 * (1.0 + mat.nu))
    return IGALayer(rows^, angle, thickness, mat.rho)


def create_iga_patch[
    A: CommandArgs
](mut builder: CaseBuilder, mut patches: Dict[Int, IGAPatch], args: A) raises:
    expect(
        args.count() >= 8 and args.word(1) in ["Patch", "SurfacePatch"],
        "expected IGA Patch tag nodeStartTag p q numPointsU numPointsV",
    )
    expect(
        builder.dimension == 3 and builder.dofs == 3 and builder.analysis_state.steps == 0,
        "IGA KLShell requires a 3D model with 3 DOFs",
    )
    var tag = args.integer(2)
    var start = args.integer(3)
    var p = args.integer(4)
    var q = args.integer(5)
    var nu = args.integer(6)
    var nv = args.integer(7)
    expect(1 <= p < nu and 1 <= q < nv, "invalid IGA control point count or degree")
    var arrays = Dict[String, List[Float64]]()
    var tags: List[Int] = []
    var nonlinear_geometry = True
    var i = 8
    while i < args.count():
        var flag = args.word(i)
        i += 1
        if flag == "-type":
            expect(args.word(i) == "KLShell", "unsupported IGA shell type")
            i += 1
        elif flag in ["-nodeStartTag", "-elementStartTag", "-sectionTag", "-nonLinearGeometry"]:
            var value = args.integer(i)
            i += 1
            if flag == "-nodeStartTag":
                start = value
            elif flag == "-nonLinearGeometry":
                nonlinear_geometry = value == 1
        else:
            expect(
                flag
                in [
                    "-planeStressMatTags",
                    "-theta",
                    "-thickness",
                    "-gFact",
                    "-uKnot",
                    "-vKnot",
                    "-controlPts",
                ],
                "unknown IGA option " + flag,
            )
            if flag == "-planeStressMatTags":
                while i < args.count():
                    try:
                        tags.append(args.integer(i))
                    except:
                        break
                    i += 1
            else:
                if flag not in arrays:
                    arrays[flag] = []
                while i < args.count():
                    try:
                        arrays[flag].append(args.number(i))
                    except:
                        break
                    i += 1
    expect(
        "-uKnot" in arrays
        and "-vKnot" in arrays
        and "-controlPts" in arrays
        and "-theta" in arrays
        and "-thickness" in arrays
        and len(tags) > 0,
        "IGA requires knots, control points and plane-stress layers",
    )
    ref u = arrays["-uKnot"]
    ref v = arrays["-vKnot"]
    ref controls = arrays["-controlPts"]
    ref angles = arrays["-theta"]
    ref thicknesses = arrays["-thickness"]
    expect(
        len(controls) == 4 * nu * nv and len(angles) == len(tags) and len(thicknesses) == len(tags),
        "IGA control points or layer data have the wrong length",
    )
    var gravity = _Vector(0.0)
    if "-gFact" in arrays:
        ref acceleration = arrays["-gFact"]
        expect(len(acceleration) == 3, "IGA -gFact requires three acceleration components")
        for j in range(3):
            expect(isfinite(acceleration[j]), "IGA gravity components must be finite")
            gravity[j] = acceleration[j]
    var layers: List[IGALayer] = []
    for j in range(len(tags)):
        var found = False
        for mat in builder.input.materials:
            if mat.id == tags[j] and mat.nd_material:
                if mat.type == "PlaneStress":
                    var elastic_base = False
                    for base in builder.input.materials:
                        if (
                            base.id == mat.base_material
                            and base.nd_material
                            and base.type == "ElasticIsotropic"
                        ):
                            layers.append(_layer(base, angles[j], thicknesses[j]))
                            elastic_base = True
                            break
                    expect(elastic_base, "IGA PlaneStress requires an elastic isotropic base")
                else:
                    expect(not mat.isotropic_3d, "IGA KLShell requires a plane-stress material")
                    layers.append(_layer(mat, angles[j], thicknesses[j]))
                found = True
                break
        expect(found, "IGA plane-stress material tag not found")
    var u_spans = _spans(u, nu, p)
    var v_spans = _spans(v, nv, q)
    var coords: List[_Vector] = []
    var weights: List[Float64] = []
    for j in range(nu * nv):
        expect(start + j not in builder.nodes, "duplicate IGA node tag")
        for k in range(4):
            expect(isfinite(controls[4 * j + k]), "IGA control points must be finite")
        expect(controls[4 * j + 3] > 0.0, "IGA control-point weights must be positive")
        coords.append(_Vector(controls[4 * j], controls[4 * j + 1], controls[4 * j + 2], 0.0))
        weights.append(controls[4 * j + 3])
    for j in range(len(u_spans) * len(v_spans) + 1):
        expect(
            tag + j not in patches and tag + j not in builder.elements_state.element_tags,
            "duplicate IGA element tag",
        )

    var shells: List[Tuple[List[Int], ElementInput]] = []
    for sv in v_spans:
        for su in u_spans:
            var nodes: List[Int] = []
            var span_coords: List[_Vector] = []
            var span_weights: List[Float64] = []
            for y in range(sv - q, sv + 1):
                for x in range(su - p, su + 1):
                    var index = nu * y + x
                    nodes.append(start + index)
                    span_coords.append(coords[index])
                    span_weights.append(weights[index])
            var element = ElementInput()
            element.id = tag + len(shells) + 1
            element.type = "IGAKLShell"
            element.iga_shell = prepare_iga_shell(
                u, v, su, sv, p, q, span_coords, span_weights, layers, gravity, nonlinear_geometry
            )
            shells.append((nodes^, element^))

    for j in range(len(coords)):
        add_node(builder, start + j, [coords[j][0], coords[j][1], coords[j][2]], 3)
    for i in range(len(shells)):
        var element = shells[i][1].copy()
        set_element_nodes(builder, element, shells[i][0])
        append_element(builder, element^)
    patches[tag] = IGAPatch([Float64(p), Float64(q)], u.copy(), v.copy())
    # Reserve the patch tag against subsequent regular element creation.
    builder.elements_state.element_tags.add(tag)
