from std.math import sqrt
from engine_api.case_builder import CaseBuilder
from engine_api.builder.elements import append_element, set_element_nodes
from elements.asd_absorbing_boundary import ASDAbsorbingParameters
from elements.lysmer_triangle import LysmerTriangleParameters
from elements.pml import PMLProperties
from elements.pml_3d import PML3DProperties, PMLHistoryProperties
from elements.continuum import ContinuumVector
from solver.run_case.input_types import ElementInput
from ..args import CommandArgs, integers, optional_integer, optional_number, require


def absorbing_boundary[A: CommandArgs](mut s: CaseBuilder, n: Int, args: A, kind: String) raises:
    var spatial = kind == "ASDAbsorbingBoundary3D"
    var start = 11 if spatial else 7
    var boundary_index = start + (3 if spatial else 4)
    require(n > boundary_index, kind + " argument form")
    var element = ElementInput()
    element.id = args.integer(2)
    element.type = kind
    var nodes = integers(args, 3, start)
    set_element_nodes(s, element, nodes)
    if spatial:
        element.solid_extra_nodes = None
        for i in range(4, 8):
            element.extra_nodes[i - 4] = nodes[i]
    var thickness = 1.0 if spatial else args.number(start + 3)
    element.thickness = 0.0 if spatial else thickness
    var flags = args.word(boundary_index)
    var bottom = "B" in flags
    var left = "L" in flags
    var right = "R" in flags
    require(
        bottom or left or right or (spatial and ("F" in flags or "K" in flags)),
        kind + " boundary flags",
    )
    var series = [-1, -1, -1]
    if bottom:
        var i = boundary_index + 1
        while i < n:
            var flag = args.word(i)
            require(
                i + 1 < n and (flag in ["-fx", "-fy"] or (spatial and flag == "-fz")),
                kind + " base velocity option",
            )
            var axis = 0 if flag == "-fx" else 1 if flag == "-fy" else 2
            require(series[axis] == -1, kind + " duplicate base velocity option")
            series[axis] = args.integer(i + 1)
            i += 2
    element.asd_boundary_flags = flags^
    element.asd_boundary = ASDAbsorbingParameters(
        args.number(start),
        args.number(start + 1),
        args.number(start + 2),
        thickness,
        bottom,
        left,
        right,
        series[0],
        series[1],
        series[2],
    )
    append_element(s, element^)


def lysmer_triangle[A: CommandArgs](mut s: CaseBuilder, n: Int, args: A) raises:
    require(n in [9, 10, 11], "LysmerTriangle argument form")
    var element = ElementInput()
    element.id = args.integer(2)
    element.type = "LysmerTriangle"
    set_element_nodes(s, element, integers(args, 3, 6))
    element.lysmer_triangle = LysmerTriangleParameters(
        args.number(6),
        args.number(7),
        args.number(8),
        optional_number(args, n, 9, 0.0),
        optional_integer(args, n, 10, 0),
    )
    append_element(s, element^)


def pml_element[A: CommandArgs](mut s: CaseBuilder, n: Int, args: A, kind: String) raises:
    require(n >= 3 and s.dimension in [2, 3], kind + " argument form")
    var element = ElementInput()
    element.id = args.integer(2)
    if s.dimension == 3:
        require(kind in ["PML", "PMLVISCOUS"] and n >= 20, kind + " 3D form")
        element.type = "PML3DVISCOUS"
        var nodes = integers(args, 3, 11)
        set_element_nodes(s, element, nodes)
        element.solid_extra_nodes = None
        for i in range(4, 8):
            element.extra_nodes[i - 4] = nodes[i]
        element.material = args.integer(11)
        element.thickness = args.number(12)
        element.pml_3d_properties = pml_3d_options(n, args, element.thickness)
    else:
        var viscous = kind == "PMLVISCOUS"
        element.type = "PML2DVISCOUS" if viscous else "PML2D" if kind == "PML" else kind
        var end = 7 if kind in ["PML", "PMLVISCOUS"] else 8
        var start = end + (3 if viscous else 0)
        var condensed = kind in ["PML2D_3", "PML2D_5"]
        require(n >= start + (7 if condensed else 11), kind + " property form")
        require(n <= start + (10 if condensed else 11), kind + " option form")
        var nodes = integers(args, 3, end)
        set_element_nodes(s, element, nodes)
        if len(nodes) == 5:
            element.solid_extra_nodes = None
            element.extra_nodes[0] = nodes[4]
        var properties = PMLProperties(fill=0.0)
        for i in range(n - start):
            properties[i] = args.number(start + i)
        if condensed:
            if n - start < 8:
                properties[7] = 1.25
            if n - start < 9:
                properties[8] = 0.001
            if n - start < 10:
                properties[9] = sqrt(properties[0] / (2.0 * (1.0 + properties[1]) * properties[2]))
        if viscous:
            for i in range(3):
                element.pml_history[i] = args.number(end + i)
        element.pml_properties = properties
    append_element(s, element^)


def pml_3d_options[A: CommandArgs](n: Int, args: A, thickness: Float64) raises -> PML3DProperties:
    var mesh = args.word(13)
    require(mesh in ["General", "Box", "box"], "3D PML mesh " + mesh)
    var center = ContinuumVector(0.0)
    var normal = ContinuumVector(0.0)
    for axis in range(3):
        center[axis] = args.number(14 + axis)
        normal[axis] = args.number(17 + axis)
        if mesh != "General":
            # The pinned Tcl factory supplies a zero element center to the box classifier.
            var size = normal[axis] * (1.0 if axis == 2 else 0.5)
            normal[axis] = 0.0
            if center[axis] - size > 0.0:
                center[axis] -= size
                normal[axis] = -1.0
            elif axis < 2 and center[axis] + size <= 0.0:
                center[axis] += size
                normal[axis] = 1.0
    var history = PMLHistoryProperties(fill=0.0)
    history[0] = 1.0 / 12.0
    history[1] = 0.25
    history[2] = 0.5
    history[3] = 1.0 / 48.0
    var exponent = 2.0
    var reflection = 1.0e-8
    var wave_speed: Optional[Float64] = None
    var explicit_stretch = False
    var alpha = 0.0
    var beta = 0.0
    var i = 20
    while i < n:
        var flag = args.word(i)
        require(i + 1 < n, "3D PML incomplete option " + flag)
        if flag.lower() == "-newmark":
            require(i + 4 < n, "3D PML Newmark option")
            history[2] = args.number(i + 1)
            history[1] = args.number(i + 2)
            history[0] = args.number(i + 3)
            history[3] = args.number(i + 4)
            i += 4
        elif flag.lower() == "-cp":
            wave_speed = args.number(i + 1)
            i += 1
        elif flag.lower() == "-m":
            exponent = args.number(i + 1)
            i += 1
        elif flag.lower() == "-r":
            reflection = args.number(i + 1)
            i += 1
        else:
            require(flag == "-alphabeta" and i + 2 < n, "3D PML option " + flag)
            explicit_stretch = True
            alpha = args.number(i + 1)
            beta = args.number(i + 2)
            i += 2
        i += 1
    return PML3DProperties(
        thickness,
        center,
        normal,
        exponent,
        reflection,
        wave_speed,
        explicit_stretch,
        alpha,
        beta,
        history,
    )
