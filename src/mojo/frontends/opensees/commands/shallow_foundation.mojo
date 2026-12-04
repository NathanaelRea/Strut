"""Generate the BNWF footing and spring model of ShallowFoundationGen."""
from std.math import exp, sqrt, tan
from std.pathlib import Path
from std.ffi import external_call
from ..args import expect


def _number(value: Float64) -> String:
    var buffer = Array[UInt8, 64](fill=0)
    var n = external_call["strfromd", Int32](
        buffer.unsafe_ptr(), UInt(len(buffer)), "%.6g".as_c_string_span(), value
    )
    return String(unsafe_from_utf8=Span(unsafe_ptr=buffer.unsafe_ptr(), length=Int(n)))


def shallow_foundation(
    tag: Int, connecting_node: Int, condition: Int, input_path: String, id_text: String
) raises:
    var fields = Dict[String, List[Float64]]()
    var supplied_capacity = False
    var contents = Path(input_path).read_text()
    var lines = contents.split("\n")
    var line_index = 0
    while line_index < len(lines):
        var words = lines[line_index].split()
        line_index += 1
        if len(words) == 0:
            continue
        var key = String(words[0])
        if key not in ["SoilProp", "CapSoil", "FootProp", "MeshProp"]:
            continue
        var count = (
            8 if key == "SoilProp" else 5 if key == "CapSoil" else 7 if key == "FootProp" else 3
        )
        var values: List[Float64] = []
        var word_index = 1
        while len(values) < count:
            if word_index == len(words):
                expect(line_index < len(lines), "missing " + key + " values")
                words = lines[line_index].split()
                line_index += 1
                word_index = 0
                continue
            values.append(Float64(words[word_index]))
            word_index += 1
        fields[key] = values^
        if key in ["SoilProp", "CapSoil"]:
            supplied_capacity = key == "CapSoil"

    ref soil = fields["SoilProp"]
    ref foot = fields["FootProp"]
    ref mesh = fields["MeshProp"]
    var soil_type = Int(soil[0])
    var damping = soil[6]
    var suction = soil[7]
    var length = foot[0]
    var breadth = foot[1]
    var height = foot[2]
    var depth = foot[3]
    var young = foot[4]
    var weight = foot[5]
    var inclination = foot[6]
    var end_stiffness_ratio = mesh[0]
    var end_fraction = mesh[1]
    var trial_ratio = mesh[2]
    expect(
        length > 0 and breadth > 0 and 0.0 < end_fraction < 0.5 and trial_ratio > 0,
        "invalid footing geometry",
    )
    var q_ult: Float64
    var p_ult: Float64
    var t_ult: Float64
    var kv: Float64
    var kx: Float64
    if supplied_capacity:
        ref capacity = fields["CapSoil"]
        q_ult = capacity[0]
        p_ult = capacity[1]
        t_ult = capacity[2]
        kv = capacity[3]
        kx = capacity[4]
    else:
        var cohesion = soil[1]
        var friction = soil[2]
        var unit_weight = soil[3]
        var shear = soil[4]
        var poisson = soil[5]
        var pi = 3.14159265
        var phi = friction * pi / 180.0
        var nphi = tan(pi / 4.0 + phi / 2.0) ** 2
        var nq = nphi * exp(pi * tan(phi))
        var nc = (nq - 1.0) / tan(phi) if friction != 0.0 else 5.14
        var ngamma = (nq - 1.0) * tan(1.4 * phi)
        var aspect = breadth / length
        var embedment = depth / breadth
        var fcs = 1.0 + 0.2 * aspect * (nphi if friction != 0 else 1.0)
        var fcd = 1.0 + 0.2 * embedment * (sqrt(nphi) if friction != 0 else 1.0)
        var fqs = 1.0 + 0.1 * aspect * nphi if friction != 0 else 1.0
        var fqd = 1.0 + 0.1 * embedment * sqrt(nphi) if friction != 0 else 1.0
        var fci = (1.0 - inclination / 90.0) ** 2
        var fgi = (1.0 - inclination / friction) ** 2 if friction != 0 else 1.0
        q_ult = (
            (
                cohesion * nc * fcs * fcd * fci
                + unit_weight * depth * nq * fqs * fqd * fci
                + 0.5 * unit_weight * breadth * ngamma * fqs * fqd * fgi
            )
            * length
            * breadth
        )
        p_ult = (
            0.5 * nphi * unit_weight * depth * depth + 2.0 * cohesion * depth * sqrt(nphi)
        ) * breadth
        t_ult = (cohesion + weight * tan(0.667 * phi)) * length * breadth
        kx = shear * length / (2.0 - poisson) * (2.0 + 2.5 * aspect**0.85)
        kv = shear * length / (1.0 - poisson) * (0.73 + 1.54 * aspect**0.75)
    var mid_length = length * (1.0 - 2.0 * end_fraction)
    var trial_length = length * trial_ratio
    var mid_divisions = 2 * Int(mid_length / (2 * trial_length) + 0.5)
    var end_divisions = 2 * Int(end_fraction * length / trial_length + 0.5)
    expect(mid_divisions > 0 and end_divisions > 0, "mesh must contain middle and end subdivisions")
    var count = 2 * end_divisions + mid_divisions + 1
    var last = Float64(count)
    var middle = count // 2 + 1
    var mid_step = mid_length / Float64(mid_divisions)
    var end_step = end_fraction * length / Float64(end_divisions)
    var area = breadth * height
    var inertia = breadth * height**3 / 12.0
    var qmid = q_ult * (mid_step / length)
    var qend = q_ult * (end_step / length)
    var qext = qend / 2
    var stiffness = kv / (mid_length + (length - mid_length) * end_stiffness_ratio)
    var kmid = stiffness * mid_step
    var kend = stiffness * end_stiffness_ratio * end_step
    var kext = kend / 2
    var qfactor = 0.525 if soil_type == 1 else 1.39
    var zmid = qfactor * qmid / kmid
    var zend = qfactor * qend / kend
    var zext = qfactor * qext / kext
    var xp = (8.0 if soil_type == 1 else 0.542) * p_ult / kx
    var xt = (0.708 if soil_type == 1 else 2.05) * t_ult / kx
    var text = String()
    text += (
        "######################################################################################\n# "
        "                                                                                   #\n#"
        " This is an intermediate file generated by the command ShallowFoundationGen.        #\n#"
        " Source it after the ShallowFoundationGen command.                                  #\n#"
        " Use this file to check shallow foundation nodes, elements,  fixity details         #\n#"
        " ShallowFoundationGen.cpp is developed by Prishati Raychowdhury (UCSD)              #\n#  "
        "                                                                                 "
        " #\n######################################################################################\n\n\n"
        " # Foundation Tag ="
        + String(tag)
        + "\n # Foundation Base Condition Tag ="
        + String(condition)
        + "\n\n"
    )
    text += " #node   $NodeTag  $Xcoord  $Ycoord \n"
    for i in range(1, count + 1):
        var x: Float64
        if i <= end_divisions + 1:
            x = -length / 2 + Float64(i - 1) * end_step
        elif i >= count - end_divisions:
            x = length / 2 + Float64(i - count) * end_step
        else:
            x = (
                -length / 2
                + end_step * Float64(end_divisions)
                + Float64(i - end_divisions - 1) * mid_step
            )
        text += (
            " node  "
            + String(tag * 1000 + i)
            + "  "
            + _number(x)
            + " "
            + String(0)
            + "\n node  "
            + String(tag * 100000 + i)
            + " "
            + _number(x)
            + " "
            + String(0)
            + "\n"
        )
        if i == count and condition in [3, 5]:
            text += (
                " node  " + String(tag * 100000 + i + 1) + " " + _number(x) + " " + String(0) + "\n"
            )
            if condition == 5:
                text += (
                    " node  "
                    + String(tag * 100000 + i + 2)
                    + " "
                    + _number(x)
                    + " "
                    + String(0)
                    + "\n"
                )
    text += (
        "\n #equalDOF $rNodeTag $cNodeTag $dof1 $dof2 $dof3\n equalDOF "
        + String(connecting_node)
        + "  "
        + String(tag * 1000 + middle)
        + " 1 2 3 \n"
    )
    text += "\n #Materials for shallow foundation\n"
    if condition == 1:
        text += "\n #fix  $ConnectingNode  1 1 1\n fix " + String(connecting_node) + "  1 1 1\n"
    if condition in [1, 2, 3]:
        text += (
            "\n #uniaxialMaterial  Elastic  $matTag  $KvendExtreme \n uniaxialMaterial  Elastic "
            + String(tag * 100 + 1)
            + "  "
            + _number(kext)
            + "\n\n #uniaxialMaterial  Elastic  $matTag  $Kvend \n uniaxialMaterial  Elastic "
            + String(tag * 100 + 2)
            + "  "
            + _number(kend)
            + "\n\n #uniaxialMaterial  Elastic  $matTag  $Kvmid \n uniaxialMaterial  Elastic "
            + String(tag * 100 + 3)
            + "  "
            + _number(kmid)
            + "\n"
        )
    if condition == 2:
        text += "\n #fix  $midNode  1 0 0\n fix " + String(connecting_node) + " 1 0 0\n"
    if condition == 3:
        text += (
            "\n #uniaxialMaterial  Elastic  $matTag  $Kx\n uniaxialMaterial  Elastic "
            + String(tag * 100 + 4)
            + "  "
            + _number(kx)
            + "\n"
        )
    if condition in [4, 5]:
        text += (
            "\n #uniaxialMaterial  QzSimple2  $matTag  $SoilType  $Qult-end-extreme  $z50-end "
            " <TpSoil>  <CradSoil> \n uniaxialMaterial  QzSimple2 "
            + String(tag * 100 + 1)
            + "  "
            + String(soil_type)
            + " "
            + _number(qext)
            + " "
            + _number(zext)
            + " "
            + _number(suction)
            + " "
            + _number(damping)
            + "\n\n #uniaxialMaterial  QzSimple2  $matTag  $SoilType  $Qult-end  $z50-end  <TpSoil>"
            "  <CradSoil> \n uniaxialMaterial  QzSimple2 "
            + String(tag * 100 + 2)
            + "  "
            + String(soil_type)
            + " "
            + _number(qend)
            + " "
            + _number(zend)
            + " "
            + _number(suction)
            + " "
            + _number(damping)
            + "\n\n #uniaxialMaterial  QzSimple2  $matTag  $SoilType  $Qult-mid  $z50-mid  <TpSoil>"
            "  <CradSoil> \n uniaxialMaterial  QzSimple2 "
            + String(tag * 100 + 3)
            + "  "
            + String(soil_type)
            + " "
            + _number(qmid)
            + " "
            + _number(zmid)
            + " "
            + _number(suction)
            + " "
            + _number(damping)
            + "\n"
        )
    if condition == 4:
        text += "\n #fix  $midNode  1 0 0\n fix " + String(connecting_node) + " 1 0 0\n"
    if condition == 5:
        text += (
            "\n #uniaxialMaterial  PySimple2  $matTag  $SoilType  $Pp  $xp50  Cd  <CradSoil> \n"
            " uniaxialMaterial  PySimple2 "
            + String(tag * 100 + 5)
            + "  "
            + String(soil_type)
            + " "
            + _number(p_ult)
            + " "
            + _number(xp)
            + " "
            + _number(0.1)
            + " "
            + _number(damping)
            + "\n\n #uniaxialMaterial  TzSimple2  $matTag  $SoilType  $Tult  $xt50  <CradSoil> \n"
            " uniaxialMaterial  TzSimple2 "
            + String(tag * 100 + 6)
            + "  "
            + String(soil_type)
            + " "
            + _number(t_ult)
            + " "
            + _number(xt)
            + " "
            + _number(0.1)
            + " "
            + _number(damping)
            + "\n"
        )
    text += (
        "\n #Vertical spring element connectivity\n #element   zeroLength  $eleTag  $iNode  $jNode "
        " -mat$matTag  -dir  $dir \n"
    )
    for i in range(1, count + 1):
        var spring = (
            3 if end_divisions
            < i
            <= end_divisions + mid_divisions + 1 else (1 if i in [1, count] else 2)
        )
        text += (
            " element   zeroLength "
            + String(tag * 100000 + i)
            + "  "
            + String(tag * 100000 + i)
            + "  "
            + String(tag * 1000 + i)
            + " -mat "
            + String(tag * 100 + spring)
            + "   -dir  2 \n"
        )
    if condition in [3, 5]:
        text += (
            "\n #Horizontal spring element connectivity\n #element   zeroLength  $eleTag  $iNode "
            " $jNode  -mat$matTag  -dir  $dir \n"
        )
        if condition == 3:
            text += (
                " element   zeroLength "
                + _number(Float64(tag * 100000) + last + 1)
                + "  "
                + _number(Float64(tag * 1000) + last)
                + "  "
                + _number(Float64(tag * 100000) + last + 1)
                + " -mat "
                + String(tag * 100 + 4)
                + "   -dir  1 \n"
            )
        else:
            text += (
                " element   zeroLength "
                + _number(Float64(tag * 100000) + last + 1)
                + "  "
                + _number(Float64(tag * 1000) + last)
                + "  "
                + _number(Float64(tag * 100000) + last + 1)
                + " -mat "
                + String(tag * 100 + 5)
                + "   -dir  1 \n element   zeroLength "
                + _number(Float64(tag * 100000) + last + 2)
                + "  "
                + _number(Float64(tag * 1000) + last)
                + "  "
                + _number(Float64(tag * 100000) + last + 2)
                + " -mat "
                + String(tag * 100 + 6)
                + "   -dir  1 \n"
            )
    text += (
        "\n # geomTransf Linear $transfTag <-jntOffset $dXi $dYi $dXj $dYj>\n geomTransf Linear  "
        + _number(Float64(10 * tag))
        + "\n\n #foundation element connectivity\n #element   elasticBeamColumn  $eleTag  $iNode "
        " $jNode  $A  $E  $Iz  $transfTag \n"
    )
    for i in range(1, count):
        text += (
            " element elasticBeamColumn "
            + String(tag * 1000 + i)
            + " "
            + String(tag * 1000 + i)
            + "  "
            + String(tag * 1000 + i + 1)
            + " "
            + _number(area)
            + " "
            + _number(young)
            + " "
            + _number(inertia)
            + " "
            + _number(Float64(10 * tag))
            + "\n"
        )
    text += "\n #fixity \n"
    for i in range(1, count + 1):
        text += " fix  " + String(tag * 100000 + i) + " 1 1 1\n"
    if condition in [3, 5]:
        text += " fix  " + _number(Float64(tag * 100000) + last + 1) + " 1 1 1\n"
        if condition == 5:
            text += " fix  " + _number(Float64(tag * 100000) + last + 2) + " 1 1 1\n"
    text += (
        "\n set endFootNodeL_"
        + String(tag)
        + "   "
        + String(tag * 1000 + 1)
        + "\n set endFootNodeR_"
        + String(tag)
        + "   "
        + _number(Float64(tag * 1000) + last)
        + "\n set endSprEleL_"
        + String(tag)
        + "   "
        + String(tag * 100000 + 1)
        + "\n set endSprEleR_"
        + String(tag)
        + "   "
        + _number(Float64(tag * 100000) + last)
        + "\n set midSprEle_"
        + String(tag)
        + "   "
        + String(tag * 100000 + middle)
        + "\n"
    )
    Path("Foundation_" + id_text + ".tcl").write_text(text)
