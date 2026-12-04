from std.math import abs, sqrt
from std.ffi import external_call
from frontends.opensees.args import CommandArgs, expect
from frontends.opensees.reply import ModalDictionary


def append_column(
    mut table: ModalDictionary,
    name: String,
    values: List[Float64],
    count: Int,
    offset: Int,
    stride: Int,
    cumulative: Bool = False,
    scale: Float64 = 1.0,
):
    var output: List[Float64] = []
    var sum = 0.0
    for i in range(count):
        var value = values[offset + i * stride]
        sum += value
        output.append((sum if cumulative else value) * scale)
    table.entries.append((name.copy(), output^))


def modal_directions(dimension: Int) -> List[String]:
    if dimension == 1:
        return ["MX"]
    if dimension == 2:
        return ["MX", "MY", "RMZ"]
    return ["MX", "MY", "MZ", "RMX", "RMY", "RMZ"]


def modal_dictionary(values: List[Float64]) -> ModalDictionary:
    var dimension = Int(values[0])
    var width = Int(values[1])
    var modes = Int(values[2])
    var offset = 3 + width * 2 + dimension
    var stride = 2 + 2 * width
    var table = ModalDictionary([])
    var size: List[Float64] = [Float64(dimension)]
    table.entries.append(("domainSize", size^))
    append_column(table, "eigenLambda", values, modes, offset, stride)
    var omega: List[Float64] = []
    var frequency: List[Float64] = []
    var period: List[Float64] = []
    for i in range(modes):
        var w = sqrt(values[offset + i * stride])
        var f = w / 6.283185307179586
        omega.append(w)
        frequency.append(f)
        period.append(1.0 / f)
    table.entries.append(("eigenOmega", omega^))
    table.entries.append(("eigenFrequency", frequency^))
    table.entries.append(("eigenPeriod", period^))
    append_column(table, "totalMass", values, width, 3, 1)
    append_column(table, "totalFreeMass", values, width, 3 + width, 1)
    append_column(table, "centerOfMass", values, dimension, 3 + 2 * width, 1)
    var directions = modal_directions(dimension)
    var columns: List[String] = [
        "partiFactor",
        "partiMass",
        "partiMassesCumu",
        "partiMassRatios",
        "partiMassRatiosCumu",
    ]
    for column in range(len(columns)):
        for j in range(width):
            var mass = values[3 + width + j]
            var percent = (1.0e202 if mass == 0.0 else 100.0 / mass) if column >= 3 else 1.0
            append_column(
                table,
                columns[column] + directions[j],
                values,
                modes,
                offset + 2 + j + (0 if column == 0 else width),
                stride,
                column in [2, 4],
                percent,
            )
    return table^


def modal_field(value: String) -> String:
    var text = String()
    for _ in range(14 - value.byte_length()):
        text += " "
    return text + value


def modal_field(value: Float64) -> String:
    var buffer = Array[UInt8, 64](fill=0)
    var n = external_call["strfromd", Int32](
        buffer.unsafe_ptr(),
        UInt(len(buffer)),
        "%.6g".as_c_string_span(),
        value,
    )
    return modal_field(
        String(
            unsafe_from_utf8=Span(
                unsafe_ptr=Pointer(to=buffer[0]),
                length=Int(n),
            )
        )
    )


def modal_header(mut report: String, labels: List[String]):
    report += "#"
    for label in labels:
        report += modal_field(label)
    report += "\n#"
    for _ in labels:
        report += " -------------"
    report += "\n"


def render_modal_report(table: ModalDictionary) -> String:
    var dimension = Int(table.entries[0][1][0])
    var modes = len(table.entries[1][1])
    var width = len(table.entries[5][1])
    var text = String("# MODAL ANALYSIS REPORT\n\n* 1. DOMAIN SIZE:\n")
    text += (
        "# This is the size of the problem: 1 for 1D problems, 2 for 2D problems, 3 for 3D"
        " problems.\n"
    )
    text += String(dimension) + "\n\n\n* 2. EIGENVALUE ANALYSIS:\n"
    modal_header(text, ["MODE", "LAMBDA", "OMEGA", "FREQUENCY", "PERIOD"])
    for i in range(modes):
        text += " " + modal_field(String(i + 1))
        for j in range(1, 5):
            text += modal_field(table.entries[j][1][i])
        text += "\n"
    var labels = modal_directions(dimension)
    var coordinates: List[String] = ["X", "Y", "Z"]
    coordinates.resize(dimension, "")
    var titles: List[String] = [
        "3. TOTAL MASS OF THE STRUCTURE:",
        "4. TOTAL FREE MASS OF THE STRUCTURE:",
        "5. CENTER OF MASS:",
    ]
    var captions: List[String] = [
        (
            "# The total masses (translational and rotational) of the structure\n# including the"
            " masses at fixed DOFs (if any).\n"
        ),
        (
            "# The total masses (translational and rotational) of the structure\n# including only"
            " the masses at free DOFs.\n"
        ),
        "# The center of mass of the structure, calculated from free masses.\n",
    ]
    for i in range(3):
        text += "\n\n* " + titles[i] + "\n" + captions[i]
        if i < 2:
            modal_header(text, labels)
        else:
            modal_header(text, coordinates)
        ref column = table.entries[i + 5][1]
        var maximum = 0.0
        for value in column:
            maximum = max(maximum, abs(value))
        var tolerance = max(1.0e-16, 1.0e-12 * maximum)
        text += " "
        for value in column:
            text += modal_field(value if abs(value) > tolerance else 0.0)
        text += "\n"
    labels.insert(0, "MODE")
    var mode_titles: List[String] = [
        "6. MODAL PARTICIPATION FACTORS:",
        "7. MODAL PARTICIPATION MASSES:",
        "8. MODAL PARTICIPATION MASSES (cumulative):",
        "9. MODAL PARTICIPATION MASS RATIOS (%):",
        "10. MODAL PARTICIPATION MASS RATIOS (%) (cumulative):",
    ]
    var mode_captions: List[String] = [
        (
            "# The participation factor for a certain mode 'a' in a certain direction 'i'\n#"
            " indicates how strongly displacement along (or rotation about)\n# the global axes is"
            " represented in the eigenvector of that mode.\n"
        ),
        "# The modal participation masses for each mode.\n",
        "# The cumulative modal participation masses for each mode.\n",
        "# The modal participation mass ratios (%) for each mode.\n",
        "# The cumulative modal participation mass ratios (%) for each mode.\n",
    ]
    for i in range(5):
        text += "\n\n* " + mode_titles[i] + "\n" + mode_captions[i]
        modal_header(text, labels)
        var maximum = 0.0
        for j in range(width):
            for value in table.entries[8 + i * width + j][1]:
                maximum = max(maximum, abs(value))
        var minimum = 1.0e-14 if i >= 3 else 1.0e-16
        var tolerance = max(minimum, 1.0e-12 * maximum)
        for k in range(modes):
            text += " " + modal_field(String(k + 1))
            for j in range(width):
                var value = table.entries[8 + i * width + j][1][k]
                text += modal_field(value if abs(value) > tolerance else 0.0)
            text += "\n"
    return text + "\n\n"


def modal_table_args[
    A: CommandArgs
](args: A, start: Int, mut values: List[Float64],) raises -> Int:
    var i = start
    while i < args.count():
        try:
            values.append(args.number(i))
            i += 1
            continue
        except:
            if i != start or args.token(i).startswith("-"):
                return i
        var list = args.list(i)
        for j in range(list.count()):
            values.append(list.number(j))
        return i + 1
    return i


def modal_acceleration(period: Float64, periods: List[Float64], values: List[Float64]) -> Float64:
    if period <= periods[0]:
        return values[0]
    for i in range(1, len(periods)):
        if period <= periods[i]:
            var x = (period - periods[i - 1]) / (periods[i] - periods[i - 1])
            return values[i - 1] + x * (values[i] - values[i - 1])
    return values[len(values) - 1]
