from std.ffi import external_call
from frontends.opensees.args import CommandArgs, require
from frontends.opensees.commands.units import default_units
from std.math import isinf, isnan
from std.memory import bitcast

from frontends.opensees.reply import Reply, EmptyReply, ModalDictionary
from .arguments import Raw, TclArgs, eval, result, result_string


def value_list(
    interp: Raw,
    values: List[Float64],
    start: Int,
    count: Int,
    format_spec: String,
    separator: String = " ",
    round_trip_width: Int = 0,
    suffix: String = "",
) raises -> String:
    var text = String()
    for i in range(count):
        if i > 0:
            text += separator
        var number = values[start + i]
        if isnan(number) or isinf(number):
            if bitcast[DType.int64](number) < 0:
                text += "-"
            text += "nan" if isnan(number) else "inf"
            text += suffix
            continue
        if eval(interp, "format " + format_spec + " " + String(number)) != 0:
            raise Error(result_string(interp))
        var field = result_string(interp)
        if round_trip_width > 0:
            var parsed = Float64(0)
            var obj = external_call["Tcl_GetObjResult", Raw](interp)
            if (
                external_call["Tcl_GetDoubleFromObj", Int32](interp, obj, Pointer(to=parsed)) != 0
                or parsed != number
            ):
                field = String(number)
                while field.byte_length() < round_trip_width:
                    field = " " + field
            if i > 0 and separator == "" and suffix == "" and not field.startswith(" "):
                text += " "
        text += field
        text += suffix
    return text^


def render_reply(
    interp: Raw,
    reply: Reply,
    format_spec: String = "",
    separator: String = " ",
    round_trip_width: Int = 0,
    suffix: String = "",
) raises:
    ref value = reply.value
    if value.isa[EmptyReply]():
        if value[EmptyReply].clear:
            result(interp, "")
        return
    if value.isa[Int]():
        result(interp, String(value[Int]))
    elif value.isa[String]():
        result(interp, value[String].copy())
    elif value.isa[Float64]():
        var number = value[Float64]
        if format_spec == "":
            var obj = external_call["Tcl_NewDoubleObj", Raw](number)
            external_call["Tcl_SetObjResult", NoneType](interp, obj)
        else:
            result(
                interp,
                value_list(
                    interp, [number], 0, 1, format_spec, separator, round_trip_width, suffix
                ),
            )
    elif value.isa[ModalDictionary]():
        var fields: List[String] = []
        for i in range(len(value[ModalDictionary].entries)):
            ref entry = value[ModalDictionary].entries[i]
            fields.append(entry[0].copy())
            var numbers: List[String] = []
            for number in entry[1]:
                numbers.append(String(number))
            var column = String(" ").join(numbers)
            fields.append(column if len(numbers) == 1 else "{" + column + "}")
        result(interp, String(" ").join(fields))
    elif value.isa[List[Float64]]():
        ref numbers = value[List[Float64]]
        if format_spec == "":
            var fields: List[String] = []
            for number in numbers:
                fields.append(String(number))
            result(interp, String(" ").join(fields))
        else:
            result(
                interp,
                value_list(
                    interp,
                    numbers,
                    0,
                    len(numbers),
                    format_spec,
                    separator,
                    round_trip_width,
                    suffix,
                ),
            )
    elif value.isa[List[Int]]():
        var fields: List[String] = []
        for number in value[List[Int]]:
            fields.append(String(number))
        result(interp, String(" ").join(fields))
    else:
        result(interp, String(" ").join(value[List[String]]))


def time_result_format(args: TclArgs) raises -> String:
    require(args.count() <= 2, "getTime argument count")
    var spec = "%f" if args.count() == 1 else args.word(1)
    require(spec in ["%f", "%g", "%.17g", "%.15g"], "getTime format " + spec)
    return spec^


def render_query_reply(interp: Raw, command: String, reply: Reply) raises:
    if not reply.value.isa[Float64]() and not reply.value.isa[List[Float64]]():
        render_reply(interp, reply)
        return
    if command in [
        "nodeDisp",
        "nodeVel",
        "nodeAccel",
        "nodeReaction",
        "nodeUnbalance",
        "nodeResponse",
        "eleForce",
        "eleDynamicalForce",
        "eleResponse",
        "localForce",
        "nodeEigenvector",
        "nodeCoord",
        "nodeMass",
        "nodePressure",
        "getParamValue",
        "getLoadFactor",
        "sensNodeDisp",
        "sensNodeVel",
        "sensNodeAccel",
        "sensNodePressure",
        "sensLambda",
    ]:
        render_reply(interp, reply, "%35.20f", "", round_trip_width=35)
    elif command == "eigen":
        render_reply(interp, reply, "%35.20f", "", round_trip_width=35, suffix="  ")
    elif (
        command
        in [
            "basicForce",
            "basicDeformation",
            "basicStiffness",
            "sectionStiffness",
            "sectionFlexibility",
        ]
        and reply.value.isa[List[Float64]]()
    ):
        render_reply(interp, reply, "%12.8f", "", round_trip_width=12, suffix=" ")
    elif command in ["sectionForce", "sectionDeformation", "sensSectionForce"]:
        render_reply(interp, reply, "%12.8g", "", round_trip_width=12)
    elif command in ["testNorm", "testNorms"]:
        render_reply(interp, reply, "%35.20e", "", round_trip_width=35)
    elif command in ["solveCPU", "accelCPU", "totalCPU"]:
        render_reply(interp, reply, "%f", "", round_trip_width=1)
    elif (
        command in ["sectionLocation", "sectionWeight", "sectionDisplacement"]
        and reply.value.isa[List[Float64]]()
    ):
        render_load_data(interp, reply)
    else:
        render_reply(interp, reply)


def render_load_data(interp: Raw, reply: Reply) raises:
    ref values = reply.value[List[Float64]]
    result(
        interp,
        value_list(interp, values, 0, len(values), "%35.20f", "", round_trip_width=35, suffix=" "),
    )


def render_tester_result(interp: Raw, reply: Reply) raises:
    if reply.value.isa[List[Float64]]():
        ref numbers = reply.value[List[Float64]]
        result(interp, value_list(interp, numbers, 0, len(numbers), "%.10e") + " ")
    else:
        render_reply(interp, reply, "%.10e")


def set_default_units[A: CommandArgs](interp: Raw, args: A) raises:
    var units = default_units(args, False)
    ref fields = units.value[List[String]]
    for i in range(0, len(fields), 2):
        if eval(interp, "set " + fields[i] + " " + fields[i + 1]) != 0:
            raise Error(result_string(interp))
    if eval(interp, "set PI") != 0:
        raise Error(result_string(interp))
