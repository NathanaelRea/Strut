from frontends.opensees.args import CommandArgs
from frontends.opensees.commands.units import default_units
from std.math import isinf, isnan
from std.memory import bitcast

from frontends.opensees.reply import Reply, EmptyReply, ModalDictionary
from .arguments import Raw, eval, result, result_string


def value_list(
    interp: Raw,
    values: List[Float64],
    start: Int,
    count: Int,
    format_spec: String,
    separator: String = " ",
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
            continue
        if eval(interp, "format " + format_spec + " " + String(number)) != 0:
            raise Error(result_string(interp))
        text += result_string(interp)
    return text^


def render_reply(
    interp: Raw, reply: Reply, format_spec: String = "", separator: String = " "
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
            result(interp, String(number))
        else:
            result(interp, value_list(interp, [number], 0, 1, format_spec))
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
            result(interp, value_list(interp, numbers, 0, len(numbers), format_spec, separator))
    elif value.isa[List[Int]]():
        var fields: List[String] = []
        for number in value[List[Int]]:
            fields.append(String(number))
        result(interp, String(" ").join(fields))
    else:
        result(interp, String(" ").join(value[List[String]]))


def render_load_data(interp: Raw, reply: Reply) raises:
    ref values = reply.value[List[Float64]]
    var text = value_list(interp, values, 0, len(values), "%35.20f")
    result(interp, text + " " if len(values) else "")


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
