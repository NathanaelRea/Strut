from frontends.opensees.reply import Reply, EmptyReply
from .arguments import Raw, eval, result, result_string


def value_list(
    interp: Raw, values: List[Float64], start: Int, count: Int, format_spec: String
) raises -> String:
    var text = String()
    for i in range(count):
        if eval(interp, "format " + format_spec + " " + String(values[start + i])) != 0:
            raise Error(result_string(interp))
        if i > 0:
            text += " "
        text += result_string(interp)
    return text^


def render_reply(interp: Raw, reply: Reply, format_spec: String = "") raises:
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
    elif value.isa[List[Float64]]():
        ref numbers = value[List[Float64]]
        if format_spec == "":
            var fields: List[String] = []
            for number in numbers:
                fields.append(String(number))
            result(interp, String(" ").join(fields))
        else:
            result(interp, value_list(interp, numbers, 0, len(numbers), format_spec))
    elif value.isa[List[Int]]():
        var fields: List[String] = []
        for number in value[List[Int]]:
            fields.append(String(number))
        result(interp, String(" ").join(fields))
    else:
        result(interp, String(" ").join(value[List[String]]))
