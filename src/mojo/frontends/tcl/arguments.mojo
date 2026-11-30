from std.ffi import external_call
from std.os import getenv
from std.sys.defines import get_defined_string

comptime Raw = Pointer[UInt8, MutUntrackedOrigin]
comptime Words = Pointer[Raw, MutUntrackedOrigin]
comptime Command = def(Raw, Raw, Int32, Words) thin -> Int32


def tcl_string(value: Raw) -> String:
    return String(
        unsafe_from_utf8=Span(unsafe_ptr=value, length=external_call["strlen", Int](value))
    )


def word(words: Words, index: Int) -> String:
    return tcl_string(external_call["Tcl_GetString", Raw](words[unsafe_offset=index]))


def result_string(interp: Raw) -> String:
    var obj = external_call["Tcl_GetObjResult", Raw](interp)
    return tcl_string(external_call["Tcl_GetString", Raw](obj))


def result(interp: Raw, var value: String):
    var bytes = value.as_c_string_span()
    var obj = external_call["Tcl_NewStringObj", Raw](bytes.ptr(), value.byte_length())
    external_call["Tcl_SetObjResult", NoneType](interp, obj)


def eval(interp: Raw, var script: String) -> Int32:
    var bytes = script.as_c_string_span()
    return external_call["Tcl_EvalEx", Int32](
        interp, bytes.ptr(), Int32(script.byte_length()), Int32(0)
    )


def register(interp: Raw, var name: String, handler: Command, context: Raw):
    var bytes = name.as_c_string_span()
    _ = external_call["Tcl_CreateObjCommand", Raw](interp, bytes.ptr(), handler, context, Int(0))


def create_interpreter() raises -> Raw:
    var library = get_defined_string["STRUT_TCL_LIBRARY", ""]()
    if getenv("TCL_LIBRARY") == "" and library != "":
        var name = String("TCL_LIBRARY")
        var path = String(library)
        _ = external_call["setenv", Int32](
            name.as_c_string_span().ptr(), path.as_c_string_span().ptr(), Int32(0)
        )
    var executable = String("strut")
    external_call["Tcl_FindExecutable", NoneType](executable.as_c_string_span().ptr())
    var interp = external_call["Tcl_CreateInterp", Raw]()
    if external_call["Tcl_Init", Int32](interp) != 0:
        var message = result_string(interp)
        external_call["Tcl_DeleteInterp", NoneType](interp)
        raise Error(message)
    return interp


def integer(interp: Raw, words: Words, i: Int) raises -> Int:
    var value: Int32 = 0
    if (
        external_call["Tcl_GetIntFromObj", Int32](interp, words[unsafe_offset=i], Pointer(to=value))
        != 0
    ):
        raise Error(result_string(interp))
    return Int(value)


def number(interp: Raw, words: Words, i: Int) raises -> Float64:
    var value: Float64 = 0
    if (
        external_call["Tcl_GetDoubleFromObj", Int32](
            interp, words[unsafe_offset=i], Pointer(to=value)
        )
        != 0
    ):
        raise Error(result_string(interp))
    return value


def require(supported: Bool, form: String = "arguments or command order") raises:
    if not supported:
        raise Error("unsupported " + form)


def expect(valid: Bool, usage: String) raises:
    if not valid:
        raise Error(usage)


def flag(words: Words, count: Int, index: Int, name: String) -> Bool:
    return index < count and word(words, index) == name


def doubles(interp: Raw, words: Words, start: Int, stop: Int) raises -> List[Float64]:
    var values: List[Float64] = []
    for index in range(start, stop):
        values.append(number(interp, words, index))
    return values^


def integers(interp: Raw, words: Words, start: Int, stop: Int) raises -> List[Int]:
    var values: List[Int] = []
    for index in range(start, stop):
        values.append(integer(interp, words, index))
    return values^


def list_words(interp: Raw, words: Words, index: Int) raises -> List[String]:
    var count: Int = 0
    var items = Words()
    if (
        external_call["Tcl_ListObjGetElements", Int32](
            interp, words[unsafe_offset=index], Pointer(to=count), Pointer(to=items)
        )
        != 0
    ):
        raise Error(result_string(interp))
    var values: List[String] = []
    for i in range(count):
        values.append(word(items, i))
    return values^


def optional_integer(interp: Raw, words: Words, count: Int, index: Int, default: Int) raises -> Int:
    return integer(interp, words, index) if index < count else default


def optional_number(
    interp: Raw, words: Words, count: Int, index: Int, default: Float64
) raises -> Float64:
    return number(interp, words, index) if index < count else default


def number_option(
    interp: Raw, words: Words, count: Int, index: Int, name: String
) raises -> Float64:
    expect(flag(words, count, index, name) and index + 1 < count, name + " expects a numeric value")
    return number(interp, words, index + 1)


def list_items(interp: Raw, words: Words, index: Int) raises -> Tuple[Int, Words]:
    var count: Int = 0
    var items = words
    if (
        external_call["Tcl_ListObjGetElements", Int32](
            interp, words[unsafe_offset=index], Pointer(to=count), Pointer(to=items)
        )
        != 0
    ):
        raise Error(result_string(interp))
    return (count, items)
