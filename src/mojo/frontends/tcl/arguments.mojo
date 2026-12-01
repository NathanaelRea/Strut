from frontends.opensees.args import CommandArgs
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


@fieldwise_init
struct TclArgs(CommandArgs, ImplicitlyCopyable):
    var interp: Raw
    var words: Words
    var size: Int

    def count(self) -> Int:
        return self.size

    def word(self, i: Int) -> String:
        return word(self.words, i)

    def token(self, i: Int) -> String:
        return self.word(i)

    def integer(self, i: Int) raises -> Int:
        return integer(self.interp, self.words, i)

    def number(self, i: Int) raises -> Float64:
        return number(self.interp, self.words, i)

    def list(self, i: Int) raises -> Self:
        var (count, items) = list_items(self.interp, self.words, i)
        return Self(self.interp, items, count)

    def integer_token(self, i: Int) raises -> Int:
        return Int(self.word(i))

    def number_token(self, i: Int) raises -> Float64:
        return Float64(self.word(i))
