from std.ffi import OwnedDLHandle, external_call
from std.sys.defines import get_defined_string
from sections.nd_fiber import SectionVector

comptime _LINKED_TCL = get_defined_string["STRUT_LINKED_TCL", "0"]() == "1"


def _tcl_call[
    name: StaticString, result: RegisterPassable, *arg_types: AnyType
](lib: Optional[OwnedDLHandle], *args: *arg_types) -> result:
    comptime if _LINKED_TCL:
        return external_call[name, result](*args)
    else:
        return lib.value().call[name, result](*args)


def hinge_number(value: Float64) -> String:
    var buffer = Array[UInt8, 64](fill=0)
    var spec = String("%.6e")
    var n = external_call["strfromd", Int32](
        Pointer(to=buffer[0]), UInt(64), spec.as_c_string_span().ptr(), value
    )
    return String(unsafe_from_utf8=Span(unsafe_ptr=Pointer(to=buffer[0]), length=Int(n)))


def hinge_value(var expression: String, force: SectionVector, axis: Int) raises -> Float64:
    # ASDCoupledHinge3D replaces placeholders to six decimal places in scientific notation.
    var keys = ["__N__", "__My__", "__Mz__", "__Vy__", "__Vz__"]
    for i in range(5):
        var key = keys[i]
        if key in expression:
            expression = expression.replace(key, hinge_number(force[i]))
    if "__M__" in expression:
        expression = expression.replace("__M__", hinge_number(force[1 + axis]))
    if "__V__" in expression:
        expression = expression.replace("__V__", hinge_number(force[4 - axis]))
    comptime if get_defined_string["STRUT_WITH_TCL", "1"]() == "0":
        # A solver worker cannot evaluate Python expressions through CPython's GIL.
        raise Error(
            "ASDCoupledHinge3D expressions require the Tcl CLI. Use numeric hinge properties."
        )
    else:
        # Standalone Mojo callers can import solver modules without linking Tcl.
        var lib: Optional[OwnedDLHandle] = None
        comptime if not _LINKED_TCL:
            lib = Optional(OwnedDLHandle("libtcl9.0.so"))
        comptime Raw = Pointer[UInt8, MutUntrackedOrigin]
        var parent = _tcl_call["Tcl_CreateInterp", Raw](lib)
        var name = String("section")
        var interp = _tcl_call["Tcl_CreateChild", Optional[Raw]](
            lib, parent, name.as_c_string_span().ptr(), Int32(1)
        )
        if not interp:
            _tcl_call["Tcl_DeleteInterp", NoneType](lib, parent)
            raise Error("could not initialize the hinge expression interpreter")
        var value = 0.0
        var code = _tcl_call["Tcl_ExprDouble", Int32](
            lib, interp.value(), expression.as_c_string_span().ptr(), Pointer(to=value)
        )
        _tcl_call["Tcl_DeleteInterp", NoneType](lib, parent)
        if code != 0:
            raise Error("invalid ASDCoupledHinge3D expression " + expression)
        return value
