from std.ffi import OwnedDLHandle, external_call
from std.sys.defines import get_defined_string
from std.pathlib import Path
from std.os.path import dirname
from sections.nd_fiber import SectionVector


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
        from std.python import Python

        var builtins = Python.import_module("builtins")
        var scope = builtins.vars(Python.import_module("__main__"))
        var py = Python()
        ref cpy = py.cpython()
        var result = builtins.eval(expression, scope, scope)
        if not cpy.PyFloat_Check(result._obj_ptr) and not cpy.PyLong_Check(result._obj_ptr):
            raise Error("ASDCoupledHinge3D expression requires a numeric result")
        return Float64(cpy.PyFloat_AsDouble(result._obj_ptr))
    else:
        # The Python-enabled build evaluates Python expressions. CLI and
        # standalone Mojo consumers use the same Tcl evaluator as the reference.
        comptime Raw = Pointer[UInt8, MutUntrackedOrigin]
        var bundled = get_defined_string["STRUT_TCL_LIBRARY", ""]()
        var path = String(Path(dirname(bundled)) / "libtcl9.0.so") if bundled != "" else String(
            "libtcl9.0.so"
        )
        var lib = OwnedDLHandle(path)
        var parent = lib.call["Tcl_CreateInterp", Raw]()
        var name = String("section")
        var interp = lib.call["Tcl_CreateChild", Optional[Raw]](
            parent, name.as_c_string_span().ptr(), Int32(1)
        )
        if not interp:
            lib.call["Tcl_DeleteInterp", NoneType](parent)
            raise Error("could not initialize the hinge expression interpreter")
        var value = 0.0
        var code = lib.call["Tcl_ExprDouble", Int32](
            interp.value(), expression.as_c_string_span().ptr(), Pointer(to=value)
        )
        lib.call["Tcl_DeleteInterp", NoneType](parent)
        if code != 0:
            raise Error("invalid ASDCoupledHinge3D expression " + expression)
        return value
