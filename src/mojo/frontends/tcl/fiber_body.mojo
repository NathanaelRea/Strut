from frontends.opensees.commands.sections import add_fiber_args
from std.ffi import external_call
from engine_api.builder.sections_state import FiberSectionState
from frontends.opensees.args import expect, require
from .arguments import TclArgs, Raw, eval, result, result_string


def fiber_context(interp: Raw) -> Int:
    var key = String("strut_fiber_section")
    return external_call["Tcl_GetAssocData", Int](interp, key.as_c_string_span().ptr(), Int(0))


def read_fiber_body(interp: Raw, body: String) raises -> FiberSectionState:
    require(fiber_context(interp) == 0, "nested fiber section body")
    var fibers = FiberSectionState()
    var key = String("strut_fiber_section")
    var context = Raw(unsafe_from_address=Int(Pointer(to=fibers)))
    external_call["Tcl_SetAssocData", NoneType](
        interp, key.as_c_string_span().ptr(), Int(0), context
    )
    var code = eval(interp, body)
    external_call["Tcl_DeleteAssocData", NoneType](interp, key.as_c_string_span().ptr())
    expect(code == 0, result_string(interp))
    result(interp, "")
    return fibers^


def handle_fiber_body_command(args: TclArgs, command: String) raises:
    var context = fiber_context(args.interp)
    expect(context != 0, command + " is only supported inside a Fiber section")
    var pending = Raw(unsafe_from_address=context).unsafe_bitcast[FiberSectionState]()
    add_fiber_args(pending[], command, args.count(), args)
