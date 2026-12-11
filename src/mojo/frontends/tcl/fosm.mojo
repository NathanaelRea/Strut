from std.ffi import external_call
from frontends.opensees.commands.fosm import FosmHost
from frontends.opensees.session import OpenSeesSession
from .arguments import Raw, eval, result_string


def _tcl_eval(interp: Raw, script: String) raises -> String:
    if eval(interp, script) != 0:
        raise Error(result_string(interp))
    return result_string(interp)


def _set_parameter(interp: Raw, tag: Int, value: Float64) raises:
    _ = _tcl_eval(interp, "updateParameter " + String(tag) + " " + String(value))


def eval_lsf(interp: Raw, var expression: String) raises -> Float64:
    var value: Float64 = 0.0
    var bytes = expression.as_c_string_span()
    if external_call["Tcl_ExprDouble", Int32](interp, bytes.ptr(), Pointer(to=value)) != 0:
        raise Error(result_string(interp))
    return value


def _set_namespace(interp: Raw) raises:
    var array = String("par")
    var tags = _tcl_eval(interp, "getParamTags")
    for token in tags.split(" "):
        if token == "":
            continue
        var text = _tcl_eval(interp, "getParamValue " + token)
        var value = external_call["Tcl_NewDoubleObj", Raw](Float64(String(text.strip())))
        var tag = String(token)
        var entry = external_call["Tcl_SetVar2Ex", Int](
            interp,
            array.as_c_string_span().ptr(),
            Int(tag.as_c_string_span().ptr()),
            value,
            Int32(0),
        )
        if Int(entry) == 0:
            raise Error(result_string(interp))


def _run_evaluator(
    interp: Raw,
    script: String,
    refresh_namespace: Bool,
    session: Optional[Pointer[OpenSeesSession, MutUntrackedOrigin]],
) raises:
    if refresh_namespace:
        _set_namespace(interp)
    _ = _tcl_eval(interp, "reset")
    if script != "":
        _ = _tcl_eval(interp, script)
        if session:
            var owner = session.value()
            var parameters = owner[].builder.analysis_state.node_parameters.copy()
            for tag in parameters.keys():
                var (node, dof, kind) = parameters[tag]
                if kind == "disp" and node in owner[].builder.nodes:
                    var width = owner[].builder.nodes[node].ndf
                    var value = owner[].node_state_component(node, width, 0, dof)
                    owner[].builder.analysis_state.parameter_values[tag] = value
        _set_namespace(interp)


struct TclFosmHost(FosmHost):
    var interp: Raw
    var script: String
    var session: Optional[Pointer[OpenSeesSession, MutUntrackedOrigin]]

    def __init__(
        out self,
        interp: Raw,
        var script: String,
        session: Optional[Pointer[OpenSeesSession, MutUntrackedOrigin]] = None,
    ):
        self.interp = interp
        self.script = script^
        self.session = session

    def set_parameter(mut self, tag: Int, value: Float64) raises:
        _set_parameter(self.interp, tag, value)

    def run_evaluator(mut self) raises:
        _run_evaluator(self.interp, self.script, True, self.session)

    def run_evaluator_preserving_namespace(mut self) raises:
        _run_evaluator(self.interp, self.script, False, self.session)

    def evaluate(mut self, expression: String) raises -> Float64:
        return eval_lsf(self.interp, expression)

    def set_response(
        mut self, name: String, lsf: Int, variable: Optional[Int], value: Float64
    ) raises:
        var tag = String(lsf)
        if variable:
            tag += "," + String(variable.value())
        var obj = external_call["Tcl_NewDoubleObj", Raw](value)
        var label = name.copy()
        var entry = external_call["Tcl_SetVar2Ex", Int](
            self.interp,
            label.as_c_string_span().ptr(),
            Int(tag.as_c_string_span().ptr()),
            obj,
            Int32(0),
        )
        if Int(entry) == 0:
            raise Error(result_string(self.interp))
