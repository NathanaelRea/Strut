from std.ffi import OwnedDLHandle, external_call, _Global
from std.sys.defines import get_defined_string
from sections.nd_fiber import SectionVector

comptime _LINKED_TCL = get_defined_string["STRUT_LINKED_TCL", "0"]() == "1"
comptime _WITH_TCL = get_defined_string["STRUT_WITH_TCL", "1"]() == "1"
comptime _SHARED_SOLVER = get_defined_string["STRUT_SHARED_SOLVER", "0"]() == "1"


def _cli_disabled() -> Bool:
    return False


comptime _cli_enabled = _Global[
    StorageType=Bool, name="StrutHingeTclEnabled", init_fn=_cli_disabled
]


def enable_cli_hinge_expressions() raises:
    _cli_enabled.get_or_create_ptr()[] = True


comptime _Raw = Pointer[UInt8, MutUntrackedOrigin]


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


def hinge_text(var expression: String, force: SectionVector, axis: Int) -> String:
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
    return expression^


def reuses_interpreter(expression: String) -> Bool:
    """Whether `expression` may run in an interpreter that earlier expressions used.

    A new safe interpreter holds no user variables or procedures. An expression changes
    the interpreter only by running a command, which needs `[`, or by calling `rand()` or
    `srand()`, which advance its random-number state. Any other expression reads nothing
    an earlier one can change, so it gives the same value in a reused interpreter as in a
    new one. A failed expression also sets `errorInfo`, so the evaluator drops its
    interpreter after a failure.
    """
    return "[" not in expression and "rand" not in expression


def _thread() -> UInt:
    return external_call["pthread_self", UInt]()


struct HingeExpressionEvaluator(Movable):
    """Evaluates ASDCoupledHinge3D expressions with `Tcl_ExprDouble` in a safe child interpreter.

    Creating and deleting an interpreter costs far more than evaluating an expression, so the
    evaluator keeps one parent and safe child for every expression `reuses_interpreter`
    accepts. It creates them at the first such expression and deletes them when it is
    destroyed. Every other expression runs in a new pair, deleted at once, as before.

    Owners: `CoupledSectionCache` holds one for all hinges of a domain, and `SectionTester`
    one for its section. Tcl allows an interpreter only on the thread that created it.
    Each owner runs on one thread: a domain's commits run in a serial loop on the thread
    that runs the case (the session worker for live Tcl), and that thread also destroys the
    domain; the tester runs on the Tcl thread.
    """

    var lib: Optional[OwnedDLHandle]
    var parent: Optional[_Raw]
    var child: Optional[_Raw]
    # The thread that created `parent`, checked in bounds-checked builds.
    var owner: UInt

    def __init__(out self):
        self.lib = None
        self.parent = None
        self.child = None
        self.owner = 0

    def __deinit__(deinit self):
        if self.parent:
            debug_assert[assert_mode="safe"](
                self.owner == _thread(), "hinge interpreter deleted on another thread"
            )
            _tcl_call["Tcl_DeleteInterp", NoneType](self.lib, self.parent.value())

    def value(mut self, var expression: String) raises -> Float64:
        comptime if not _WITH_TCL:
            # A solver worker cannot evaluate Python expressions through CPython's GIL.
            raise Error(
                "ASDCoupledHinge3D expressions require the Tcl CLI. Use numeric hinge properties."
            )
        else:
            comptime if _SHARED_SOLVER:
                if not _cli_enabled.get_or_create_ptr()[]:
                    raise Error(
                        "ASDCoupledHinge3D expressions require the Tcl CLI. Use numeric hinge"
                        " properties."
                    )
            comptime if not _LINKED_TCL:
                # Standalone Mojo callers can import solver modules without linking Tcl.
                if not self.lib:
                    self.lib = Optional(OwnedDLHandle("libtcl9.0.so"))
            var result: Optional[Float64]
            if reuses_interpreter(expression):
                if not self.child:
                    var (parent, child) = self._create()
                    self.parent = parent
                    self.child = child
                    self.owner = _thread()
                debug_assert[assert_mode="safe"](
                    self.owner == _thread(), "hinge interpreter used on another thread"
                )
                result = self._evaluate(self.child.value(), expression)
                if not result:
                    self._delete()
            else:
                var (parent, child) = self._create()
                result = self._evaluate(child, expression)
                _tcl_call["Tcl_DeleteInterp", NoneType](self.lib, parent)
            if not result:
                raise Error("invalid ASDCoupledHinge3D expression " + expression)
            return result.value()

    def _create(self) raises -> Tuple[_Raw, _Raw]:
        var parent = _tcl_call["Tcl_CreateInterp", _Raw](self.lib)
        var name = String("section")
        var child = _tcl_call["Tcl_CreateChild", Optional[_Raw]](
            self.lib, parent, name.as_c_string_span().ptr(), Int32(1)
        )
        if not child:
            _tcl_call["Tcl_DeleteInterp", NoneType](self.lib, parent)
            raise Error("could not initialize the hinge expression interpreter")
        return (parent, child.value())

    def _evaluate(self, interp: _Raw, mut expression: String) -> Optional[Float64]:
        var result = 0.0
        var code = _tcl_call["Tcl_ExprDouble", Int32](
            self.lib, interp, expression.as_c_string_span().ptr(), Pointer(to=result)
        )
        if code != 0:
            return None
        return result

    def _delete(mut self):
        if self.parent:
            _tcl_call["Tcl_DeleteInterp", NoneType](self.lib, self.parent.value())
        self.parent = None
        self.child = None


def hinge_value(var expression: String, force: SectionVector, axis: Int) raises -> Float64:
    # A section definition evaluates each expression once, in an interpreter of its own.
    var evaluator = HingeExpressionEvaluator()
    return evaluator.value(hinge_text(expression^, force, axis))
