"""CPython entry point for the Tcl-free OpenSees command session."""

from std.ffi import _Global
from std.runtime import initialize_runtime
from std.python import Python, PythonObject
from std.python._cpython import (
    CPython,
    PyObjectPtr,
    Py_ssize_t,
    Py_TPFLAGS_LIST_SUBCLASS,
    Py_TPFLAGS_TUPLE_SUBCLASS,
    Py_TPFLAGS_UNICODE_SUBCLASS,
)
from std.python.bindings import PythonModuleBuilder, raise_python_exception

from frontends.opensees.reply import Reply, ModalDictionary
from frontends.python.session import PythonSession
from frontends.opensees.value_args import CommandValue, ValueArgs


def new_session() -> PythonSession:
    return PythonSession()


# CPython holds the GIL during dispatch. Convert arguments before taking a
# reference to the session because numeric protocols can run Python code.
comptime session_global = _Global[
    StorageType=PythonSession, name="StrutOpenSeesPySession", init_fn=new_session
]


def python_string(cpy: CPython, obj: PythonObject) raises -> String:
    # Read the pointer before forming a span. CPython returns NULL for lone
    # surrogates and can leave the length untouched.
    var size = Py_ssize_t(0)
    var bytes = cpy._PyUnicode_AsUTF8AndSize(
        obj._obj_ptr, Pointer(to=size).unsafe_origin_cast[MutUntrackedOrigin]()
    )
    if not bytes:
        cpy.PyErr_Clear()
        raise Error("expected a string encodable as UTF-8")
    return String(
        StringSpan(
            unsafe_from_utf8=Span(
                unsafe_ptr=bytes.unsafe_value().unsafe_bitcast[Byte](), length=Int(size)
            )
        )
    )


def box(cpy: CPython, obj: PythonObject, depth: Int) raises -> CommandValue:
    var ptr = obj._obj_ptr
    if cpy.PyLong_Check(ptr):
        return CommandValue(Int(Python.py_long_as_ssize_t(obj)))
    var kind = cpy.Py_TYPE(ptr)
    if cpy.PyType_HasFeature(kind, Py_TPFLAGS_UNICODE_SUBCLASS):
        return CommandValue(python_string(cpy, obj))
    if cpy.PyFloat_Check(ptr):
        return CommandValue(Float64(cpy.PyFloat_AsDouble(ptr)))
    var is_list = Bool(cpy.PyType_HasFeature(kind, Py_TPFLAGS_LIST_SUBCLASS))
    if is_list or cpy.PyType_HasFeature(kind, Py_TPFLAGS_TUPLE_SUBCLASS):
        if depth >= 64:
            raise Error("argument list is nested too deeply")
        var items = List[CommandValue](capacity=len(obj))
        for i in range(len(obj)):
            var item = cpy.PyList_GetItem(ptr, i) if is_list else cpy.PyTuple_GetItem(ptr, i)
            if not item:
                cpy.PyErr_Clear()
                raise Error("argument list changed during conversion")
            items.append(box(cpy, PythonObject(from_borrowed=item), depth + 1))
        return CommandValue(items^)
    if cpy.PyObject_HasAttrString(ptr, "__index__"):
        var index = obj.__getattr__("__index__")()
        return CommandValue(Int(Python.py_long_as_ssize_t(index)))
    if cpy.PyObject_HasAttrString(ptr, "__float__"):
        var scalar = cpy.PyFloat_AsDouble(ptr)
        if scalar == -1.0 and cpy.PyErr_Occurred():
            var error = cpy.PyErr_Fetch()
            raise Error(python_string(cpy, Python.str(PythonObject(from_owned=error))))
        return CommandValue(Float64(scalar))
    raise Error("expected an integer, number, string, list or tuple")


def to_python(reply: Reply) raises -> PythonObject:
    ref value = reply.value
    if value.isa[Int]():
        return PythonObject(value[Int])
    if value.isa[Float64]():
        return PythonObject(value[Float64])
    if value.isa[String]():
        return PythonObject(value[String].copy())
    if value.isa[ModalDictionary]():
        var py = Python()
        ref cpy = py.cpython()
        var dictionary = PythonObject(from_owned=cpy.PyDict_New())
        for i in range(len(value[ModalDictionary].entries)):
            ref entry = value[ModalDictionary].entries[i]
            var name = PythonObject(entry[0].copy())
            var items: List[PythonObject] = []
            for number in entry[1]:
                items.append(PythonObject(number))
            var column = Python.list(items)
            if cpy.PyDict_SetItem(dictionary._obj_ptr, name._obj_ptr, column._obj_ptr) != 0:
                raise Error("could not construct modal properties result")
        return dictionary^
    var items: List[PythonObject] = []
    if value.isa[List[Float64]]():
        for item in value[List[Float64]]:
            items.append(PythonObject(item))
    elif value.isa[List[Int]]():
        for item in value[List[Int]]:
            items.append(PythonObject(item))
    elif value.isa[List[String]]():
        for item in value[List[String]]:
            items.append(PythonObject(item.copy()))
    else:
        return PythonObject()
    return Python.list(items)


def call(name: PythonObject, args: PythonObject) raises -> PythonObject:
    var py = Python()
    ref cpy = py.cpython()
    if not cpy.PyType_HasFeature(cpy.Py_TYPE(name._obj_ptr), Py_TPFLAGS_UNICODE_SUBCLASS):
        raise Error("expected a command name")
    if not cpy.PyType_HasFeature(cpy.Py_TYPE(args._obj_ptr), Py_TPFLAGS_TUPLE_SUBCLASS):
        raise Error("expected a tuple of command arguments")
    var command = python_string(cpy, name)
    var n = len(args)
    var values = List[CommandValue](capacity=n + 1)
    values.append(CommandValue(command.copy()))
    for i in range(n):
        var item = PythonObject(from_borrowed=cpy.PyTuple_GetItem(args._obj_ptr, i))
        values.append(box(cpy, item, 0))

    var session = session_global.get_or_create_ptr()
    return to_python(session[].dispatch(command, ValueArgs(values^)))


def close() raises:
    var session = session_global.get_or_create_ptr()
    session[].close()


@export
def PyInit__native() abi("C") -> PyObjectPtr:
    return init_python_module()


def init_python_module() -> PyObjectPtr:
    initialize_runtime()
    try:
        var module = PythonModuleBuilder("_native")
        module.def_function[call]("call")
        module.def_function[close]("close")
        return module.finalize().steal_data()
    except e:
        return raise_python_exception(e)
