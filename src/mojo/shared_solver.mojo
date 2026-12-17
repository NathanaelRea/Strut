"""C and CPython entry points for the packaged solver."""

from std.ffi import external_call
from std.runtime import initialize_runtime
from std.python._cpython import PyObjectPtr

from python_module import init_python_module
from strut import invoke_cli


@export
def PyInit__native() abi("C") -> PyObjectPtr:
    return init_python_module()


@export
def strut_main(
    argc: Int32, argv: Pointer[Pointer[UInt8, MutUntrackedOrigin], MutUntrackedOrigin]
) abi("C") -> Int32:
    initialize_runtime()
    var args = List[String](capacity=Int(argc))
    for i in range(Int(argc)):
        var arg = argv[unsafe_offset=i]
        var length = external_call["strlen", UInt](arg)
        args.append(String(unsafe_from_utf8=Span(unsafe_ptr=arg, length=Int(length))))
    invoke_cli(args)
    return 0
