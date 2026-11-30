from std.sys import argv
from std.ffi import external_call
from frontends.tcl.session import run_tcl_session_script


def main():
    var args = argv()
    try:
        run_tcl_session_script(String(args[1]), String(args[2]), String(args[3]))
    except error:
        var reason = String(error)
        print(reason)
        external_call["exit", NoneType](Int32(78 if reason.startswith("unsupported: ") else 1))
