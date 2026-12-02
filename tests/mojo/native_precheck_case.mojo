from json_native import parse_json_native
from solver.run_case.precheck import precheck_case_input_native
from std.sys import argv


def main() raises:
    var args = argv()
    var doc = parse_json_native(String(args[1]))
    precheck_case_input_native(doc, String(args[2]) == "1")
