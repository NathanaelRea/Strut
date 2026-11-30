from frontends.tcl import load_tcl_case
from solver.run_case.input_types import CaseInput, parse_case_input_native_from_source
from strut_io import case_source_from_path, load_json_native


def load_micro_case(path: String) raises -> CaseInput:
    if path.lower().endswith(".tcl"):
        return load_tcl_case(path, True)
    return parse_case_input_native_from_source(load_json_native(path), case_source_from_path(path))
