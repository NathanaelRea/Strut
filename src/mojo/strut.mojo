from std.sys.defines import get_defined_string
from engine_api.debug import dump_case_input
from solver.run_case.input_types import parse_case_input_native_from_source

from std.os import abort
from std.pathlib import Path
from std.sys.arg import argv
from std.time import perf_counter_ns

from json_native import JsonValueTag
from frontends.tcl import TclCaseResult, check_tcl, load_tcl_case_result
from frontends.opensees.commands.recorders import output_stem
from frontends.tcl.session import run_tcl_session_script
from std.ffi import external_call
from strut_gpu import require_gpu_backend
from engine_api import submit_case, run_session_stdio, CaseInput
from solver.run_case.precheck import precheck_case_input_native, precheck_typed_case
from std.os.path import dirname, realpath
from solver.run_case.session import SessionProtocol
from solver.run_case.input_types import _json_get_string
from strut_io import (
    arg_value,
    load_case_document,
    load_json_native,
    NativeCaseDocument,
    CaseSourceInfo,
    parse_args,
)


def main() raises:
    var args = argv()
    comptime if get_defined_string["STRUT_WITH_TCL", "1"]() == "1":
        if len(args) == 2 and args[1] == "--check-tcl":
            check_tcl()
            return
    if len(args) == 2 and args[1] == "--check-gpu":
        require_gpu_backend()
        return
    var (
        input_path,
        input_bin_path,
        write_input_bin_path,
        output_path,
        batch_path,
        profile_path,
        compute_only,
        session,
        backend,
        explain_backend,
    ) = parse_args()
    var dump_path = arg_value(args, "--dump-case-input")
    var recorder_path = arg_value(args, "--dump-recorders")
    var case_json_path = arg_value(args, "--emit-case-json")
    var tcl_path = arg_value(args, "--input-tcl")
    var interactive_path = arg_value(args, "--interactive-tcl")
    if len(args) > 1:
        var first = String(args[1])
        if not first.startswith("-") and first.lower().endswith(".tcl"):
            if (
                tcl_path != ""
                or interactive_path != ""
                or input_path != ""
                or input_bin_path != ""
                or write_input_bin_path != ""
                or batch_path != ""
                or session
            ):
                abort("a positional Tcl script cannot be combined with other input modes")
            tcl_path = first^
            if (
                output_path == ""
                and dump_path == ""
                and recorder_path == ""
                and case_json_path == ""
            ):
                output_path = output_stem(tcl_path)

    if session and (batch_path != "" or compute_only or profile_path != ""):
        abort("--session does not support batch, profiling or compute-only")
    if session and input_path == "" and input_bin_path == "":
        if output_path != "" or write_input_bin_path != "":
            abort("session outputs are set by each open command")
        run_session_stdio(backend, explain_backend)
        return
    if batch_path != "":
        var batch = load_json_native(batch_path)
        var cases = batch.object_find(batch.root_index, "cases")
        if cases < 0:
            return
        if batch.node_tag(cases) != JsonValueTag.Array:
            abort("batch cases must be an array")
        for i in range(batch.node_len(cases)):
            var entry = batch.array_item(cases, i)
            var entry_input = _json_get_string(batch, entry, "input", "")
            var entry_input_bin = _json_get_string(batch, entry, "input_bin", "")
            var entry_output = _json_get_string(batch, entry, "output", "")
            var entry_profile = _json_get_string(batch, entry, "profile", "")
            if (entry_input == "" and entry_input_bin == "") or entry_output == "":
                abort("batch entry missing input/output")
            var t_case_start = Int(perf_counter_ns())
            var loaded = load_case_document(entry_input, entry_input_bin, "")
            var case_load_us = (Int(perf_counter_ns()) - t_case_start) // 1000
            precheck_case_input_native(loaded.doc, not compute_only)
            var input = parse_case_input_native_from_source(
                loaded.doc, loaded.source_info, not compute_only
            )
            precheck_typed_case(input, not compute_only)
            submit_case(
                input^,
                loaded.source_info,
                entry_output,
                entry_profile,
                case_load_us,
                backend,
                explain_backend,
            )
            var elapsed_us = (Int(perf_counter_ns()) - t_case_start) // 1000
            (Path(entry_output) / "case_time_us.txt").write_text(String(elapsed_us) + "\n")
        return

    if interactive_path != "":
        comptime if get_defined_string["STRUT_WITH_TCL", "1"]() == "1":
            try:
                if output_path == "":
                    raise Error("--interactive-tcl requires --output")
                if backend == "gpu":
                    raise Error("unsupported: GPU backend for interactive Tcl")
                if profile_path != "" or arg_value(args, "--dump-case-input") != "":
                    raise Error("unsupported: profiling or input dump for interactive Tcl")
                var exit_code = run_tcl_session_script(
                    interactive_path, output_path, arg_value(args, "--replay-mode"), compute_only
                )
                finish_tcl_exit(exit_code)
            except error:
                report_tcl_error(String(error))
            return
        else:
            report_tcl_error("unsupported: this Strut binary was built without Tcl support")
            return

    if (recorder_path != "" or case_json_path != "") and tcl_path == "":
        abort("--dump-recorders and --emit-case-json require --input-tcl")
    if output_path == "" and dump_path == "" and recorder_path == "" and case_json_path == "":
        if write_input_bin_path != "":
            _ = load_case_document(input_path, input_bin_path, write_input_bin_path)
            return
        abort(
            "usage: strut (<script.tcl> | --input <case.json> | --input-bin <case.bin> |"
            " --input-tcl <script.tcl> | --interactive-tcl <script.tcl>) --output <dir> [--batch"
            " <manifest.json>] [--profile <speedscope.json>] [--compute-only] [--write-input-bin"
            " <case.bin>] [--session] [--backend cpu|gpu|auto] [--explain-backend]"
            " [--dump-case-input <file>] [--dump-recorders <file>] [--emit-case-json <file>]"
        )
    var t_load_start = Int(perf_counter_ns())
    var loaded: NativeCaseDocument
    if tcl_path != "":
        comptime if get_defined_string["STRUT_WITH_TCL", "1"]() == "1":
            var outcome: TclCaseResult
            var source = realpath(tcl_path)
            try:
                outcome = load_tcl_case_result(source, compute_only, recorder_path, case_json_path)
            except error:
                report_tcl_error(String(error))
                return
            var exit_code = outcome.exit_code
            var input = CaseInput()
            swap(input, outcome.input)
            if len(input.stages) == 0:
                # Model queries and standalone testers finish within the Tcl interpreter.
                if dump_path != "":
                    Path(dump_path).write_text(dump_case_input(input))
                finish_tcl_exit(exit_code)
                return
            precheck_typed_case(input, not compute_only)
            if dump_path != "":
                Path(dump_path).write_text(dump_case_input(input))
            if output_path == "":
                finish_tcl_exit(exit_code)
                return
            var load_us = (Int(perf_counter_ns()) - t_load_start) // 1000
            submit_case(
                input^,
                CaseSourceInfo(source, dirname(source)),
                output_path,
                profile_path,
                load_us,
                backend,
                explain_backend,
            )
            finish_tcl_exit(exit_code)
            return
        else:
            abort("this Strut binary was built without Tcl support")
    if input_path == "-":
        if session or input_bin_path != "" or write_input_bin_path != "":
            abort("stdin input does not support session or cache options")
        var protocol = SessionProtocol(True)
        var line = protocol.read_line()
        if line == "":
            abort("missing JSON input on stdin")
        loaded = NativeCaseDocument()
        loaded.doc = protocol.decode(line)
    else:
        loaded = load_case_document(input_path, input_bin_path, write_input_bin_path)
    var case_load_us = (Int(perf_counter_ns()) - t_load_start) // 1000
    precheck_case_input_native(loaded.doc, not compute_only)
    var input = parse_case_input_native_from_source(
        loaded.doc, loaded.source_info, not compute_only
    )
    precheck_typed_case(input, not compute_only)
    if dump_path != "":
        Path(dump_path).write_text(dump_case_input(input))
        if output_path == "":
            return
    submit_case(
        input^,
        loaded.source_info,
        output_path,
        profile_path,
        case_load_us,
        backend,
        explain_backend,
        session,
    )


def finish_tcl_exit(code: Int):
    if code != 0:
        external_call["exit", NoneType](Int32(code))


def report_tcl_error(reason: String):
    var detail = String(reason[byte=13:]) if reason.startswith("unsupported: ") else reason
    var message = String("native Tcl error: ") + detail + "\n"
    var bytes = message.as_c_string_span()
    _ = external_call["write", Int](Int32(2), bytes.ptr(), message.byte_length())
    external_call["exit", NoneType](Int32(1))
