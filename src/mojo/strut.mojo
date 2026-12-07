from std.sys.defines import get_defined_string
from engine_api.debug import dump_case_input
from solver.run_case.input_types import parse_case_input_native_from_source

from std.pathlib import Path
from std.sys.arg import argv
from std.time import perf_counter_ns

from json_native import JsonValueTag
from frontends.tcl import (
    TclCaseResult,
    check_tcl,
    evaluate_tcl_case,
    load_tcl_case_result,
)
from frontends.opensees.commands.recorders import output_stem
from frontends.tcl.arguments import Raw
from frontends.tcl.files import (
    TclFileJournal,
    create_file_journal_interp,
    finish_tcl_journal,
    read_file_journal,
)
from frontends.tcl.output_capture import OutputCapture
from frontends.tcl.recorder_metadata import StagedRecorderFiles, activate_staged_recorders
from frontends.tcl.session import run_tcl_session_script
from std.ffi import external_call
from strut_gpu import require_gpu_backend
from solver.analysis_failure import is_analysis_failure
from engine_api import submit_case, run_session_stdio, CaseInput
from solver.run_case.precheck import precheck_case_input_native, precheck_typed_case
from solver.run_case.recorder_sink import RecorderStageCallback, RecorderStageContext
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


def usage() -> String:
    return (
        "Usage: strut <case.tcl|case.json|case.bin> [--output <dir>]\n"
        "       strut --interactive-tcl <script.tcl> [--output <dir>]\n"
        "       strut (--input <case.json> | --input-bin <case.bin> | --input-tcl <script.tcl>)"
        " --output <dir>\n"
        "       strut --batch <manifest.json> | --session | --help | --version\n"
        "\n"
        "Positional Tcl scripts try staged analysis first and switch to live when needed.\n"
        "Options: --backend cpu|gpu|auto, --compute-only, --explain-backend,\n"
        "         --profile <file>, --write-input-bin <file>, --dump-case-input <file>,\n"
        "         --dump-recorders <file>, --emit-case-json <file>"
    )


def main():
    try:
        run_cli()
    except error:
        cli_error(String(error))


def run_cli() raises:
    var args = argv()
    if len(args) == 1:
        cli_error(usage(), 2)
    if len(args) == 2 and (args[1] == "--help" or args[1] == "-h"):
        print(usage())
        return
    if len(args) == 2 and args[1] == "--version":
        print("strut " + get_defined_string["STRUT_VERSION", "development build"]())
        return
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
    var replay_mode = arg_value(args, "--replay-mode")
    var interactive_path = String()
    var positional = String()
    var interactive = False
    var index = 1
    while index < len(args):
        var option = String(args[index])
        if option in ["--session", "--compute-only", "--explain-backend"] or option.startswith(
            "--backend="
        ):
            pass
        elif option == "--interactive-tcl":
            interactive = True
            if (
                positional == ""
                and index + 1 < len(args)
                and not String(args[index + 1]).startswith("-")
            ):
                index += 1
                positional = String(args[index])
        elif option in [
            "--input",
            "--input-bin",
            "--write-input-bin",
            "--output",
            "--batch",
            "--profile",
            "--backend",
            "--dump-case-input",
            "--dump-recorders",
            "--emit-case-json",
            "--input-tcl",
            "--replay-mode",
        ]:
            index += 1
            if index >= len(args) or String(args[index]).startswith("--"):
                raise Error(option + " requires a value")
        elif positional == "" and not option.startswith("-"):
            var filename = option.lower()
            if not (
                filename.endswith(".tcl") or filename.endswith(".json") or filename.endswith(".bin")
            ):
                raise Error("unexpected argument: " + option)
            positional = option
        else:
            raise Error("unexpected argument: " + option)
        index += 1

    if positional != "":
        if (
            tcl_path != ""
            or input_path != ""
            or input_bin_path != ""
            or batch_path != ""
            or session
        ):
            raise Error("a positional input file cannot be combined with other input modes")
        var filename = positional.lower()
        if filename.endswith(".json") or filename.endswith(".bin"):
            if interactive or replay_mode != "":
                raise Error("--interactive-tcl and --replay-mode require a Tcl script")
            if not Path(positional).is_file():
                raise Error("cannot open input file: " + positional)
            if filename.endswith(".json"):
                input_path = positional
            else:
                input_bin_path = positional
        else:
            if write_input_bin_path != "":
                raise Error("--write-input-bin is unavailable for positional Tcl scripts")
            if (
                dump_path != ""
                or recorder_path != ""
                or case_json_path != ""
                or profile_path != ""
                or backend == "gpu"
            ):
                raise Error("use --input-tcl for Tcl input dumps, profiling, or the GPU backend")
            if interactive or replay_mode != "":
                interactive_path = positional
            else:
                tcl_path = positional
        if output_path == "":
            output_path = default_case_output(positional)
    elif interactive:
        raise Error("--interactive-tcl requires a Tcl script")

    if interactive_path != "" and replay_mode not in ["", "live", "domains"]:
        report_tcl_error("replay mode " + replay_mode)
        return

    if interactive_path != "" or tcl_path != "":
        var script = interactive_path if interactive_path != "" else tcl_path
        if not Path(script).is_file():
            raise Error("cannot open Tcl script: " + script)

    if tcl_path != "" and (input_path != "" or input_bin_path != "" or batch_path != "" or session):
        raise Error("--input-tcl cannot be combined with other input modes")
    if batch_path != "" and (input_path != "" or input_bin_path != ""):
        raise Error("--batch cannot be combined with --input or --input-bin")
    if session and (batch_path != "" or compute_only or profile_path != ""):
        raise Error("--session does not support batch, profiling or compute-only")
    if session and input_path == "" and input_bin_path == "":
        if output_path != "" or write_input_bin_path != "":
            raise Error("session outputs are set by each open command")
        run_session_stdio(backend, explain_backend)
        return
    if batch_path != "":
        var batch = load_json_native(batch_path)
        var cases = batch.object_find(batch.root_index, "cases")
        if cases < 0:
            return
        if batch.node_tag(cases) != JsonValueTag.Array:
            raise Error("batch cases must be an array")
        for i in range(batch.node_len(cases)):
            var entry = batch.array_item(cases, i)
            var entry_input = _json_get_string(batch, entry, "input", "")
            var entry_input_bin = _json_get_string(batch, entry, "input_bin", "")
            var entry_output = _json_get_string(batch, entry, "output", "")
            var entry_profile = _json_get_string(batch, entry, "profile", "")
            if (entry_input == "" and entry_input_bin == "") or entry_output == "":
                raise Error("batch entry missing input/output")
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
                var exit_code = run_tcl_session_script(
                    interactive_path, output_path, replay_mode, compute_only
                )
                finish_tcl_exit(exit_code)
            except error:
                report_tcl_error(String(error))
            return
        else:
            report_tcl_error("unsupported: this Strut binary was built without Tcl support")
            return

    if (recorder_path != "" or case_json_path != "") and tcl_path == "":
        raise Error("--dump-recorders and --emit-case-json require --input-tcl")
    if output_path == "" and dump_path == "" and recorder_path == "" and case_json_path == "":
        if write_input_bin_path != "":
            _ = load_case_document(input_path, input_bin_path, write_input_bin_path)
            return
        cli_error(usage(), 2)
    var t_load_start = Int(perf_counter_ns())
    var loaded: NativeCaseDocument
    if tcl_path != "":
        comptime if get_defined_string["STRUT_WITH_TCL", "1"]() == "1":
            if positional != "":
                run_automatic_tcl(
                    realpath(tcl_path), output_path, compute_only, backend, explain_backend
                )
                return
            var outcome: TclCaseResult
            var source = realpath(tcl_path)
            try:
                outcome = load_tcl_case_result(source, compute_only, recorder_path, case_json_path)
            except error:
                report_tcl_error(String(error))
                return
            var exit_code = outcome.exit_code
            if len(outcome.input.stages) == 0:
                # Model queries and standalone testers finish within the Tcl interpreter.
                if dump_path != "":
                    Path(dump_path).write_text(dump_case_input(outcome.input))
                finish_tcl_exit(exit_code)
                return
            precheck_typed_case(outcome.input, not compute_only)
            if dump_path != "":
                Path(dump_path).write_text(dump_case_input(outcome.input))
            if output_path == "":
                finish_tcl_exit(exit_code)
                return
            var load_us = (Int(perf_counter_ns()) - t_load_start) // 1000
            var journal = TclFileJournal()
            submit_tcl_case(
                outcome,
                source,
                output_path,
                profile_path,
                load_us,
                backend,
                explain_backend,
                journal,
            )
            finish_tcl_exit(exit_code)
            return
        else:
            raise Error("this Strut binary was built without Tcl support")
    if input_path == "-":
        if session or input_bin_path != "" or write_input_bin_path != "":
            raise Error("stdin input does not support session or cache options")
        var protocol = SessionProtocol(True)
        var line = protocol.read_line()
        if line == "":
            raise Error("missing JSON input on stdin")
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


def run_automatic_tcl(
    source: String, output: String, compute_only: Bool, backend: String, explain_backend: Bool
) raises:
    var stdout = OutputCapture(1)
    var stderr = OutputCapture(2)
    var started = Int(perf_counter_ns())
    var outcome = TclCaseResult(CaseInput(), 0)
    var journal = TclFileJournal()
    var replay = False
    try:
        outcome = evaluate_tcl_case(source, compute_only, "", "", True, journal)
    except error:
        if "load -const in a Tcl pattern" in String(error):
            finish_tcl_journal(journal, False)
            stdout.restore(True)
            stderr.restore(True)
            report_tcl_error(String(error))
            return
        replay = True
    if not replay and len(outcome.input.stages) > 0:
        try:
            precheck_typed_case(outcome.input, not compute_only)
            submit_tcl_case(
                outcome,
                source,
                output,
                "",
                (Int(perf_counter_ns()) - started) // 1000,
                backend,
                explain_backend,
                journal,
                journal_files=True,
            )
        except error:
            if not is_analysis_failure(error):
                finish_tcl_journal(journal, False)
                stdout.restore(True)
                stderr.restore(True)
                report_tcl_error(String(error))
                return
            replay = True
    finish_tcl_journal(journal, replay)
    stdout.restore(not replay)
    stderr.restore(not replay)
    if replay:
        restart_tcl(source, output, compute_only, backend, explain_backend)
    else:
        finish_tcl_exit(outcome.exit_code)


def restart_tcl(
    source: String, output: String, compute_only: Bool, backend: String, explain_backend: Bool
) raises:
    var stdout = OutputCapture(1)
    var stderr = OutputCapture(2)
    var live_error: String
    try:
        var exit_code = run_tcl_session_script(source, output, "", compute_only, journal_files=True)
        stdout.restore(True)
        stderr.restore(True)
        finish_tcl_exit(exit_code)
        return
    except error:
        live_error = String(String(error).split("\n")[0])
    var unsupported = live_error.startswith("unsupported: ")
    stdout.restore(not unsupported)
    stderr.restore(not unsupported)
    if not unsupported:
        report_tcl_error(live_error)
        return

    # Plain staged evaluation can finish scripts that hit a live-only restriction.
    var staged_stdout = OutputCapture(1)
    var staged_stderr = OutputCapture(2)
    var journal = TclFileJournal()
    var started = Int(perf_counter_ns())
    var exit_code: Int
    try:
        var outcome = evaluate_tcl_case(
            source, compute_only, "", "", False, journal, journal_files=True
        )
        exit_code = outcome.exit_code
        if len(outcome.input.stages) > 0:
            precheck_typed_case(outcome.input, not compute_only)
            submit_tcl_case(
                outcome,
                source,
                output,
                "",
                (Int(perf_counter_ns()) - started) // 1000,
                backend,
                explain_backend,
                journal,
                journal_files=True,
            )
    except:
        finish_tcl_journal(journal, True)
        staged_stdout.restore(False)
        staged_stderr.restore(False)
        report_tcl_error(live_error)
        return
    finish_tcl_journal(journal, False)
    staged_stdout.restore(True)
    staged_stderr.restore(True)
    finish_tcl_exit(exit_code)


def submit_tcl_case(
    mut outcome: TclCaseResult,
    source: String,
    output: String,
    profile: String,
    load_us: Int,
    backend: String,
    explain_backend: Bool,
    mut journal: TclFileJournal,
    journal_files: Bool = False,
) raises:
    var interp: Optional[Raw] = None
    if journal_files and len(outcome.recorder_sources) > 0:
        interp = create_file_journal_interp()
    var sinks = StagedRecorderFiles(interp)
    try:
        sinks.attach(outcome.input, output, outcome.recorder_sources, outcome.recorder_tags)
        var context = RecorderStageContext(unsafe_from_address=Int(Pointer(to=sinks)))
        var input = CaseInput()
        swap(input, outcome.input)
        submit_case(
            input^,
            CaseSourceInfo(source, dirname(source)),
            output,
            profile,
            load_us,
            backend,
            explain_backend,
            recorder_stage=RecorderStageCallback(context, activate_staged_recorders),
        )
        sinks.close()
    except error:
        # OpenSees writes the accumulated envelope on recorder destruction.
        # Preserve the analysis failure if finalizing the output fails too.
        try:
            sinks.close()
        except:
            pass
        raise error
    finally:
        if interp:
            journal.append(read_file_journal(interp.value()))
            external_call["Tcl_DeleteInterp", NoneType](interp.value())


def default_case_output(path: String) -> String:
    var parent = dirname(path)
    var stem = output_stem(path)
    return stem if parent == "" else String(Path(parent) / stem)


def finish_tcl_exit(code: Int):
    if code != 0:
        external_call["exit", NoneType](Int32(code))


def report_tcl_error(reason: String):
    var detail = String(reason[byte=13:]) if reason.startswith("unsupported: ") else reason
    var message = String("native Tcl error: ") + detail + "\n"
    var bytes = message.as_c_string_span()
    _ = external_call["write", Int](Int32(2), bytes.ptr(), message.byte_length())
    external_call["exit", NoneType](Int32(1))


def cli_error(reason: String, code: Int = 2):
    var message = reason + "\n"
    var bytes = message.as_c_string_span()
    _ = external_call["write", Int](Int32(2), bytes.ptr(), message.byte_length())
    external_call["exit", NoneType](Int32(code))
