from frontends.opensees.args import CommandArgs, expect
from frontends.opensees.commands.log_file import write_diagnostic
from frontends.opensees.commands.model_print import ModelMetadata, render_model, _number
from frontends.opensees.session import OpenSeesSession


def _print_algorithm(session: OpenSeesSession, flag: Int) -> String:
    ref analysis = session.builder.analysis_state
    if analysis.linear_algorithm:
        return "\t Linear algorithm"
    var kind = analysis.algorithm.algorithm
    if (
        kind == "Newton"
        or (kind == "" and (analysis.static_analysis or analysis.transient_analysis))
    ) and flag == 0:
        return "NewtonRaphson\n"
    return ""


def _print_integrator(session: OpenSeesSession) -> String:
    ref analysis = session.builder.analysis_state
    if not analysis.integrator:
        if analysis.static_analysis:
            return String(
                "\t LoadControl - currentLambda: ", _number(session.time), "  deltaLambda: 1\n"
            )
        return ""
    ref integrator = analysis.integrator.value()
    if integrator.integrator_type == "LoadControl":
        if not (analysis.static_analysis or analysis.transient_analysis):
            return "\t LoadControl - no associated AnalysisModel\n"
        return String(
            "\t LoadControl - currentLambda: ",
            _number(session.time),
            "  deltaLambda: ",
            _number(integrator.integrator_step),
            "\n",
        )
    if integrator.integrator_type == "Newmark" and not analysis.transient_analysis:
        return "\t Newmark - no associated AnalysisModel\n"
    return ""


def print_tcl_model[
    A: CommandArgs
](mut session: OpenSeesSession, metadata: ModelMetadata, args: A,) raises:
    var n = args.count()
    var path = String()
    var subset = String()
    var selected: List[Int] = []
    var json = False
    var flag = 0
    var i = 1
    while i < n:
        var word = args.word(i)
        if word in ["node", "-node", "ele", "-ele"]:
            subset = "node" if word in ["node", "-node"] else "ele"
            i += 1
            if i < n and args.token(i) in ["flag", "-flag"]:
                expect(i + 1 < n, "print flag requires an integer")
                flag = args.integer(i + 1)
                i += 2
            for j in range(i, n):
                selected.append(args.integer(j))
            break
        if word in ["algorithm", "-algorithm", "integrator", "-integrator"]:
            subset = "algorithm" if word in ["algorithm", "-algorithm"] else "integrator"
            if i + 1 < n:
                flag = args.integer(i + 1)
            break
        if word == "-JSON":
            json = True
            i += 1
            continue
        if word in ["file", "-file"]:
            i += 1
            expect(i < n, "print file requires a filename")
        path = args.word(i)
        with open(path, "w" if json else "a") as stream:
            stream.write("")
        i += 1
    expect(not json or path != "" or subset != "", "print -JSON requires a filename")
    var text: String
    if subset == "algorithm":
        text = _print_algorithm(session, flag)
    elif subset == "integrator":
        text = _print_integrator(session)
    else:
        text = render_model(
            session, metadata, subset, selected, 25000 if json and subset == "" else flag, True
        )
    if path == "":
        write_diagnostic(text)
    else:
        with open(path, "a") as stream:
            stream.write(text)
