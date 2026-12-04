from std.python import Python, PythonObject
from frontends.opensees.args import expect
from frontends.opensees.commands.model_print import ModelMetadata, render_model
from frontends.opensees.session import OpenSeesSession
from frontends.opensees.value_args import ValueArgs


def print_model(mut session: OpenSeesSession, metadata: ModelMetadata, args: ValueArgs) raises:
    var n = args.count()
    var path = String()
    var subset = String()
    var selected: List[Int] = []
    var json_file = False
    var json_flag = False
    var flag = 0
    var i = 1
    var render = n == 1
    while i < n:
        var word = args.word(i)
        if word in ["node", "-node", "ele", "-ele"]:
            subset = "node" if word in ["node", "-node"] else "ele"
            var may_reset = i == 1
            i += 1
            if i < n:
                if args.token(i) in ["flag", "-flag"]:
                    expect(i + 1 < n, "printModel flag requires an integer")
                    flag = args.integer(i + 1)
                    i += 2
                else:
                    expect(may_reset, "printModel could not read a selected object tag")
            for j in range(i, n):
                selected.append(args.integer(j))
            render = True
            break
        elif word in ["algorithm", "-algorithm", "integrator", "-integrator"]:
            break
        elif word in ["JSON", "-JSON"]:
            json_flag = True
        elif i + 1 < n:
            i += 1
            path = args.word(i)
            json_file = json_flag
            if i + 1 == n:
                flag = 25000 if json_flag else 0
                render = True
        i += 1
    if not render:
        return
    var text = render_model(session, metadata, subset, selected, flag)
    if text == "":
        return
    if path == "":
        _ = Python.import_module("sys").stderr.write(PythonObject(text))
    else:
        with open(path, "w" if json_file else "a") as stream:
            stream.write(text)
