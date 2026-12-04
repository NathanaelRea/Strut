from .arguments import Raw, eval, result_string
from frontends.opensees.args import expect
from frontends.opensees.reply import Reply


def is_serial_command(name: String) -> Bool:
    return name in ["build", "version", "getPID", "getNP", "barrier", "partition", "send", "recv"]


struct TclRuntime:
    # Tcl retains its ModelBuilder and builtModel flag across wipe.
    var model_declared: Bool
    var built: Bool

    def __init__(out self):
        self.model_declared = False
        self.built = False

    def declare_model(mut self, interp: Raw) raises:
        if not self.model_declared:
            # The released TclModelBuilder registers remesh, but its body only
            # checks the argument count. The Python mesh implementation is separate.
            if eval(interp, "proc ::mesh {type args} {}\nproc ::remesh {alpha args} {}") != 0:
                raise Error(result_string(interp))
            self.model_declared = True

    def apply(mut self, command: String) raises -> Reply:
        if command == "build":
            expect(self.model_declared, "No ModelBuilder type has been specified")
            expect(not self.built, "Model has already been built")
            self.built = True
        elif command == "version":
            return Reply(String("3.8.0"))
        elif command == "getPID" or command == "getNP":
            return Reply(0 if command == "getPID" else 1)
        # With one process there is no synchronization or domain partitioning.
        return Reply(clear=True)
