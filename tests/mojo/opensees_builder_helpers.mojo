from engine_api.case_builder import CaseBuilder
from frontends.opensees.dispatch import dispatch_builder
from frontends.opensees.host import DefaultHost
from frontends.opensees.reply import Reply
from frontends.opensees.session import OpenSeesSession
from frontends.opensees.state import CommandState
from frontends.opensees.value_args import CommandValue, ValueArgs


def value_args(command_line: String) -> ValueArgs:
    """Convert simple command words to typed arguments. Use CommandValue for nested lists."""
    var values: List[CommandValue] = []
    for word in command_line.split():
        try:
            values.append(CommandValue(atol(StringSpan(word))))
            continue
        except:
            pass
        try:
            values.append(CommandValue(Float64(word)))
        except:
            values.append(CommandValue(String(word)))
    return ValueArgs(values^)


struct ModelCommands:
    var builder: CaseBuilder
    var state: CommandState

    def __init__(out self):
        self.builder = CaseBuilder()
        self.state = CommandState()

    def run(mut self, var values: List[CommandValue]) raises -> Reply:
        return self.dispatch(ValueArgs(values^))

    def run_words(mut self, command_line: String) raises -> Reply:
        return self.dispatch(value_args(command_line))

    # Share dispatch and its error handling across the builder cases.
    @inline(.never)
    def dispatch(mut self, args: ValueArgs) raises -> Reply:
        var command = args.word(0)
        try:
            return dispatch_builder(self.builder, self.state, command, args, DefaultHost())
        except e:
            var invocation = command
            for i in range(1, args.count()):
                invocation += " " + args.token(i)
            raise Error(invocation + ": " + String(e))


@inline(.never)
def run_session(mut session: OpenSeesSession, command_line: String) raises -> Reply:
    var args = value_args(command_line)
    return session.dispatch(args.word(0), args)
