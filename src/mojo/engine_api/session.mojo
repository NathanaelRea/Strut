from tuning.execution import SESSION_POLL_DELAY_NS
from std.atomic import Atomic, Ordering
from std.ffi import external_call
from std.memory.alloc import unsafe_alloc
from std.sys import CompilationTarget

from solver.run_case.input_types import CaseInput, StageInput
from solver.run_case.main import run_typed_case
from solver.run_case.session import (
    ParkedDriverRef,
    answer_parked_query,
    parked_node_scalar,
    parked_node_vector,
    parked_query_supported,
    SessionCallbacks,
    SessionCommand,
    SessionContext,
    SessionProgress,
    SessionQuery,
    SessionResponse,
)
from strut_io import CaseSourceInfo
from tag_types import AnalysisTypeTag

comptime _State = Atomic[Int32]
comptime _waiting_for_command = Int32(0)
comptime _command_ready = Int32(1)
comptime _response_ready = Int32(2)
comptime _finished = Int32(3)


struct _SessionWorker(Movable):
    var signal: Int32
    # 1 while the worker waits in a driver and `parked` points at its committed
    # state. Only the worker writes either field: it sets `parked` before it
    # stores 1 (release) and stores 0 before it clears `parked`, and the caller
    # reads `parked` only after it loads 1 (acquire).
    var idle: Int32
    var parked: Optional[ParkedDriverRef]
    var command: Optional[SessionCommand]
    var response: Optional[SessionResponse]
    var input: Optional[CaseInput]
    var source: CaseSourceInfo
    var output: String
    var backend: String
    var recording_only: Bool
    var track_energy: Bool

    def __init__(
        out self,
        var input: CaseInput,
        var source: CaseSourceInfo,
        var output: String,
        var backend: String,
        recording_only: Bool,
        track_energy: Bool,
    ):
        self.signal = _waiting_for_command
        self.idle = 0
        self.parked = None
        self.command = None
        self.response = None
        self.input = input^
        self.source = source^
        self.output = output^
        self.backend = backend^
        self.recording_only = recording_only
        self.track_energy = track_energy

    def signal_state(mut self, value: Int32):
        var ptr = Pointer(to=self.signal)
        var previous = _State.load[ordering=Ordering.ACQUIRE](ptr)
        while not _State.compare_exchange(ptr, previous, value):
            previous = _State.load[ordering=Ordering.ACQUIRE](ptr)
        comptime if CompilationTarget.is_linux() and CompilationTarget.is_x86():
            _ = external_call["syscall", Int](Int(202), ptr, Int(129), Int(1), Int(0))

    def wait_once(mut self, previous: Int32):
        comptime if CompilationTarget.is_linux() and CompilationTarget.is_x86():
            _ = external_call["syscall", Int](
                Int(202), Pointer(to=self.signal), Int(128), Int(previous), Int(0)
            )
        else:
            var delay = Array[Int, 2](fill=0)
            delay[1] = SESSION_POLL_DELAY_NS
            _ = external_call["nanosleep", Int32](Pointer(to=delay[0]), Int(0))

    def value(mut self) -> Int32:
        return _State.load[ordering=Ordering.ACQUIRE](Pointer(to=self.signal))

    def wait_for_response(mut self) -> SessionResponse:
        var current = self.value()
        while current != _response_ready and current != _finished:
            self.wait_once(current)
            current = self.value()
        return self.response.take()


def _receive(context: SessionContext) raises -> SessionCommand:
    var state = context.unsafe_bitcast[_SessionWorker]()
    var current = state[].value()
    while current != _command_ready:
        state[].wait_once(current)
        current = state[].value()
    return state[].command.take()


def _park(context: SessionContext, parked: Optional[ParkedDriverRef]):
    var state = context.unsafe_bitcast[_SessionWorker]()
    if parked:
        state[].parked = parked
        _State.store[ordering=Ordering.RELEASE](Pointer(to=state[].idle), 1)
    else:
        _State.store[ordering=Ordering.RELEASE](Pointer(to=state[].idle), 0)
        state[].parked = None


def _send(context: SessionContext, var response: SessionResponse) raises:
    var state = context.unsafe_bitcast[_SessionWorker]()
    state[].response = response^
    state[].signal_state(_response_ready)


def _run(context: SessionContext) -> SessionContext:
    var state = context.unsafe_bitcast[_SessionWorker]()
    try:
        var progress = SessionProgress(False)
        progress.enabled = True
        progress.recording_only = state[].recording_only
        progress.track_energy = state[].track_energy
        progress.callbacks = SessionCallbacks(context, _receive, _send, _park)
        run_typed_case(
            state[].input.take(), state[].source, state[].output, "", 0, progress, state[].backend
        )
        state[].response = SessionResponse()
    except error:
        state[].response = SessionResponse(error=String(error))
    state[].signal_state(_finished)
    return context


struct CaseSession(Movable):
    var _worker: Optional[Pointer[_SessionWorker, MutUntrackedOrigin]]
    var _thread: UInt

    def __init__(out self):
        self._worker = None
        self._thread = 0

    def __deinit__(deinit self):
        if self._worker:
            var state = self._worker.unsafe_value()
            if state[].value() != _finished:
                state[].command = SessionCommand("discard")
                state[].signal_state(_command_ready)
            _ = external_call["pthread_join", Int32](self._thread, Int(0))
            state.unsafe_deinit_pointee()
            state.unsafe_free()

    def open(
        mut self,
        var input: CaseInput,
        var source: CaseSourceInfo,
        var output: String,
        var backend: String = "",
        recording_only: Bool = False,
        track_energy: Bool = True,
    ) raises:
        if self._worker:
            raise Error("a solver session domain is already open")
        input.analysis.type = "staged"
        input.analysis.type_tag = AnalysisTypeTag.Staged
        var state = unsafe_alloc[_SessionWorker](1)
        state.unsafe_write(
            _SessionWorker(input^, source^, output^, backend^, recording_only, track_energy)
        )
        var run: def(SessionContext) thin -> SessionContext = _run
        var code = external_call["pthread_create", Int32](
            Pointer(to=self._thread), Int(0), run, state.unsafe_bitcast[UInt8]()
        )
        if code != 0:
            state.unsafe_deinit_pointee()
            state.unsafe_free()
            raise Error("could not start solver session worker")
        self._worker = state
        var response = state[].wait_for_response()
        if response.error != "":
            self._join()
            raise Error(response.error)

    def _join(mut self):
        var state = self._worker.unsafe_value()
        _ = external_call["pthread_join", Int32](self._thread, Int(0))
        state.unsafe_deinit_pointee()
        state.unsafe_free()
        self._worker = None

    def request(mut self, var command: SessionCommand) raises -> SessionResponse:
        if not self._worker:
            raise Error("no solver session domain is open")
        var state = self._worker.unsafe_value()
        if state[].value() == _finished:
            self._join()
            raise Error("solver session worker has ended")
        state[].command = command^
        state[].signal_state(_command_ready)
        var response = state[].wait_for_response()
        if state[].value() == _finished:
            self._join()
        if response.error != "":
            raise Error(response.error)
        return response^

    def analyze(
        mut self,
        var stage: StageInput,
        resume_integrator: Bool = False,
        refresh_static_reference: Bool = False,
        var recorders: Optional[CaseInput] = None,
        var node_states: Dict[Int, List[Float64]] = {},
        reset_algorithm_stats: Bool = False,
        reset_system: Bool = False,
    ) raises -> SessionResponse:
        var command = SessionCommand("analyze")
        command.node_states = node_states^
        command.reset_algorithm_stats = reset_algorithm_stats
        command.reset_system = reset_system
        command.stage = stage^
        command.resume_integrator = resume_integrator
        command.refresh_static_reference = refresh_static_reference
        command.recorders = recorders^
        return self.request(command^)

    def eigen(
        mut self, var stage: StageInput, var recorders: Optional[CaseInput] = None
    ) raises -> List[Float64]:
        var command = SessionCommand("eigen")
        command.stage = stage^
        command.recorders = recorders^
        var response = self.request(command^)
        return response.values.copy()

    def _parked(self) -> Optional[ParkedDriverRef]:
        # The driver state the worker has parked, if it is waiting in a driver.
        # The worker keeps it until this thread sends its next command.
        if not self._worker:
            return None
        var state = self._worker.unsafe_value()
        if _State.load[ordering=Ordering.ACQUIRE](Pointer(to=state[].idle)) != 1:
            return None
        return state[].parked

    def query(mut self, var query: SessionQuery) raises -> SessionResponse:
        if parked_query_supported(query):
            var parked = self._parked()
            if parked:
                var answer = answer_parked_query(parked.unsafe_value(), query)
                if answer:
                    var response = answer.take()
                    if response.error != "":
                        raise Error(response.error)
                    return response^
        var command = SessionCommand("")
        command.query = query^
        return self.request(command^)

    def node_state(mut self, tag: Int) raises -> SessionResponse:
        return self.query(SessionQuery("node", tag, "", False, 1))

    def try_parked_node_value(self, tag: Int, field: Int, dof: Int, mut value: Float64) -> Bool:
        # `node_state(tag)` component `dof` of `field` (0 displacement, 1
        # velocity, 2 acceleration), read from a parked driver without building
        # the response. False when no driver is parked or the query needs the
        # full path.
        var parked = self._parked()
        if not parked:
            return False
        return parked_node_scalar(parked.unsafe_value(), tag, field, dof, value)

    def try_parked_node_values(
        self, tag: Int, field: Int, count: Int, mut values: List[Float64]
    ) -> Bool:
        # The first `count` components of one `node_state(tag)` field, as above.
        var parked = self._parked()
        if not parked:
            return False
        return parked_node_vector(parked.unsafe_value(), tag, field, count, values)

    def node_eigenvector(mut self, tag: Int, mode: Int) raises -> List[Float64]:
        var response = self.query(SessionQuery("nodeEigenvector", tag, "", False, mode))
        return response.values.copy()

    def node_reaction(mut self, tag: Int) raises -> List[Float64]:
        var response = self.query(SessionQuery("nodeReaction", tag, "", False, 1))
        return response.values.copy()

    def reactions(mut self) raises -> List[Float64]:
        var response = self.request(SessionCommand("reactions"))
        return response.values.copy()

    def element_response(
        mut self,
        tag: Int,
        var response_kind: String,
        section: Int = 1,
        material_stress: Bool = False,
    ) raises -> List[Float64]:
        var response = self.query(
            SessionQuery("element", tag, response_kind^, material_stress, section)
        )
        return response.values.copy()

    def repeat(mut self, steps: Int, reset_algorithm_stats: Bool = False) raises -> SessionResponse:
        var command = SessionCommand("repeat")
        command.steps = steps
        command.reset_algorithm_stats = reset_algorithm_stats
        return self.request(command^)

    def get_time(mut self) raises -> Float64:
        return self.request(SessionCommand("time")).time.unsafe_value()

    def reset(mut self) raises:
        _ = self.request(SessionCommand("reset"))

    def set_time(mut self, time: Float64) raises:
        var command = SessionCommand("setTime")
        command.time = time
        _ = self.request(command^)

    def load_const(mut self, time: Optional[Float64] = None) raises:
        var command = SessionCommand("loadConst")
        command.time = time
        _ = self.request(command^)

    def replace_recorders(mut self, var recorders: CaseInput) raises:
        var command = SessionCommand("replaceRecorders")
        command.recorders = recorders^
        _ = self.request(command^)

    def remove_recorders(mut self) raises:
        self.replace_recorders(CaseInput())

    def flush_recorders(mut self) raises:
        _ = self.request(SessionCommand("flush_recorders"))

    def wipe(mut self) raises:
        if self._worker:
            _ = self.request(SessionCommand("close"))
