"""Diagnostics from the pinned Tcl POSIX timer and OpenSeesPy MPI wall timer."""

from std.ffi import _Global, external_call
from std.sys import CompilationTarget
from std.time import perf_counter_ns
from ..args import CommandArgs


from .log_file import write_diagnostic


def _seconds(value: Float64, precision: Int) -> String:
    # Even the smallest double subnormal has fewer than 768 significant digits.
    var buffer = Array[Byte, 800](uninitialized=True)
    var digits = min(768, precision) if precision >= 0 else 6
    var format = "%." + String(digits) + "g"
    var count = external_call["strfromd", Int32](
        buffer.unsafe_ptr(), UInt(len(buffer)), format.as_c_string_span().ptr(), value
    )
    if 0 <= Int(count) < len(buffer):
        return String(
            StringSlice(unsafe_from_utf8=Span(unsafe_ptr=buffer.unsafe_ptr(), length=Int(count)))
        )
    return String(value)


struct _PosixSample(Copyable, Movable):
    var elapsed: Int
    var cpu: Int
    var system: Int
    var max_rss: Int32
    var minor_faults: Int32
    var major_faults: Int32
    var swaps: Int32
    var voluntary_switches: Int32
    var involuntary_switches: Int32

    def __init__(out self):
        # On LP64 Linux, tms consists of four clock_t values. rusage starts
        # with two timeval pairs followed by fourteen long counters.
        var cpu_times = Array[Int, 4](fill=0)
        self.elapsed = external_call["times", Int](cpu_times.unsafe_ptr())
        self.cpu = cpu_times[0]
        self.system = cpu_times[1]
        var usage = Array[Int, 18](fill=0)
        _ = external_call["getrusage", Int32](Int32(0), usage.unsafe_ptr())
        self.max_rss = Int32(usage[4])
        self.minor_faults = Int32(usage[8])
        self.major_faults = Int32(usage[9])
        self.swaps = Int32(usage[10])
        self.voluntary_switches = Int32(usage[16])
        self.involuntary_switches = Int32(usage[17])

    def report(self, start: Self, precision: Int) -> String:
        var ticks = Float64(external_call["sysconf", Int](Int32(2)))  # Linux _SC_CLK_TCK
        var minor = self.minor_faults - start.minor_faults
        var major = self.major_faults - start.major_faults
        var voluntary = self.voluntary_switches - start.voluntary_switches
        var involuntary = self.involuntary_switches - start.involuntary_switches
        var elapsed = _seconds(Float64(self.elapsed - start.elapsed) / ticks, precision)
        var cpu = _seconds(Float64(self.cpu - start.cpu) / ticks, precision)
        var system = _seconds(Float64(self.system - start.system) / ticks, precision)
        return (
            "\nTIME(sec) Real: "
            + elapsed
            + "  CPU: "
            + cpu
            + "   System: "
            + system
            + "\n"
            + "PAGE FAULTS: "
            + String(minor + major)
            + " (NO i/o: "
            + String(minor)
            + " YES i/o "
            + String(major)
            + ") CONTEXT SWITCHES "
            + String(voluntary + involuntary)
            + " (Invol: "
            + String(involuntary)
            + " Voluntary "
            + String(voluntary)
            + ") Swapped: "
            + String(self.swaps - start.swaps)
            + " Max Res Set Size: "
            + String(self.max_rss)
            + "\n\n"
        )


struct _TclProcessTimer(Movable):
    var baseline: Optional[_PosixSample]
    var precision: Int

    def __init__(out self):
        self.baseline = None
        self.precision = 6


def _new_tcl_timer() -> _TclProcessTimer:
    return _TclProcessTimer()


comptime _tcl_timer = _Global[
    StorageType=_TclProcessTimer, name="StrutTclProcessTimer", init_fn=_new_tcl_timer
]


def tcl_timer_command[Args: CommandArgs](command: String, args: Args) raises -> Bool:
    var timer = _tcl_timer.get_or_create_ptr()
    if command == "setPrecision":
        if args.count() <= 1:
            write_diagnostic("WARNING setPrecision precision? - no precision value supplied\n")
            return False
        try:
            timer[].precision = args.integer(1)
        except:
            write_diagnostic(
                "WARNING setPrecision precision? - error reading precision value supplied\n"
            )
            return False
        return True

    comptime if CompilationTarget.is_linux():
        if command == "start":
            timer[].baseline = _PosixSample()
        elif timer[].baseline:
            write_diagnostic(_PosixSample().report(timer[].baseline.value(), timer[].precision))
        return True
    else:
        return False


struct PythonProcessTimer(Movable):
    var baseline_ns: UInt64

    def __init__(out self):
        self.baseline_ns = 0

    def start(mut self):
        self.baseline_ns = UInt64(perf_counter_ns())

    def report(self) -> String:
        var elapsed = Float64(UInt64(perf_counter_ns()) - self.baseline_ns) * 1.0e-9
        return "TIME(sec) Real: " + _seconds(elapsed, 6) + "\n"
