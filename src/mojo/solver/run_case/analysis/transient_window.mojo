"""Opt-in timing of committed fixed-step Newmark advances."""

from std.ffi import external_call
from std.os import getenv
from std.pathlib import Path
from std.time import perf_counter_ns


struct TransientWindow:
    var warmup_steps: Int
    var expected_steps: Int
    var completed_steps: Int
    var iterations: Int
    var elapsed_ns: Int

    def __init__(out self):
        self.warmup_steps = -1
        self.expected_steps = 0
        self.completed_steps = 0
        self.iterations = 0
        self.elapsed_ns = 0

    def configure(mut self, output_path: String, interactive: Bool) raises:
        var raw = getenv("STRUT_TRANSIENT_WARMUP_STEPS")
        if raw == "":
            return
        if interactive:
            raise Error("transient window timing requires a standalone case output directory")
        var filename = output_path + "/transient_window.json"
        if Path(filename).exists():
            var bytes = filename.as_c_string_span()
            if external_call["unlink", Int32](bytes.ptr()) != 0:
                raise Error("cannot remove previous transient window: " + filename)
        for byte in raw.as_bytes():
            if byte < 48 or byte > 57:
                raise Error("STRUT_TRANSIENT_WARMUP_STEPS must be a nonnegative integer")
        self.warmup_steps = atol(StringSpan(raw))

    @always_inline
    def enabled(self) -> Bool:
        return self.warmup_steps >= 0

    def expect(mut self, steps: Int, supported: Bool) raises:
        if self.enabled():
            if not supported:
                raise Error("transient window timing requires fixed-step Newmark analysis")
            self.expected_steps += steps

    @always_inline
    def start_step(self) -> Int:
        if self.enabled() and self.completed_steps >= self.warmup_steps:
            return Int(perf_counter_ns())
        return 0

    @staticmethod
    @always_inline
    def elapsed(start: Int) -> Int:
        return Int(perf_counter_ns()) - start if start != 0 else 0

    @always_inline
    def commit(mut self, elapsed_ns: Int, iterations: Int):
        if self.enabled():
            if self.completed_steps >= self.warmup_steps:
                self.elapsed_ns += elapsed_ns
                self.iterations += iterations
            self.completed_steps += 1

    def validate(self) raises:
        if self.enabled() and (
            self.completed_steps != self.expected_steps
            or self.completed_steps <= self.warmup_steps
            or self.elapsed_ns <= 0
        ):
            raise Error("incomplete or empty transient measurement window")

    def write(self, out_dir: Path) raises:
        if self.enabled():
            (out_dir / "transient_window.json").write_text(
                '{"elapsed_ns": '
                + String(self.elapsed_ns)
                + ', "steps": '
                + String(self.completed_steps - self.warmup_steps)
                + ', "iterations": '
                + String(self.iterations)
                + ', "warmup_steps": '
                + String(self.warmup_steps)
                + "}\n"
            )
