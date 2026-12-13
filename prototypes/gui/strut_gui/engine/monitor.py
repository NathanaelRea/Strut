"""Build monitor events from committed-step traces and public engine queries."""

import math
from collections import defaultdict


class _ExcitationFactors(dict):
    """Axis totals plus evidence of which axes had just one trace entry."""

    def __init__(self, pairs):
        super().__init__()
        self.single_axes = set()
        for axis, value in pairs:
            if axis in self:
                self.single_axes.discard(axis)
                self[axis] += value
            else:
                self.single_axes.add(axis)
                self[axis] = value


class AnalysisTrace:
    """Tail complete trace rows and retain them until the call finishes."""

    def __init__(self, path):
        self.path = path
        self.offset = 0
        self.begin_call()

    def begin_call(self):
        self.rows = []

    def read_delta(self):
        delta = []
        try:
            with open(self.path, "rb") as stream:
                stream.seek(self.offset)
                for line in stream:
                    if not line.endswith(b"\n"):
                        break
                    self.offset += len(line)
                    try:
                        row, factors = self._parse_row(line)
                    except ValueError:
                        continue
                    if row["step"] == len(self.rows) + 1:
                        self.rows.append((row, factors))
                        delta.append((row, factors))
        except OSError:
            pass
        return delta

    def read_call(self):
        self.read_delta()
        rows = self.rows
        self.begin_call()
        return rows

    @staticmethod
    def _parse_row(line):
        step, time, iterations, norms, excitation = (
            line.decode("ascii").rstrip("\n").split("\t")
        )
        step, time, iterations = int(step), float(time), int(iterations)
        if not math.isfinite(time) or iterations < 0:
            raise ValueError("invalid committed step")
        factors = _ExcitationFactors(
            (int(direction) - 1, float(value))
            for direction, value in (
                pair.split(":") for pair in excitation.split(",") if pair
            )
        )
        return (
            {
                "step": step,
                "time": time,
                "iterations": iterations or None,
                "norms": [
                    value if math.isfinite(value) else None
                    for value in map(float, norms.split(",") if norms else ())
                ],
                "rc": 0,
            },
            factors,
        )


def _motion_series(axis, samples):
    times = sorted(samples)
    return {"axis": axis, "times": times, "values": [samples[time] for time in times]}


def _motion_monitor(start, end, trace, delta):
    axis_tags = defaultdict(list)
    for tag, axis in start.get("excitationAxes", {}).items():
        axis_tags[axis].append(tag)
    by_axis = defaultdict(dict)
    by_tag = defaultdict(dict)

    if not delta:
        for event in (start, end):
            time = event.get("time")
            if time is None or not math.isfinite(time):
                continue
            factors = event.get("loadFactors", {})
            for axis, tags in axis_tags.items():
                values = []
                for tag in tags:
                    if tag in factors and math.isfinite(factors[tag]):
                        value = factors[tag]
                        by_tag[tag][time] = value
                        values.append(value)
                if len(values) == len(tags):
                    value = sum(values)
                    if math.isfinite(value):
                        by_axis[axis][time] = value

    trace_axes = set()
    for row, factors in trace:
        time = row["time"]
        for axis, value in factors.items():
            if not math.isfinite(value):
                continue
            trace_axes.add(axis)
            by_axis[axis][time] = value
            tags = axis_tags.get(axis, ())
            if len(tags) == 1 and axis in getattr(factors, "single_axes", ()):
                by_tag[tags[0]][time] = value

    motions = [_motion_series(axis, by_axis[axis]) for axis in sorted(by_axis)]
    monitor = {}
    if motions:
        primary_axis = min(trace_axes or by_axis)
        monitor["motion"] = next(
            motion for motion in motions if motion["axis"] == primary_axis
        )
        monitor["motions"] = motions
    patterns = [
        {"tag": int(tag), **_motion_series(axis, by_tag[tag])}
        for axis, tags in sorted(axis_tags.items())
        for tag in sorted(tags, key=int)
        if by_tag[tag]
    ]
    if patterns:
        monitor["patternMotions"] = patterns
    return monitor


def analysis_monitor(start, end, committed_steps, trace=(), *, delta=False):
    convergence = end.get("convergence", {})
    monitor = {
        key: convergence[key]
        for key in ("tolerance", "iterations", "norms")
        if key in convergence
    }
    for key in ("algorithm", "test"):
        if encoded := convergence.get(f"{key}Hex"):
            monitor[key] = bytes.fromhex(encoded).decode()

    step = None
    if not delta:
        if start["steps"] == 1:
            step = 1
        elif end["rc"] == 0 and committed_steps:
            step = committed_steps
    if trace:
        monitor["steps"] = [row for row, _ in trace]
    elif step is not None:
        monitor["steps"] = [
            {
                "step": step,
                "time": end["time"],
                "iterations": monitor.get("iterations"),
                "norms": monitor.get("norms", []),
                "rc": end["rc"],
            }
        ]

    monitor.update(_motion_monitor(start, end, trace, delta))
    return monitor or None
