"""Build monitor events from committed-step traces and public engine queries."""

import math


class AnalysisTrace:
    """Read newly appended rows once the native analyze call has returned."""

    def __init__(self, path):
        self.path = path
        self.offset = 0

    def read_call(self):
        rows = []
        try:
            with open(self.path, encoding="ascii", errors="replace") as stream:
                stream.seek(self.offset)
                lines = stream.readlines()
                self.offset = stream.tell()
            for ordinal, line in enumerate(lines, 1):
                step, time, iterations, norms, excitation = line.rstrip("\n").split(
                    "\t"
                )
                step, time, iterations = int(step), float(time), int(iterations)
                if step != ordinal or not math.isfinite(time) or iterations < 0:
                    return []
                factors = {}
                for pair in excitation.split(",") if excitation else ():
                    direction, value = pair.split(":")
                    axis = int(direction) - 1
                    factors[axis] = factors.get(axis, 0.0) + float(value)
                rows.append(
                    (
                        {
                            "step": step,
                            "time": time,
                            "iterations": iterations or None,
                            "norms": [
                                value if math.isfinite(value) else None
                                for value in map(
                                    float, norms.split(",") if norms else ()
                                )
                            ],
                            "rc": 0,
                        },
                        factors,
                    )
                )
        except (OSError, ValueError):
            return []
        return rows


def analysis_monitor(start, end, committed_steps, trace=()):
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

    axes = start.get("excitationAxes", {})
    trace_axes = {axis for _, factors in trace for axis in factors}
    if axes or trace_axes:
        axis = min(trace_axes or axes.values())
        tags = [tag for tag, direction in axes.items() if direction == axis]
        samples = {}
        for event in (start, end):
            time = event.get("time")
            factors = event.get("loadFactors", {})
            if (
                time is not None
                and math.isfinite(time)
                and tags
                and all(tag in factors for tag in tags)
            ):
                value = sum(factors[tag] for tag in tags)
                if math.isfinite(value):
                    samples[time] = value
        for row, factors in trace:
            if axis in factors and math.isfinite(factors[axis]):
                samples[row["time"]] = factors[axis]
        if samples:
            times = sorted(samples)
            monitor["motion"] = {
                "axis": axis,
                "times": times,
                "values": [samples[time] for time in times],
            }
    return monitor or None
