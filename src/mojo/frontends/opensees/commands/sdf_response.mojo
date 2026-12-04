from std.math import isfinite, sqrt
from std.pathlib import Path
from engine_api.case_builder import CaseBuilder
from engine_api.builder.patterns_state import SeriesDefinition
from solver.time_series import TimeSeriesInput
from tag_types import TimeSeriesTypeTag
from ..args import CommandArgs, expect
from ..host import CommandHost
from ..reply import Reply


def oscillator_response(
    series: SeriesDefinition,
    mass: Float64,
    damping_ratio: Float64,
    stiffness: Float64,
    yield_force: Float64,
    hardening_ratio: Float64,
    dt: Float64,
    residual: Float64,
    previous_peak: Float64,
    end_time: Optional[Float64],
) raises -> List[Float64]:
    var time = 0.0
    var end = 0.0
    if series.input.type_tag == TimeSeriesTypeTag.Path:
        if series.times:
            ref times = series.times.value()
            if len(times) > 0:
                end = times[len(times) - 1]
        else:
            time = series.input.start_time
            end = Float64(len(series.values)) * series.input.dt
    else:
        (time, end) = series.input.waveform_interval()
    end = end_time.or_else(end)
    expect(
        isfinite(dt) and dt > 0.0 and isfinite(end),
        "sdfResponse requires a positive time step and finite end time",
    )

    var damping = 2.0 * damping_ratio * sqrt(stiffness * mass)
    var hardening = hardening_ratio / (1.0 - hardening_ratio) * stiffness
    var a1 = mass / (0.25 * dt * dt) + (0.5 / (0.25 * dt)) * damping
    var a2 = mass / (0.25 * dt) + damping
    var au = 1.0 / (0.25 * dt * dt)
    var av = 1.0 / (0.25 * dt)
    var vu = 0.5 / (0.25 * dt)
    var u = 0.0
    var committed_u = residual
    var velocity = 0.0
    var acceleration = 0.0
    var force = 0.0
    var tangent = stiffness
    var plastic = residual
    var committed_plastic = residual
    var peak_u = abs(previous_peak)
    var peak_a = 0.0
    var peak_time = 0.0
    var step = 0
    while time < end:
        var load = series.factor_at(time) + a1 * committed_u + a2 * velocity + mass * acceleration
        u = committed_u
        plastic = committed_plastic
        var imbalance = load - force - a1 * u
        var initial = 1.0 if imbalance == 0.0 else imbalance
        for _ in range(10):
            if not (abs(imbalance / initial) > 1.0e-8):
                break
            u += imbalance / (tangent + a1)
            force = stiffness * (u - committed_plastic)
            var shifted_force = force - hardening * committed_plastic
            var yield_excess = abs(shifted_force) - yield_force
            if yield_excess > 0.0:
                var amount = yield_excess / (stiffness + hardening)
                # OpenSees chooses the return direction from the trial force.
                var signed_amount = -amount if force < 0.0 else amount
                force -= signed_amount * stiffness
                plastic = committed_plastic + signed_amount
                tangent = stiffness * hardening / (stiffness + hardening)
            else:
                tangent = stiffness
            imbalance = load - force - a1 * u
        var next_velocity = vu * (u - committed_u) - velocity
        acceleration = au * (u - committed_u) - av * velocity - acceleration
        velocity = next_velocity
        committed_u = u
        committed_plastic = plastic
        step += 1
        peak_u = max(peak_u, abs(u))
        if abs(acceleration) > peak_a:
            peak_a = abs(acceleration)
            peak_time = Float64(step) * dt
        time += dt
    return [peak_u, u, plastic, peak_a, peak_time]


def sdf_response[
    A: CommandArgs, H: CommandHost
](builder: CaseBuilder, args: A, host: H) raises -> Reply:
    var n = args.count()
    var end_time: Optional[Float64] = None
    var residual = 0.0
    var peak = 0.0
    var i = 1
    while i < n and args.token(i) not in ["-tend", "-uresid", "-uresidual", "-umaxprev"]:
        i += 1
    var positional = i - 1
    expect(positional in [7, 8], "sdfResponse expects oscillator parameters and a time series")
    while i < n:
        var flag = args.word(i)
        expect(
            flag in ["-tend", "-uresid", "-uresidual", "-umaxprev"], "sdfResponse option " + flag
        )
        i += 1
        if i == n:
            break
        var value: Float64
        try:
            value = args.number(i)
        except:
            return Reply()
        if flag == "-tend":
            end_time = value
        elif flag == "-umaxprev":
            peak = value
        else:
            residual = value
        i += 1
    var mass = args.number(1)
    var damping = args.number(2)
    var stiffness = args.number(3)
    var yield_force = args.number(4)
    var ratio = args.number(5)
    var dt = args.number(positional)
    if positional == 7:
        var tag = args.integer(6)
        expect(
            tag in builder.patterns_state.series, "sdfResponse unknown time series " + String(tag)
        )
        ref series = builder.patterns_state.series[tag]
        return Reply(
            oscillator_response(
                series, mass, damping, stiffness, yield_force, ratio, dt, residual, peak, end_time
            )
        )
    var source = TimeSeriesInput()
    source.type_tag = TimeSeriesTypeTag.Path
    source.has_dt = True
    source.dt = args.number(6)
    var values: List[Float64] = []
    var path = Path(host.input_path(args.word(7)))
    if path.exists():
        for token in path.read_text().split():
            try:
                values.append(Float64(token))
            except:
                break
    var series = SeriesDefinition(source, True, values^, None)
    return Reply(
        oscillator_response(
            series, mass, damping, stiffness, yield_force, ratio, dt, residual, peak, end_time
        )
    )
