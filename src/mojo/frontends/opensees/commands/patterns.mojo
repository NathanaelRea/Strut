from ..reply import Reply
from ..state import CommandState
from ..host import CommandHost
from engine_api.builder.recorders import remove_recorders
from solver.run_case.input_types import SupportMotionInput
from engine_api.builder.patterns import (
    add_ground_motion,
    impose_ground_motion,
)
from std.math import isfinite
from engine_api.builder.analysis import remove_element, remove_node
from engine_api.builder.loads import remove_sp
from engine_api.case_builder import CaseBuilder
from ..args import CommandArgs, expect, require
from engine_api.builder.patterns import (
    add_uniform_excitation,
    motion_time_increment,
    uniform_acceleration_series,
    next_series_tag,
    remove_plain_pattern,
)
from .time_series import handle as handle_time_series, inline_series


def handle[
    A: CommandArgs, H: CommandHost
](mut s: CaseBuilder, mut state: CommandState, command: String, args: A, host: H) raises -> Reply:
    var n = args.count()
    if command == "pattern":
        state.check_pattern_scope()
        expect(n >= 2, "pattern type is required")
        var kind = args.word(1)
        if kind == "UniformExcitation":
            _uniform_excitation(s, host, n, args)
            if state.in_pattern:
                state.end_pattern(s)
            return Reply(clear=True)
        if kind == "MultipleSupport" or (
            not host.python_semantics() and kind in ["MultiSupport", "MultipleSupportExcitation"]
        ):
            expect(n == 3, "pattern MultipleSupport expects a tag")
            state.begin_support_pattern(s, args.integer(2))
            return Reply()
        require(kind == "Plain", "pattern " + kind)
        require(n >= 4, "pattern Plain argument form")
        var factor = 1.0
        if n >= 6 and args.token(4) in ["-factor", "-fact"]:
            factor = args.number(5)
        var tag = args.integer(2)
        var reference: Optional[Int] = None
        try:
            reference = args.integer_token(3)
        except:
            pass
        var series: Int
        if reference:
            series = reference.value()
            expect(has_explicit_series(s, series), "unknown Plain time series " + String(series))
        else:
            series = next_series_tag(s) if tag == 0 or tag in s.patterns_state.series else tag
            inline_series(s, host, args, 3, series)
        state.begin_plain_pattern(s, tag, series, factor)
    elif command == "groundMotion":
        _ground_motion(s, host, n, args)
        return Reply(clear=True)
    elif command in ["imposedMotion", "imposedSupportMotion"]:
        require(s.patterns_state.active_support, command + " outside MultipleSupport")
        require(n == 4, command + " argument form")
        impose_ground_motion(s, args.integer(1), args.integer(2), args.integer(3))
    elif command == "remove":
        expect(n >= 2, "remove expects an object type")
        var kind = args.word(1)
        if kind == "recorders":
            require(n == 2, "remove recorders arguments")
            remove_recorders(s)
        elif kind == "recorder":
            require(n == 3, "remove recorder arguments")
            remove_recorders(s, args.integer(2))
        elif kind in ["sp", "SPconstraint"]:
            expect(n == 4, "remove " + kind + " expects node and DOF")
            remove_sp(s, args.integer(2), args.integer(3))
        elif kind == "timeSeries":
            expect(n == 3, "remove timeSeries expects a tag")
            var tag = args.integer(2)
            # Patterns own copies. Keep the retired definition alive and let
            # add_series retag it if another explicit series takes this tag.
            if tag in s.patterns_state.series:
                s.patterns_state.series[tag].generated = True
        else:
            require(
                kind in ["loadPattern", "node", "element", "ele", "parameter"], "remove " + kind
            )
            expect(n == 3, "remove " + kind + " expects a tag")
            var tag = args.integer(2)
            if kind == "loadPattern":
                remove_plain_pattern(s, tag)
            elif kind == "node":
                remove_node(s, tag)
            elif kind == "parameter":
                if tag in s.stochastic.parameters:
                    _ = s.stochastic.parameters.pop(tag)
                if tag in s.analysis_state.parameter_values:
                    _ = s.analysis_state.parameter_values.pop(tag)
                if tag in s.analysis_state.node_parameters:
                    _ = s.analysis_state.node_parameters.pop(tag)
                if tag in s.analysis_state.load_parameters:
                    _ = s.analysis_state.load_parameters.pop(tag)
                if tag in s.analysis_state.solid_parameters:
                    _ = s.analysis_state.solid_parameters.pop(tag)
                if tag in s.analysis_state.permeability_parameters:
                    _ = s.analysis_state.permeability_parameters.pop(tag)
            else:
                remove_element(s, tag)
    elif command == "timeSeries":
        handle_time_series(s, host, n, args)
    return Reply()


def _uniform_excitation[
    A: CommandArgs, H: CommandHost
](mut s: CaseBuilder, host: H, n: Int, args: A) raises:
    require(n >= 6, "UniformExcitation expects tag, direction and a motion series")
    var tag = args.integer(2)
    var direction = args.integer(3)
    var motion = SupportMotionInput(-1, -1, -1, -1, -1, 1.0)
    var velocity = 0.0
    var simpson = False
    var last_series = -1
    for i in range(4, n - 1, 2):
        var option = args.word(i)
        if option in ["-accel", "-acceleration", "-vel", "-velocity", "-disp", "-displacement"]:
            last_series = args.integer_token(
                i + 1
            ) if host.python_semantics() else _series_reference(s, host, args, i + 1)
            require(last_series in s.patterns_state.series, "unknown UniformExcitation series")
            if host.python_semantics():
                expect(has_explicit_series(s, last_series), "unknown UniformExcitation series")
            if option in ["-accel", "-acceleration"]:
                motion.acceleration_series = last_series
            elif option in ["-vel", "-velocity"]:
                motion.velocity_series = last_series
            else:
                motion.time_series = last_series
        elif option in ["-vel0", "-initialVel"]:
            velocity = args.number(i + 1)
        elif option in ["-fact", "-factor"]:
            motion.factor = args.number(i + 1)
        elif option in ["-int", "-integrator"]:
            var integrator = args.word(i + 1)
            if not host.python_semantics():
                var words = args.list(i + 1)
                expect(words.count() > 0, "UniformExcitation expects a series integrator")
                integrator = words.word(0)
            expect(
                integrator in ["Trapezoidal", "Simpson"],
                "unsupported UniformExcitation series integrator",
            )
            simpson = integrator == "Simpson"
        else:
            break
    require(last_series >= 0, "UniformExcitation without a motion series")
    var dt = motion_time_increment(s, last_series) if host.python_semantics() else 0.01
    var accel = uniform_acceleration_series(s, motion, dt, simpson)
    if s.analysis_state.eigen_initialized_transient:
        velocity = 0.0
    add_uniform_excitation(s, tag, direction, accel, velocity, motion.factor)


def has_explicit_series(s: CaseBuilder, tag: Int) raises -> Bool:
    return tag in s.patterns_state.series and not s.patterns_state.series[tag].generated


def _series_reference[
    A: CommandArgs, H: CommandHost
](mut s: CaseBuilder, host: H, args: A, index: Int) raises -> Int:
    var reference: Int
    try:
        reference = args.integer_token(index)
    except:
        var tag = next_series_tag(s)
        inline_series(s, host, args, index, tag)
        return tag
    require(has_explicit_series(s, reference), "unknown UniformExcitation series")
    return reference


def _ground_motion[
    A: CommandArgs, H: CommandHost
](mut s: CaseBuilder, host: H, n: Int, args: A) raises:
    require(s.patterns_state.active_support, "groundMotion outside MultipleSupport")
    require(
        n >= 5 and n % 2 == 1 and args.word(2) in ["Series", "Plain"], "groundMotion argument form"
    )
    var tag = args.integer(1)
    var motion = SupportMotionInput(-1, -1, -1, -1, -1, 1.0)
    var dt = 0.01
    for i in range(3, n, 2):
        var option = args.word(i)
        if option in ["-disp", "-displacement"]:
            motion.time_series = _series_reference(s, host, args, i + 1)
        elif option in ["-vel", "-velocity"]:
            motion.velocity_series = _series_reference(s, host, args, i + 1)
        elif option in ["-accel", "-acceleration"]:
            motion.acceleration_series = _series_reference(s, host, args, i + 1)
        elif option in ["-dtInt", "-dtIntegrator", "-deltaT"]:
            dt = args.number(i + 1)
            require(isfinite(dt), "groundMotion integration time step")
        elif option in ["-fact", "-factor", "-scale"]:
            motion.factor = args.number(i + 1)
        else:
            require(
                option in ["-int", "-integrator"] and args.word(i + 1) == "Trapezoidal",
                "groundMotion option " + option,
            )
    require(
        motion.time_series >= 0 or motion.velocity_series >= 0 or motion.acceleration_series >= 0,
        "groundMotion without a time series",
    )
    add_ground_motion(s, tag, motion, dt)
