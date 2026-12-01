from engine_api.builder.recorders import remove_recorders
from solver.run_case.input_types import SupportMotionInput
from engine_api.builder.patterns import (
    begin_multiple_support,
    end_pattern,
    add_ground_motion,
    impose_ground_motion,
)
from std.math import isfinite
from engine_api.builder.analysis import remove_element, remove_node
from engine_api.builder.loads import remove_sp
from engine_api.case_builder import CaseBuilder
from frontends.tcl.arguments import Raw, Words, expect, require, word, integer, number, result
from engine_api.builder.patterns import (
    add_plain_pattern,
    add_uniform_excitation,
    next_series_tag,
    remove_plain_pattern,
)
from .time_series import handle as handle_time_series, inline_series


def handle(
    mut s: CaseBuilder, mut in_pattern: Bool, interp: Raw, command: String, n: Int, w: Words
) raises:
    if command == "pattern":
        require(not in_pattern, "nested pattern")
        expect(n >= 2, "pattern type is required")
        var kind = word(w, 1)
        if kind == "UniformExcitation":
            _uniform_excitation(s, interp, n, w)
            return
        if kind == "MultipleSupport":
            expect(n == 3, "pattern MultipleSupport expects a tag")
            begin_multiple_support(s, integer(interp, w, 2))
            in_pattern = True
            return
        require(kind == "Plain", "pattern " + kind)
        require(n == 4, "pattern Plain argument form")
        var tag = integer(interp, w, 2)
        var series: Int
        try:
            series = Int(word(w, 3))
        except:
            series = next_series_tag(s) if tag in s.patterns_state.series else tag
            inline_series(s, interp, w, 3, series)
        add_plain_pattern(s, tag, series)
        in_pattern = True
    elif command == "::strut_end_pattern":
        end_pattern(s)
        in_pattern = False
    elif command == "groundMotion":
        _ground_motion(s, interp, n, w)
    elif command in ["imposedMotion", "imposedSupportMotion"]:
        require(s.patterns_state.active_support, command + " outside MultipleSupport")
        require(n == 4, command + " argument form")
        impose_ground_motion(s, integer(interp, w, 1), integer(interp, w, 2), integer(interp, w, 3))
    elif command == "remove":
        expect(n >= 2, "remove expects an object type")
        var kind = word(w, 1)
        if kind == "recorders":
            require(n == 2, "remove recorders arguments")
            remove_recorders(s)
        elif kind == "recorder":
            require(n == 3, "remove recorder arguments")
            remove_recorders(s, integer(interp, w, 2))
        elif kind in ["sp", "SPconstraint"]:
            expect(n == 4, "remove " + kind + " expects node and DOF")
            remove_sp(s, integer(interp, w, 2), integer(interp, w, 3))
        else:
            require(
                kind in ["loadPattern", "node", "element", "ele", "parameter"], "remove " + kind
            )
            expect(n == 3, "remove " + kind + " expects a tag")
            var tag = integer(interp, w, 2)
            if kind == "loadPattern":
                remove_plain_pattern(s, tag)
            elif kind == "node":
                remove_node(s, tag)
            elif kind == "parameter":
                if tag in s.analysis_state.permeability_parameters:
                    _ = s.analysis_state.permeability_parameters.pop(tag)
            else:
                remove_element(s, tag)
    elif command == "timeSeries":
        handle_time_series(s, interp, n, w)


def _uniform_excitation(mut s: CaseBuilder, interp: Raw, n: Int, w: Words) raises:
    require(
        n >= 6 and n % 2 == 0, "UniformExcitation expects tag direction -accel series ?-vel0 value?"
    )
    var tag = integer(interp, w, 2)
    var direction = integer(interp, w, 3)
    var accel: Optional[Int] = None
    var velocity = 0.0
    for i in range(4, n, 2):
        var option = word(w, i)
        if option == "-accel":
            accel = _series_reference(s, interp, w, i + 1)
        elif option == "-vel0":
            velocity = number(interp, w, i + 1)
        else:
            require(False, "UniformExcitation option " + option)
    require(Bool(accel), "UniformExcitation without -accel")
    if s.analysis_state.eigen_initialized_transient:
        velocity = 0.0
    add_uniform_excitation(s, tag, direction, accel.value(), velocity)
    result(interp, "")


def _series_reference(mut s: CaseBuilder, interp: Raw, w: Words, index: Int) raises -> Int:
    try:
        return Int(word(w, index))
    except:
        var tag = next_series_tag(s)
        inline_series(s, interp, w, index, tag)
        return tag


def _ground_motion(mut s: CaseBuilder, interp: Raw, n: Int, w: Words) raises:
    require(s.patterns_state.active_support, "groundMotion outside MultipleSupport")
    require(
        n >= 5 and n % 2 == 1 and word(w, 2) in ["Series", "Plain"], "groundMotion argument form"
    )
    var tag = integer(interp, w, 1)
    var motion = SupportMotionInput(-1, -1, -1, -1, -1, 1.0)
    var dt = 0.01
    for i in range(3, n, 2):
        var option = word(w, i)
        if option in ["-disp", "-displacement"]:
            motion.time_series = _series_reference(s, interp, w, i + 1)
        elif option in ["-vel", "-velocity"]:
            motion.velocity_series = _series_reference(s, interp, w, i + 1)
        elif option in ["-accel", "-acceleration"]:
            motion.acceleration_series = _series_reference(s, interp, w, i + 1)
        elif option in ["-dtInt", "-dtIntegrator", "-deltaT"]:
            dt = number(interp, w, i + 1)
            require(isfinite(dt), "groundMotion integration time step")
        elif option in ["-fact", "-factor", "-scale"]:
            motion.factor = number(interp, w, i + 1)
        else:
            require(
                option in ["-int", "-integrator"] and word(w, i + 1) == "Trapezoidal",
                "groundMotion option " + option,
            )
    require(
        motion.time_series >= 0 or motion.velocity_series >= 0 or motion.acceleration_series >= 0,
        "groundMotion without a time series",
    )
    add_ground_motion(s, tag, motion, dt)
    result(interp, "")
