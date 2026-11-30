from engine_api.case_builder import CaseBuilder
from solver.run_case.input_types import constraint_handler_tag
from solver.run_case.nonlinear_convergence import ConvergenceTestOptions
from ..arguments import (
    Raw,
    Words,
    expect,
    require,
    word,
    integer,
    number,
    result,
    optional_integer,
    optional_number,
)
from engine_api.builder.analysis import analyze


def handle(
    mut s: CaseBuilder, mut in_pattern: Bool, interp: Raw, command: String, n: Int, w: Words
) raises:
    if command == "system":
        require(
            n == 2
            and word(w, 1) in ["BandSPD", "ProfileSPD", "BandGeneral", "BandGen"]
            and s.analysis_state.steps == 0
        )
        s.analysis_state.system = "BandGeneral" if word(w, 1) == "BandGen" else word(w, 1)
    elif command == "numberer":
        require(n == 2 and word(w, 1) in ["RCM", "Plain"] and s.analysis_state.steps == 0)
        s.analysis_state.numberer = word(w, 1)
    elif command == "constraints":
        require(
            n == 2 and word(w, 1) in ["Plain", "Transformation"] and s.analysis_state.steps == 0
        )
        s.input.analysis.constraints = word(w, 1)
        s.input.analysis.constraints_tag = constraint_handler_tag(word(w, 1))
    elif command == "algorithm":
        require(n == 2 and word(w, 1) in ["Linear", "Newton"] and s.analysis_state.steps == 0)
    elif command == "analysis":
        require(n == 2 and word(w, 1) == "Static" and s.analysis_state.steps == 0)
        s.analysis_state.static_analysis = True
    elif command == "test":
        expect(n >= 2, "test type is required")
        var kind = word(w, 1)
        require(
            kind in ["NormUnbalance", "NormDispIncr", "EnergyIncr"] and s.analysis_state.steps == 0,
            "test " + kind,
        )
        expect(
            4 <= n <= 7, "test " + kind + " expects tol maxIters ?printFlag? ?normType? ?maxTol?"
        )
        var tolerance = number(interp, w, 2)
        var max_iterations = integer(interp, w, 3)
        var options = ConvergenceTestOptions(
            optional_integer(interp, w, n, 5, 2),
            optional_integer(interp, w, n, 4, 0),
        )
        if n == 7:
            options.max_tol = number(interp, w, 6)
        s.analysis_state.test_type = kind
        s.analysis_state.test_options = options
        s.analysis_state.tolerance = tolerance
        s.analysis_state.max_iterations = max_iterations
    elif command == "integrator":
        expect(n >= 2, "integrator type is required")
        var kind = word(w, 1)
        require(kind == "LoadControl" and s.analysis_state.steps == 0, "integrator " + kind)
        expect(n >= 3, "LoadControl expects dLambda ?Jd minLambda maxLambda?")
        require(n == 3 or n == 6, "LoadControl trailing arguments")
        var step = number(interp, w, 2)
        var bounds: Optional[Tuple[Int, Float64, Float64]] = None
        if n == 6:
            bounds = (integer(interp, w, 3), number(interp, w, 4), number(interp, w, 5))
        s.analysis_state.step = step
        s.analysis_state.load_control_bounds = bounds
    elif command == "analyze":
        expect(n == 2, "analyze expects the number of steps")
        expect(s.analysis_state.static_analysis, "analysis type must be set before analyze")
        expect(Bool(s.analysis_state.step), "static analysis requires an integrator")
        analyze(s, integer(interp, w, 1))
        result(interp, "0")
    elif command == "nodeDisp":
        expect(n >= 2 and s.dimension > 0, "nodeDisp expects a node id")
        _ = integer(interp, w, 1)
        if n >= 3:
            _ = integer(interp, w, 2)
            result(interp, "0.0")
        else:
            var values = String()
            for i in range(s.dofs):
                if i > 0:
                    values += " "
                values += "0.0"
            result(interp, values)
