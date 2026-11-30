from solver.run_case.nonlinear_convergence import ConvergenceTestOptions


struct AnalysisState:
    var step: Optional[Float64]
    var load_control_bounds: Optional[Tuple[Int, Float64, Float64]]
    var steps: Int
    var system: String
    var numberer: String
    var static_analysis: Bool
    var test_type: String
    var test_options: ConvergenceTestOptions
    var tolerance: Float64
    var max_iterations: Int

    def __init__(out self):
        self.step = None
        self.load_control_bounds = None
        self.steps = 0
        self.system = "BandGeneral"
        self.numberer = ""
        self.static_analysis = False
        self.test_type = "NormUnbalance"
        self.test_options = ConvergenceTestOptions(2, 0)
        self.tolerance = 1e-6
        self.max_iterations = 25
