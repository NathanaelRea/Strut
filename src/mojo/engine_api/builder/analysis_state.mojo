from materials.uniaxial.core import UniMaterialDef
from .nd_materials_state import NDMaterialStageState
from solver.run_case.input_types import (
    AnalysisInput,
    AutoConstraintOptions,
    RayleighInput,
    MaterialStageInput,
    PermeabilityUpdate,
    ElementParameterUpdate,
    PrescribedPressureInput,
    SolverAttemptInput,
    analysis_algorithm_tag,
)
from solver.run_case.nonlinear_convergence import ConvergenceTestOptions


struct AnalysisState:
    var pending_samples: List[Int]
    var active_recorder_tags: List[Int]
    var recorder_tags: List[Int]
    var recorder_pools_need_compaction: Bool
    var material_stages: List[MaterialStageInput]
    var nd_material_stages: NDMaterialStageState
    var parameter_values: Dict[Int, Float64]
    var node_parameters: Dict[Int, Tuple[Int, Int, String]]
    var load_parameters: Dict[Int, Tuple[Int, Int, String]]
    var solid_parameters: Dict[Int, List[Tuple[Int, String]]]
    var permeability_parameters: Dict[Int, Tuple[Int, String]]
    var permeability_updates: List[PermeabilityUpdate]
    var truss_material_parameters: Dict[Int, UniMaterialDef]
    var quad_up_parameter_updates: List[ElementParameterUpdate]
    var asd_boundary_updates: List[ElementParameterUpdate]
    var lysmer_updates: List[ElementParameterUpdate]
    var rocking_updates: List[ElementParameterUpdate]
    var prescribed_pressures: List[PrescribedPressureInput]
    var initial_state_active: Bool
    var initial_state_reset: Optional[Bool]
    var preserve_newmark_on_initial_state_reset: Bool
    var pending_contact_friction: Optional[Bool]
    var pending_initialize: Bool
    var previous_initialize: Bool
    var modified_newton_has_run: Bool
    var modified_newton_system_changed: Bool
    var modified_newton_system_resized: Bool
    var removed_nodes: List[Int]
    var removed_elements: List[Int]
    var pending_removed_nodes: List[Int]
    var pending_removed_elements: List[Int]
    var regions: Dict[Int, Tuple[List[Int], List[Int]]]
    var rayleigh: RayleighInput
    var node_rayleigh: Dict[Int, Float64]
    var algorithm: SolverAttemptInput
    var load_control_has_run: Bool
    var displacements: Dict[Tuple[Int, Int], Float64]
    var static_path_has_run: Bool
    var current_time: Float64
    var start_time: Optional[Float64]
    var creep_enabled: Bool
    var eigen_modes: Int
    var eigen_standard: Bool
    var eigen_largest: Bool
    var eigen_arpack: Bool
    var eigen_full_gen_lapack: Bool
    var eigen_initialized_transient: Bool
    var transient_handler_initialized: Bool
    var modal_damping_matrix: Bool
    var modal_damping: List[Float64]
    var modal_damping_modes: Int
    var previous_pattern_tag: Int
    var steps: Int
    var has_system: Bool
    var superlu_replaced: Bool
    var system: String
    var system_options: List[String]
    var has_constraints: Bool
    var penalty_sp: Float64
    var penalty_mp: Float64
    var numberer: String
    var pending_tcl_numberer: Optional[String]
    var transient_analysis: Bool
    var variable_transient_analysis: Bool
    var adaptive_time_unresolved: Bool
    var integrator: Optional[AnalysisInput]
    var static_integrator: Bool
    var linear_algorithm: Bool
    var static_analysis: Bool
    var tcl_static_analysis: Bool
    var pending_tcl_handler: Optional[Tuple[String, Int, Float64, Float64, AutoConstraintOptions]]
    var has_test: Bool
    var test_type: String
    var test_options: ConvergenceTestOptions
    var tolerance: Float64
    var max_iterations: Int

    def __init__(out self):
        self.pending_samples = []
        self.active_recorder_tags = []
        self.recorder_tags = []
        self.recorder_pools_need_compaction = False
        self.material_stages = []
        self.nd_material_stages = NDMaterialStageState()
        self.parameter_values = {}
        self.node_parameters = {}
        self.load_parameters = {}
        self.solid_parameters = {}
        self.permeability_parameters = {}
        self.permeability_updates = []
        self.truss_material_parameters = {}
        self.quad_up_parameter_updates = []
        self.asd_boundary_updates = []
        self.lysmer_updates = []
        self.rocking_updates = []
        self.prescribed_pressures = []
        self.initial_state_active = False
        self.initial_state_reset = None
        self.preserve_newmark_on_initial_state_reset = False
        self.pending_contact_friction = None
        self.pending_initialize = False
        self.previous_initialize = False
        self.modified_newton_has_run = False
        self.modified_newton_system_changed = False
        self.modified_newton_system_resized = False
        self.removed_nodes = []
        self.removed_elements = []
        self.pending_removed_nodes = []
        self.pending_removed_elements = []
        self.regions = {}
        self.rayleigh = RayleighInput()
        self.node_rayleigh = {}
        self.algorithm = SolverAttemptInput()
        self.algorithm.algorithm = "Newton"
        self.algorithm.algorithm_tag = analysis_algorithm_tag("Newton")
        self.load_control_has_run = False
        self.displacements = {}
        self.static_path_has_run = False
        self.current_time = 0.0
        self.start_time = None
        self.creep_enabled = False
        self.eigen_modes = 0
        self.eigen_standard = False
        self.eigen_largest = False
        self.eigen_arpack = True
        self.eigen_full_gen_lapack = False
        self.eigen_initialized_transient = False
        self.transient_handler_initialized = False
        self.modal_damping_matrix = True
        self.modal_damping = []
        self.modal_damping_modes = -1
        self.previous_pattern_tag = -1
        self.steps = 0
        self.has_system = False
        self.superlu_replaced = False
        self.system = "BandGeneral"
        self.system_options = []
        self.has_constraints = False
        self.penalty_sp = 0.0
        self.penalty_mp = 0.0
        self.numberer = ""
        self.pending_tcl_numberer = None
        self.transient_analysis = False
        self.variable_transient_analysis = False
        self.adaptive_time_unresolved = False
        self.integrator = None
        self.static_integrator = False
        self.linear_algorithm = False
        self.static_analysis = False
        self.tcl_static_analysis = False
        self.pending_tcl_handler = None
        self.has_test = False
        self.test_type = "NormUnbalance"
        self.test_options = ConvergenceTestOptions(2, 0)
        self.tolerance = 1e-6
        self.max_iterations = 25
