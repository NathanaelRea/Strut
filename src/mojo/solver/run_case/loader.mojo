from std.utils import StaticTuple
from solver.assembly.context import AssemblyModel, AutoConstraintGroup, LagrangeGroup
from sections.shell_rebar_bank import ShellRebarBank
from solver.frequency_damping import FrequencyDampingHistory
from solver.rocking_numeric import use_frame_lapack
from .material_namespaces import lower_material_definitions, lower_material_namespaces
from elements.tfp_state import TFPHistory
from elements.fp_ptv_state import FPPTVHistory
from materials.uniaxial.continuum import continuum_j2_tangent
from materials.j2_plasticity import J2History, J2Vector, j2_trial
from sections.fiber2d import BeamYieldPoint
from sections.fiber2d import AxialEquilibriumPoint
from elements.tpb1d import tpb1d_material
from sections.interaction import InteractionSection
from sections.fiber2d import interaction_section_from_input
from sections.parallel_frame import expand_parallel_frames
from materials.uniaxial.catalogue import (
    is_direct_uniaxial_kind,
    is_simple_soil_kind,
    lower_concrete,
    lower_elastic,
    lower_ent,
    lower_envelope_material,
    lower_simple_soil,
    lower_smooth_hysteretic,
    lower_viscous,
    lower_viscous_damper,
)
from solver.run_case.uniaxial_input import lower_concrete02_input, lower_steel01_input
from solver.run_case.steel02_input import lower_steel02_input
from solver.run_case.analysis_context import AnalysisDomain, AnalysisModel
from elements.mixed_beam_section import MixedPointFiber, MixedPointSection
from elements.mixed_beam_column import mixed_beam_history_size
from solver.run_case.joint2d_input import expand_joint2d_center_nodes
from solver.run_case.joint3d_input import expand_joint3d_center_nodes, joint3d_point
from elements.joint3d import joint_arm_matrix
from elements.elastic_timoshenko_mass import consistent_beam_mass
from solver.assembly.frame_mass import FrameMass, lumped_beam_end_mass
from elements.acoustic_hex import acoustic_hex_matrices
from elements.wave_boundary3d import (
    spatial_acoustic_interface,
    spatial_acoustic_boundary,
    spatial_viscous_boundary,
)
from elements.continuum import ContinuumVector
from elements.fluid_structure2d import (
    AcousticPoint,
    AcousticPoints,
    acoustic_fluid_matrices,
    acoustic_interface_matrices,
    acoustic_boundary_matrices,
)
from solver.assembly.stiffness_internal_links import matrix_link_inertance
from elements.inertia_truss import inertia_truss_direction, inertia_truss_mass
from elements.py_macro2d import PyMacroHistory
from elements.masonry_panel import MasonryCoord, MasonryNodes, MasonryPanel
from elements.lehigh_joint import LehighJointGeometry
from elements.updated_lagrangian_beam import GnlVector
from elements.n4_biaxial_truss import N4BiaxialGeometry, N4Displacements
from elements.corot_truss import TrussVector
from elements.shell_asd_t3 import ASDT3SecStif
from elements.mvlem_3d import MVLEM3DGeometry, WallCornerPoints, WallPoint, prepare_wall3d_height
from elements.bearing_state import BearingHistory, BEARING_EPSILON, TriplePendulumHistory
from elements.multi_fp_2d import MultiFP2dHistory
from elements.rubber_bearing import RubberBearingHistory
from solver.run_case.analysis.penalty import PenaltyMPRows
from sections.fiber3d import (
    CONCRETE01_BANKED_SLOT_BYTES,
    CONCRETE02_BANKED_SLOT_BYTES,
    STEEL02_BANKED_SLOT_BYTES,
    fiber_history_defer_for_model,
)
from sections.beam_aggregator import (
    axial_bending_components,
    elastic_aggregator_3d,
    fiber_aggregated_shear_flexibility,
    planar_beam_aggregator,
)
from std.collections import Array, List
from elements.continuum import continuum_dimension
from elements.force_beam_column2d import force_beam_column2d_fiber_state_count
from elements.force_beam_column_cbdi import CBDI_2D_STATE_SIZE
from elements.force_beam_column3d import force_beam_column3d_fiber_state_count
from sections.nd_fiber_input import nd_fiber_from_input
from sections.plate_fiber import elastic_plate_fiber_base
from sections.shell_layered import plate_fiber_section_definition
from materials.von_papa_damage import von_papa_parameter
from elements.shell_mass import ShellMass, shell_quad_mass, shell_triangle_mass
from materials.uniaxial.core import CoupledForceHistory
from elements import (
    beam_integration_validate_or_abort,
    link_element_dof_count,
    two_node_link_internal_dir,
    zero_length_internal_dir,
)
from std.math import pow, sqrt
from materials.uniaxial.core import configure_asd_concrete_1d_length, asd_concrete_1d_controlled
from elements.actuator_channel import (
    ActuatorChannel,
    AdapterChannel,
    RemoteElementClient,
    RemoteTestServer,
)
from std.os import abort

from materials import (
    UniMaterialDef,
    UniMaterialState,
    uni_mat_initial_tangent,
    uni_mat_is_elastic,
)
from materials.fsam import FSAMParameters, FSAMState, PanelVector
from materials.uniaxial.ops import fsam_set_trial_strain
from materials.uniaxial.core import UniMaterialLeafState, concrete02_is_definition
from materials.uniaxial.fatigue import FatigueParameters
from materials.uniaxial.parallel import (
    add_strain_limits,
    make_parallel_def,
    make_series_def,
    make_single_child_def,
)
from materials.uniaxial.min_max import StrainLimits
from solver.assembly.shell_cache import shell9_points
from solver.assembly.surface_cache import SurfaceAssemblyCache
from solver.dof import node_dof_index, require_dof_in_range
from elements.quad_up import quad_up_displacement_dof
from solver.amd_order import amd_order
from solver.reorder import (
    build_node_adjacency_typed,
    opensees_rcm_node_order,
    is_parallel_numberer,
    min_degree_order,
    rcm_order,
)
from solver.run_case.helpers import (
    _aggregator_section2d_expected_state_count,
    _aggregator_section3d_expected_state_count,
    _collapse_vector_by_mpc,
    _write_run_progress,
)
from solver.run_case.initial_nd_input import initial_nd_chain
from solver.assembly.section_link import section_link_directions
from solver.run_case.input_types import (
    AnalysisInput,
    CaseInput,
    DampingInput,
    ElementLoadInput,
    ElementInput,
    EquationConstraintInput,
    MaterialInput,
    MPConstraintInput,
    NodeInput,
    RayleighInput,
    RecorderInput,
    SectionInput,
    SolverAttemptInput,
    StageInput,
    UniformExcitationInput,
    beam_integration_tag,
    uses_default_newmark,
)
from solver.time_series import TimeSeriesInput, find_time_series_input
from sections import (
    FiberCell,
    FiberSection2dDef,
    FiberSection3dDef,
    append_fiber_section2d_from_input,
    append_fiber_section3d_from_input,
    fiber_section2d_runtime_alloc_instances,
    fiber_section3d_runtime_alloc_instances,
    fiber_section3d_runtime_reserve_instances,
    LayeredShellSectionDef,
    append_layered_shell_section_from_input,
    layered_shell_runtime_alloc_instances,
)
from strut_io import py_len
from tag_types import (
    AnalysisTypeTag,
    AnalysisSystemTag,
    BeamIntegrationTag,
    ConstraintHandlerTag,
    ElementLoadTypeTag,
    ElementTypeTag,
    ForceBeamModeTag,
    GeomTransfTag,
    IntegratorTypeTag,
    LinkDirectionTag,
    NumbererTag,
    PatternTypeTag,
    RecorderTypeTag,
    UniMaterialTypeTag,
)


def beam_gt_analysis_supported(analysis: AnalysisInput) -> Bool:
    return analysis.type_tag == AnalysisTypeTag.StaticNonlinear or (
        analysis.type_tag == AnalysisTypeTag.TransientNonlinear and uses_default_newmark(analysis)
    )


struct RunCaseState(Movable):
    var model: AnalysisModel
    var domain: AnalysisDomain

    var node_has_z: List[Bool]
    var node_constraint_offsets: List[Int]
    var node_constraint_pool: List[Int]

    var elem_count: Int
    var element_loads: List[ElementLoadInput]
    var elem_load_offsets: List[Int]
    var elem_load_pool: List[Int]
    var elem_material_offsets: List[Int]
    var elem_material_pool: List[Int]
    var elem_dof_counts: List[Int]

    var F_total: List[Float64]

    var analysis: AnalysisInput
    var analysis_type: String
    var analysis_type_tag: Int
    var steps: Int
    var modal_num_modes: Int
    var constraints_handler: String
    var constraints_handler_tag: Int
    var use_banded_linear: Bool
    var use_banded_nonlinear: Bool
    var penalty_sp_dofs: List[Int]
    var supports_linear_transient_fast_path: Bool

    var rep_dof: List[Int]
    var active_index_by_dof: List[Int]

    var rayleigh: RayleighInput
    var analysis_integrator_targets_pool: List[Float64]
    var analysis_solver_chain_pool: List[SolverAttemptInput]
    var stages: List[StageInput]
    var ts_index: Int
    var pattern_type: String
    var pattern_type_tag: Int
    var uniform_excitations: List[UniformExcitationInput]
    var rayleigh_alpha_m: Float64
    var rayleigh_beta_k: Float64
    var rayleigh_beta_k_init: Float64
    var rayleigh_beta_k_comm: Float64
    var recorder_material_by_id: List[Int]
    var material_index_by_raw_id: List[Int]
    var nd_material_alias: Dict[Int, Int]

    @inline(.never)
    def __deinit__(deinit self):
        # Share field cleanup across the loader and analysis error paths.
        pass

    def __init__(out self):
        self.model = AnalysisModel()
        self.domain = AnalysisDomain()
        self.node_has_z = []
        self.node_constraint_offsets = []
        self.node_constraint_pool = []
        self.elem_count = 0
        self.element_loads = []
        self.elem_load_offsets = []
        self.elem_load_pool = []
        self.elem_material_offsets = []
        self.elem_material_pool = []
        self.elem_dof_counts = []
        self.F_total = []
        self.analysis = AnalysisInput()
        self.analysis_type = ""
        self.analysis_type_tag = AnalysisTypeTag.Unknown
        self.steps = 0
        self.modal_num_modes = 0
        self.constraints_handler = "Plain"
        self.constraints_handler_tag = ConstraintHandlerTag.Plain
        self.use_banded_linear = False
        self.use_banded_nonlinear = False
        self.penalty_sp_dofs = []
        self.supports_linear_transient_fast_path = False
        self.rep_dof = []
        self.active_index_by_dof = []
        self.rayleigh = RayleighInput()
        self.analysis_integrator_targets_pool = []
        self.analysis_solver_chain_pool = []
        self.stages = []
        self.ts_index = -1
        self.pattern_type = "Plain"
        self.pattern_type_tag = PatternTypeTag.Plain
        self.uniform_excitations = []
        self.rayleigh_alpha_m = 0.0
        self.rayleigh_beta_k = 0.0
        self.rayleigh_beta_k_init = 0.0
        self.rayleigh_beta_k_comm = 0.0
        self.recorder_material_by_id = []
        self.material_index_by_raw_id = []
        self.nd_material_alias = {}


def _set_elem_dof(mut elem: ElementInput, idx: Int, value: Int):
    if idx == 0:
        elem.dof_1 = value
    elif idx == 1:
        elem.dof_2 = value
    elif idx == 2:
        elem.dof_3 = value
    elif idx == 3:
        elem.dof_4 = value
    elif idx == 4:
        elem.dof_5 = value
    elif idx == 5:
        elem.dof_6 = value
    elif idx == 6:
        elem.dof_7 = value
    elif idx == 7:
        elem.dof_8 = value
    elif idx == 8:
        elem.dof_9 = value
    elif idx == 9:
        elem.dof_10 = value
    elif idx == 10:
        elem.dof_11 = value
    elif idx == 11:
        elem.dof_12 = value
    elif idx == 12:
        elem.dof_13 = value
    elif idx == 13:
        elem.dof_14 = value
    elif idx == 14:
        elem.dof_15 = value
    elif idx == 15:
        elem.dof_16 = value
    elif idx == 16:
        elem.dof_17 = value
    elif idx == 17:
        elem.dof_18 = value
    elif idx == 18:
        elem.dof_19 = value
    elif idx == 19:
        elem.dof_20 = value
    elif idx == 20:
        elem.dof_21 = value
    elif idx == 21:
        elem.dof_22 = value
    elif idx == 22:
        elem.dof_23 = value
    elif idx == 23:
        elem.dof_24 = value
    else:
        elem.extra_dofs[idx - 24] = value


def _set_elem_material(mut elem: ElementInput, idx: Int, value: Int):
    if idx == 0:
        elem.material_1 = value
    elif idx == 1:
        elem.material_2 = value
    elif idx == 2:
        elem.material_3 = value
    elif idx == 3:
        elem.material_4 = value
    elif idx == 4:
        elem.material_5 = value
    else:
        elem.material_6 = value


def _set_elem_damp_material(mut elem: ElementInput, idx: Int, value: Int):
    if idx == 0:
        elem.damp_material_1 = value
    elif idx == 1:
        elem.damp_material_2 = value
    elif idx == 2:
        elem.damp_material_3 = value
    elif idx == 3:
        elem.damp_material_4 = value
    elif idx == 4:
        elem.damp_material_5 = value
    else:
        elem.damp_material_6 = value


def _remap_compact_index_or_abort(raw_id: Int, raw_to_compact: List[Int], label: String) -> Int:
    if raw_id < 0:
        return -1
    if raw_id >= len(raw_to_compact) or raw_to_compact[raw_id] < 0:
        abort(label + " not found")
    return raw_to_compact[raw_id]


def remap_fiber_recorder_materials(mut recorders: List[RecorderInput], material_by_id: List[Int]):
    for i in range(len(recorders)):
        ref recorder = recorders[i]
        if (
            recorder.type_tag == RecorderTypeTag.SectionFiberStressStrain
            and recorder.fiber_material >= 0
        ):
            var tag = recorder.fiber_material
            if recorder.continuum_response and (
                tag >= len(material_by_id) or material_by_id[tag] < 0
            ):
                # A coordinate selector with no matching material has no response.
                recorder.fiber_material = -2
            else:
                recorder.fiber_material = _remap_compact_index_or_abort(
                    tag, material_by_id, "fiber recorder uniaxial material"
                )


def _set_elem_dir(mut elem: ElementInput, idx: Int, value: Int):
    if idx == 0:
        elem.dir_1 = value
    elif idx == 1:
        elem.dir_2 = value
    elif idx == 2:
        elem.dir_3 = value
    elif idx == 3:
        elem.dir_4 = value
    elif idx == 4:
        elem.dir_5 = value
    else:
        elem.dir_6 = value


def _element_supports_linear_transient_fast_path(
    elem: ElementInput, sections_by_id: List[SectionInput]
) -> Bool:
    if elem.adapter or elem.actuator or elem.vertical_gate or elem.masonry_panel:
        return False
    if elem.gnl_beam and not elem.gnl_beam.value()[2]:
        return False
    if elem.component_stiffness or elem.spring_count > 0 or elem.type == "N4BiaxialTruss":
        return False
    if elem.has_pdelta and (len(elem.link_matrix) != 0 or elem.type == "twoNodeLinkSection"):
        return False
    if elem.type == "corotTruss" and elem.truss_aux:
        return False
    if elem.truss_initial_displacement != SIMD[DType.float64, 4](0.0):
        return False
    if (
        elem.type_tag == ElementTypeTag.ElasticBeamColumn2d
        or elem.type_tag == ElementTypeTag.ElasticBeamColumn3d
        or elem.type_tag == ElementTypeTag.Truss
        or elem.type_tag == ElementTypeTag.ZeroLength
        or elem.type_tag == ElementTypeTag.TwoNodeLink
        or elem.type_tag == ElementTypeTag.MVLEM
        or elem.type_tag == ElementTypeTag.FourNodeQuad
        or elem.type_tag == ElementTypeTag.Tri31
        or elem.type_tag == ElementTypeTag.Continuum
        or (
            elem.type_tag == ElementTypeTag.Shell
            and elem.type
            not in ["ShellNLDKGQ", "ShellNLDKGT", "ShellNLDKGQThermal", "ShellNLDKGTThermal"]
            and elem.type != "ASDShellT3"
            and (elem.type != "ASDShellQ4" or elem.geom_tag != GeomTransfTag.Corotational)
        )
    ):
        return True
    if elem.type_tag == ElementTypeTag.ZeroLengthSection:
        if elem.section < 0 or elem.section >= len(sections_by_id):
            return False
        var sec = sections_by_id[elem.section]
        return sec.type == "ElasticSection2d" or sec.type == "ElasticSection3d"
    return False


def _require_elastic_beam_aggregator(
    sec: SectionInput,
    sections: List[SectionInput],
    uniaxial_defs: List[UniMaterialDef],
    uniaxial_def_by_id: List[Int],
    beam_col_type: String,
) raises:
    var section = sec
    for _ in range(len(sections)):
        if section.type not in ["AggregatorSection2d", "AggregatorSection3d"]:
            return
        var materials = section.aggregator_materials
        if section.aggregator_order[0] == 0:
            materials = StaticTuple[Int, 6](
                section.axial_material,
                section.flexural_material,
                section.moment_y_material,
                section.torsion_material,
                section.shear_y_material,
                section.shear_z_material,
            )
        for i in range(6):
            var material = materials[i]
            if material >= 0:
                var index = uniaxial_def_by_id[material]
                if index < 0 or not uni_mat_is_elastic(uniaxial_defs[index]):
                    raise Error(beam_col_type + " does not support nonelastic Aggregator materials")
        if section.base_section < 0:
            return
        section = sections[section.base_section]
    raise Error(beam_col_type + " does not support cyclic Aggregator base sections")


def _coerce_aggregator_section2d_for_beam_column(
    mut sec: SectionInput,
    sections_by_id: List[SectionInput],
    uniaxial_defs: List[UniMaterialDef],
    uniaxial_def_by_id: List[Int],
    beam_col_type: String,
) raises -> SectionInput:
    if sec.type != "AggregatorSection2d":
        return sec
    _require_elastic_beam_aggregator(
        sec, sections_by_id, uniaxial_defs, uniaxial_def_by_id, beam_col_type
    )
    if sec.base_section >= 0 and sections_by_id[sec.base_section].type == "ElasticSection2d":
        var base = sections_by_id[sec.base_section]
        if (
            base.type != "ElasticSection2d"
            or sec.axial_material >= 0
            or sec.flexural_material >= 0
            or sec.shear_y_material < 0
            or sec.shear_z_material >= 0
            or sec.moment_y_material >= 0
            or sec.torsion_material >= 0
        ):
            abort(beam_col_type + " expects a single Vy addition to an elastic 2D base section")
        base.id = sec.id
        base.shear_rigidity_y = _elastic_aggregated_shear_rigidity(
            base.shear_rigidity_y, sec.shear_y_material, uniaxial_defs, uniaxial_def_by_id
        )
        return base
    var axial: Int
    var flexural: Int
    (axial, flexural) = axial_bending_components(sec, sections_by_id, uniaxial_def_by_id)
    var axial_def = uniaxial_defs[axial]
    var flexural_def = uniaxial_defs[flexural]
    sec.type = "ElasticSection2d"
    sec.E = 1.0
    sec.A = uni_mat_initial_tangent(axial_def)
    sec.I = uni_mat_initial_tangent(flexural_def)
    sec.shear_rigidity_y = _elastic_aggregated_shear_rigidity(
        0.0, sec.shear_y_material, uniaxial_defs, uniaxial_def_by_id
    )
    if sec.A <= 0.0 or sec.I <= 0.0:
        abort(beam_col_type + " AggregatorSection2d surrogate stiffness must be positive")
    return sec


def _planar_aggregator_beam_section(
    var section: SectionInput,
    mut sections: List[SectionInput],
    definitions: List[UniMaterialDef],
    definitions_by_id: List[Int],
    mut fiber_definitions: List[FiberSection2dDef],
    mut fiber_index: List[Int],
    fibers: List[FiberCell],
    mut beam_section_by_id: Dict[Int, Int],
) raises -> Int:
    var original = section.id
    if original in beam_section_by_id:
        return beam_section_by_id[original]
    var definition = planar_beam_aggregator(
        section, sections, definitions, definitions_by_id, fiber_definitions, fiber_index, fibers
    )
    # Keep the source definition for other elements that use the same section.
    section.type = "FiberSection2d"
    section.nd_fiber = True
    section.id = len(sections)
    var index = section.id
    _ensure_id_slot(fiber_index, index)
    fiber_index[index] = len(fiber_definitions)
    fiber_definitions.append(definition^)
    beam_section_by_id[original] = index
    sections.append(section^)
    return index


def _hinge_end_materials(
    section: Int,
    sections_by_id: List[SectionInput],
    fiber_defs: List[FiberSection2dDef],
    fiber_index: List[Int],
    mut uniaxial_defs: List[UniMaterialDef],
    uniaxial_def_by_id: List[Int],
) raises -> Tuple[Int, Int]:
    ref end = sections_by_id[section]
    if end.type == "AggregatorSection2d":
        if (
            end.shear_y_material >= 0
            or end.shear_z_material >= 0
            or end.moment_y_material >= 0
            or end.torsion_material >= 0
            or end.aggregator_order[2] != 0
        ):
            raise Error("beamWithHinges Aggregator end sections require one P and one Mz response")
        return axial_bending_components(end, sections_by_id, uniaxial_def_by_id)

    var ea = 0.0
    var ei = 0.0
    if end.type == "ElasticSection2d":
        ea = end.E * end.A
        ei = end.E * end.I
    elif end.orbison:
        ea = end.orbison.value().ea
        ei = end.orbison.value().ei
    elif end.type == "FiberSection2d":
        ref definition = fiber_defs[fiber_index[section]]
        if definition.elastic_count != definition.fiber_count or not definition.initial_flex_valid:
            abort("beamWithHinges requires an elastic fiber end section")
        if abs(definition.initial_f01) > 1.0e-12 * sqrt(
            definition.initial_f00 * definition.initial_f11
        ):
            abort("beamWithHinges elastic fiber ends require uncoupled axial and bending response")
        ea = 1.0 / definition.initial_f00
        ei = 1.0 / definition.initial_f11
    else:
        abort("unsupported beamWithHinges end section")

    var axial = len(uniaxial_defs)
    uniaxial_defs.append(lower_elastic(ea, 0.0, 0.0, False))
    var flexural = len(uniaxial_defs)
    uniaxial_defs.append(lower_elastic(ei, 0.0, 0.0, False))
    return (axial, flexural)


def _elastic_aggregated_shear_rigidity(
    base: Float64,
    material: Int,
    uniaxial_defs: List[UniMaterialDef],
    uniaxial_def_by_id: List[Int],
) -> Float64:
    if material < 0:
        return base
    var index = uniaxial_def_by_id[material]
    if index < 0 or not uni_mat_is_elastic(uniaxial_defs[index]):
        abort("elastic beam section requires an elastic aggregated shear material")
    var rigidity = uni_mat_initial_tangent(uniaxial_defs[index])
    if rigidity <= 0.0:
        abort("aggregated shear stiffness must be positive")
    # Force interpolation applies the same shear to every response with
    # the same code. Their independent flexibilities add.
    if base != 0.0:
        return base * rigidity / (base + rigidity)
    return rigidity


def _coerce_aggregator_section3d_for_beam_column(
    sec: SectionInput,
    sections: List[SectionInput],
    uniaxial_defs: List[UniMaterialDef],
    uniaxial_def_by_id: List[Int],
) raises -> SectionInput:
    if sec.type != "AggregatorSection3d":
        return sec
    if (
        sec.base_section < 0
        or sec.axial_material >= 0
        or sec.flexural_material >= 0
        or sec.moment_y_material >= 0
        or sec.torsion_material >= 0
    ):
        raise Error("3D beam section Aggregator requires Vy or Vz and an elastic base")
    var base = sections[sec.base_section]
    if base.type != "ElasticSection3d":
        raise Error("3D beam section Aggregator requires an elastic 3D base")
    base.id = sec.id
    base.base_section = sec.base_section
    base.shear_rigidity_y = _elastic_aggregated_shear_rigidity(
        base.shear_rigidity_y, sec.shear_y_material, uniaxial_defs, uniaxial_def_by_id
    )
    base.shear_rigidity_z = _elastic_aggregated_shear_rigidity(
        base.shear_rigidity_z, sec.shear_z_material, uniaxial_defs, uniaxial_def_by_id
    )
    return base


def _elem_node(elem: ElementInput, idx: Int) -> Int:
    if idx == 0:
        return elem.node_index_1
    if idx == 1:
        return elem.node_index_2
    if idx == 2:
        return elem.node_index_3
    if idx == 3:
        return elem.node_index_4
    if elem.solid_extra_nodes:
        return elem.solid_extra_nodes.value()[idx - 4]
    return elem.extra_node_indices[idx - 4]


def _elem_material(elem: ElementInput, idx: Int) -> Int:
    if idx == 0:
        return elem.material_1
    if idx == 1:
        return elem.material_2
    if idx == 2:
        return elem.material_3
    if idx == 3:
        return elem.material_4
    if idx == 4:
        return elem.material_5
    return elem.material_6


def _elem_damp_material(elem: ElementInput, idx: Int) -> Int:
    if idx == 0:
        return elem.damp_material_1
    if idx == 1:
        return elem.damp_material_2
    if idx == 2:
        return elem.damp_material_3
    if idx == 3:
        return elem.damp_material_4
    if idx == 4:
        return elem.damp_material_5
    return elem.damp_material_6


def _mp_constraint_dof(mpc: MPConstraintInput, idx: Int) -> Int:
    if idx == 0:
        return mpc.dof_1
    if idx == 1:
        return mpc.dof_2
    if idx == 2:
        return mpc.dof_3
    if idx == 3:
        return mpc.dof_4
    if idx == 4:
        return mpc.dof_5
    return mpc.dof_6


def _mp_constraint_rigid_constrained_dof(mpc: MPConstraintInput, idx: Int) -> Int:
    if idx == 0:
        return mpc.rigid_constrained_dof_1
    if idx == 1:
        return mpc.rigid_constrained_dof_2
    return mpc.rigid_constrained_dof_3


def _mp_constraint_rigid_retained_dof(mpc: MPConstraintInput, idx: Int) -> Int:
    if idx == 0:
        return mpc.rigid_retained_dof_1
    if idx == 1:
        return mpc.rigid_retained_dof_2
    return mpc.rigid_retained_dof_3


def _mp_constraint_rigid_matrix_entry(mpc: MPConstraintInput, row: Int, col: Int) -> Float64:
    if row == 0:
        if col == 0:
            return mpc.rigid_matrix_11
        if col == 1:
            return mpc.rigid_matrix_12
        return mpc.rigid_matrix_13
    if row == 1:
        if col == 0:
            return mpc.rigid_matrix_21
        if col == 1:
            return mpc.rigid_matrix_22
        return mpc.rigid_matrix_23
    if col == 0:
        return mpc.rigid_matrix_31
    if col == 1:
        return mpc.rigid_matrix_32
    return mpc.rigid_matrix_33


def _find_damping_input(dampings: List[DampingInput], tag: Int) -> Int:
    for i in range(len(dampings)):
        if dampings[i].tag == tag:
            return i
    return -1


def _elem_dof(elem: ElementInput, idx: Int) -> Int:
    if idx >= 24 and elem.type == "ShellMITC9":
        return 6 * elem.extra_node_indices[idx // 6 - 4] + idx % 6
    if elem.type_tag == ElementTypeTag.SFIMVLEM3D and idx >= 24:
        return 6 * (elem.wall_internal_node_start + idx - 24)
    if elem.pml_dofs:
        return elem.pml_dofs.value()[idx]
    if elem.variable_dofs:
        return elem.variable_dofs.value()[idx]
    if elem.type_tag == ElementTypeTag.SFIMVLEM and idx >= 6:
        return node_dof_index(elem.wall_internal_node_start + idx - 6, 1, 3)
    if idx == 0:
        return elem.dof_1
    if idx == 1:
        return elem.dof_2
    if idx == 2:
        return elem.dof_3
    if idx == 3:
        return elem.dof_4
    if idx == 4:
        return elem.dof_5
    if idx == 5:
        return elem.dof_6
    if idx == 6:
        return elem.dof_7
    if idx == 7:
        return elem.dof_8
    if idx == 8:
        return elem.dof_9
    if idx == 9:
        return elem.dof_10
    if idx == 10:
        return elem.dof_11
    if idx == 11:
        return elem.dof_12
    if idx == 12:
        return elem.dof_13
    if idx == 13:
        return elem.dof_14
    if idx == 14:
        return elem.dof_15
    if idx == 15:
        return elem.dof_16
    if idx == 16:
        return elem.dof_17
    if idx == 17:
        return elem.dof_18
    if idx == 18:
        return elem.dof_19
    if idx == 19:
        return elem.dof_20
    if idx == 20:
        return elem.dof_21
    if idx == 21:
        return elem.dof_22
    if idx == 22:
        return elem.dof_23
    if idx == 23:
        return elem.dof_24
    if idx >= 32 and elem.type_tag == ElementTypeTag.SSPBrickUP:
        return elem.brick_up_midside_dof(idx)
    return elem.extra_dofs[idx - 24]


def _element_accepts_beam_load(elem: ElementInput, ndm: Int, ndf: Int) -> Bool:
    if ndm == 2 and ndf == 3:
        return (
            elem.type_tag == ElementTypeTag.ElasticBeamColumn2d
            or elem.type_tag == ElementTypeTag.ForceBeamColumn2d
            or elem.type_tag == ElementTypeTag.DispBeamColumn2d
            or elem.type == "dispBeamColumnInt"
        )
    if ndm == 3 and ndf == 6:
        return (
            elem.type_tag == ElementTypeTag.ElasticBeamColumn3d
            or elem.type_tag == ElementTypeTag.ForceBeamColumn3d
            or elem.type_tag == ElementTypeTag.DispBeamColumn3d
        )
    return False


def _validate_element_load_for_element(
    load: ElementLoadInput, elem: ElementInput, ndm: Int, ndf: Int
):
    if elem.inelastic_ys_beam:
        abort(elem.type + " currently supports nodal loading")
    if elem.gradient_beam:
        abort(elem.type + " currently supports nodal loading")
    if elem.pfem:
        abort(elem.type + " uses its body acceleration or external nodal loads")
    if elem.disp_asym_center:
        abort(elem.type + " currently supports nodal loading")
    if elem.type in [
        "timoshenkoBeamColumn2d",
        "timoshenkoBeamColumn3d",
        "dispBeamColumnNL2d",
        "dispBeamColumnNL3d",
    ] and load.type_tag not in [
        ElementLoadTypeTag.BeamUniform,
        ElementLoadTypeTag.BeamPoint,
    ]:
        abort(elem.type + " supports full-span uniform and point loads")
    if elem.type in ["elasticBeamColumnWarping", "dispBeamColumnWarping"]:
        abort(elem.type + " currently supports nodal loading")
    if elem.type in ["elasticForceBeamColumnWarping", "forceBeamColumnWarping"]:
        abort(elem.type + " currently supports nodal loading")

    if elem.masonry_panel:
        return
    if elem.lehigh_joint:
        # The source returns success without storing element loads.
        return
    if elem.component_stiffness:
        if load.type_tag not in [ElementLoadTypeTag.BeamUniform, ElementLoadTypeTag.BeamPoint]:
            abort("componentElement2d requires uniform or point beam loads")
        if (load.type_tag == ElementLoadTypeTag.BeamUniform and load.wx != 0.0) or (
            load.type_tag == ElementLoadTypeTag.BeamPoint and load.px != 0.0
        ):
            abort("componentElement2d requires transverse element loads")
        return
    if load.type_tag == ElementLoadTypeTag.SurfaceLoader:
        if elem.type not in ["SurfaceLoad", "TriSurfaceLoad"]:
            abort("surfaceLoad requires SurfaceLoad or TriSurfaceLoad")
        return
    if load.type_tag == ElementLoadTypeTag.SelfWeight:
        if (
            elem.type != "SSPquadUP"
            and elem.type != "bbarQuadUP"
            and elem.type != "brickUP"
            and elem.type != "bbarBrickUP"
            and elem.type != "20_8_BrickUP"
            and elem.type != "20NodeBrick"
        ):
            abort("selfWeight requires a supported solid element")
        return
    if load.type_tag == ElementLoadTypeTag.BeamTemp:
        if ndm != 2 or ndf != 3 or elem.type_tag != ElementTypeTag.ElasticBeamColumn2d:
            abort("beamTemp requires a planar modified elastic beam")
        return
    if load.type_tag == ElementLoadTypeTag.ShellThermal:
        if elem.type not in ["ShellMITC4Thermal", "ShellNLDKGQThermal", "ShellNLDKGTThermal"]:
            abort("shellThermal requires a thermal shell element")
        return
    if load.type_tag == ElementLoadTypeTag.BeamThermal:
        var planar = (
            ndm == 2
            and ndf == 3
            and elem.type_tag in [ElementTypeTag.DispBeamColumn2d, ElementTypeTag.ForceBeamColumn2d]
        )
        var spatial = ndm == 3 and ndf == 6 and elem.type_tag == ElementTypeTag.ForceBeamColumn3d
        if not elem.thermal_beam or not (planar or spatial):
            abort("beamThermal requires a thermal beam-column element")
        if spatial and load.thermal.count != 2:
            abort("spatial beamThermal requires a linear temperature gradient")
        return
    if elem.type_tag == ElementTypeTag.CatenaryCable:
        if load.type_tag != ElementLoadTypeTag.BeamUniform:
            abort("CatenaryCable only accepts beamUniform element loads")
        return
    if not _element_accepts_beam_load(elem, ndm, ndf):
        abort(
            load.type
            + " requires elasticBeamColumn"
            + String(ndm)
            + "d, forceBeamColumn"
            + String(ndm)
            + "d, or dispBeamColumn"
            + String(ndm)
            + "d"
        )
    if load.type_tag == ElementLoadTypeTag.BeamUniform:
        if ndm == 2 and ndf != 3:
            abort("beamUniform requires ndf=3")
        if ndm == 3 and ndf != 6:
            abort("beamUniform requires ndf=6")
        return
    if load.type_tag == ElementLoadTypeTag.BeamPoint:
        if load.x < 0.0 or load.x > 1.0:
            abort("beamPoint requires x in [0, 1]")
        if ndm == 2 and ndf != 3:
            abort("beamPoint requires ndf=3")
        if ndm == 3 and ndf != 6:
            abort("beamPoint requires ndf=6")
        return
    abort("unsupported element load type")


def resolve_uniform_excitations(
    inputs: List[UniformExcitationInput], time_series: List[TimeSeriesInput], ndm: Int, ndf: Int
) -> List[UniformExcitationInput]:
    if len(inputs) == 0:
        abort("UniformExcitation requires at least one excitation")
    var resolved: List[UniformExcitationInput] = []
    for i in range(len(inputs)):
        var excitation = inputs[i]
        if excitation.direction < 1 or excitation.direction > min(ndf, ndm * (ndm - 1) // 2 + ndm):
            abort("UniformExcitation direction out of range")
        var series_index = find_time_series_input(time_series, excitation.accel)
        if series_index < 0:
            abort("UniformExcitation accel time_series tag not found")
        excitation.accel = series_index
        resolved.append(excitation)
    return resolved^


def _build_element_load_index(
    element_loads: List[ElementLoadInput],
    typed_elements: List[ElementInput],
    elem_id_to_index: List[Int],
    ndm: Int,
    ndf: Int,
    mut elem_load_offsets: List[Int],
    mut elem_load_pool: List[Int],
):
    var elem_count = len(typed_elements)
    elem_load_offsets.resize(elem_count + 1, 0)
    for i in range(len(element_loads)):
        var load = element_loads[i]
        var elem_id = load.element
        if elem_id < 0 or elem_id >= len(elem_id_to_index) or elem_id_to_index[elem_id] < 0:
            abort("element load refers to unknown element")
        var elem_index = elem_id_to_index[elem_id]
        _validate_element_load_for_element(load, typed_elements[elem_index], ndm, ndf)
        if (
            load.type_tag == ElementLoadTypeTag.BeamPoint
            and typed_elements[elem_index].ignore_beam_point_load
        ):
            continue
        elem_load_offsets[elem_index + 1] += 1
    for e in range(elem_count):
        elem_load_offsets[e + 1] += elem_load_offsets[e]

    elem_load_pool.resize(elem_load_offsets[elem_count], -1)
    var next_slot = elem_load_offsets.copy()
    for i in range(len(element_loads)):
        var load = element_loads[i]
        var elem_index = elem_id_to_index[load.element]
        if (
            load.type_tag == ElementLoadTypeTag.BeamPoint
            and typed_elements[elem_index].ignore_beam_point_load
        ):
            continue
        var slot = next_slot[elem_index]
        elem_load_pool[slot] = i
        next_slot[elem_index] += 1


def _planar_beam_consistent_mass(elem: ElementInput, typed_nodes: List[NodeInput]) -> List[Float64]:
    ref a = typed_nodes[elem.node_index_1]
    ref b = typed_nodes[elem.node_index_2]
    var offsets = elem.component_offsets
    var dx = b.x - a.x + offsets[2] - offsets[0]
    var dy = b.y - a.y + offsets[3] - offsets[1]
    var length = sqrt(dx * dx + dy * dy)
    var c = dx / length
    var s = dy / length
    var l2 = length * length
    var local: List[List[Float64]] = [
        [140.0, 0.0, 0.0, 70.0, 0.0, 0.0],
        [0.0, 156.0, 22.0 * length, 0.0, 54.0, -13.0 * length],
        [0.0, 22.0 * length, 4.0 * l2, 0.0, 13.0 * length, -3.0 * l2],
        [70.0, 0.0, 0.0, 140.0, 0.0, 0.0],
        [0.0, 54.0, 13.0 * length, 0.0, 156.0, -22.0 * length],
        [0.0, -13.0 * length, -3.0 * l2, 0.0, -22.0 * length, 4.0 * l2],
    ]
    var rotation: List[List[Float64]] = [[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]]
    var scale = elem.rho * length / 420.0
    var result: List[Float64] = []
    for i in range(6):
        for j in range(6):
            var contribution = 0.0
            for k in range(3):
                for l in range(3):
                    contribution += (
                        rotation[k][i % 3]
                        * local[3 * (i // 3) + k][3 * (j // 3) + l]
                        * rotation[l][j % 3]
                    )
            result.append(scale * contribution)
    return result^


def _accumulate_beam_element_lumped_mass(
    elem: ElementInput,
    rho: Float64,
    typed_nodes: List[NodeInput],
    ndf: Int,
    mut m_total: List[Float64],
):
    if (
        rho == 0.0
        # The link pass assembles the component's lumped mass using its offset length.
        or elem.component_stiffness
        # Catenary mass uses the unstretched length in its own assembly pass.
        or elem.type_tag == ElementTypeTag.CatenaryCable
        # Quad density is integrated over the element by the quad assembly.
        or elem.type_tag == ElementTypeTag.FourNodeQuad
        or elem.type_tag == ElementTypeTag.MVLEM3D
        or elem.type_tag == ElementTypeTag.SFIMVLEM3D
    ):
        return
    if (
        elem.type_tag == ElementTypeTag.DispBeamColumn2d
        or elem.type_tag == ElementTypeTag.DispBeamColumn3d
    ):
        if elem.use_cmass:
            abort(elem.type + " cMass is not yet supported")
    var node1 = typed_nodes[elem.node_index_1]
    var node2 = typed_nodes[elem.node_index_2]
    var dx = node2.x - node1.x
    var dy = node2.y - node1.y
    var dz = node2.z - node1.z
    var l = sqrt(dx * dx + dy * dy + dz * dz)
    if l == 0.0:
        abort("zero-length element")
    var lump = lumped_beam_end_mass(rho, l)
    m_total[node_dof_index(elem.node_index_1, 1, ndf)] += lump
    m_total[node_dof_index(elem.node_index_2, 1, ndf)] += lump
    if ndf >= 2:
        m_total[node_dof_index(elem.node_index_1, 2, ndf)] += lump
        m_total[node_dof_index(elem.node_index_2, 2, ndf)] += lump
    if ndf >= 6:
        m_total[node_dof_index(elem.node_index_1, 3, ndf)] += lump
        m_total[node_dof_index(elem.node_index_2, 3, ndf)] += lump


def _snapshot_copy_mass(
    source: Int,
    copies: List[Tuple[Int, Int]],
    offsets: List[Int],
    dofs: List[Int],
    mass: List[Float64],
) -> List[Float64]:
    var result: List[Float64] = []
    for pair in copies:
        if pair[0] == source:
            for i in range(offsets[source], offsets[source + 1]):
                result.append(mass[dofs[i]])
            break
    return result^


def _capture_copy_mass(
    source: Int,
    offsets: List[Int],
    dofs: List[Int],
    mass: List[Float64],
    var before: List[Float64],
    mut captured: Dict[Int, List[Float64]],
) raises:
    if len(before) == 0:
        return
    for i in range(len(before)):
        before[i] = mass[dofs[offsets[source] + i]] - before[i]
    if source not in captured:
        captured[source] = before^
    else:
        for i in range(len(before)):
            captured[source][i] += before[i]


def _accumulate_two_node_link_lumped_mass(
    elem: ElementInput, ndm: Int, ndf: Int, mut m_total: List[Float64]
):
    if elem.element_mass == 0.0 or (elem.element_mass < 0.0 and elem.type != "twoNodeLinkSection"):
        return
    var lump = 0.5 * elem.element_mass
    for d in range(ndm):
        m_total[node_dof_index(elem.node_index_1, d + 1, ndf)] += lump
        m_total[node_dof_index(elem.node_index_2, d + 1, ndf)] += lump


def _elem_dir(elem: ElementInput, idx: Int) -> Int:
    if idx == 0:
        return elem.dir_1
    if idx == 1:
        return elem.dir_2
    if idx == 2:
        return elem.dir_3
    if idx == 3:
        return elem.dir_4
    if idx == 4:
        return elem.dir_5
    return elem.dir_6


def _ensure_id_slot(mut table: List[Int], raw_id: Int):
    """Make `table[raw_id]` addressable, filling new slots with -1.

    Model ids are sparse and can run into the tens of millions. Growing the
    table to exactly `raw_id + 1` for every new id copies the whole table each
    time; growing geometrically keeps the total copy work linear in its size.
    """
    var size = len(table)
    if raw_id < size:
        return
    var grown = size + size // 2
    if grown < raw_id + 1:
        grown = raw_id + 1
    table.resize(grown, -1)


def _resolve_composite_definition(
    material_id: Int,
    materials: List[MaterialInput],
    mut definitions: List[UniMaterialDef],
    mut index_by_id: List[Int],
) -> Int:
    var resolved = index_by_id[material_id]
    if resolved >= 0:
        return resolved
    if resolved == -2:
        abort("cyclic uniaxial material dependency")

    ref material = materials[material_id]
    index_by_id[material_id] = -2
    if (
        material.type == "MinMax"
        or material.type == "TensionOnly"
        or material.type == "Multiplier"
        or material.type == "Creep"
        or material.type == "CreepShrinkageACI209"
        or material.type == "Penalty"
        or material.type == "PathIndependent"
        or material.type == "SimpleFracture"
        or material.type == "DuctileFracture"
        or (material.type == "ASDSteel1D" and material.base_material >= 0)
        or material.type == "InitStrainMaterial"
        or material.type == "Damper"
        or material.type == "DamperMaterial"
        or material.type == "InitStressMaterial"
    ):
        var definition: UniMaterialDef
        if material.base_material >= 0:
            var child_index = _resolve_composite_definition(
                material.base_material, materials, definitions, index_by_id
            )
            definition = definitions[child_index]
        elif material.type in ["Creep", "CreepShrinkageACI209"]:
            ref properties = material.direct_uniaxial_def
            definition = concrete02_is_definition(
                [
                    properties.p4,
                    properties.p5,
                    2.0 * properties.p5 / properties.p4,
                    properties.p6,
                    properties.p7,
                ]
            )
        else:
            abort(material.type + " requires a base material")
        if material.type == "MinMax":
            add_strain_limits(
                definition.strain_limits, StrainLimits(material.strain_min, material.strain_max)
            )
        elif material.type == "Damper" or material.type == "DamperMaterial":
            definition = make_single_child_def(UniMaterialTypeTag.Damper, definition)
        elif material.type == "ASDSteel1D":
            definition = make_single_child_def(UniMaterialTypeTag.ASDSteel1D, definition)
            definition.p0 = material.direct_uniaxial_def.p0
            definition.parameters = material.direct_uniaxial_def.parameters
        elif material.type == "DuctileFracture":
            definition = make_single_child_def(UniMaterialTypeTag.DuctileFracture, definition)
            definition.parameters = material.direct_uniaxial_def.parameters
        elif material.type == "SimpleFracture":
            definition = make_single_child_def(
                UniMaterialTypeTag.SimpleFracture, definition, material.initial_offset
            )
        elif material.type == "PathIndependent":
            definition = make_single_child_def(UniMaterialTypeTag.PathIndependent, definition, 1.0)
        elif material.type == "Multiplier":
            definition = make_single_child_def(
                UniMaterialTypeTag.Multiplier, definition, material.initial_offset
            )
        elif material.type == "Penalty":
            ref properties = material.direct_uniaxial_def
            definition = make_single_child_def(
                UniMaterialTypeTag.Penalty, definition, properties.p1
            )
            definition.p0 += properties.p1
            definition.p2 = properties.p2
        elif material.type in ["Creep", "CreepShrinkageACI209"]:
            ref properties = material.direct_uniaxial_def
            definition = make_single_child_def(
                UniMaterialTypeTag.CreepWrapper, definition, properties.p1
            )
            definition.parameters = properties.parameters
        elif material.type == "TensionOnly":
            definition = make_single_child_def(UniMaterialTypeTag.TensionOnly, definition)
        else:
            var wrapper_type = (
                UniMaterialTypeTag.InitStrain if material.type
                == "InitStrainMaterial" else UniMaterialTypeTag.InitStress
            )
            definition = make_single_child_def(wrapper_type, definition, material.initial_offset)
        var index = len(definitions)
        definitions.append(definition)
        index_by_id[material_id] = index
        return index
    if not material.parallel_components:
        abort("composite requires uniaxial child materials")
    ref components = material.parallel_components.value()
    var children = List[UniMaterialDef](capacity=len(components))
    var factors = List[Float64](capacity=len(components))
    for i in range(len(components)):
        ref component = components[i]
        var child_index = _resolve_composite_definition(
            component.material, materials, definitions, index_by_id
        )
        children.append(definitions[child_index])
        factors.append(component.factor)
    var index = len(definitions)
    if material.type == "Series":
        definitions.append(
            make_series_def(children, material.series_iterations, material.series_tolerance)
        )
    else:
        definitions.append(make_parallel_def(children, factors))
    index_by_id[material_id] = index
    return index


def _allocate_mixed_section_fiber_states(
    points: List[MixedPointSection],
    num_int_pts: Int,
    trial_only: Bool,
    definitions: List[UniMaterialDef],
    mut states: List[UniMaterialState],
    mut state_definitions: List[Int],
    mut state_ids: List[Int],
    mut force_beam_has_nonelastic: Bool,
    mut used_nonelastic_uniaxial: Bool,
) -> Int:
    if len(points) != num_int_pts:
        abort("mixedBeamColumn section count must match integration point count")
    var start = len(state_ids)
    for point in points:
        for fiber in point.fibers:
            var definition = definitions[fiber.material]
            state_ids.append(len(states))
            var state = UniMaterialState(definition)
            state.trial_only = trial_only
            states.append(state^)
            state_definitions.append(fiber.material)
            if not uni_mat_is_elastic(definition):
                force_beam_has_nonelastic = True
                used_nonelastic_uniaxial = True
    return len(state_ids) - start


def continuum_uniaxial_definition(source: MaterialInput) raises -> UniMaterialDef:
    if source.type in ["ElasticIsotropic", "ElasticIsotropic3D"]:
        return UniMaterialDef(UniMaterialTypeTag.Elastic, source.E, 0.0, 0.0, 0.0)
    if source.type in ["ElasticOrthotropic", "ElasticOrthotropic3D"]:
        return UniMaterialDef(UniMaterialTypeTag.Elastic, source.orthotropic[0], 0.0, 0.0, 0.0)
    if source.type in ["J2Plasticity", "J2", "Simplified3DJ2", "3DJ2"] and source.j2:
        var definition = source.j2.value()
        if definition.eta == 0.0:
            var initial = j2_trial(definition, J2History(), J2Vector(fill=0.0))
            var modulus = continuum_j2_tangent(initial.tangent)
            var result = UniMaterialDef(
                UniMaterialTypeTag.ContinuumJ2,
                modulus,
                definition.bulk,
                definition.shear,
                definition.sig0,
            )
            result.p4 = definition.sig_inf
            result.p5 = definition.delta
            result.p6 = definition.hardening
            if definition.kinematic:
                result.p7 = definition.kinematic.value()
                result.p8 = 1.0
            return result^
    raise Error("unsupported Continuum nD material " + source.type)


def build_material_definitions(
    materials: List[MaterialInput],
    mut uniaxial_defs: List[UniMaterialDef],
    mut uniaxial_def_by_id: List[Int],
) raises:
    uniaxial_def_by_id.resize(len(materials), -1)
    for i in range(len(materials)):
        var mat = materials[i]
        var mid = mat.id
        _ensure_id_slot(uniaxial_def_by_id, mid)
        var mat_type = mat.type
        if mat_type == "Elastic":
            var negative_modulus = mat.elastic_negative_modulus.or_else(mat.E)
            uniaxial_def_by_id[mid] = len(uniaxial_defs)
            uniaxial_defs.append(
                lower_elastic(
                    mat.E, mat.viscous_coefficient, negative_modulus, negative_modulus != mat.E
                )
            )
        elif is_simple_soil_kind(mat_type):
            uniaxial_def_by_id[mid] = len(uniaxial_defs)
            uniaxial_defs.append(
                lower_simple_soil(
                    mat_type,
                    mat.soil_type,
                    mat.soil_ultimate,
                    mat.soil_disp50,
                    mat.soil_drag_or_suction,
                    mat.soil_dashpot,
                )
            )
        elif mat_type == "ENT":
            uniaxial_def_by_id[mid] = len(uniaxial_defs)
            uniaxial_defs.append(lower_ent(mat.E, mat.ent_a, mat.ent_b))
        elif (
            mat_type == "Parallel"
            or mat_type == "MinMax"
            or mat_type == "Series"
            or mat_type == "TensionOnly"
            or mat_type == "Multiplier"
            or mat_type == "Creep"
            or mat_type == "CreepShrinkageACI209"
            or mat_type == "Penalty"
            or mat_type == "PathIndependent"
            or mat_type == "SimpleFracture"
            or mat_type == "DuctileFracture"
            or (mat_type == "ASDSteel1D" and mat.base_material >= 0)
            or mat_type == "InitStrainMaterial"
            or mat_type == "Damper"
            or mat_type == "DamperMaterial"
            or mat_type == "InitStressMaterial"
        ):
            continue
        elif mat_type == "Viscous":
            uniaxial_def_by_id[mid] = len(uniaxial_defs)
            uniaxial_defs.append(lower_viscous(mat.viscous_coefficient, mat.viscous_exponent))
        elif mat_type == "Steel01" or mat_type == "Steel01Thermal":
            uniaxial_def_by_id[mid] = len(uniaxial_defs)
            uniaxial_defs.append(lower_steel01_input[True, allow_softening=True](mat))
        elif mat_type == "HystereticSmooth" or mat_type == "HystereticAsym":
            uniaxial_def_by_id[mid] = len(uniaxial_defs)
            uniaxial_defs.append(
                lower_smooth_hysteretic(
                    mat_type, mat.ka, mat.kb, mat.fbar, mat.beta1, mat.beta2, mat.gamma
                )
            )
        elif mat_type == "Concrete01":
            uniaxial_def_by_id[mid] = len(uniaxial_defs)
            uniaxial_defs.append(
                lower_concrete[False, True](mat.fpc, mat.epsc0, mat.fpcu, mat.epscu)
            )
        elif mat_type == "Steel02":
            uniaxial_def_by_id[mid] = len(uniaxial_defs)
            uniaxial_defs.append(lower_steel02_input[True, True](mat))
        elif mat_type == "Concrete02":
            uniaxial_def_by_id[mid] = len(uniaxial_defs)
            uniaxial_defs.append(lower_concrete02_input[True](mat))
        elif mat_type == "ModIMKPeakOriented":
            uniaxial_def_by_id[mid] = len(uniaxial_defs)
            uniaxial_defs.append(
                lower_envelope_material[UniMaterialTypeTag.ModIMKPeakOriented](mat.uniaxial_values)
            )
        elif mat_type == "Bilin":
            uniaxial_def_by_id[mid] = len(uniaxial_defs)
            uniaxial_defs.append(
                lower_envelope_material[UniMaterialTypeTag.Bilin](mat.uniaxial_values)
            )
        elif mat_type == "Hysteretic":
            uniaxial_def_by_id[mid] = len(uniaxial_defs)
            uniaxial_defs.append(
                lower_envelope_material[UniMaterialTypeTag.Hysteretic](mat.uniaxial_values)
            )
        elif mat_type == "ViscousDamper":
            var mat_def = lower_viscous_damper(
                mat.K,
                mat.C,
                mat.alpha,
                mat.LGap,
                mat.NM,
                mat.RelTol,
                mat.AbsTol,
                mat.MaxHalf,
            )
            uniaxial_def_by_id[mid] = len(uniaxial_defs)
            uniaxial_defs.append(mat_def)
        elif is_direct_uniaxial_kind(mat_type):
            uniaxial_def_by_id[mid] = len(uniaxial_defs)
            uniaxial_defs.append(mat.direct_uniaxial_def)
        elif mat_type == "Continuum":
            if mat.base_material < 0:
                abort("Continuum requires a source nD material")
            uniaxial_def_by_id[mid] = len(uniaxial_defs)
            try:
                uniaxial_defs.append(continuum_uniaxial_definition(materials[mat.base_material]))
            except error:
                abort(String(error))
        elif (
            mat_type == "Fatigue"
            or mat_type == "ElasticIsotropic"
            or mat_type == "InitStrain"
            or mat_type == "InitStressNDMaterial"
            or mat_type == "Parallel3D"
            or mat_type == "Series3D"
            or mat_type == "MinMaxND"
            or mat_type == "Orthotropic"
            or mat_type == "ElasticIsotropicThermal"
            or mat_type == "PlateFiberMaterialThermal"
            or mat_type == "IncrementalElasticIsotropic3D"
            or mat_type == "FSAM"
            or mat_type == "ElasticOrthotropic"
            or mat_type == "ElasticPlaneStress"
            or mat_type == "ElasticOrthotropicPlaneStress"
            or mat_type == "J2Plasticity"
            or mat_type == "J2PlasticityThermal"
            or mat_type == "J2BeamFiber"
            or mat_type == "J2PlateFibre"
            or mat_type == "Simplified3DJ2"
            or mat_type == "PlaneStressSimplifiedJ2"
            or mat_type == "PlasticDamageConcrete3d"
            or mat_type == "ASDConcrete3D"
            or mat_type == "PlasticDamageConcretePlaneStress"
            or mat_type == "DruckerPrager"
            or mat_type == "DruckerPragerThermal"
            or mat_type == "PM4Sand"
            or mat_type == "PM4Silt"
            or mat_type == "stressDensity"
            or mat_type == "ManzariDafalias"
            or mat_type == "ManzariDafaliasRO"
            or mat_type == "SAniSandMS"
            or mat_type == "PressureIndependMultiYield"
            or mat_type == "MultiYieldSurfaceClay"
            or mat_type == "BoundingCamClay"
            or mat_type == "J2CyclicBoundingSurface"
            or mat_type == "LinearElasticGGmax"
            or mat_type == "TruncatedDP"
            or mat_type == "CapPlasticity"
            or mat_type == "ASDPlasticMaterial3D"
            or mat_type == "MultiaxialCyclicPlasticity"
            or mat_type == "ReinforcedConcretePlaneStress"
            or mat_type == "FAReinforcedConcretePlaneStress"
            or mat_type == "RAFourSteelRCPlaneStress"
            or mat_type == "FAFourSteelRCPlaneStress"
            or mat_type == "PrestressedConcretePlaneStress"
            or mat_type == "FAPrestressedConcretePlaneStress"
            or mat_type == "RAFourSteelPCPlaneStress"
            or mat_type == "FAFourSteelPCPlaneStress"
            or mat_type == "VonPapaDamage"
            or mat_type == "ConcreteMcftNonLinear5"
            or mat_type == "ConcreteMcftNonLinear7"
            or mat_type == "UVCmultiaxial"
            or mat_type == "UVCplanestress"
            or mat_type == "OrthotropicRAConcrete"
            or mat_type == "SmearedSteelDoubleLayer"
            or mat_type == "PlaneStressLayeredMaterial"
            or mat_type == "PlaneStressRebarMaterial"
            or mat_type == "PressureDependentElastic3D"
            or mat_type == "CycLiqCP"
            or mat_type == "CycLiqCPSP"
            or mat_type == "FluidSolidPorous"
            or mat_type == "PressureDependMultiYield"
            or mat_type == "PressureDependMultiYield02"
            or mat_type == "PressureDependMultiYield03"
            or mat_type == "InitialStateAnalysisWrapper"
            or mat_type == "FluidSolidPorous"
            or mat_type == "ContactMaterial2D"
            or mat_type == "ContactMaterial3D"
            or mat_type == "AcousticMedium"
            or mat_type == "ConcreteS"
            or mat_type == "BeamFiber"
            or mat_type == "BeamFiber2d"
            or mat_type == "BeamFiber2dPS"
            or mat_type == "PlaneStrain"
            or mat_type == "PlaneStress"
            or mat_type == "PlateFromPlaneStress"
            or mat_type == "PlateFiber"
            or mat_type == "PlateRebar"
            or mat_type == "PlateRebarThermal"
            or mat_type == "PlateFromPlaneStressThermal"
        ):
            continue
        else:
            abort("unsupported material type: " + mat_type)

    for i in range(len(materials)):
        var mat = materials[i]
        if mat.type != "Fatigue":
            continue
        if mat.base_material < 0 or materials[mat.base_material].type != "Steel02":
            abort("Fatigue requires a Steel02 base material")
        var mat_def = uniaxial_defs[uniaxial_def_by_id[mat.base_material]]
        mat_def.fatigue = FatigueParameters(
            mat.fatigue_dmax, mat.E0, mat.fatigue_slope, mat.strain_min, mat.strain_max
        )
        uniaxial_def_by_id[mat.id] = len(uniaxial_defs)
        uniaxial_defs.append(mat_def)

    for i in range(len(materials)):
        if (
            materials[i].type == "Parallel"
            or materials[i].type == "MinMax"
            or materials[i].type == "Series"
            or materials[i].type == "TensionOnly"
            or materials[i].type == "Multiplier"
            or materials[i].type == "Creep"
            or materials[i].type == "CreepShrinkageACI209"
            or materials[i].type == "Penalty"
            or materials[i].type == "PathIndependent"
            or materials[i].type == "SimpleFracture"
            or materials[i].type == "DuctileFracture"
            or (materials[i].type == "ASDSteel1D" and materials[i].base_material >= 0)
            or materials[i].type == "InitStrainMaterial"
            or materials[i].type == "Damper"
            or materials[i].type == "DamperMaterial"
            or materials[i].type == "InitStressMaterial"
        ):
            _ = _resolve_composite_definition(i, materials, uniaxial_defs, uniaxial_def_by_id)


def material_index_map(materials: List[MaterialInput]) -> List[Int]:
    var material_index_by_raw_id: List[Int] = []
    material_index_by_raw_id.resize(10000, -1)
    for i in range(len(materials)):
        var raw_id = materials[i].id
        _ensure_id_slot(material_index_by_raw_id, raw_id)
        material_index_by_raw_id[raw_id] = i
    return material_index_by_raw_id^


def remap_materials(mut materials: List[MaterialInput], material_index_by_raw_id: List[Int]):
    for i in range(len(materials)):
        var mat = materials[i]
        if mat.composite_3d:
            ref composite = mat.composite_3d.value()
            for child in range(len(composite.materials)):
                composite.materials[child] = _remap_compact_index_or_abort(
                    composite.materials[child], material_index_by_raw_id, "composite 3D constituent"
                )
        if mat.base_material >= 0:
            mat.base_material = _remap_compact_index_or_abort(
                mat.base_material, material_index_by_raw_id, "base material"
            )
        for j in range(len(mat.plane_stress_layers)):
            ref layer = mat.plane_stress_layers[j]
            layer.material = _remap_compact_index_or_abort(
                layer.material, material_index_by_raw_id, "plane stress layer material"
            )
        if mat.rc_plane_stress:
            ref panel = mat.rc_plane_stress.value()
            for j in range(len(panel.reinforcement)):
                ref layer = panel.reinforcement[j]
                layer.material = _remap_compact_index_or_abort(
                    layer.material, material_index_by_raw_id, "RC panel reinforcement"
                )
            panel.concrete1 = _remap_compact_index_or_abort(
                panel.concrete1, material_index_by_raw_id, "first RC panel concrete"
            )
            panel.concrete2 = _remap_compact_index_or_abort(
                panel.concrete2, material_index_by_raw_id, "second RC panel concrete"
            )
        if mat.smeared_steel:
            ref steel = mat.smeared_steel.value()
            steel.steel1 = _remap_compact_index_or_abort(
                steel.steel1, material_index_by_raw_id, "first smeared steel material"
            )
            steel.steel2 = _remap_compact_index_or_abort(
                steel.steel2, material_index_by_raw_id, "second smeared steel material"
            )
        if mat.rotating_concrete:
            ref concrete = mat.rotating_concrete.value()
            concrete.concrete = _remap_compact_index_or_abort(
                concrete.concrete, material_index_by_raw_id, "rotating concrete material"
            )
        if mat.parallel_components:
            ref components = mat.parallel_components.value()
            for j in range(len(components)):
                components[j].material = _remap_compact_index_or_abort(
                    components[j].material, material_index_by_raw_id, mat.type + " child material"
                )
        mat.id = i
        materials[i] = mat

    # The scalar InitStress factory accepts untyped copies and ignores its
    # stress argument for the OrthotropicPlaneStress material type.
    for i in range(len(materials)):
        ref mat = materials[i]
        if mat.type == "InitStressNDMaterial" and mat.base_material >= 0:
            ref base = materials[mat.base_material]
            if base.type == "VonPapaDamage":
                mat.von_papa = base.von_papa
                mat.rho = base.rho
                mat.initial_nd = None
    for i in range(len(materials)):
        ref mat = materials[i]
        if mat.type == "PlateFromPlaneStress" and mat.base_material >= 0:
            ref base = materials[mat.base_material]
            if base.type == "InitStressNDMaterial" and base.von_papa:
                mat.von_papa = base.von_papa
                mat.rho = base.rho


def material_for_testing(input: List[MaterialInput], tag: Int) raises -> UniMaterialDef:
    var found = False
    for material in input:
        if material.id == tag and not material.nd_material:
            found = True
            break
    if not found:
        raise Error("unknown uniaxial material " + String(tag))
    var materials = input.copy()
    _ = lower_material_definitions(materials)
    var indices = material_index_map(materials)
    if tag < 0 or tag >= len(indices) or indices[tag] < 0:
        raise Error("unknown uniaxial material " + String(tag))
    remap_materials(materials, indices)
    var definitions = List[UniMaterialDef]()
    var by_id = List[Int]()
    build_material_definitions(materials, definitions, by_id)
    var index = by_id[indices[tag]]
    if index < 0:
        raise Error("material is not uniaxial: " + String(tag))
    return definitions[index]


comptime _LagrangeTerm = Tuple[Int, Int, Float64]


def _constraint_node_layout(
    nodes: List[NodeInput],
    node_index: Dict[Int, Int],
    rows: List[List[_LagrangeTerm]],
) raises -> Tuple[List[Int], Dict[Int, Int], Int]:
    var tags: List[Int] = []
    var local_dofs = Dict[Int, Int]()
    var physical = 0
    for row in rows:
        for term in row:
            var (tag, dof, _) = term
            if tag not in node_index:
                abort("constraint node not found")
            ref node = nodes[node_index[tag]]
            require_dof_in_range(dof, node.ndf, "constraint")
            if tag not in local_dofs:
                local_dofs[tag] = physical
                tags.append(tag)
                physical += node.ndf
    return (tags^, local_dofs^, physical)


def _private_constraint_element(
    tag: Int, name: String, tags: List[Int], var tangent: List[Float64]
) -> ElementInput:
    var element = ElementInput()
    element.id = tag
    element.type = name
    element.type_tag = ElementTypeTag.Continuum
    element.node_count = len(tags)
    element.node_1 = tags[0]
    element.node_2 = tags[1]
    if len(tags) > 2:
        element.node_3 = tags[2]
    if len(tags) > 3:
        element.node_4 = tags[3]
    var extra: List[Int] = []
    for i in range(4, len(tags)):
        extra.append(tags[i])
    element.solid_extra_nodes = extra^
    element.interface_stiffness = tangent^
    return element^


def _add_auto_group(
    mut input: CaseInput,
    node_index: Dict[Int, Int],
    rows: List[List[_LagrangeTerm]],
    tag: Int,
    mpc: MPConstraintInput,
    mut assembly: AssemblyModel,
) raises:
    if len(rows) == 0:
        return
    var layout = _constraint_node_layout(input.nodes, node_index, rows)
    ref tags = layout[0]
    ref local_dofs = layout[1]
    var width = layout[2]
    var tangent = List[Float64](length=width * width, fill=0.0)
    for row in rows:
        for first in row:
            var i = local_dofs[first[0]] + first[1] - 1
            for second in row:
                var j = local_dofs[second[0]] + second[1] - 1
                tangent[i * width + j] += first[2] * second[2]
    input.elements.append(
        _private_constraint_element(
            tag, "AutoConstraint", tags, List[Float64](length=width * width, fill=0.0)
        )
    )
    assembly.auto_groups.append(
        AutoConstraintGroup(
            tag, node_index[mpc.retained_node], node_index[mpc.constrained_node], tangent^
        )
    )


def _add_lagrange_group(
    mut input: CaseInput,
    node_index: Dict[Int, Int],
    rows: List[List[_LagrangeTerm]],
    node_tag: Int,
    element_tag: Int,
    sp: Bool,
    mut assembly: AssemblyModel,
) raises:
    if len(rows) == 0:
        return
    var layout = _constraint_node_layout(input.nodes, node_index, rows)
    ref tags = layout[0]
    ref local_dofs = layout[1]
    var physical = layout[2]
    var multiplier_index = len(input.nodes)
    var multiplier = NodeInput(node_tag, 0.0, 0.0, 0.0, input.model.ndm == 3)
    multiplier.coordinate_count = input.model.ndm
    multiplier.ndf = len(rows)
    input.nodes.append(multiplier)
    tags.append(node_tag)

    ref reaction_terms = assembly.lagrange_reaction_terms
    var width = physical + len(rows)
    var stiffness = List[Float64](length=width * width, fill=0.0)
    var zero_row = False
    for row in range(len(rows)):
        for term in rows[row]:
            var (tag, dof, coefficient) = term
            var column = local_dofs[tag] + dof - 1
            stiffness[(physical + row) * width + column] += coefficient
            stiffness[column * width + physical + row] += coefficient
            var physical_dof = node_dof_index(node_index[tag], dof, input.model.ndf)
            var multiplier_dof = node_dof_index(multiplier_index, row + 1, input.model.ndf)
            if physical_dof not in reaction_terms:
                reaction_terms[physical_dof] = []
            reaction_terms[physical_dof].append((multiplier_dof, coefficient, sp))
        var any_coupling = False
        for j in range(physical):
            any_coupling = any_coupling or stiffness[(physical + row) * width + j] != 0.0
        zero_row = zero_row or not any_coupling
    var alpha = input.analysis.lagrange_sp if sp else input.analysis.lagrange_mp
    var scaled = List[Float64]()
    for coefficient in stiffness:
        scaled.append(alpha * coefficient)
    input.elements.append(
        _private_constraint_element(element_tag, "LagrangeConstraint", tags, scaled^)
    )
    assembly.lagrange_groups.append(
        LagrangeGroup(
            element_tag,
            node_dof_index(multiplier_index, 1, input.model.ndf),
            len(rows),
            sp,
            zero_row,
            stiffness^,
        )
    )


def _expand_constraint_elements(
    mut input: CaseInput,
    mut assembly: AssemblyModel,
    overlay: Bool = False,
) raises:
    var auto = input.analysis.constraints_tag == ConstraintHandlerTag.Auto
    if not auto and not overlay and input.analysis.constraints_tag != ConstraintHandlerTag.Lagrange:
        return
    for stage in input.stages:
        if not overlay and stage.analysis.constraints_tag != input.analysis.constraints_tag:
            abort("cannot change an Auto or Lagrange constraint handler in staged analysis")
    var node_index = Dict[Int, Int]()
    var node_tag = 0
    var element_tag = 0
    for i in range(len(input.nodes)):
        var tag = input.nodes[i].id
        node_index[tag] = i
        node_tag = max(node_tag, tag)
    for element in input.elements:
        element_tag = max(element_tag, element.id)

    if not auto:
        var original_nodes = len(input.nodes)
        for i in range(original_nodes):
            var node = input.nodes[i]
            for s in range(node.constraint_count):
                var dof = node.constraint_dof(s)
                if input.model.embedded_1d and dof == 2:
                    continue
                node_tag += 1
                element_tag += 1
                _add_lagrange_group(
                    input,
                    node_index,
                    [[(node.id, dof, 1.0)]],
                    node_tag,
                    element_tag,
                    True,
                    assembly,
                )
            # The auxiliary transverse coordinate is outside the public 1D domain.
            if not overlay:
                input.nodes[i].constraint_count = 1 if input.model.embedded_1d else 0
            if input.model.embedded_1d:
                input.nodes[i].constraint_1 = 2

        var pattern_constraints = input.pattern.sp_constraints.copy()
        if len(pattern_constraints) == 0 and len(input.stages) > 0:
            pattern_constraints = input.stages[0].pattern.sp_constraints.copy()
        for sp in pattern_constraints:
            var key = (sp.node, sp.dof)
            if key in assembly.lagrange_pattern_sp:
                abort("duplicate Lagrange pattern SP")
            node_tag += 1
            element_tag += 1
            assembly.lagrange_pattern_sp[key] = node_tag
            _add_lagrange_group(
                input, node_index, [[(sp.node, sp.dof, 1.0)]], node_tag, element_tag, True, assembly
            )

    var mpcs: List[MPConstraintInput] = []
    if overlay:
        mpcs = input.mp_constraints.copy()
    else:
        swap(mpcs, input.mp_constraints)
    for mpc in mpcs:
        var rows: List[List[_LagrangeTerm]] = []
        if mpc.type in ["equalDOF", "equalDOF_Mixed"]:
            for i in range(mpc.dof_count):
                var dof = _mp_constraint_dof(mpc, i)
                var master = mpc.retained_dofs[i] if mpc.type == "equalDOF_Mixed" else dof
                rows.append([(mpc.constrained_node, dof, -1.0), (mpc.retained_node, master, 1.0)])
        elif mpc.type in ["rigidDiaphragm", "joint2d"]:
            for i in range(mpc.rigid_matrix_row_count):
                var dof = _mp_constraint_rigid_constrained_dof(mpc, i)
                var row: List[_LagrangeTerm] = [(mpc.constrained_node, dof, -1.0)]
                for j in range(mpc.rigid_matrix_col_count):
                    var retained = _mp_constraint_rigid_retained_dof(mpc, j)
                    var master = (
                        mpc.joint_rotation_node if mpc.type == "joint2d"
                        and retained == 3 else mpc.retained_node
                    )
                    row.append((master, retained, _mp_constraint_rigid_matrix_entry(mpc, i, j)))
                rows.append(row^)
        else:
            abort("unsupported Lagrange MP constraint " + mpc.type)
        element_tag += 1
        if auto:
            _add_auto_group(input, node_index, rows, element_tag, mpc, assembly)
        else:
            node_tag += 1
            _add_lagrange_group(input, node_index, rows, node_tag, element_tag, False, assembly)
    if auto:
        input.equation_constraints.clear()
        return
    var equations: List[EquationConstraintInput] = []
    swap(equations, input.equation_constraints)
    for equation in equations:
        var row: List[_LagrangeTerm] = [(equation.node, equation.dof, -1.0)]
        for term in equation.retained:
            row.append((term[0], term[1], term[2]))
        node_tag += 1
        element_tag += 1
        _add_lagrange_group(input, node_index, [row^], node_tag, element_tag, False, assembly)


def load_case_state_from_input(
    var input: CaseInput, progress_path: String, recording_only: Bool = False
) raises -> RunCaseState:
    var nd_material_alias = lower_material_namespaces(input)
    expand_parallel_frames(input)
    expand_joint2d_center_nodes(input)
    var joint3d_centers = expand_joint3d_center_nodes(input)
    var state = RunCaseState()
    if len(joint3d_centers) == 0:
        var overlay = (
            input.analysis.constraints_tag == ConstraintHandlerTag.Transformation
            and len(input.stages) > 0
            and input.stages[0].analysis.constraints_tag == ConstraintHandlerTag.Lagrange
        )
        if overlay:
            state.model.assembly.lagrange_overlay_node_start = len(input.nodes)
            input.analysis.lagrange_sp = input.stages[0].analysis.lagrange_sp
            input.analysis.lagrange_mp = input.stages[0].analysis.lagrange_mp
        _expand_constraint_elements(input, state.model.assembly, overlay)
        state.domain.assembly.lagrange_sp = input.analysis.lagrange_sp
        state.domain.assembly.lagrange_mp = input.analysis.lagrange_mp
        for group in state.model.assembly.lagrange_groups:
            var alpha = input.analysis.lagrange_sp if group.sp else input.analysis.lagrange_mp
            state.domain.assembly.lagrange_zero_row = (
                state.domain.assembly.lagrange_zero_row or group.has_zero_row or alpha == 0.0
            )
    var ndm = input.model.ndm
    var ndf = input.model.ndf
    ref typed_nodes = input.nodes
    ref sections = input.sections
    ref fiber_patches = input.fiber_patches
    ref fiber_layers = input.fiber_layers
    ref section_fibers = input.fibers
    ref shell_layers = input.shell_layers
    ref materials = input.materials
    ref typed_elements = input.elements
    ref element_loads = input.element_loads
    ref nodal_loads = input.loads
    ref masses = input.masses
    var analysis_input = input.analysis
    ref mp_constraints = input.mp_constraints
    var pattern_input = input.pattern
    var rayleigh_input = input.rayleigh
    ref time_series = input.time_series
    ref dampings = input.dampings
    var load_step_count = 6

    var is_2d = ndm == 2 and ndf in [1, 2, 3, 4]
    if ndm in [2, 3] and ndf == 1:
        for elem in typed_elements:
            if elem.type_tag != ElementTypeTag.Acoustic and elem.type not in [
                "LagrangeConstraint",
                "AutoConstraint",
            ]:
                abort("scalar elements require an acoustic fluid or boundary element")
    var is_3d_scalar = ndm == 3 and ndf == 1
    var is_3d_truss = ndm == 3 and ndf == 3
    var is_3d_shell = ndm == 3 and ndf == 6
    var is_3d_soil = ndm == 3 and ndf == 4
    var is_pml_width = (ndm == 2 and (ndf == 5 or ndf == 12)) or (ndm == 3 and ndf == 9)
    if (
        not (ndm == 1 and ndf == 1)
        and not is_2d
        and not is_3d_scalar
        and not is_3d_truss
        and not is_3d_shell
        and not (ndm == 3 and ndf == 7)
        and not is_3d_soil
        and not is_pml_width
    ):
        abort("unsupported model dimension and DOF count")

    var node_count = len(typed_nodes)
    var node_ids: List[Int] = []
    node_ids.resize(node_count, 0)

    for i in range(node_count):
        var node = typed_nodes[i]
        if ndm == 3 and not node.has_z:
            abort("ndm=3 requires node z coordinate")
        node_ids[i] = node.id

    var id_to_index: List[Int] = []
    id_to_index.resize(10000, -1)
    for i in range(node_count):
        var nid = node_ids[i]
        _ensure_id_slot(id_to_index, nid)
        id_to_index[nid] = i

    var material_index_by_raw_id = material_index_map(materials)
    var material_tags: List[Int] = []
    for material in materials:
        material_tags.append(material.id)
    for i in range(len(input.stages)):
        ref nd_updates = input.stages[i].nd_material_parameters
        for j in range(len(nd_updates)):
            if not von_papa_parameter(nd_updates[j].name):
                nd_updates[j].material = _remap_compact_index_or_abort(
                    nd_updates[j].material, material_index_by_raw_id, "staged nD material"
                )
        ref updates = input.stages[i].material_stages
        for j in range(len(updates)):
            updates[j].material = _remap_compact_index_or_abort(
                updates[j].material, material_index_by_raw_id, "staged material"
            )
    remap_materials(materials, material_index_by_raw_id)
    for i in range(len(fiber_patches)):
        var patch = fiber_patches[i]
        patch.material = _remap_compact_index_or_abort(
            patch.material, material_index_by_raw_id, "fiber patch material"
        )
        fiber_patches[i] = patch
    for i in range(len(fiber_layers)):
        var layer = fiber_layers[i]
        layer.material = _remap_compact_index_or_abort(
            layer.material, material_index_by_raw_id, "fiber layer material"
        )
        fiber_layers[i] = layer
    for i in range(len(section_fibers)):
        var fiber = section_fibers[i]
        fiber.material = _remap_compact_index_or_abort(
            fiber.material, material_index_by_raw_id, "fiber material"
        )
        section_fibers[i] = fiber
    for i in range(len(shell_layers)):
        var layer = shell_layers[i]
        layer.material = _remap_compact_index_or_abort(
            layer.material, material_index_by_raw_id, "shell layer material"
        )
        shell_layers[i] = layer
    var typed_materials_by_id: List[MaterialInput] = []
    typed_materials_by_id.resize(len(materials), MaterialInput())
    for i in range(len(materials)):
        typed_materials_by_id[i] = materials[i]
    var porous_atmospheric = 101.0
    for material in materials:
        if material.type == "FluidSolidPorous":
            porous_atmospheric = material.porous_atmospheric
    for i in range(len(materials)):
        ref wrapper = typed_materials_by_id[i]
        if wrapper.type == "InitialStateAnalysisWrapper":
            if wrapper.base_material < 0 or wrapper.soil_dimensions != 2:
                abort("InitialStateAnalysisWrapper requires a 2D multi-yield soil material")
            ref base = materials[wrapper.base_material]
            if base.soil_dimensions != 2 or (base.pimy_index < 0 and base.pdmy_index < 0):
                abort("InitialStateAnalysisWrapper requires a 2D multi-yield soil material")
            wrapper.pimy_index = base.pimy_index
            wrapper.pdmy_index = base.pdmy_index
            wrapper.rho = base.rho
        elif wrapper.type == "PlaneStressRebarMaterial":
            if wrapper.base_material < 0:
                abort("PlaneStressRebarMaterial uniaxial base material not found")
            wrapper.rho = materials[wrapper.base_material].rho
        elif wrapper.type == "PlaneStrain" and wrapper.base_material < 0:
            abort("PlaneStrain base material not found")
        elif wrapper.type == "FluidSolidPorous":
            if wrapper.base_material < 0 or (
                wrapper.soil_dimensions != 2 and wrapper.soil_dimensions != 3
            ):
                abort("FluidSolidPorous requires a soil material and nd=2 or nd=3")
            ref base = materials[wrapper.base_material]
            if base.pressure_dependent_elastic:
                if wrapper.soil_dimensions != 3:
                    abort("FluidSolidPorous requires a 3D wrapper for PressureDependentElastic3D")
                wrapper.pressure_dependent_elastic = base.pressure_dependent_elastic
                wrapper.E = base.E
                wrapper.nu = base.nu
            elif base.soil_dimensions != wrapper.soil_dimensions or (
                base.pimy_index < 0 and base.pdmy_index < 0
            ):
                abort("FluidSolidPorous requires a matching multi-yield soil material")
            wrapper.rho = base.rho
            wrapper.pimy_index = base.pimy_index
            wrapper.pdmy_index = base.pdmy_index
            wrapper.porous_atmospheric = porous_atmospheric

    var section_index_by_raw_id: List[Int] = []
    section_index_by_raw_id.resize(10000, -1)
    for i in range(len(sections)):
        var raw_id = sections[i].id
        _ensure_id_slot(section_index_by_raw_id, raw_id)
        section_index_by_raw_id[raw_id] = i
    for i in range(len(sections)):
        var sec = sections[i]
        if sec.axial_material >= 0:
            sec.axial_material = _remap_compact_index_or_abort(
                sec.axial_material, material_index_by_raw_id, "AggregatorSection2d axial material"
            )
        if sec.flexural_material >= 0:
            sec.flexural_material = _remap_compact_index_or_abort(
                sec.flexural_material,
                material_index_by_raw_id,
                "AggregatorSection2d flexural material",
            )
        if sec.moment_y_material >= 0:
            sec.moment_y_material = _remap_compact_index_or_abort(
                sec.moment_y_material,
                material_index_by_raw_id,
                "AggregatorSection2d moment material",
            )
        if sec.torsion_material >= 0 and sec.added_torsional_rigidity == 0.0:
            sec.torsion_material = _remap_compact_index_or_abort(
                sec.torsion_material,
                material_index_by_raw_id,
                "AggregatorSection2d torsion material",
            )
        if sec.shear_y_material >= 0:
            sec.shear_y_material = _remap_compact_index_or_abort(
                sec.shear_y_material,
                material_index_by_raw_id,
                "AggregatorSection2d shear-y material",
            )
        if sec.shear_z_material >= 0:
            sec.shear_z_material = _remap_compact_index_or_abort(
                sec.shear_z_material,
                material_index_by_raw_id,
                "AggregatorSection2d shear-z material",
            )
        for j in range(6):
            sec.aggregator_materials[j] = _remap_compact_index_or_abort(
                sec.aggregator_materials[j], material_index_by_raw_id, "Aggregator material"
            )
        if sec.base_section >= 0 and sec.added_torsional_rigidity == 0.0:
            sec.base_section = _remap_compact_index_or_abort(
                sec.base_section, section_index_by_raw_id, "base section"
            )
        if sec.thermal_shell and sec.plate_fiber_material >= 0:
            sec.plate_fiber_material = _remap_compact_index_or_abort(
                sec.plate_fiber_material, material_index_by_raw_id, "thermal plate fiber material"
            )
        if sec.type in ["PlateFiber", "DoublePlateFiber"]:
            sec.plate_fiber_material = _remap_compact_index_or_abort(
                sec.plate_fiber_material, material_index_by_raw_id, "plate fiber material"
            )
            if sec.plate_fiber_material < 0:
                abort("PlateFiber material not found")
            var material = typed_materials_by_id[sec.plate_fiber_material]
            var wrapped = material.type == "PlateFiber"
            if wrapped:
                if material.base_material < 0:
                    abort("PlateFiber base material not found")
                material = typed_materials_by_id[material.base_material]
            if (
                material.j2
                or (material.type == "PlateFromPlaneStress" and material.von_papa)
                or (sec.plate_fiber_gap and material.type == "ElasticIsotropic")
                or material.type == "J2PlateFibre"
                or (
                    wrapped
                    and (
                        material.type == "ElasticOrthotropic"
                        or material.type == "PlasticDamageConcrete3d"
                        or material.type == "ASDConcrete3D"
                    )
                )
            ):
                sec.type = "LayeredShellSection"
            else:
                material = elastic_plate_fiber_base(sec.plate_fiber_material, typed_materials_by_id)
                sec.E = material.E
                sec.nu = material.nu
                sec.rho = material.rho
        for point in range(sec.mixed_point_count):
            sec.mixed_sections[point] = _remap_compact_index_or_abort(
                sec.mixed_sections[point], section_index_by_raw_id, "mixedBeamColumn section"
            )
        sec.id = i
        sections[i] = sec
    # The LAPACK force-beam solve depends on the exact summation order of
    # both coupling terms. The native solver uses a symmetric inverse and
    # can combine fibers at the same depth before reducing their forces.
    var planar_force_sections = List[Bool](length=len(sections), fill=False)
    if ndm == 2 and use_frame_lapack():
        for element in typed_elements:
            if (
                (
                    element.type_tag == ElementTypeTag.ForceBeamColumn2d
                    or (
                        element.type_tag == ElementTypeTag.DispBeamColumn2d
                        and element.geom_transf == "PDelta"
                    )
                )
                and not element.thermal_beam
                and 0 <= element.section < len(section_index_by_raw_id)
            ):
                var sec_id = section_index_by_raw_id[element.section]
                if sec_id >= 0:
                    planar_force_sections[sec_id] = True

    var typed_sections_by_id: List[SectionInput] = []
    typed_sections_by_id.resize(len(sections), SectionInput())
    for i in range(len(sections)):
        typed_sections_by_id[i] = sections[i]

    _write_run_progress(progress_path, "loading", "case", 0, 0, 1, load_step_count)

    var uniaxial_defs: List[UniMaterialDef] = []
    var uniaxial_def_by_id: List[Int] = []
    build_material_definitions(materials, uniaxial_defs, uniaxial_def_by_id)

    _write_run_progress(progress_path, "loading", "case", 0, 0, 2, load_step_count)

    var interaction_sections = Dict[Int, InteractionSection]()
    var fiber_section_defs: List[FiberSection2dDef] = []
    var fiber_section_cells: List[FiberCell] = []
    var fiber_section_index_by_id: List[Int] = []
    fiber_section_index_by_id.resize(len(typed_sections_by_id), -1)
    var fiber_section3d_defs: List[FiberSection3dDef] = []
    var fiber_section3d_cells: List[FiberCell] = []
    var fiber_section3d_index_by_id: List[Int] = []
    fiber_section3d_index_by_id.resize(len(typed_sections_by_id), -1)
    var layered_shell_section_defs: List[LayeredShellSectionDef] = []
    var layered_shell_section_index_by_id: List[Int] = []
    var layered_shell_section_uniaxial_offsets: List[Int] = []
    layered_shell_section_index_by_id.resize(len(typed_sections_by_id), -1)
    for i in range(len(sections)):
        var sec = sections[i]
        var sec_type = sec.type
        var sid = sec.id
        if sec.mixed_point_count > 0:
            continue
        if sec.interaction_geometry:
            interaction_sections[sid] = interaction_section_from_input(
                sec,
                fiber_patches,
                fiber_layers,
                section_fibers,
                uniaxial_defs,
                uniaxial_def_by_id,
                material_index_by_raw_id,
            )
        elif sec.orbison:
            var definition = FiberSection2dDef()
            definition.yield_section = sec.orbison
            definition.fiber_count = 1
            definition.initial_flex_valid = True
            definition.initial_f00 = 1.0 / sec.orbison.value().ea
            definition.initial_f11 = 1.0 / sec.orbison.value().ei
            fiber_section_index_by_id[sid] = len(fiber_section_defs)
            fiber_section_defs.append(definition^)
            typed_sections_by_id[sid].type = "FiberSection2d"
        elif sec.nd_fiber:
            var nd_section = nd_fiber_from_input(
                sec,
                fiber_patches,
                fiber_layers,
                section_fibers,
                typed_materials_by_id,
                uniaxial_def_by_id,
                uniaxial_defs,
            )
            if sec_type == "FiberSection2d":
                var definition = FiberSection2dDef()
                definition.fiber_count = nd_section.stride()
                definition.nd_section = nd_section^
                fiber_section_defs.append(definition^)
                fiber_section_index_by_id[sid] = len(fiber_section_defs) - 1
            else:
                var definition = FiberSection3dDef()
                definition.fiber_count = nd_section.stride()
                definition.nd_section = nd_section^
                fiber_section3d_defs.append(definition^)
                fiber_section3d_index_by_id[sid] = len(fiber_section3d_defs) - 1
        elif sec_type == "FiberSection2d":
            _ensure_id_slot(fiber_section_index_by_id, sid)
            append_fiber_section2d_from_input(
                sec,
                fiber_patches,
                fiber_layers,
                section_fibers,
                uniaxial_def_by_id,
                uniaxial_defs,
                fiber_section_defs,
                fiber_section_cells,
                reference_order=planar_force_sections[sid],
            )
            fiber_section_index_by_id[sid] = len(fiber_section_defs) - 1
            ref fiber = fiber_section_defs[fiber_section_index_by_id[sid]]
            fiber.mixed_quadrature = sec.mixed_quadrature
            fiber.mixed = sec.mixed_fiber
            fiber.mixed_geom_nonlinear = sec.mixed_geom_nonlinear
        elif sec_type == "FiberSection3d":
            _ensure_id_slot(fiber_section3d_index_by_id, sid)
            append_fiber_section3d_from_input(
                sec,
                fiber_patches,
                fiber_layers,
                section_fibers,
                uniaxial_def_by_id,
                uniaxial_defs,
                fiber_section3d_defs,
                fiber_section3d_cells,
            )
            fiber_section3d_index_by_id[sid] = len(fiber_section3d_defs) - 1
            ref fiber = fiber_section3d_defs[fiber_section3d_index_by_id[sid]]
            ref mapped = typed_sections_by_id[sid]
            fiber.mixed = sec.mixed_fiber
            fiber.mixed_geom_nonlinear = sec.mixed_geom_nonlinear
            fiber.added_shear_flexibility_y = fiber_aggregated_shear_flexibility(
                mapped.shear_y_material, uniaxial_defs, uniaxial_def_by_id
            )
            fiber.added_shear_flexibility_z = fiber_aggregated_shear_flexibility(
                mapped.shear_z_material, uniaxial_defs, uniaxial_def_by_id
            )
        elif sec_type == "LayeredShellSection":
            _ensure_id_slot(layered_shell_section_index_by_id, sid)
            if sec.plate_fiber_material >= 0:
                ref plate = typed_materials_by_id[sec.plate_fiber_material]
                var wrapped = plate.type in ["PlateFiber", "PlateFiberMaterialThermal"]
                if sec.thermal_shell and plate.type != "PlateFiberMaterialThermal":
                    abort("PlateFiberThermal requires a PlateFiberMaterialThermal material")
                var material = plate.base_material if wrapped else sec.plate_fiber_material
                layered_shell_section_defs.append(
                    plate_fiber_section_definition(sec, typed_materials_by_id[material], wrapped)
                )
            else:
                append_layered_shell_section_from_input(
                    layered_shell_section_defs,
                    sec,
                    shell_layers,
                    typed_materials_by_id,
                    uniaxial_def_by_id,
                )
            layered_shell_section_index_by_id[sid] = len(layered_shell_section_defs) - 1

    for sec in sections:
        if sec.mixed_point_count == 0:
            continue
        if (not sec.mixed_fiber and not sec.elastic_force) or (
            sec.type != "FiberSection2d" and sec.type != "FiberSection3d"
        ):
            abort(
                "beam integration section set requires a dimensioned mixed or elastic force beam"
                " section"
            )
        var sid = sec.id
        var is_3d = sec.type == "FiberSection3d"
        var order = 3 if is_3d else 2
        var points: List[MixedPointSection] = []
        var state_offset = 0
        var has_nonelastic = False
        for point_index in range(sec.mixed_point_count):
            var point_id = sec.mixed_sections[point_index]
            if point_id < 0:
                abort("mixedBeamColumn integration section not found")
            var source = typed_sections_by_id[point_id]
            if sec.spatial_hinge and source.type == "AggregatorSection3d":
                _require_elastic_beam_aggregator(
                    source,
                    typed_sections_by_id,
                    uniaxial_defs,
                    uniaxial_def_by_id,
                    "beamWithHinges",
                )
                source = _coerce_aggregator_section3d_for_beam_column(
                    source, typed_sections_by_id, uniaxial_defs, uniaxial_def_by_id
                ) if source.base_section >= 0 else elastic_aggregator_3d(
                    source, uniaxial_defs, uniaxial_def_by_id
                )
            if source.mixed_point_count > 0:
                abort("mixedBeamColumn integration section must reference a base section")
            var modulus = source.beam_shear_modulus(
                ElementTypeTag.ForceBeamColumn3d
            ) if sec.spatial_hinge else source.G
            var point = MixedPointSection(order, modulus * source.J, state_offset)
            if sec.elastic_force:
                point.shear_y = source.shear_rigidity_y
                point.shear_z = source.shear_rigidity_z
            if (is_3d and source.type == "ElasticSection3d") or (
                not is_3d and source.type == "ElasticSection2d"
            ):
                point.initial_tangent[0][0] = source.E * source.A
                point.initial_tangent[1][1] = source.E * (source.Iz if is_3d else source.I)
                if is_3d:
                    point.initial_tangent[2][2] = source.E * source.Iy
            elif is_3d and source.type == "FiberSection3d":
                ref definition = fiber_section3d_defs[fiber_section3d_index_by_id[point_id]]
                if sec.spatial_hinge:
                    if definition.nd_section:
                        raise Error("3D beamWithHinges requires uniaxial fiber end sections")
                    if definition.added_shear_flexibility_y != 0.0:
                        point.shear_y = 1.0 / definition.added_shear_flexibility_y
                    if definition.added_shear_flexibility_z != 0.0:
                        point.shear_z = 1.0 / definition.added_shear_flexibility_z
                for f in range(definition.fiber_count):
                    var fiber = fiber_section3d_cells[definition.fiber_offset + f]
                    var material = uniaxial_defs[fiber.def_index]
                    point.add_fiber(
                        MixedPointFiber(
                            fiber.y - definition.y_bar,
                            fiber.z - definition.z_bar,
                            fiber.area,
                            fiber.def_index,
                        ),
                        material,
                    )
                    has_nonelastic = has_nonelastic or not uni_mat_is_elastic(material)
            elif not is_3d and source.type == "FiberSection2d":
                ref definition = fiber_section_defs[fiber_section_index_by_id[point_id]]
                for f in range(definition.fiber_count):
                    var fiber = fiber_section_cells[definition.fiber_offset + f]
                    var material = uniaxial_defs[fiber.def_index]
                    point.add_fiber(
                        MixedPointFiber(
                            fiber.y - definition.y_bar, 0.0, fiber.area, fiber.def_index
                        ),
                        material,
                    )
                    has_nonelastic = has_nonelastic or not uni_mat_is_elastic(material)
            else:
                abort("mixedBeamColumn integration section dimensions must match the element")
            state_offset += len(point.fibers)
            points.append(point^)
        if sec.spatial_hinge and has_nonelastic:
            raise Error("3D beamWithHinges requires elastic fiber end sections")
        if is_3d:
            var definition = FiberSection3dDef()
            definition.spatial_hinge = sec.spatial_hinge
            definition.mixed = sec.mixed_fiber
            definition.elastic_force_points = sec.elastic_force
            definition.mixed_geom_nonlinear = sec.mixed_geom_nonlinear
            definition.mixed_points = points^
            definition.mixed_quadrature = sec.mixed_quadrature
            definition.has_nonelastic = has_nonelastic
            fiber_section3d_index_by_id[sid] = len(fiber_section3d_defs)
            fiber_section3d_defs.append(definition^)
        else:
            var definition = FiberSection2dDef()
            definition.mixed = sec.mixed_fiber
            definition.elastic_force_points = sec.elastic_force
            definition.mixed_geom_nonlinear = sec.mixed_geom_nonlinear
            definition.mixed_points = points^
            definition.mixed_quadrature = sec.mixed_quadrature
            fiber_section_index_by_id[sid] = len(fiber_section_defs)
            fiber_section_defs.append(definition^)

    # Resolve hinge ends after all fiber layouts and aggregator bases exist.
    for i in range(len(sections)):
        var sec = sections[i]
        var sid = sec.id
        if sec.type == "HingeRadauSection2d":
            var hinge = sec.hinge_radau
            hinge.section_i = _remap_compact_index_or_abort(
                hinge.section_i, section_index_by_raw_id, "beamWithHinges section I"
            )
            hinge.section_j = _remap_compact_index_or_abort(
                hinge.section_j, section_index_by_raw_id, "beamWithHinges section J"
            )
            if hinge.section_i < 0 or hinge.section_j < 0:
                abort("beamWithHinges requires both end sections")
            var i_end = typed_sections_by_id[hinge.section_i]
            var j_end = typed_sections_by_id[hinge.section_j]
            if i_end.type == "AggregatorSection2d" and i_end.base_section >= 0:
                i_end = _coerce_aggregator_section2d_for_beam_column(
                    i_end, typed_sections_by_id, uniaxial_defs, uniaxial_def_by_id, "beamWithHinges"
                )
            if j_end.type == "AggregatorSection2d" and j_end.base_section >= 0:
                j_end = _coerce_aggregator_section2d_for_beam_column(
                    j_end, typed_sections_by_id, uniaxial_defs, uniaxial_def_by_id, "beamWithHinges"
                )
            if i_end.type == "ElasticSection2d" and j_end.type == "ElasticSection2d":
                hinge.elastic_end_i = (i_end.E * i_end.A, i_end.E * i_end.I, i_end.shear_rigidity_y)
                hinge.elastic_end_j = (j_end.E * j_end.A, j_end.E * j_end.I, j_end.shear_rigidity_y)
                hinge.elastic_ea = sec.E * sec.A
                hinge.elastic_ei = sec.E * sec.I
                sec.type = "ElasticSection2d"
                sec.hinge_radau = hinge
                typed_sections_by_id[i] = sec
                continue
            (hinge.axial_i, hinge.flexural_i) = _hinge_end_materials(
                hinge.section_i,
                typed_sections_by_id,
                fiber_section_defs,
                fiber_section_index_by_id,
                uniaxial_defs,
                uniaxial_def_by_id,
            )
            (hinge.axial_j, hinge.flexural_j) = _hinge_end_materials(
                hinge.section_j,
                typed_sections_by_id,
                fiber_section_defs,
                fiber_section_index_by_id,
                uniaxial_defs,
                uniaxial_def_by_id,
            )
            hinge.elastic_ea = sec.E * sec.A
            hinge.elastic_ei = sec.E * sec.I
            if (
                hinge.elastic_ea <= 0.0
                or hinge.elastic_ei <= 0.0
                or hinge.length_i < 0.0
                or hinge.length_j < 0.0
                or hinge.max_iters <= 0
                or hinge.tolerance <= 0.0
            ):
                abort("invalid beamWithHinges properties")
            sec.hinge_radau = hinge
            typed_sections_by_id[i] = sec
            # The force-based solver dispatches section evaluation using
            # hinge_radau and does not use a fiber layout for these sections.
            fiber_section_index_by_id[sid] = len(fiber_section_defs)
            fiber_section_defs.append(FiberSection2dDef())

    _write_run_progress(progress_path, "loading", "case", 0, 0, 3, load_step_count)

    var elem_count = len(typed_elements)
    var elem_ids: List[Int] = []
    elem_ids.resize(elem_count, 0)
    var elem_id_to_index: List[Int] = []
    elem_id_to_index.resize(10000, -1)
    for i in range(elem_count):
        var eid = typed_elements[i].id
        elem_ids[i] = eid
        _ensure_id_slot(elem_id_to_index, eid)
        elem_id_to_index[eid] = i

    for i in range(len(uniaxial_defs)):
        ref definition = uniaxial_defs[i]
        if (
            definition.mat_type == UniMaterialTypeTag.PyLiq1
            or definition.mat_type == UniMaterialTypeTag.TzLiq1
            or definition.mat_type == UniMaterialTypeTag.QzLiq1
        ):
            if definition.p8 < 0.0:
                definition.p6 = Float64(
                    _remap_compact_index_or_abort(
                        Int(definition.p6), elem_id_to_index, "adjacent soil element"
                    )
                )
                definition.p7 = Float64(
                    _remap_compact_index_or_abort(
                        Int(definition.p7), elem_id_to_index, "adjacent soil element"
                    )
                )

    for i in range(elem_count):
        var elem = typed_elements[i].copy()
        if elem.section >= 0:
            elem.section = _remap_compact_index_or_abort(
                elem.section, section_index_by_raw_id, "section"
            )
        if (
            elem.section >= 0
            and typed_sections_by_id[elem.section].elastic_frame_form == "Warping3D"
            and elem.type != "dispBeamColumnWarping"
        ):
            abort("FiberWarping requires dispBeamColumnWarping")
        if elem.gradient_beam:
            for j in range(len(elem.gradient_sections)):
                elem.gradient_sections[j] = _remap_compact_index_or_abort(
                    elem.gradient_sections[j], section_index_by_raw_id, "gradient beam section"
                )
        if (
            elem.sensitivity_beam_section >= 0 or elem.type == "dispBeamColumn2d"
        ) and elem.section >= 0:
            var section = typed_sections_by_id[elem.section]
            if section.type in ["ElasticSection2d", "ElasticSection3d"]:
                section.id = len(typed_sections_by_id)
                elem.section = section.id
                typed_sections_by_id.append(section)
        if elem.material >= 0:
            elem.material = _remap_compact_index_or_abort(
                elem.material, material_index_by_raw_id, "material"
            )
        for j in range(len(elem.spring_materials)):
            elem.spring_materials[j] = _remap_compact_index_or_abort(
                elem.spring_materials[j], material_index_by_raw_id, "spring material"
            )
        if elem.type_tag == ElementTypeTag.MVLEM or elem.type_tag == ElementTypeTag.MVLEM3D:
            for j in range(len(elem.wall.fibers)):
                ref fiber = elem.wall.fibers[j]
                fiber.concrete = _remap_compact_index_or_abort(
                    fiber.concrete,
                    material_index_by_raw_id,
                    "MVLEM concrete material",
                )
                fiber.steel = _remap_compact_index_or_abort(
                    fiber.steel,
                    material_index_by_raw_id,
                    "MVLEM steel material",
                )
        if elem.type_tag == ElementTypeTag.SFIMVLEM or elem.type_tag == ElementTypeTag.SFIMVLEM3D:
            for j in range(len(elem.wall.fibers)):
                ref panel = elem.wall.fibers[j]
                panel.concrete = _remap_compact_index_or_abort(
                    panel.concrete, material_index_by_raw_id, "SFI_MVLEM panel material"
                )
        for j in range(len(elem.joint_materials)):
            elem.joint_materials[j] = _remap_compact_index_or_abort(
                elem.joint_materials[j],
                material_index_by_raw_id,
                "joint spring material",
            )
        for m in range(elem.material_count):
            _set_elem_material(
                elem,
                m,
                _remap_compact_index_or_abort(
                    _elem_material(elem, m),
                    material_index_by_raw_id,
                    "element material",
                ),
            )
        for m in range(elem.damp_material_count):
            _set_elem_damp_material(
                elem,
                m,
                _remap_compact_index_or_abort(
                    _elem_damp_material(elem, m),
                    material_index_by_raw_id,
                    "element damp material",
                ),
            )
        if elem.actuator or elem.type == "fTruss":
            var modulus = elem.actuator.value()[2] if elem.actuator else elem.feap_modulus
            var private_mat = MaterialInput()
            private_mat.type = "Elastic"
            private_mat.id = len(typed_materials_by_id)
            private_mat.E = modulus
            elem.material = private_mat.id
            _ensure_id_slot(uniaxial_def_by_id, private_mat.id)
            uniaxial_def_by_id[private_mat.id] = len(uniaxial_defs)
            uniaxial_defs.append(UniMaterialDef(UniMaterialTypeTag.Elastic, modulus, 0.0, 0.0, 0.0))
            typed_materials_by_id.append(private_mat^)
        if elem.type == "TPB1D":
            # OpenSees creates a private ten-spring parallel material per bearing.
            var private_mat = MaterialInput()
            private_mat.id = len(typed_materials_by_id)
            private_mat.type = "Parallel"
            elem.material_count = 1
            elem.material_1 = private_mat.id
            _ensure_id_slot(uniaxial_def_by_id, private_mat.id)
            uniaxial_def_by_id[private_mat.id] = len(uniaxial_defs)
            uniaxial_defs.append(tpb1d_material(elem.tpb_properties))
            typed_materials_by_id.append(private_mat^)
        typed_elements[i] = elem^

    var continuum_indices: List[Int] = []
    var has_force_beam_column2d = False
    var planar_aggregator_beam_sections = Dict[Int, Int]()
    for i in range(elem_count):
        var elem = typed_elements[i].copy()
        if elem.type_tag == ElementTypeTag.Unknown:
            abort("unsupported element type: " + elem.type)

        if elem.type_tag == ElementTypeTag.FourNodeQuad and elem.material >= 0:
            ref material = typed_materials_by_id[elem.material]
            if material.von_papa or material.type in [
                "PlasticDamageConcretePlaneStress",
                "PlaneStressSimplifiedJ2",
                "ElasticPlaneStress",
                "ElasticOrthotropicPlaneStress",
                "PlaneStressLayeredMaterial",
                "PlaneStressRebarMaterial",
                "MinMaxND",
                "LinearElasticGGmax",
                "TruncatedDP",
                "CapPlasticity",
                "ASDPlasticMaterial3D",
                "MultiaxialCyclicPlasticity",
                "ReinforcedConcretePlaneStress",
                "FAReinforcedConcretePlaneStress",
                "RAFourSteelRCPlaneStress",
                "FAFourSteelRCPlaneStress",
                "PrestressedConcretePlaneStress",
                "FAPrestressedConcretePlaneStress",
                "RAFourSteelPCPlaneStress",
                "FAFourSteelPCPlaneStress",
                "UVCplanestress",
            ]:
                elem.type_tag = ElementTypeTag.Continuum

        if elem.node_1 >= len(id_to_index) or id_to_index[elem.node_1] < 0:
            abort("element node not found")
        if elem.node_2 >= len(id_to_index) or id_to_index[elem.node_2] < 0:
            abort("element node not found")
        elem.node_index_1 = id_to_index[elem.node_1]
        elem.node_index_2 = id_to_index[elem.node_2]
        if elem.node_count >= 3:
            if elem.node_3 >= len(id_to_index) or id_to_index[elem.node_3] < 0:
                abort("element node not found")
            elem.node_index_3 = id_to_index[elem.node_3]
        if elem.node_count >= 4:
            if elem.node_4 >= len(id_to_index) or id_to_index[elem.node_4] < 0:
                abort("element node not found")
            elem.node_index_4 = id_to_index[elem.node_4]
        for j in range(4, elem.node_count):
            if elem.solid_extra_nodes:
                break
            var id = elem.extra_nodes[j - 4]
            if id < 0 or id >= len(id_to_index) or id_to_index[id] < 0:
                abort("element node not found")
            elem.extra_node_indices[j - 4] = id_to_index[id]

        if elem.type_tag == ElementTypeTag.ElasticBeamColumn2d:
            if ndm != 2 or ndf != 3:
                abort("elasticBeamColumn2d requires ndm=2, ndf=3")
            if elem.node_count != 2:
                abort("elasticBeamColumn2d requires 2 nodes")
            if elem.section < 0 or elem.section >= len(typed_sections_by_id):
                abort("section not found")
            var sec = typed_sections_by_id[elem.section]
            if sec.id < 0:
                abort("section not found")
            if sec.type != "ElasticSection2d":
                abort("elasticBeamColumn2d requires ElasticSection2d")
            if sec.timoshenko and elem.rho < 0.0:
                elem.rho = 0.0
            if (
                elem.geom_tag != GeomTransfTag.Linear
                and elem.geom_tag != GeomTransfTag.PDelta
                and elem.geom_tag != GeomTransfTag.Corotational
            ):
                abort("unsupported geomTransf: " + elem.geom_transf)
            if elem.section < len(fiber_section_index_by_id):
                if fiber_section_index_by_id[elem.section] >= 0:
                    abort(
                        "elasticBeamColumn2d with FiberSection2d requires forceBeamColumn2d "
                        "or dispBeamColumn2d"
                    )
            elem.dof_count = 6
            _set_elem_dof(elem, 0, node_dof_index(elem.node_index_1, 1, ndf))
            _set_elem_dof(elem, 1, node_dof_index(elem.node_index_1, 2, ndf))
            _set_elem_dof(elem, 2, node_dof_index(elem.node_index_1, 3, ndf))
            _set_elem_dof(elem, 3, node_dof_index(elem.node_index_2, 1, ndf))
            _set_elem_dof(elem, 4, node_dof_index(elem.node_index_2, 2, ndf))
            _set_elem_dof(elem, 5, node_dof_index(elem.node_index_2, 3, ndf))
        elif elem.type_tag == ElementTypeTag.ForceBeamColumn2d:
            has_force_beam_column2d = True
            var beam_col_type = elem.type
            if ndm != 2 or ndf != 3:
                abort(beam_col_type + " requires ndm=2, ndf=3")
            if elem.node_count != 2:
                abort(beam_col_type + " requires 2 nodes")
            if (
                elem.geom_tag != GeomTransfTag.Linear
                and elem.geom_tag != GeomTransfTag.PDelta
                and elem.geom_tag != GeomTransfTag.Corotational
            ):
                abort(beam_col_type + " supports geomTransf Linear, PDelta, or Corotational")
            if elem.section < 0 or elem.section >= len(typed_sections_by_id):
                abort(beam_col_type + " section not found")
            var sec = typed_sections_by_id[elem.section]
            if elem.thermal_beam and (
                sec.type != "FiberSection2d"
                or elem.num_int_pts > 20
                or sec.nd_fiber
                or sec.mixed_fiber
                or sec.mixed_elastic
                or sec.hinge_radau.is_defined()
                or elem.cbdi.enabled()
            ):
                abort("forceBeamColumnThermal requires a planar uniaxial fiber section")
            if elem.integration == "Custom" and sec.mixed_quadrature.count != elem.num_int_pts:
                abort("custom beam integration requires matching point data")
            if (sec.mixed_elastic or sec.mixed_fiber) and elem.num_int_pts > 10:
                abort("mixedBeamColumn supports at most 10 integration points")

            if sec.id < 0:
                abort(beam_col_type + " section not found")
            if sec.hinge_radau.is_defined():
                if elem.integration != "HingeRadau" or elem.num_int_pts != 6:
                    abort("beamWithHinges requires six HingeRadau integration points")
            else:
                beam_integration_validate_or_abort(
                    beam_col_type, elem.integration, elem.num_int_pts
                )
                if sec.type == "AggregatorSection2d" and not elem.cbdi.enabled():
                    elem.section = _planar_aggregator_beam_section(
                        sec,
                        typed_sections_by_id,
                        uniaxial_defs,
                        uniaxial_def_by_id,
                        fiber_section_defs,
                        fiber_section_index_by_id,
                        fiber_section_cells,
                        planar_aggregator_beam_sections,
                    )
                    sec = typed_sections_by_id[elem.section]
                elif sec.type == "AggregatorSection2d":
                    var cbdi_type = (
                        "forceBeamColumnCSBDI" if elem.cbdi.include_shear else "forceBeamColumnCBDI"
                    )
                    sec = _coerce_aggregator_section2d_for_beam_column(
                        sec, typed_sections_by_id, uniaxial_defs, uniaxial_def_by_id, cbdi_type
                    )
                if sec.type != "FiberSection2d" and sec.type != "ElasticSection2d":
                    abort(beam_col_type + " requires FiberSection2d or ElasticSection2d")
            elem.exclude_frame_rayleigh = (
                sec.mixed_elastic or sec.mixed_fiber
            ) and not elem.do_rayleigh
            elem.ignore_beam_point_load = sec.mixed_elastic or sec.mixed_fiber
            elem.dof_count = 6
            if elem.cbdi.enabled():
                if elem.cbdi.include_shear:
                    if (
                        sec.type != "ElasticSection2d"
                        or sec.shear_rigidity_y < 0.0
                        or elem.num_int_pts < 2
                    ):
                        abort(
                            "forceBeamColumnCSBDI requires a planar elastic section and at least"
                            " two integration points"
                        )
                elif sec.type != "ElasticSection2d" or sec.shear_rigidity_y != 0.0:
                    abort("forceBeamColumnCBDI requires an elastic section without shear")
                sec.id = len(typed_sections_by_id)
                sec.cbdi = elem.cbdi
                elem.section = sec.id
                typed_sections_by_id.append(sec)
            _set_elem_dof(elem, 0, node_dof_index(elem.node_index_1, 1, ndf))
            _set_elem_dof(elem, 1, node_dof_index(elem.node_index_1, 2, ndf))
            _set_elem_dof(elem, 2, node_dof_index(elem.node_index_1, 3, ndf))
            _set_elem_dof(elem, 3, node_dof_index(elem.node_index_2, 1, ndf))
            _set_elem_dof(elem, 4, node_dof_index(elem.node_index_2, 2, ndf))
            _set_elem_dof(elem, 5, node_dof_index(elem.node_index_2, 3, ndf))
        elif elem.type_tag == ElementTypeTag.DispBeamColumn2d:
            has_force_beam_column2d = True
            if ndm != 2 or ndf != 3:
                abort("dispBeamColumn2d requires ndm=2, ndf=3")
            if elem.node_count != 2:
                abort("dispBeamColumn2d requires 2 nodes")
            if (
                elem.geom_tag != GeomTransfTag.Linear
                and elem.geom_tag != GeomTransfTag.PDelta
                and elem.geom_tag != GeomTransfTag.Corotational
            ):
                abort("dispBeamColumn2d supports geomTransf Linear, PDelta, or Corotational")
            if elem.axial_equilibrium:
                var tolerance, iterations = elem.axial_equilibrium.value()
                if (
                    tolerance <= 0.0
                    or iterations <= 0
                    or elem.integration not in ["Legendre", "Lobatto"]
                ):
                    abort("invalid AxEqDispBeamColumn2d tolerance, iteration count or integration")
                if elem.rho != 0.0:
                    abort("AxEqDispBeamColumn2d does not accept element mass")
                elem.use_cmass = False
            beam_integration_validate_or_abort(
                "dispBeamColumn2d", elem.integration, elem.num_int_pts
            )
            if elem.section < 0 or elem.section >= len(typed_sections_by_id):
                abort("dispBeamColumn2d section not found")
            var sec = typed_sections_by_id[elem.section]
            if sec.id < 0:
                abort("dispBeamColumn2d section not found")
            if sec.type == "AggregatorSection2d" and elem.type not in [
                "timoshenkoBeamColumn2d",
                "dispBeamColumnNL2d",
            ]:
                elem.section = _planar_aggregator_beam_section(
                    sec,
                    typed_sections_by_id,
                    uniaxial_defs,
                    uniaxial_def_by_id,
                    fiber_section_defs,
                    fiber_section_index_by_id,
                    fiber_section_cells,
                    planar_aggregator_beam_sections,
                )
                sec = typed_sections_by_id[elem.section]
            elif sec.type == "AggregatorSection2d":
                sec = _coerce_aggregator_section2d_for_beam_column(
                    sec, typed_sections_by_id, uniaxial_defs, uniaxial_def_by_id, elem.type
                )
            if sec.type != "FiberSection2d" and sec.type != "ElasticSection2d":
                abort("dispBeamColumn2d requires FiberSection2d or ElasticSection2d")
            if elem.axial_equilibrium and (sec.nd_fiber or sec.type != "FiberSection2d"):
                abort("AxEqDispBeamColumn2d requires a uniaxial fiber section")
            if (
                not elem.axial_equilibrium
                and elem.type != "dispBeamColumnNL2d"
                and elem.geom_tag == GeomTransfTag.Corotational
                and sec.type == "ElasticSection2d"
                and sec.shear_rigidity_y == 0.0
            ):
                abort("Corotational dispBeamColumn2d requires an elastic shear section")
            if elem.type in ["timoshenkoBeamColumn2d", "dispBeamColumnNL2d"]:
                var original = elem.section
                sec.id = len(typed_sections_by_id)
                sec.integrated_shear = elem.type == "timoshenkoBeamColumn2d"
                sec.integrated_nonlinear = elem.type == "dispBeamColumnNL2d"
                elem.section = sec.id
                _ensure_id_slot(fiber_section_index_by_id, sec.id)
                fiber_section_index_by_id[sec.id] = fiber_section_index_by_id[original]
                typed_sections_by_id.append(sec)
                elem.use_cmass = False
            elem.dof_count = 6
            _set_elem_dof(elem, 0, node_dof_index(elem.node_index_1, 1, ndf))
            _set_elem_dof(elem, 1, node_dof_index(elem.node_index_1, 2, ndf))
            _set_elem_dof(elem, 2, node_dof_index(elem.node_index_1, 3, ndf))
            _set_elem_dof(elem, 3, node_dof_index(elem.node_index_2, 1, ndf))
            _set_elem_dof(elem, 4, node_dof_index(elem.node_index_2, 2, ndf))
            _set_elem_dof(elem, 5, node_dof_index(elem.node_index_2, 3, ndf))
        elif elem.type_tag == ElementTypeTag.ElasticBeamColumn3d:
            if ndm != 3 or ndf != 6:
                abort("elasticBeamColumn3d requires ndm=3, ndf=6")
            if elem.node_count != 2:
                abort("elasticBeamColumn3d requires 2 nodes")
            if (
                elem.geom_tag != GeomTransfTag.Linear
                and elem.geom_tag != GeomTransfTag.PDelta
                and elem.geom_tag != GeomTransfTag.Corotational
            ):
                abort("elasticBeamColumn3d supports geomTransf Linear, PDelta, or Corotational")
            if elem.section < 0 or elem.section >= len(typed_sections_by_id):
                abort("section not found")
            var sec = typed_sections_by_id[elem.section]
            if sec.id < 0:
                abort("section not found")
            if sec.type != "ElasticSection3d":
                abort("elasticBeamColumn3d requires ElasticSection3d")
            if sec.timoshenko and elem.rho < 0.0:
                elem.rho = 0.0
            if elem.section < len(fiber_section_index_by_id):
                if fiber_section_index_by_id[elem.section] >= 0:
                    abort(
                        "elasticBeamColumn3d with FiberSection2d requires forceBeamColumn2d "
                        "or dispBeamColumn2d"
                    )
            if elem.section < len(fiber_section3d_index_by_id):
                if fiber_section3d_index_by_id[elem.section] >= 0:
                    abort("elasticBeamColumn3d requires ElasticSection3d")
            elem.dof_count = 12
            for d in range(6):
                _set_elem_dof(elem, d, node_dof_index(elem.node_index_1, d + 1, ndf))
                _set_elem_dof(elem, d + 6, node_dof_index(elem.node_index_2, d + 1, ndf))
        elif (
            elem.type_tag == ElementTypeTag.ForceBeamColumn3d
            or elem.type_tag == ElementTypeTag.DispBeamColumn3d
        ):
            var beam_col_type = elem.type
            if ndm != 3 or ndf != 6:
                abort(beam_col_type + " requires ndm=3, ndf=6")
            if elem.node_count != 2:
                abort(beam_col_type + " requires 2 nodes")
            if (
                elem.geom_tag != GeomTransfTag.Linear
                and elem.geom_tag != GeomTransfTag.PDelta
                and elem.geom_tag != GeomTransfTag.Corotational
            ):
                abort(beam_col_type + " supports geomTransf Linear, PDelta, or Corotational")
            beam_integration_validate_or_abort(beam_col_type, elem.integration, elem.num_int_pts)
            if elem.section < 0 or elem.section >= len(typed_sections_by_id):
                abort(beam_col_type + " section not found")
            var sec = typed_sections_by_id[elem.section]
            if elem.integration == "Custom" and sec.mixed_quadrature.count != elem.num_int_pts:
                abort("custom beam integration requires matching point data")
            if (sec.mixed_elastic or sec.mixed_fiber) and elem.num_int_pts > 10:
                abort("mixedBeamColumn supports at most 10 integration points")

            if sec.id < 0:
                abort(beam_col_type + " section not found")
            if sec.type == "AggregatorSection3d":
                _require_elastic_beam_aggregator(
                    sec, typed_sections_by_id, uniaxial_defs, uniaxial_def_by_id, beam_col_type
                )
                if sec.base_section >= 0:
                    sec = _coerce_aggregator_section3d_for_beam_column(
                        sec, typed_sections_by_id, uniaxial_defs, uniaxial_def_by_id
                    )
                else:
                    sec = elastic_aggregator_3d(sec, uniaxial_defs, uniaxial_def_by_id)
                typed_sections_by_id[elem.section] = sec
            if sec.type != "ElasticSection3d" and sec.type != "FiberSection3d":
                abort(beam_col_type + " requires ElasticSection3d or FiberSection3d")
            if elem.disp_asym_center:
                if elem.geom_tag != GeomTransfTag.Linear or not sec.shear_center:
                    abort(elem.type + " requires Linear transformation and FiberAsym")
                var max_points = 10 if elem.type == "mixedBeamColumnAsym3d" else 20
                if elem.rho != 0.0 or elem.num_int_pts > max_points:
                    abort(elem.type + " requires zero mass and supported integration point count")
            if elem.thermal_beam and (
                elem.type_tag != ElementTypeTag.ForceBeamColumn3d
                or elem.geom_tag != GeomTransfTag.Linear
                or sec.type != "FiberSection3d"
                or sec.nd_fiber
                or sec.mixed_fiber
                or sec.mixed_elastic
                or elem.num_int_pts > 10
                or elem.rho != 0.0
            ):
                abort(
                    "spatial forceBeamColumnThermal requires a Linear transformation, uniaxial"
                    " fiber section and zero mass"
                )
            if elem.type in ["timoshenkoBeamColumn3d", "dispBeamColumnNL3d"]:
                if elem.geom_tag != GeomTransfTag.Linear:
                    abort(beam_col_type + " requires a Linear transformation")
                if sec.type != "ElasticSection3d" and not sec.nd_fiber:
                    abort(beam_col_type + " requires ElasticSection3d or NDFiberSection3d")
                elem.use_cmass = False
            if sec.type == "FiberSection3d" and not sec.nd_fiber and (sec.G <= 0.0 or sec.J <= 0.0):
                abort(beam_col_type + " with FiberSection3d requires positive G and J")
            if elem.cbdi.include_shear:
                abort("forceBeamColumnCSBDI requires ndm=2, ndf=3")
            if elem.cbdi.enabled() and (
                elem.type_tag != ElementTypeTag.ForceBeamColumn3d
                or sec.type != "ElasticSection3d"
                or sec.shear_rigidity_y != 0.0
                or sec.shear_rigidity_z != 0.0
            ):
                abort("forceBeamColumnCBDI requires an elastic section without shear")
            elem.exclude_frame_rayleigh = (
                sec.mixed_elastic or sec.mixed_fiber or elem.type == "mixedBeamColumnAsym3d"
            ) and not elem.do_rayleigh
            elem.dof_count = 12
            for d in range(6):
                _set_elem_dof(elem, d, node_dof_index(elem.node_index_1, d + 1, ndf))
                _set_elem_dof(elem, d + 6, node_dof_index(elem.node_index_2, d + 1, ndf))
        elif elem.type_tag == ElementTypeTag.Truss:
            if elem.truss_aux:
                var tags = elem.truss_aux.value()
                var a = _remap_compact_index_or_abort(tags[0], id_to_index, "truss auxiliary node")
                var b = _remap_compact_index_or_abort(tags[1], id_to_index, "truss auxiliary node")
                if typed_nodes[a].ndf < ndm or typed_nodes[b].ndf < ndm:
                    abort("truss auxiliary nodes require translational DOFs")
                ref node_a = typed_nodes[a]
                ref node_b = typed_nodes[b]
                if node_a.x == node_b.x and node_a.y == node_b.y and node_a.z == node_b.z:
                    abort("truss auxiliary nodes require a nonzero chord")
                elem.truss_aux = (a, b)
            if elem.node_count != 2:
                abort("truss requires 2 nodes")
            if ndf != 2 and ndf != 3 and ndf != 6:
                abort("truss requires ndf=2, ndf=3, or ndf=6")
            if elem.area <= 0.0:
                abort("truss requires area > 0")
            if elem.type != "corotTruss" and elem.material >= 0:
                ref material = typed_materials_by_id[elem.material]
                elem.has_viscous_material = (
                    material.type != "Viscous" and material.viscous_coefficient != 0.0
                )
            if ndf == 2:
                elem.dof_count = 4
                _set_elem_dof(elem, 0, node_dof_index(elem.node_index_1, 1, ndf))
                _set_elem_dof(elem, 1, node_dof_index(elem.node_index_1, 2, ndf))
                _set_elem_dof(elem, 2, node_dof_index(elem.node_index_2, 1, ndf))
                _set_elem_dof(elem, 3, node_dof_index(elem.node_index_2, 2, ndf))
            else:
                elem.dof_count = 6
                _set_elem_dof(elem, 0, node_dof_index(elem.node_index_1, 1, ndf))
                _set_elem_dof(elem, 1, node_dof_index(elem.node_index_1, 2, ndf))
                _set_elem_dof(elem, 2, node_dof_index(elem.node_index_1, 3, ndf))
                _set_elem_dof(elem, 3, node_dof_index(elem.node_index_2, 1, ndf))
                _set_elem_dof(elem, 4, node_dof_index(elem.node_index_2, 2, ndf))
                _set_elem_dof(elem, 5, node_dof_index(elem.node_index_2, 3, ndf))
        elif elem.type_tag == ElementTypeTag.ZeroLength:
            if elem.vertical_gate:
                var raw, tolerance = elem.vertical_gate.value()
                var gate = _remap_compact_index_or_abort(raw, id_to_index, "vertical gate node")
                if (
                    gate < 0
                    or ndm != 2
                    or ndf != 3
                    or typed_nodes[gate].ndf != 3
                    or typed_nodes[elem.node_index_1].ndf != 3
                    or typed_nodes[elem.node_index_2].ndf != 3
                    or elem.material_count == 0
                ):
                    abort("ZeroLengthVG_HG requires a gate node, materials and planar frame DOFs")
                elem.vertical_gate = (node_dof_index(gate, 2, ndf), tolerance)
            if elem.node_count != 2:
                abort("zeroLength requires 2 nodes")
            if elem.type == "CoupledZeroLength":
                if elem.material_count != 1 or elem.dir_count != 2:
                    abort("CoupledZeroLength requires one material and two directions")
                var first = _elem_dir(elem, 0)
                var second = _elem_dir(elem, 1)
                if first < 1 or first > ndf or second < 1 or second > ndf or first == second:
                    abort("CoupledZeroLength requires two distinct nodal DOFs")
            elif elem.material_count != elem.dir_count:
                abort("zeroLength materials/dirs mismatch")
            for j in range(elem.material_count):
                var id = _elem_material(elem, j)
                if id >= 0 and id < len(typed_materials_by_id):
                    if typed_materials_by_id[id].viscous_coefficient != 0.0:
                        elem.has_viscous_material = True
            if elem.damp_material_count > 0 and elem.damp_material_count != elem.material_count:
                abort("zeroLength dampMats/materials mismatch")
            for m in range(elem.damp_material_count):
                var damp_mat_id = _elem_damp_material(elem, m)
                if damp_mat_id < 0 or damp_mat_id >= len(typed_materials_by_id):
                    abort("zeroLength damp material not found")
                var damp_mat = typed_materials_by_id[damp_mat_id]
                if damp_mat.id < 0:
                    abort("zeroLength damp material not found")
                if damp_mat.type != "Elastic":
                    abort("zeroLength dampMats currently require Elastic materials")
                if (
                    damp_mat.elastic_negative_modulus
                    and damp_mat.elastic_negative_modulus.value() != damp_mat.E
                ):
                    abort("zeroLength dampMats currently require symmetric Elastic stiffness")
            if elem.damping_tag >= 0:
                if elem.damp_material_count > 0:
                    abort("zeroLength does not support both damp and dampMats")
            elem.dof_count = link_element_dof_count(ndm, ndf)
            if elem.type in ["zeroLength", "TPB1D"]:
                for d in range(elem.dir_count):
                    _set_elem_dir(
                        elem,
                        d,
                        zero_length_internal_dir(_elem_dir(elem, d), ndm, ndf),
                    )
            for d in range(ndf):
                _set_elem_dof(elem, d, node_dof_index(elem.node_index_1, d + 1, ndf))
                _set_elem_dof(elem, d + ndf, node_dof_index(elem.node_index_2, d + 1, ndf))
        elif elem.type_tag == ElementTypeTag.MVLEM3D or elem.type_tag == ElementTypeTag.SFIMVLEM3D:
            var sfi = elem.type_tag == ElementTypeTag.SFIMVLEM3D
            if ndm != 3 or ndf != 6 or elem.node_count != 4:
                abort(elem.type + " requires four 3D, 6-DOF nodes")
            if len(elem.wall.fibers) == 0 or (sfi and len(elem.wall.fibers) > 999):
                abort(elem.type + " has an invalid fiber count")
            # OpenSees swaps the last two user nodes in its constructor.
            swap(elem.node_index_3, elem.node_index_4)
            var points = WallCornerPoints(fill=WallPoint(0.0))
            for n in range(4):
                var node = _elem_node(elem, n)
                ref position = typed_nodes[node]
                points[n] = WallPoint(position.x, position.y, position.z, 0.0)
                for d in range(6):
                    _set_elem_dof(elem, n * 6 + d, node_dof_index(node, d + 1, ndf))
            elem.dof_count = 24
            var area = elem.wall.set_height(prepare_wall3d_height(points))
            var modulus = elem.wall3d_modulus
            if modulus <= 0.0:
                modulus = 0.0
                for fiber in elem.wall.fibers:
                    var material = fiber.concrete
                    if sfi:
                        ref panel = typed_materials_by_id[material]
                        if not panel.fsam:
                            abort("SFI_MVLEM_3D requires an FSAM material for each panel")
                        material = _remap_compact_index_or_abort(
                            panel.fsam.value().concrete,
                            material_index_by_raw_id,
                            "FSAM concrete material",
                        )
                    if material >= len(uniaxial_def_by_id) or uniaxial_def_by_id[material] < 0:
                        abort(elem.type + " requires a uniaxial concrete material")
                    modulus += (
                        uni_mat_initial_tangent(uniaxial_defs[uniaxial_def_by_id[material]])
                        * (fiber.concrete_area + fiber.steel_area)
                        / area
                    )
            elem.wall3d.append(
                MVLEM3DGeometry(
                    points,
                    elem.wall,
                    modulus,
                    elem.wall3d_poisson,
                    elem.wall3d_thickness_modifier,
                    elem.rho,
                    compare_edge_lengths=not sfi,
                    use_horizontal_ratio=elem.wall3d_modulus <= 0.0,
                )
            )
            if elem.type == "SFI_MVLEM_3D":
                elem.wall_internal_node_start = len(typed_nodes)
                elem.dof_count += len(elem.wall.fibers)
                ref axes = elem.wall3d[0].axes
                var width = 0.0
                for fiber in elem.wall.fibers:
                    width += fiber.width
                var x0 = (points[0] * axes[0]).reduce_add()
                var y = (0.5 * (points[0] + points[2]) * axes[1]).reduce_add()
                var z = (points[0] * axes[2]).reduce_add()
                for j in range(len(elem.wall.fibers)):
                    var tag = -(elem.id * 1000 + j + 1)
                    var x = x0 + elem.wall.fibers[j].center + 0.5 * width
                    var point = axes[0] * x + axes[1] * y + axes[2] * z
                    var node = NodeInput(tag, point[0], point[1], point[2], True)
                    node.ndf = 1
                    typed_nodes.append(node)
                    node_ids.append(tag)
        elif elem.type_tag == ElementTypeTag.MVLEM or elem.type_tag == ElementTypeTag.SFIMVLEM:
            if ndm != 2 or ndf != 3 or elem.node_count != 2:
                abort("MVLEM requires two 2D, 3-DOF nodes")
            var bottom = typed_nodes[elem.node_index_1]
            var top = typed_nodes[elem.node_index_2]
            if top.y <= bottom.y or (bottom.x != top.x and elem.type != "E_SFI"):
                abort(elem.type + " requires bottom-to-top node ordering and positive wall height")
            if len(elem.wall.fibers) == 0:
                abort("MVLEM requires at least one fiber")
            var height = top.y - bottom.y
            # OpenSees 3.7.1 computes the element mass before setDomain
            # assigns the height, leaving the translational mass at zero.
            _ = elem.wall.set_height(height)
            elem.dof_count = 6
            if elem.type == "SFI_MVLEM":
                elem.wall_internal_node_start = len(typed_nodes)
                elem.dof_count += len(elem.wall.fibers)
                for j in range(len(elem.wall.fibers)):
                    var tag = -(elem.id * 1000 + j + 1)
                    var x = bottom.x + elem.wall.fibers[j].center
                    var node = NodeInput(tag, x, 0.5 * (bottom.y + top.y), 0.0, False)
                    node.ndf = 1
                    typed_nodes.append(node)
                    node_ids.append(tag)

            if elem.type == "E_SFI":
                elem.element_mass = 0.0
                for fiber in elem.wall.fibers:
                    ref material = typed_materials_by_id[fiber.concrete]
                    if not material.fsam:
                        abort("E_SFI requires an FSAM material for each panel")
                    elem.element_mass += (
                        material.fsam.value().density * fiber.concrete_area * height
                    )
            for d in range(3):
                _set_elem_dof(elem, d, node_dof_index(elem.node_index_1, d + 1, ndf))
                _set_elem_dof(elem, d + 3, node_dof_index(elem.node_index_2, d + 1, ndf))
        elif elem.type_tag == ElementTypeTag.CatenaryCable:
            if ndm != 3 or ndf != 3 or elem.node_count != 2:
                abort("CatenaryCable requires two 3D, 3-DOF nodes")
            if (
                elem.cable.modulus <= 0.0
                or elem.cable.area <= 0.0
                or elem.cable.tolerance <= 0.0
                or elem.cable.substeps < 1
            ):
                abort("invalid CatenaryCable stiffness or iteration controls")
            if elem.cable.mass_type < 0 or elem.cable.mass_type > 1:
                abort("CatenaryCable supports lumped or integration-fallback mass")
            if elem.cable.length <= 0.0:
                ref first = typed_nodes[elem.node_index_1]
                ref last = typed_nodes[elem.node_index_2]
                var dx = last.x - first.x
                var dy = last.y - first.y
                var dz = last.z - first.z
                elem.cable.length = sqrt(dx * dx + dy * dy + dz * dz)
                if elem.cable.length == 0.0:
                    abort("CatenaryCable unstretched length must be positive")
            elem.dof_count = 6
            for d in range(3):
                _set_elem_dof(elem, d, node_dof_index(elem.node_index_1, d + 1, ndf))
                _set_elem_dof(elem, d + 3, node_dof_index(elem.node_index_2, d + 1, ndf))
        elif elem.type == "MultiFP2d":
            if ndm != 2 or (ndf != 2 and ndf != 3) or elem.node_count != 2:
                abort("MultiFP2d requires two 2D nodes with two or three DOFs each")
            if elem.material_count != 0 and elem.material_count != 2:
                abort("MultiFP2d requires two materials in its -material form")
            elem.dof_count = 2 * ndf
            for d in range(ndf):
                _set_elem_dof(elem, d, node_dof_index(elem.node_index_1, d + 1, ndf))
                _set_elem_dof(elem, d + ndf, node_dof_index(elem.node_index_2, d + 1, ndf))
        elif elem.type_tag == ElementTypeTag.Bearing:
            if not ((ndm == 2 and ndf == 3) or (ndm == 3 and ndf == 6)) or elem.node_count != 2:
                abort("bearing requires two 2D/3-DOF or 3D/6-DOF nodes")
            if elem.fp_ptv:
                ref law = elem.fp_ptv.value()
                if (
                    ndm != 3
                    or ndf != 6
                    or elem.material_count != 4
                    or law.contact_radius <= 0.0
                    or law.unit < 1
                    or law.unit > 8
                    or law.conductivity <= 0.0
                    or law.diffusivity < 0.0
                ):
                    abort("invalid FPBearingPTV geometry, units or thermal properties")
            if elem.tfp:
                ref tfp = elem.tfp.value()
                if tfp.yield_displacement <= 0.0 or tfp.vertical_stiffness <= 0.0:
                    abort("TFPbearing requires positive yield displacement and vertical stiffness")
                for i in range(4):
                    if tfp.radii[i] <= tfp.heights[i] or tfp.outside[i] <= tfp.inside[i]:
                        abort("invalid TFPbearing sliding surface geometry")
            elif elem.type in ["TripleFrictionPendulum", "TripleFrictionPendulumX"]:
                if ndm != 3 or elem.material_count != 4:
                    abort("TripleFrictionPendulum requires 3D/6-DOF nodes and four materials")
            else:
                var rubber = len(elem.rubber_bearing) != 0
                if rubber or elem.yamamoto_hdr or elem.bouc_wen_mod:
                    if ndm != 3 or elem.material_count != 0:
                        abort(
                            elem.type
                            + " requires 3D/6-DOF nodes and defines its own material response"
                        )
                elif elem.type == "RJWatsonEqsBearing":
                    if elem.material_count != ndf:
                        abort("RJWatsonEqsBearing requires axial, shear, and rotational materials")
                elif elem.material_count != (2 if ndm == 2 else 4):
                    abort("bearing requires axial and rotational materials")
                if elem.has_orient_x != elem.has_orient_y and (ndm == 2 or elem.has_orient_x):
                    abort("invalid bearing orientation")
                if not elem.has_orient_x:
                    ref first = typed_nodes[elem.node_index_1]
                    ref last = typed_nodes[elem.node_index_2]
                    var dx = last.x - first.x
                    var dy = last.y - first.y
                    var dz = last.z - first.z
                    if sqrt(dx * dx + dy * dy + dz * dz) <= BEARING_EPSILON:
                        abort("coincident bearing nodes require both orientation vectors")
                    if ndm == 3 and not elem.has_orient_y:
                        elem.has_orient_y = True
                        elem.orient_y_1 = -1.0 if rubber else 0.0
                        elem.orient_y_2 = 0.0 if rubber else 1.0
                        elem.orient_y_3 = 0.0
            elem.dof_count = 2 * ndf
            for d in range(ndf):
                _set_elem_dof(elem, d, node_dof_index(elem.node_index_1, d + 1, ndf))
                _set_elem_dof(elem, d + ndf, node_dof_index(elem.node_index_2, d + 1, ndf))
        elif elem.type in ["MasonPan12", "MasonPan3D"]:
            var spatial = elem.type == "MasonPan3D"
            var node_width = 6 if spatial else 3
            if elem.node_count != 12 or ndf != node_width or ndm != (3 if spatial else 2):
                abort(elem.type + " requires 12 matching frame nodes")
            var extra = elem.solid_extra_nodes.value().copy()
            for j in range(len(extra)):
                extra[j] = _remap_compact_index_or_abort(
                    extra[j], id_to_index, "masonry panel node"
                )
            elem.solid_extra_nodes = extra^
            var coordinates = MasonryNodes(fill=MasonryCoord(fill=0.0))
            var dofs: List[Int] = []
            for j in range(12):
                var index = _elem_node(elem, j)
                ref node = typed_nodes[index]
                if node.ndf != node_width:
                    abort(elem.type + " requires matching nodal DOF counts")
                coordinates[j] = [node.x, node.y, node.z]
                for d in range(node_width):
                    dofs.append(node_dof_index(index, d + 1, ndf))
            elem.dof_count = len(dofs)
            elem.variable_dofs = dofs^
            elem.do_rayleigh = True
            elem.masonry_panel = MasonryPanel(
                coordinates,
                node_width,
                elem.thickness,
                elem.masonry_width_ratio,
                elem.masonry_central_fraction,
            )
        elif elem.type == "LehighJoint2D":
            if ndm != 2 or ndf != 3 or elem.node_count != 4 or len(elem.joint_materials) != 9:
                abort("LehighJoint2D requires four planar frame nodes and nine materials")
            for j in range(4):
                var index = _elem_node(elem, j)
                if typed_nodes[index].ndf != 3:
                    abort("LehighJoint2D requires three DOFs at each node")
                for d in range(3):
                    _set_elem_dof(elem, 3 * j + d, node_dof_index(index, d + 1, ndf))
            ref first = typed_nodes[elem.node_index_1]
            ref second = typed_nodes[elem.node_index_2]
            ref third = typed_nodes[elem.node_index_3]
            ref fourth = typed_nodes[elem.node_index_4]
            var dx = third.x - first.x
            var dy = third.y - first.y
            var width = sqrt(dx * dx + dy * dy)
            var hx = second.x - fourth.x
            var hy = second.y - fourth.y
            var height = sqrt(hx * hx + hy * hy)
            if width <= 1.0e-12 or height <= 1.0e-12:
                abort("LehighJoint2D requires nonzero joint width and height")
            elem.lehigh_joint = LehighJointGeometry(width, height, dx / width, dy / width)
            elem.dof_count = 12
        elif elem.type == "N4BiaxialTruss":
            if elem.node_count != 4 or not (
                (ndm == 2 and ndf in [2, 3]) or (ndm == 3 and ndf in [3, 6])
            ):
                abort("N4BiaxialTruss requires four planar or spatial nodes with matching DOFs")
            elem.dof_count = 4 * ndf
            var points = N4Displacements(fill=TrussVector(0.0))
            for i in range(4):
                var index = _elem_node(elem, i)
                ref node = typed_nodes[index]
                if node.ndf != ndf:
                    abort("N4BiaxialTruss nodes require matching DOFs")
                points[i] = TrussVector(node.x, node.y, node.z if ndm == 3 else 0.0, 0.0)
                for d in range(ndf):
                    _set_elem_dof(elem, i * ndf + d, node_dof_index(index, d + 1, ndf))
            elem.n4_biaxial.append(
                N4BiaxialGeometry(ndm, points[0], points[1], points[2], points[3])
            )
            if elem.material < 0:
                abort("N4BiaxialTruss material not found")
            elem.has_viscous_material = (
                typed_materials_by_id[elem.material].viscous_coefficient != 0.0
            )
        elif elem.spring_count > 0:
            if ndm != 3 or ndf != 6 or elem.node_count != 2:
                abort(elem.type + " requires two 3D nodes with six DOFs")
            if not elem.has_orient_x:
                ref first = typed_nodes[elem.node_index_1]
                ref second = typed_nodes[elem.node_index_2]
                var dx = second.x - first.x
                var dy = second.y - first.y
                var dz = second.z - first.z
                if sqrt(dx * dx + dy * dy + dz * dz) <= 2.220446049250313e-16:
                    abort(elem.type + " requires a local x axis for coincident nodes")
            if not elem.has_orient_y:
                elem.has_orient_y = True
                elem.orient_y_2 = 1.0
            elem.dof_count = 12
            for d in range(ndf):
                _set_elem_dof(elem, d, node_dof_index(elem.node_index_1, d + 1, ndf))
                _set_elem_dof(elem, d + ndf, node_dof_index(elem.node_index_2, d + 1, ndf))
        elif elem.type_tag == ElementTypeTag.TwoNodeLink:
            if elem.node_count != 2:
                abort("twoNodeLink requires 2 nodes")
            if elem.component_stiffness:
                ref first = typed_nodes[elem.node_index_1]
                ref second = typed_nodes[elem.node_index_2]
                if ndm != 2 or ndf != 3 or first.ndf != 3 or second.ndf != 3:
                    abort("componentElement2d requires planar frame DOFs")
                if elem.geom_tag not in [
                    GeomTransfTag.Linear,
                    GeomTransfTag.PDelta,
                    GeomTransfTag.Corotational,
                ]:
                    abort("componentElement2d requires a planar frame transformation")
                var offsets = elem.component_offsets
                var dx = second.x - first.x + offsets[2] - offsets[0]
                var dy = second.y - first.y + offsets[3] - offsets[1]
                var length = sqrt(dx * dx + dy * dy)
                if length == 0.0:
                    abort("componentElement2d requires distinct end coordinates")
                elem.element_mass = elem.rho * length
            if elem.gnl_beam:
                ref first = typed_nodes[elem.node_index_1]
                ref last = typed_nodes[elem.node_index_2]
                if ndm != 2 or ndf != 3 or first.ndf != 3 or last.ndf != 3:
                    abort("elastic2dGNL requires two planar frame nodes")
                if first.x == last.x and first.y == last.y:
                    abort("elastic2dGNL requires a nonzero chord")
            if elem.py_macro:
                ref first = typed_nodes[elem.node_index_1]
                ref second = typed_nodes[elem.node_index_2]
                if ndm != 2 or ndf != 2 or first.ndf != 2 or second.ndf != 2:
                    abort("pyMacro2D requires two-dimensional translation DOFs")
                if first.x == second.x and first.y == second.y:
                    abort("pyMacro2D requires distinct end coordinates")
            if (
                not elem.component_stiffness
                and len(elem.link_matrix) == 0
                and elem.material_count != elem.dir_count
            ):
                abort("twoNodeLink materials/dirs mismatch")
            if (
                (ndm == 1 or elem.link_reduced_1d)
                and len(elem.link_matrix) != 0
                and not elem.has_orient_y
            ):
                if typed_nodes[elem.node_index_1].x != typed_nodes[elem.node_index_2].x:
                    abort(elem.type + " requires local y orientation for distinct 1D nodes")
            if len(elem.link_damping) != 0:
                elem.has_viscous_material = True
            if elem.damp_material_count > 0:
                abort("twoNodeLink does not support dampMats")
            if elem.damping_tag >= 0:
                abort("twoNodeLink does not support damp")
            for j in range(elem.material_count):
                var id = _elem_material(elem, j)
                if id >= 0 and typed_materials_by_id[id].viscous_coefficient != 0.0:
                    elem.has_viscous_material = True
            elem.dof_count = link_element_dof_count(ndm, ndf)
            for d in range(elem.dir_count):
                _set_elem_dir(
                    elem,
                    d,
                    _elem_dir(elem, d) if ndm == 1
                    and len(elem.link_matrix)
                    != 0 else two_node_link_internal_dir(_elem_dir(elem, d), ndm, ndf),
                )
            for d in range(ndf):
                _set_elem_dof(elem, d, node_dof_index(elem.node_index_1, d + 1, ndf))
                _set_elem_dof(elem, d + ndf, node_dof_index(elem.node_index_2, d + 1, ndf))
        elif elem.type == "twoNodeLinkSection":
            if elem.section < 0 or elem.section >= len(typed_sections_by_id):
                abort("twoNodeLinkSection section not found")
            ref sec = typed_sections_by_id[elem.section]
            if (
                sec.type
                not in [
                    "ElasticSection2d",
                    "FiberSection2d",
                    "AggregatorSection2d",
                    "ElasticSection3d",
                    "FiberSection3d",
                    "AggregatorSection3d",
                ]
                or sec.hinge
                or sec.elliptical
                or sec.iso2spring
                or sec.base_section >= 0
            ):
                abort("unsupported twoNodeLinkSection section")
            if (
                sec.nd_fiber
                or sec.shear_center
                or sec.elastic_frame_form == "Warping"
                or (
                    sec.type == "FiberSection3d"
                    and max(sec.shear_y_material, sec.shear_z_material) >= 0
                )
                or (
                    sec.type == "AggregatorSection2d"
                    and max(sec.shear_z_material, sec.torsion_material, sec.moment_y_material) >= 0
                )
            ):
                abort("unsupported twoNodeLinkSection response codes")
            if ndm == 3 and ndf == 4:
                abort("twoNodeLinkSection does not support four DOFs per spatial node")
            elem.dof_count = link_element_dof_count(ndm, ndf)
            var dirs = section_link_directions(sec, ndm)
            if len(dirs) == 0:
                abort("twoNodeLinkSection requires section response codes")
            elem.dir_count = len(dirs)
            for d in range(len(dirs)):
                if dirs[d] > (1 if elem.link_reduced_1d else ndf):
                    abort("twoNodeLinkSection response requires unavailable node DOF")
                for previous in range(d):
                    if dirs[d] == dirs[previous]:
                        abort("twoNodeLinkSection requires distinct response codes")
                _set_elem_dir(elem, d, dirs[d])
            elem.shear_dist_1 = min(1.0, abs(elem.shear_dist_1))
            elem.shear_dist_2 = min(1.0, abs(elem.shear_dist_2))
            elem.pdelta_1 = abs(elem.pdelta_1)
            elem.pdelta_2 = abs(elem.pdelta_2)
            elem.pdelta_3 = abs(elem.pdelta_3)
            elem.pdelta_4 = abs(elem.pdelta_4)
            var sum_y = max(1.0, elem.pdelta_1 + elem.pdelta_2)
            var sum_z = max(1.0, elem.pdelta_3 + elem.pdelta_4)
            elem.pdelta_1 /= sum_y
            elem.pdelta_2 /= sum_y
            elem.pdelta_3 /= sum_z
            elem.pdelta_4 /= sum_z
            for d in range(ndf):
                _set_elem_dof(elem, d, node_dof_index(elem.node_index_1, d + 1, ndf))
                _set_elem_dof(elem, d + ndf, node_dof_index(elem.node_index_2, d + 1, ndf))
        elif elem.type_tag == ElementTypeTag.ZeroLengthSection:
            if not ((ndm == 2 and ndf == 3) or (ndm == 3 and ndf == 6)):
                abort("zeroLengthSection requires (ndm=2, ndf=3) or (ndm=3, ndf=6)")
            if elem.node_count != 2:
                abort("zeroLengthSection requires 2 nodes")
            if elem.section < 0 or elem.section >= len(typed_sections_by_id):
                abort("zeroLengthSection section not found")
            var sec = typed_sections_by_id[elem.section]
            if sec.id < 0:
                abort("zeroLengthSection section not found")
            if ndm == 2 and ndf == 3:
                if (
                    sec.type != "FiberSection2d"
                    and sec.type != "ElasticSection2d"
                    and sec.type != "AggregatorSection2d"
                    and not sec.elliptical
                    and not sec.iso2spring
                    and not sec.orbison
                    and not sec.soil_footing
                ):
                    abort(
                        "zeroLengthSection (2D) requires FiberSection2d, ElasticSection2d, or"
                        " AggregatorSection2d"
                    )
                elem.dof_count = 6
                for d in range(3):
                    _set_elem_dof(elem, d, node_dof_index(elem.node_index_1, d + 1, ndf))
                    _set_elem_dof(elem, d + 3, node_dof_index(elem.node_index_2, d + 1, ndf))
            else:
                if sec.type == "FiberSection3d" and (
                    sec.shear_y_material >= 0 or sec.shear_z_material >= 0
                ):
                    abort(
                        "zeroLengthSection does not support shear additions to a 3D fiber section"
                    )
                if (
                    sec.type != "FiberSection3d"
                    and sec.type != "ElasticSection3d"
                    and sec.type != "AggregatorSection3d"
                    and not sec.hinge
                    and not sec.elliptical
                    and not sec.iso2spring
                ):
                    abort(
                        "zeroLengthSection (3D) requires FiberSection3d, ElasticSection3d, or"
                        " AggregatorSection3d"
                    )
                elem.dof_count = 12
                for d in range(6):
                    _set_elem_dof(elem, d, node_dof_index(elem.node_index_1, d + 1, ndf))
                    _set_elem_dof(elem, d + 6, node_dof_index(elem.node_index_2, d + 1, ndf))
        elif elem.type_tag == ElementTypeTag.PML and elem.pml_3d_properties:
            if ndm != 3 or elem.node_count != 8:
                abort(elem.type + " requires eight 3D nodes")
            if (
                elem.material < 0
                or elem.material >= len(typed_materials_by_id)
                or typed_materials_by_id[elem.material].type != "ElasticIsotropic"
            ):
                abort(elem.type + " requires an ElasticIsotropic material")
            elem.dof_count = 72
            var dofs: List[Int] = []
            for j in range(8):
                var node = _elem_node(elem, j)
                if typed_nodes[node].ndf != 9:
                    abort(elem.type + " requires nine DOFs at each node")
                for d in range(9):
                    dofs.append(node_dof_index(node, d + 1, ndf))
            elem.pml_dofs = dofs^
        elif elem.type_tag == ElementTypeTag.PML:
            var condensed = elem.type == "PML2D_3" or elem.type == "PML2D_5"
            var relocated = condensed or elem.type == "PML2D_12"
            if ndm != 2 or elem.node_count != (5 if relocated else 4):
                abort(elem.type + " requires four planar points and any required stress node")
            var stress_width = 12
            if condensed:
                stress_width = 3 if elem.type == "PML2D_3" else 5
                var xmin = typed_nodes[elem.node_index_1].x
                var ymin = typed_nodes[elem.node_index_1].y
                for j in range(1, 5):
                    ref n = typed_nodes[_elem_node(elem, j)]
                    xmin = min(xmin, n.x)
                    ymin = min(ymin, n.y)
                var order: List[Int] = []
                order.resize(5, -1)
                for j in range(5):
                    var node = _elem_node(elem, j)
                    ref n = typed_nodes[node]
                    var left = abs(n.x - xmin) < 1.0e-4
                    var bottom = abs(n.y - ymin) < 1.0e-4
                    var slot = (1 if bottom else 0) if left else (
                        2 if bottom else (3 if n.ndf == 2 else 4)
                    )
                    if order[slot] >= 0:
                        abort(elem.type + " requires four corners and an upper-right stress node")
                    order[slot] = node
                for node in order:
                    if node < 0:
                        abort(elem.type + " requires four corners and an upper-right stress node")
                elem.node_index_1 = order[0]
                elem.node_index_2 = order[1]
                elem.node_index_3 = order[2]
                elem.node_index_4 = order[3]
                elem.extra_node_indices[0] = order[4]
            var index = 0
            elem.dof_count = 8 + stress_width if relocated else 20
            for j in range(elem.node_count):
                var count = stress_width if j == 4 else (2 if relocated else 5)
                var node = _elem_node(elem, j)
                if typed_nodes[node].ndf != count:
                    abort(elem.type + " node has an incompatible DOF count")
                for d in range(count):
                    _set_elem_dof(elem, index, node_dof_index(node, d + 1, ndf))
                    index += 1
        elif elem.type_tag == ElementTypeTag.ASDAbsorbingBoundary:
            var dimension = 2 if elem.type == "ASDAbsorbingBoundary2D" else 3
            if ndm != dimension or ndf < dimension or elem.node_count != 1 << dimension:
                abort(elem.type + " has an incompatible model dimension or node count")
            elem.dof_count = dimension * elem.node_count
            for j in range(elem.node_count):
                var node = _elem_node(elem, j)
                if typed_nodes[node].ndf < dimension:
                    abort(elem.type + " requires translation DOFs at every node")
                for d in range(dimension):
                    _set_elem_dof(elem, dimension * j + d, node_dof_index(node, d + 1, ndf))
        elif elem.type_tag == ElementTypeTag.LysmerTriangle:
            if ndm != 3 or ndf != 3 or elem.node_count != 3:
                abort("LysmerTriangle requires three 3D nodes with three DOFs each")
            elem.dof_count = 9
            for j in range(3):
                var node = _elem_node(elem, j)
                if typed_nodes[node].ndf != 3:
                    abort("LysmerTriangle requires three DOFs at every node")
                for d in range(3):
                    _set_elem_dof(elem, 3 * j + d, node_dof_index(node, d + 1, ndf))
        elif elem.type_tag == ElementTypeTag.SSPBrickUP:
            if ndm != 3 or ndf != 4:
                abort(elem.type + " requires ndm=3, ndf=4")
            if elem.material < 0 or elem.material >= len(typed_materials_by_id):
                abort(elem.type + " material not found")
            ref mat = typed_materials_by_id[elem.material]
            if elem.type == "SSPbrickUP":
                if (
                    mat.type != "ElasticIsotropic"
                    and not mat.bounding_cam_clay
                    and not mat.j2_cyclic_bounding_surface
                    and not mat.cyc_liq_cp
                    and not mat.cyc_liq_cpsp
                    and not mat.pressure_dependent_elastic
                    and not mat.manzari
                    and not (
                        (
                            mat.pdmy_index >= 0
                            or mat.type == "MultiYieldSurfaceClay"
                            or mat.type == "FluidSolidPorous"
                        )
                        and mat.soil_dimensions == 3
                    )
                ):
                    abort("SSPbrickUP requires a supported three-dimensional soil material")
            else:
                var supported_material = mat.type == "ElasticIsotropic" or (
                    mat.pdmy_index >= 0 and mat.soil_dimensions == 3
                )
                if elem.type != "SSPbrickUP":
                    supported_material = (
                        supported_material
                        or Bool(mat.drucker_prager)
                        or (mat.pimy_index >= 0 and mat.soil_dimensions == 3)
                    )
                if not supported_material:
                    abort(elem.type + " requires a supported three-dimensional material")
            if elem.up_bulk <= 0.0 or elem.up_void_ratio < 0.0 or elem.up_stabilization < 0.0:
                abort(
                    elem.type
                    + " requires positive fluid bulk modulus and nonnegative void ratio and"
                    " stabilization"
                )
            if elem.quad_density < 0.0 or min(elem.up_perm_x, elem.up_perm_y, elem.up_perm_z) < 0.0:
                abort(elem.type + " requires nonnegative fluid density and permeabilities")
            elem.dof_count = 32 + 3 * (elem.node_count - 8)
            if elem.solid_extra_nodes:
                var nodes = elem.solid_extra_nodes.value().copy()
                for n in range(len(nodes)):
                    nodes[n] = _remap_compact_index_or_abort(nodes[n], id_to_index, "element node")
                    if nodes[n] < 0:
                        abort("element node not found")
                elem.solid_extra_nodes = nodes^
            for j in range(elem.node_count):
                var node = _elem_node(elem, j)
                var local_ndf = 4 if j < 8 else 3
                if typed_nodes[node].ndf != local_ndf:
                    abort(elem.type + " requires four DOFs at corners and three at midside nodes")
                if j < 8:
                    for d in range(4):
                        _set_elem_dof(elem, 4 * j + d, node_dof_index(node, d + 1, ndf))
        elif elem.type_tag == ElementTypeTag.QuadUP:
            if ndm != 2 or ndf != 3:
                abort(elem.type + " requires ndm=2, ndf=3")
            if elem.material < 0 or elem.material >= len(typed_materials_by_id):
                abort("u-p quadrilateral material not found")
            ref mat = typed_materials_by_id[elem.material]
            if mat.type == "InitialStateAnalysisWrapper" and elem.type != "SSPquadUP":
                abort("InitialStateAnalysisWrapper requires a fourNodeQuad or SSPquadUP")
            if (
                mat.type != "ElasticIsotropic"
                and not mat.bounding_cam_clay
                and not mat.j2_cyclic_bounding_surface
                and not mat.cyc_liq_cp
                and not mat.cyc_liq_cpsp
                and not mat.pm4sand
                and not mat.manzari
                and mat.pimy_index < 0
                and mat.pdmy_index < 0
            ):
                abort("u-p quadrilateral requires ElasticIsotropic or a supported soil material")
            if (
                mat.type != "ElasticIsotropic"
                and not mat.bounding_cam_clay
                and not mat.j2_cyclic_bounding_surface
                and not mat.cyc_liq_cp
                and not mat.cyc_liq_cpsp
                and not mat.manzari
                and mat.soil_dimensions != 2
            ):
                abort("u-p quadrilateral requires plane strain soil material")
            if elem.thickness <= 0.0 or elem.up_bulk <= 0.0:
                abort("u-p quadrilateral requires positive thickness and fluid bulk modulus")
            if elem.quad_density < 0.0 or elem.up_perm_x < 0.0 or elem.up_perm_y < 0.0:
                abort("u-p quadrilateral requires nonnegative fluid density and permeabilities")
            elem.dof_count = 12 + 2 * (elem.node_count - 4)
            for j in range(elem.node_count):
                var node = _elem_node(elem, j)
                var local_ndf = 3 if j < 4 else 2
                if typed_nodes[node].ndf != local_ndf:
                    abort("u-p quadrilateral requires 3 DOF at corners and 2 DOF elsewhere")
                for d in range(local_ndf):
                    _set_elem_dof(
                        elem, quad_up_displacement_dof(j) + d, node_dof_index(node, d + 1, ndf)
                    )
        elif elem.type == "Joint3D":
            for j in range(3):
                var tag = elem.joint_materials[j]
                if tag < 0 or tag >= len(uniaxial_def_by_id) or uniaxial_def_by_id[tag] < 0:
                    abort("Joint3D spring requires a uniaxial material")
            var nodes = elem.solid_extra_nodes.value().copy()
            for j in range(len(nodes)):
                nodes[j] = _remap_compact_index_or_abort(nodes[j], id_to_index, "Joint3D node")
            elem.solid_extra_nodes = nodes^
            var dofs: List[Int] = []
            for j in range(7):
                for d in range(6):
                    dofs.append(node_dof_index(_elem_node(elem, j), d + 1, ndf))
            for d in range(3):
                dofs.append(node_dof_index(_elem_node(elem, 7), d + 1, ndf))
            elem.variable_dofs = dofs^
            elem.dof_count = 45
            continuum_indices.append(i)
        elif elem.type == "Inno3DPnPJoint":
            if ndm != 3 or ndf != 6 or elem.node_count != 5 or len(elem.joint_materials) != 32:
                abort("Inno3DPnPJoint requires five spatial frame nodes and thirty-two springs")
            var fifth = elem.solid_extra_nodes.value().copy()
            fifth[0] = _remap_compact_index_or_abort(fifth[0], id_to_index, "Inno3DPnPJoint center")
            elem.solid_extra_nodes = fifth^
            for j in range(5):
                if typed_nodes[_elem_node(elem, j)].ndf != 6:
                    abort("Inno3DPnPJoint nodes require six DOFs")
            for tag in elem.joint_materials:
                if tag < 0 or tag >= len(uniaxial_def_by_id) or uniaxial_def_by_id[tag] < 0:
                    abort("Inno3DPnPJoint requires uniaxial spring materials")
            elem.dof_count = 30
            continuum_indices.append(i)
        elif elem.rocking_bc:
            ref rock = elem.rocking_bc.value()
            if ndm != 2 or ndf != 3 or elem.node_count != 2:
                abort("RockingBC requires two planar frame nodes")
            if (
                rock.points < 2
                or rock.young <= 0.0
                or rock.depth <= 0.0
                or rock.width <= 0.0
                or rock.yield_stress >= 0.0
                or rock.friction < 0.0
                or rock.tolerance <= 0.0
                or rock.iterations <= 0
            ):
                abort("Invalid RockingBC parameters")
            elem.dof_count = 6
            continuum_indices.append(i)
        elif elem.beam_gt:
            if ndm != 2 or ndf != 3 or elem.node_count != 2:
                abort("BeamGT requires two planar frame nodes")
            for tag in [elem.material_1, elem.material_2, elem.material_3]:
                if tag < 0 or tag >= len(uniaxial_def_by_id) or uniaxial_def_by_id[tag] < 0:
                    abort("BeamGT requires three uniaxial materials")
            if (
                analysis_input.type_tag != AnalysisTypeTag.Staged
                and not beam_gt_analysis_supported(analysis_input)
            ):
                abort("BeamGT requires nonlinear static analysis or displacement-form Newmark")
            for stage in input.stages:
                if not beam_gt_analysis_supported(stage.analysis):
                    abort("BeamGT requires nonlinear static or displacement-form Newmark stages")
            elem.dof_count = 6
            continuum_indices.append(i)
        elif elem.wheel_rail:
            if ndm != 2 or ndf != 3 or elem.node_count < 3:
                abort("WheelRail requires a wheel and at least two planar rail nodes")
            if elem.solid_extra_nodes:
                var nodes = elem.solid_extra_nodes.value().copy()
                for i in range(len(nodes)):
                    nodes[i] = _remap_compact_index_or_abort(nodes[i], id_to_index, "rail node")
                elem.solid_extra_nodes = nodes^
            for j in range(elem.node_count):
                if typed_nodes[_elem_node(elem, j)].ndf != 3:
                    abort("WheelRail requires three DOFs at each node")
            elem.dof_count = 3 * elem.node_count
            continuum_indices.append(i)
        elif elem.type == "Joint2D":
            for j in range(5):
                var tag = elem.joint_materials[j]
                if j < 4 and tag < 0:
                    continue
                if tag < 0 or tag >= len(uniaxial_def_by_id) or uniaxial_def_by_id[tag] < 0:
                    abort("Joint2D spring requires a uniaxial material")
            var nodes = elem.solid_extra_nodes.value().copy()
            for n in range(len(nodes)):
                nodes[n] = _remap_compact_index_or_abort(
                    nodes[n], id_to_index, "Joint2D center node"
                )
            elem.solid_extra_nodes = nodes^
            elem.dof_count = 18
            continuum_indices.append(i)
        elif elem.type == "beamColumnJoint":
            if not ((ndm == 2 and ndf == 3) or (ndm == 3 and ndf == 6)):
                abort("beamColumnJoint requires 2D/3DOF or 3D/6DOF nodes")
            for j in range(len(elem.joint_materials)):
                var tag = elem.joint_materials[j]
                if tag < 0 or tag >= len(uniaxial_def_by_id) or uniaxial_def_by_id[tag] < 0:
                    abort("beamColumnJoint requires 13 uniaxial materials")
            elem.dof_count = 4 * ndf
            continuum_indices.append(i)
        elif elem.type == "zeroLengthND":
            if not ((ndm == 2 and ndf == 3) or (ndm == 3 and ndf == 6)):
                abort("zeroLengthND requires 2D/3DOF or 3D/6DOF nodes")
            if elem.material < 0 or elem.material >= len(typed_materials_by_id):
                abort("zeroLengthND nD material not found")
            ref material = typed_materials_by_id[elem.material]
            if material.pimy_index >= 0 or material.pdmy_index >= 0:
                if (
                    material.soil_dimensions != ndm
                    or material.type == "InitialStateAnalysisWrapper"
                ):
                    abort("zeroLengthND requires a soil material of the matching dimension")
            elif not (
                material.type == "ElasticIsotropic"
                or (
                    ndm == 3
                    and (
                        material.type == "IncrementalElasticIsotropic3D"
                        or Bool(material.drucker_prager)
                    )
                )
            ):
                abort("unsupported zeroLengthND material: " + material.type)
            if elem.material_1 >= 0 and (
                elem.material_1 >= len(uniaxial_def_by_id)
                or uniaxial_def_by_id[elem.material_1] < 0
            ):
                abort("zeroLengthND uniaxial material not found")
            elem.formulation = "PlaneStrain" if ndm == 2 else ""
            elem.dof_count = 2 * ndf
            continuum_indices.append(i)
        elif elem.type in ["Quad4FiberOverlay", "Brick8FiberOverlay"]:
            var dimension = continuum_dimension(elem.type)
            var count = 4 if dimension == 2 else 8
            if ndm != dimension or ndf != dimension or elem.node_count != count:
                abort(elem.type + " requires matching solid nodes and DOFs")
            if (
                elem.material < 0
                or elem.material >= len(uniaxial_def_by_id)
                or uniaxial_def_by_id[elem.material] < 0
            ):
                abort(elem.type + " requires a uniaxial material")
            if elem.solid_extra_nodes:
                ref extra = elem.solid_extra_nodes.value()
                for j in range(len(extra)):
                    extra[j] = _remap_compact_index_or_abort(
                        extra[j], id_to_index, "fiber overlay node"
                    )
            elem.dof_count = count * ndf
            continuum_indices.append(i)
        elif elem.end_contact:
            ref props = elem.end_contact.value()
            props.reference_node = _remap_compact_index_or_abort(
                props.reference_node, id_to_index, "beam end reference node"
            )
            if (
                ndm != 3
                or typed_nodes[elem.node_index_1].ndf != 6
                or typed_nodes[elem.node_index_2].ndf != 3
                or (not props.penalty and typed_nodes[elem.node_index_3].ndf != 3)
            ):
                abort(
                    "beam end contact requires a spatial 6-DOF beam end and 3-DOF secondary and"
                    " multiplier nodes"
                )
            elem.dof_count = 9 if props.penalty else 12
            var pos = 0
            for a in range(elem.node_count):
                var node = _elem_node(elem, a)
                for d in range(typed_nodes[node].ndf):
                    _set_elem_dof(elem, pos, node_dof_index(node, d + 1, ndf))
                    pos += 1
            continuum_indices.append(i)
        elif elem.pfem:
            if analysis_input.type_tag != AnalysisTypeTag.Staged and (
                analysis_input.type_tag != AnalysisTypeTag.TransientNonlinear
                or analysis_input.integrator_tag != IntegratorTypeTag.PFEM
            ):
                abort("PFEM triangle requires transient analysis with the PFEM integrator")
            for stage in input.stages:
                if stage.analysis.integrator_tag != IntegratorTypeTag.PFEM:
                    abort("PFEM triangle requires the PFEM integrator in each stage")
            var spatial = elem.type == "PFEMElement3DBubble"
            var velocity_dofs = 3 if spatial else 2
            if ndm != velocity_dofs or ndf != velocity_dofs:
                abort(elem.type + " requires matching model dimension and number of DOFs")
            if elem.solid_extra_nodes:
                ref extra = elem.solid_extra_nodes.value()
                for j in range(len(extra)):
                    extra[j] = _remap_compact_index_or_abort(
                        extra[j], id_to_index, "PFEM triangle node"
                    )
            elem.dof_count = 0
            for index in range(elem.node_count):
                var node = _elem_node(elem, index)
                var count = velocity_dofs if index % 2 == 0 else 1
                if typed_nodes[node].ndf != count:
                    abort("PFEM nodes require spatial velocity DOFs or a single pressure DOF")
                for d in range(count):
                    _set_elem_dof(elem, elem.dof_count, node_dof_index(node, d + 1, ndf))
                    elem.dof_count += 1
            continuum_indices.append(i)
        elif elem.inelastic_ys_beam:
            if ndm != 2 or ndf != 3 or elem.node_count != 2:
                abort(elem.type + " requires two planar three-DOF nodes")
            elem.dof_count = 6
            continuum_indices.append(i)
        elif elem.gradient_beam:
            if elem.node_count != 2 or not ((ndm == 2 and ndf == 3) or (ndm == 3 and ndf == 6)):
                abort("gradient beam requires two planar or spatial frame nodes")
            if elem.geom_tag != GeomTransfTag.Linear:
                abort("gradient beam requires a Linear transformation")
            if len(elem.gradient_sections) != elem.num_int_pts:
                abort("gradient beam section count must match the integration rule")
            for id in elem.gradient_sections:
                ref section = typed_sections_by_id[id]
                var section_type = "FiberSection2d" if ndm == 2 else "FiberSection3d"
                if section.type != section_type or section.nd_fiber or section.thermal_shell:
                    abort("gradient beam requires uniaxial Fiber sections")
                if ndm == 3 and section.G * section.J <= 0.0:
                    abort("spatial gradient beam requires positive section torsional stiffness")
            elem.dof_count = 2 * ndf
            continuum_indices.append(i)
        elif elem.type in ["elasticBeamColumnWarping", "dispBeamColumnWarping"]:
            if ndm != 3 or ndf != 7 or elem.node_count != 2:
                abort(elem.type + " requires two spatial seven-DOF nodes")
            if elem.geom_tag != GeomTransfTag.Corotational:
                abort(elem.type + " requires a Corotational transformation")
            if elem.rho != 0.0:
                abort(elem.type + " currently requires zero mass")
            if not 0 <= elem.section < len(typed_sections_by_id):
                abort(elem.type + " section not found")
            ref section = typed_sections_by_id[elem.section]
            if elem.type == "dispBeamColumnWarping":
                if section.elastic_frame_form != "Warping3D" or section.fiber_count == 0:
                    abort(elem.type + " requires a FiberWarping section with explicit fibers")
                if section.fiber_patch_count or section.fiber_layer_count:
                    abort("FiberWarping currently supports explicit fibers")
                beam_integration_validate_or_abort(elem.type, elem.integration, elem.num_int_pts)
            elif section.type != "ElasticSection3d":
                abort(elem.type + " requires spatial elastic section properties")
            if typed_nodes[elem.node_index_1].ndf != 7 or typed_nodes[elem.node_index_2].ndf != 7:
                abort(elem.type + " requires spatial seven-DOF nodes")
            elem.dof_count = 14
            continuum_indices.append(i)
        elif elem.type in ["elasticForceBeamColumnWarping", "forceBeamColumnWarping"]:
            if ndm != 2 or ndf != 4 or elem.node_count != 2:
                abort(elem.type + " requires two planar four-DOF nodes")
            if elem.geom_tag != GeomTransfTag.Corotational:
                abort(elem.type + " requires a Corotational transformation")
            if not 0 <= elem.section < len(typed_sections_by_id):
                abort(elem.type + " section not found")
            ref section = typed_sections_by_id[elem.section]
            if section.elastic_frame_form != "Warping" and (
                elem.type != "forceBeamColumnWarping" or not section.nd_fiber_warping
            ):
                abort(elem.type + " requires a warping section")
            if elem.rho > 0.0:
                abort(elem.type + " currently requires zero mass")
            beam_integration_validate_or_abort(elem.type, elem.integration, elem.num_int_pts)
            if elem.num_int_pts > 20:
                abort(elem.type + " supports at most 20 integration points")
            elem.dof_count = 8
            continuum_indices.append(i)
        elif elem.kikuchi:
            if ndm != 3 or ndf != 6 or elem.node_count != 2:
                abort("KikuchiBearing requires two spatial nodes with six DOFs")
            if (
                elem.material < 0
                or elem.material_1 < 0
                or (
                    uniaxial_def_by_id[elem.material] < 0 or uniaxial_def_by_id[elem.material_1] < 0
                )
            ):
                abort("KikuchiBearing requires two uniaxial materials")
            elem.dof_count = 12
            continuum_indices.append(i)
        elif elem.rocking:
            if (ndm != 2 or ndf != 3) and (ndm != 3 or ndf != 6):
                abort("zeroLengthRocking requires planar 3-DOF or spatial 6-DOF nodes")
            elem.dof_count = 2 * ndf
            continuum_indices.append(i)
        elif elem.type == "dispBeamColumnInt":
            if ndm != 2 or ndf != 3 or elem.node_count != 2:
                abort("dispBeamColumnInt requires two planar 3-DOF nodes")
            for j in range(len(elem.interaction_sections)):
                var tag = _remap_compact_index_or_abort(
                    elem.interaction_sections[j],
                    section_index_by_raw_id,
                    "dispBeamColumnInt section",
                )
                if tag not in interaction_sections:
                    abort("dispBeamColumnInt requires FiberInt sections")
                elem.interaction_sections[j] = tag
            elem.dof_count = 6
            continuum_indices.append(i)
        elif elem.tubular_joint:
            if ndf != 3 or ndm < 2 or elem.node_count != 2:
                abort("elasticTubularJoint requires two nodes with three DOFs each")
            elem.dof_count = 6
            continuum_indices.append(i)
        elif elem.type == "InertiaTruss":
            if elem.node_count != 2 or not (
                (ndm == 1 and ndf == 1)
                or (ndm == 2 and ndf in [2, 3])
                or (ndm == 3 and ndf in [3, 6])
            ):
                abort("InertiaTruss requires compatible dimension and nodal DOFs")
            elem.dof_count = 2 * ndf
            continuum_indices.append(i)
        elif elem.type == "MEFI":
            if ndm != 2 or ndf != 3 or elem.node_count != 4:
                abort("MEFI requires four planar 3-DOF nodes")
            if len(elem.mefi_widths) == 0 or len(elem.mefi_widths) != len(elem.mefi_sections):
                abort("MEFI requires one width and membrane section per fiber")
            for j in range(len(elem.mefi_widths)):
                var tag = _remap_compact_index_or_abort(
                    elem.mefi_sections[j], section_index_by_raw_id, "MEFI fiber section"
                )
                if tag < 0 or typed_sections_by_id[tag].type not in [
                    "ElasticMembraneSection",
                    "LayeredMembraneSection",
                    "ReinforcedConcreteLayeredMembraneSection",
                ]:
                    abort("MEFI requires valid membrane section tags")
                elem.mefi_sections[j] = tag
            elem.dof_count = 12
            continuum_indices.append(i)
        elif elem.type in ["SurfaceLoad", "TriSurfaceLoad"]:
            var count = 4 if elem.type == "SurfaceLoad" else 3
            if ndm != 3 or ndf not in [3, 6] or elem.node_count != count:
                abort(elem.type + " requires matching 3D pressure surface nodes")
            elem.dof_count = count * ndf
            continuum_indices.append(i)
        elif elem.adapter:
            ref props = elem.adapter.value()
            if props.port <= 0 or props.port > 65535:
                abort("adapter requires a valid port")
            if elem.solid_extra_nodes:
                ref extra = elem.solid_extra_nodes.value()
                for j in range(len(extra)):
                    extra[j] = _remap_compact_index_or_abort(extra[j], id_to_index, "adapter node")
            var dofs: List[Int] = []
            var offsets: List[Int] = []
            for j in range(elem.node_count):
                offsets.append(len(dofs))
                var node = _elem_node(elem, j)
                for d in range(typed_nodes[node].ndf):
                    dofs.append(node_dof_index(node, d + 1, ndf))
            offsets.append(len(dofs))
            for j in range(len(props.directions)):
                var encoded = props.directions[j]
                var n = encoded // ndf
                var pos = encoded % ndf
                if n < 0 or n >= elem.node_count or pos >= offsets[n + 1] - offsets[n]:
                    abort("adapter degree of freedom unavailable on node")
                props.directions[j] = offsets[n] + pos
            elem.dof_count = len(dofs)
            elem.variable_dofs = dofs^
            continuum_indices.append(i)
        elif elem.interface_stiffness or len(elem.interface_material_points):
            ref extra = elem.solid_extra_nodes.value()
            for j in range(len(extra)):
                extra[j] = _remap_compact_index_or_abort(extra[j], id_to_index, "interface node")
            var dofs: List[Int] = []
            for j in range(elem.node_count):
                var node = _elem_node(elem, j)
                for d in range(typed_nodes[node].ndf):
                    dofs.append(node_dof_index(node, d + 1, ndf))
            elem.dof_count = len(dofs)
            elem.variable_dofs = dofs^
            continuum_indices.append(i)
        elif elem.iga_shell:
            var extra = elem.solid_extra_nodes.value().copy()
            for j in range(len(extra)):
                extra[j] = _remap_compact_index_or_abort(extra[j], id_to_index, "IGA shell node")
            elem.solid_extra_nodes = extra^
            elem.dof_count = 3 * elem.node_count
            continuum_indices.append(i)
        elif elem.type_tag == ElementTypeTag.Continuum:
            if ndm != continuum_dimension(elem.type) or ndf < ndm:
                abort(elem.type + " requires matching solid model dimensions")
            if elem.material < 0:
                abort("continuum element material not found")
            var wrapped_plane_strain = typed_materials_by_id[elem.material].type == "PlaneStrain"
            if wrapped_plane_strain:
                if ndm != 2 or elem.type == "bbarQuad":
                    abort("PlaneStrain wrapper requires a plane continuum element")
                elem.material = typed_materials_by_id[elem.material].base_material
                elem.formulation = "PlaneStrain"
            var constitutive_material = elem.material
            if typed_materials_by_id[elem.material].initial_nd:
                if ndm != 3 or elem.type == "quad3d":
                    abort("initial nD wrapper requires a three-dimensional continuum")
                var chain = initial_nd_chain(elem.material, typed_materials_by_id)
                constitutive_material = chain[0]
            ref material = typed_materials_by_id[constitutive_material]
            var supports_3d_soil = (
                elem.type == "stdBrick"
                or elem.type == "FourNodeTetrahedron"
                or elem.type == "TenNodeTetrahedron"
            )
            if material.type == "MinMaxND":
                if ndm != 3 and (
                    elem.formulation != "PlaneStress"
                    or elem.type in ["bbarQuad", "nineNodeMixedQuad", "enhancedQuad"]
                ):
                    abort("nD MinMax requires a 3D continuum or a plane-stress quadrilateral")
            elif material.composite_3d:
                if ndm != 3 or elem.type == "quad3d":
                    abort(material.type + " requires a three-dimensional continuum")
            elif material.j2:
                ref definition = material.j2.value()
                if material.type == "PlaneStressSimplifiedJ2":
                    if (
                        ndm != 2
                        or elem.formulation != "PlaneStress"
                        or elem.type in ["bbarQuad", "nineNodeMixedQuad", "enhancedQuad"]
                    ):
                        abort("PlaneStressSimplifiedJ2 requires a plane-stress continuum")
                elif material.type == "Simplified3DJ2":
                    if (ndm != 3 or elem.type == "quad3d") and not wrapped_plane_strain:
                        abort("Simplified3DJ2 requires a 3D continuum")
                elif (
                    elem.type != "stdBrick"
                    and elem.type != "bbarBrick"
                    and elem.type != "SSPbrick"
                    and elem.type != "SSPquad"
                ):
                    abort("J2Plasticity requires stdBrick, bbarBrick, SSPbrick or SSPquad")
                if definition.bulk <= 0.0 or definition.shear <= 0.0:
                    abort(material.type + " requires positive elastic moduli")
            elif material.asd_concrete:
                if ndm != 3 or elem.type == "quad3d":
                    abort("ASDConcrete3D requires a 3D continuum element")
            elif material.concrete_damage:
                if material.type == "PlasticDamageConcrete3d":
                    if ndm != 3 or elem.type == "quad3d":
                        abort("PlasticDamageConcrete3d requires a 3D continuum element")
                elif ndm != 2 or elem.formulation != "PlaneStress":
                    abort("PlasticDamageConcretePlaneStress requires a plane-stress element")
            elif material.drucker_prager:
                ref definition = material.drucker_prager.value()
                if not supports_3d_soil or definition.bulk <= 0.0 or definition.shear <= 0.0:
                    abort(
                        "DruckerPrager requires a supported 3D continuum and positive elastic"
                        " moduli"
                    )
            elif material.type in ["ElasticPlaneStress", "ElasticOrthotropicPlaneStress"]:
                if (
                    ndm != 2
                    or elem.formulation != "PlaneStress"
                    or elem.type in ["bbarQuad", "nineNodeMixedQuad"]
                ):
                    abort(
                        "elastic plane stress material requires a two-dimensional plane stress"
                        " element"
                    )
            elif (
                len(material.plane_stress_layers) > 0
                or material.type == "PlaneStressRebarMaterial"
                or material.rc_plane_stress
                or material.von_papa
            ):
                if material.type == "VonPapaDamage":
                    abort("VonPapaDamage requires an InitStressND material wrapper")
                if (
                    ndm != 2
                    or elem.formulation != "PlaneStress"
                    or elem.type
                    in [
                        "bbarQuad",
                        "nineNodeMixedQuad",
                        "enhancedQuad",
                    ]
                ):
                    abort(material.type + " requires a plane-stress continuum")
            elif material.uvc:
                if material.uvc.value().plane_stress:
                    if (
                        ndm != 2
                        or elem.formulation != "PlaneStress"
                        or elem.type in ["bbarQuad", "nineNodeMixedQuad", "enhancedQuad"]
                    ):
                        abort("UVCplanestress requires a plane-stress continuum")
                elif ndm != 3 or elem.type == "quad3d":
                    abort("UVCmultiaxial requires a three-dimensional continuum")
            elif material.mcp:
                if not supports_3d_soil and (ndm != 2 or elem.formulation != "PlaneStrain"):
                    abort("MultiaxialCyclicPlasticity requires a solid or plane-strain continuum")
            elif material.asd_plastic:
                if not supports_3d_soil:
                    abort("ASDPlasticMaterial3D requires a three-dimensional solid")
            elif material.cap_plasticity:
                if (
                    ndm != material.cap_plasticity.value().dimensions
                    or elem.type == "quad3d"
                    or (ndm == 2 and elem.formulation != "PlaneStrain")
                ):
                    abort("CapPlasticity requires a continuum matching its declared dimension")
            elif material.linear_cap:
                if ndm != material.linear_cap.value().dimensions or elem.type in [
                    "quad3d",
                    "bbarQuad",
                    "nineNodeMixedQuad",
                    "enhancedQuad",
                ]:
                    abort("TruncatedDP requires a continuum matching its declared dimension")
            elif material.ggmax:
                if elem.type in ["enhancedQuad", "bbarQuad", "nineNodeMixedQuad"]:
                    abort("LinearElasticGGmax requires an unmixed continuum element")
            elif material.pressure_dependent_elastic:
                if elem.type != "stdBrick":
                    abort("PressureDependentElastic3D requires stdBrick")
            elif (
                material.bounding_cam_clay
                or material.j2_cyclic_bounding_surface
                or material.cyc_liq_cp
                or material.cyc_liq_cpsp
            ):
                if elem.type != "stdBrick" and not (
                    elem.type == "SSPquad" and elem.formulation == "PlaneStrain"
                ):
                    abort("soil material requires PlaneStrain SSPquad or stdBrick")
            elif material.manzari:
                if elem.type != "stdBrick" and (
                    elem.type != "SSPquad" or elem.formulation != "PlaneStrain"
                ):
                    abort("ManzariDafalias requires stdBrick or PlaneStrain SSPquad")
            elif material.pm4sand:
                if elem.type != "SSPquad" or elem.formulation != "PlaneStrain":
                    abort("PM4Sand requires PlaneStrain SSPquad")
            elif material.pimy_index >= 0 or material.pdmy_index >= 0:
                if material.type == "InitialStateAnalysisWrapper" or not (
                    (
                        (elem.type == "SSPquad" or elem.type == "tri6n")
                        and elem.formulation == "PlaneStrain"
                        and material.soil_dimensions == 2
                    )
                    or (supports_3d_soil and material.soil_dimensions == 3)
                ):
                    abort(
                        "continuum soil material requires PlaneStrain SSPquad or a supported 3D"
                        " continuum"
                    )
            elif not (
                material.type == "ElasticIsotropic"
                or (
                    material.type == "IncrementalElasticIsotropic3D"
                    and (ndm == 3 or wrapped_plane_strain)
                    and elem.type != "quad3d"
                )
                or (
                    material.type == "ElasticOrthotropic"
                    and (wrapped_plane_strain or (ndm == 3 and elem.type != "quad3d"))
                )
            ):
                abort("unsupported continuum element material: " + material.type)
            if ndm == 2 or elem.type == "quad3d":
                if elem.formulation != "PlaneStress" and elem.formulation != "PlaneStrain":
                    abort(elem.type + " requires PlaneStress or PlaneStrain formulation")
                if elem.thickness <= 0.0:
                    abort(elem.type + " requires positive thickness")
            if elem.solid_extra_nodes:
                var nodes = elem.solid_extra_nodes.value().copy()
                for n in range(len(nodes)):
                    nodes[n] = _remap_compact_index_or_abort(nodes[n], id_to_index, "element node")
                    if nodes[n] < 0:
                        abort("element node not found")
                elem.solid_extra_nodes = nodes^
            elem.dof_count = ndm * elem.node_count
            continuum_indices.append(i)
        elif elem.type_tag == ElementTypeTag.GenericCopy:
            if elem.solid_extra_nodes:
                var extra = elem.solid_extra_nodes.value().copy()
                for j in range(len(extra)):
                    extra[j] = _remap_compact_index_or_abort(
                        extra[j], id_to_index, "genericCopy node"
                    )
                elem.solid_extra_nodes = extra^
            var copy_dofs: List[Int] = []
            for j in range(elem.node_count):
                var node = _elem_node(elem, j)
                for d in range(typed_nodes[node].ndf):
                    copy_dofs.append(node_dof_index(node, d + 1, ndf))
            elem.dof_count = len(copy_dofs)
            elem.variable_dofs = copy_dofs^
        elif elem.type_tag == ElementTypeTag.QuadBeamEmbedContact:
            if ndm != 2 or ndf != 3 or elem.node_count != 6 or not elem.quad_beam_embed:
                abort("QuadBeamEmbedContact requires a planar mixed-width model and six nodes")
            var beam = elem.solid_extra_nodes.value().copy()
            for j in range(len(beam)):
                beam[j] = _remap_compact_index_or_abort(beam[j], id_to_index, "embedded beam node")
            elem.solid_extra_nodes = beam^
            var dofs: List[Int] = []
            for j in range(6):
                var node = _elem_node(elem, j)
                var count = 2 if j < 4 else 3
                if typed_nodes[node].ndf != count:
                    abort(
                        "QuadBeamEmbedContact requires 2 DOFs at each quad node and 3 at each beam"
                        " node"
                    )
                for d in range(count):
                    dofs.append(node_dof_index(node, d + 1, ndf))
            elem.dof_count = 14
            elem.variable_dofs = dofs^
        elif elem.type_tag == ElementTypeTag.ASDEmbeddedNode:
            if ndm != 2 and ndm != 3:
                abort("ASDEmbeddedNodeElement requires a planar or spatial model")
            if ndm == 2 and elem.node_count == 5:
                abort("ASDEmbeddedNodeElement tetrahedral support requires three dimensions")
            var dofs: List[Int] = []
            for j in range(elem.node_count):
                var node = _elem_node(elem, j)
                var count = typed_nodes[node].ndf
                if (ndm == 2 and count != 2 and count != 3) or (
                    ndm == 3 and count != 3 and count != 4 and count != 6
                ):
                    abort("unsupported node DOF count for ASDEmbeddedNodeElement")
                for d in range(count):
                    dofs.append(node_dof_index(node, d + 1, ndf))
            elem.dof_count = len(dofs)
            elem.variable_dofs = dofs^
        elif elem.type_tag == ElementTypeTag.PileToe3D:
            if ndm != 3 or typed_nodes[elem.node_index_1].ndf != 6:
                abort("PileToe3D requires a spatial toe node with six DOFs")
            if elem.geom_tag == GeomTransfTag.Unknown:
                abort("PileToe3D requires a supported three-dimensional coordinate transformation")
            # Only the toe node participates in the element equations.
            elem.node_count = 1
            elem.dof_count = 6
            for d in range(6):
                _set_elem_dof(elem, d, node_dof_index(elem.node_index_1, d + 1, ndf))
        elif elem.type_tag == ElementTypeTag.ZeroLengthContactASDimplex:
            var count = 0
            for node in [elem.node_index_1, elem.node_index_2]:
                var dofs = typed_nodes[node].ndf
                if ndm == 2:
                    if dofs != 2 and dofs != 3:
                        abort("planar zeroLengthContactASDimplex nodes require two or three DOFs")
                elif ndm == 3:
                    if dofs != 3 and dofs != 4 and dofs != 6:
                        abort(
                            "spatial zeroLengthContactASDimplex nodes require three, four, or six"
                            " DOFs"
                        )
                else:
                    abort("zeroLengthContactASDimplex requires two or three dimensions")
                for d in range(dofs):
                    _set_elem_dof(elem, count, node_dof_index(node, d + 1, ndf))
                    count += 1
            elem.dof_count = count
        elif (
            elem.type_tag == ElementTypeTag.ZeroLengthContactNTS2D
            or elem.type_tag == ElementTypeTag.ZeroLengthInterface2D
        ):
            if ndm != 2:
                abort("segment contact requires a planar model")
            if elem.solid_extra_nodes:
                var nodes = elem.solid_extra_nodes.value().copy()
                for j in range(len(nodes)):
                    nodes[j] = _remap_compact_index_or_abort(nodes[j], id_to_index, "contact node")
                elem.solid_extra_nodes = nodes^
            var dofs: List[Int] = []
            for j in range(elem.node_count):
                var node = _elem_node(elem, j)
                var count = (
                    elem.contact_secondary_dof if j
                    < elem.contact_secondary_count else elem.contact_primary_dof
                )
                if typed_nodes[node].ndf != count:
                    abort("segment contact node DOF count does not match its group")
                for d in range(count):
                    dofs.append(node_dof_index(node, d + 1, ndf))
            elem.dof_count = len(dofs)
            elem.variable_dofs = dofs^
        elif elem.type_tag == ElementTypeTag.ZeroLengthContact3D:
            if (
                ndm != 3
                or typed_nodes[elem.node_index_1].ndf != 3
                or typed_nodes[elem.node_index_2].ndf != 3
            ):
                abort("zeroLengthContact3D requires three translational DOFs at each node")
            elem.dof_count = 6
            for d in range(3):
                _set_elem_dof(elem, d, node_dof_index(elem.node_index_1, d + 1, ndf))
                _set_elem_dof(elem, d + 3, node_dof_index(elem.node_index_2, d + 1, ndf))
        elif elem.type_tag == ElementTypeTag.ZeroLengthContact2D:
            ref first = typed_nodes[elem.node_index_1]
            ref second = typed_nodes[elem.node_index_2]
            if ndm != 2 or first.ndf != second.ndf or (first.ndf != 2 and first.ndf != 3):
                abort("zeroLengthContact2D requires planar nodes with matching DOFs")
            elem.dof_count = 2 * first.ndf
            for d in range(first.ndf):
                _set_elem_dof(elem, d, node_dof_index(elem.node_index_1, d + 1, ndf))
                _set_elem_dof(elem, d + first.ndf, node_dof_index(elem.node_index_2, d + 1, ndf))
        elif elem.type == "AC3D8":
            if ndm != 3 or elem.node_count != 8:
                abort("AC3D8 requires eight spatial nodes")
            if (
                elem.material < 0
                or elem.material >= len(typed_materials_by_id)
                or typed_materials_by_id[elem.material].type != "AcousticMedium"
            ):
                abort("AC3D8 requires AcousticMedium")
            if elem.solid_extra_nodes:
                var extra = elem.solid_extra_nodes.value().copy()
                for j in range(len(extra)):
                    extra[j] = _remap_compact_index_or_abort(extra[j], id_to_index, "element node")
                elem.solid_extra_nodes = extra^
            var points: List[ContinuumVector] = []
            elem.dof_count = 8
            for j in range(8):
                var node = _elem_node(elem, j)
                ref location = typed_nodes[node]
                if location.ndf != 1:
                    abort("AC3D8 requires one pressure DOF at each node")
                points.append(ContinuumVector(location.x, location.y, location.z, 0.0))
                _set_elem_dof(elem, j, node_dof_index(node, 1, ndf))
            ref material = typed_materials_by_id[elem.material]
            elem.acoustic_matrices = acoustic_hex_matrices(points, material.K, material.rho)
            elem.exclude_frame_rayleigh = True
        elif elem.type in ["ASI3D8", "AV3D4", "VS3D4"]:
            var interface = elem.type == "ASI3D8"
            var acoustic = elem.type == "AV3D4"
            var node_count = 8 if interface else 4
            if ndm != 3 or elem.node_count != node_count:
                abort(elem.type + " requires compatible spatial nodes")
            if elem.solid_extra_nodes:
                var extra = elem.solid_extra_nodes.value().copy()
                for j in range(len(extra)):
                    extra[j] = _remap_compact_index_or_abort(extra[j], id_to_index, "element node")
                elem.solid_extra_nodes = extra^
            var points: List[ContinuumVector] = []
            var index = 0
            for j in range(node_count):
                var node = _elem_node(elem, j)
                ref location = typed_nodes[node]
                var node_dofs = 1 if acoustic or j >= 4 else 3
                if location.ndf != node_dofs:
                    abort(elem.type + " requires compatible nodal DOFs")
                if j < 4:
                    points.append(ContinuumVector(location.x, location.y, location.z, 0.0))
                for d in range(node_dofs):
                    _set_elem_dof(elem, index, node_dof_index(node, d + 1, ndf))
                    index += 1
            elem.dof_count = index
            if interface:
                elem.acoustic_matrices = spatial_acoustic_interface(points)
            elif acoustic:
                if (
                    elem.material < 0
                    or elem.material >= len(typed_materials_by_id)
                    or typed_materials_by_id[elem.material].type != "AcousticMedium"
                ):
                    abort("AV3D4 requires AcousticMedium")
                ref material = typed_materials_by_id[elem.material]
                elem.acoustic_matrices = spatial_acoustic_boundary(points, material.K, material.rho)
            else:
                if not elem.wave_properties:
                    abort("VS3D4 requires viscous boundary properties")
                elem.acoustic_matrices = spatial_viscous_boundary(
                    points, elem.wave_properties.value()
                )
            elem.exclude_frame_rayleigh = True
        elif elem.type_tag == ElementTypeTag.Acoustic:
            var fluid = elem.type == "FSIFluidElement2D"
            var interface = elem.type == "FSIInterfaceElement2D"
            var node_count = 4 if fluid else 2
            var node_dofs = 3 if interface else 1
            if ndm != 2 or elem.node_count != node_count or not elem.acoustic:
                abort(elem.type + " requires a planar acoustic element")
            var points = AcousticPoints(fill=AcousticPoint(0.0))
            elem.dof_count = node_count * node_dofs
            for j in range(node_count):
                var node = _elem_node(elem, j)
                if typed_nodes[node].ndf != node_dofs:
                    abort(elem.type + " requires compatible nodal DOFs")
                ref location = typed_nodes[node]
                points[j] = AcousticPoint(location.x, location.y)
                for d in range(node_dofs):
                    _set_elem_dof(elem, j * node_dofs + d, node_dof_index(node, d + 1, ndf))
            ref properties = elem.acoustic.value()
            if fluid:
                elem.acoustic_matrices = acoustic_fluid_matrices(
                    points, properties.wave_speed, elem.thickness
                )
            elif interface:
                elem.acoustic_matrices = acoustic_interface_matrices(
                    points[1] - points[0], properties.density, elem.thickness
                )
            else:
                elem.acoustic_matrices = acoustic_boundary_matrices(
                    points[1] - points[0], properties, elem.thickness
                )
            elem.exclude_frame_rayleigh = True
        elif elem.type_tag == ElementTypeTag.SimpleContact3D:
            if ndm != 3 or elem.node_count != 6:
                abort("SimpleContact3D requires six spatial nodes")
            if (
                elem.material < 0
                or elem.material >= len(typed_materials_by_id)
                or typed_materials_by_id[elem.material].type != "ContactMaterial3D"
            ):
                abort("SimpleContact3D requires ContactMaterial3D")
            if elem.solid_extra_nodes:
                var nodes = elem.solid_extra_nodes.value().copy()
                for j in range(len(nodes)):
                    nodes[j] = _remap_compact_index_or_abort(nodes[j], id_to_index, "element node")
                elem.solid_extra_nodes = nodes^
            elem.dof_count = 18
            for j in range(6):
                var node = _elem_node(elem, j)
                if typed_nodes[node].ndf != 3:
                    abort("SimpleContact3D requires three DOFs at each node")
                for d in range(3):
                    _set_elem_dof(elem, 3 * j + d, node_dof_index(node, d + 1, ndf))
        elif elem.type_tag == ElementTypeTag.SimpleContact2D:
            if ndm != 2 or elem.node_count != 4:
                abort("SimpleContact2D requires four planar nodes")
            if (
                elem.material < 0
                or elem.material >= len(typed_materials_by_id)
                or typed_materials_by_id[elem.material].type != "ContactMaterial2D"
            ):
                abort("SimpleContact2D requires ContactMaterial2D")
            ref a = typed_nodes[elem.node_index_1]
            ref b = typed_nodes[elem.node_index_2]
            var dx = b.x - a.x
            var dy = b.y - a.y
            if dx * dx + dy * dy == 0.0 or sqrt(dx * dx + dy * dy) < elem.contact_gap_tol:
                abort("SimpleContact2D requires distinct segment endpoints")
            elem.dof_count = 8
            for j in range(4):
                var node = _elem_node(elem, j)
                if typed_nodes[node].ndf != 2:
                    abort("SimpleContact2D requires two DOFs at each node")
                for d in range(2):
                    _set_elem_dof(elem, 2 * j + d, node_dof_index(node, d + 1, ndf))
        elif elem.type_tag == ElementTypeTag.BeamContact3D:
            var penalty = elem.type == "BeamContact3Dp"
            if ndm != 3 or ndf != 6 or elem.node_count != (3 if penalty else 4):
                abort(elem.type + " requires two spatial beam nodes and a secondary node")
            if (
                elem.material < 0
                or typed_materials_by_id[elem.material].type != "ContactMaterial3D"
            ):
                abort(elem.type + " requires ContactMaterial3D")
            if elem.thickness <= 0.0:
                abort(elem.type + " requires a positive radius")
            elem.dof_count = 15 if penalty else 18
            elem.exclude_frame_rayleigh = True
            var d = 0
            for j in range(elem.node_count):
                var node = _elem_node(elem, j)
                var count = 6 if j < 2 else 3
                if typed_nodes[node].ndf != count:
                    abort(
                        elem.type
                        + " beam ends require six DOFs and contact nodes require three DOFs"
                    )
                for i in range(count):
                    _set_elem_dof(elem, d, node_dof_index(node, i + 1, ndf))
                    d += 1
        elif elem.type_tag == ElementTypeTag.BeamContact2D:
            var penalty = elem.type == "BeamContact2Dp"
            if ndm != 2 or ndf != 3 or elem.node_count != (3 if penalty else 4):
                abort(elem.type + " requires two planar beam nodes and a secondary node")
            if (
                elem.material < 0
                or typed_materials_by_id[elem.material].type != "ContactMaterial2D"
            ):
                abort(elem.type + " requires ContactMaterial2D")
            if (
                elem.thickness <= 0.0
                or elem.contact_gap_tol <= 0.0
                or (not penalty and elem.contact_force_tol <= 0.0)
            ):
                abort(elem.type + " requires positive width and tolerances")
            ref a = typed_nodes[elem.node_index_1]
            ref b = typed_nodes[elem.node_index_2]
            if a.x == b.x and a.y == b.y:
                abort(elem.type + " requires distinct beam-end coordinates")
            elem.dof_count = 8 if penalty else 10
            var local_dof = 0
            for j in range(elem.node_count):
                var node = _elem_node(elem, j)
                var count = 3 if j < 2 else 2
                if typed_nodes[node].ndf != count:
                    abort(elem.type + " beam ends require 3 DOFs and contact nodes require 2 DOFs")
                for d in range(count):
                    _set_elem_dof(elem, local_dof, node_dof_index(node, d + 1, ndf))
                    local_dof += 1
        elif elem.type_tag == ElementTypeTag.FourNodeQuad or elem.type_tag == ElementTypeTag.Tri31:
            if ndm != 2:
                abort(elem.type + " requires ndm=2")
            var is_triangle = elem.type_tag == ElementTypeTag.Tri31
            var expected_nodes = 3 if is_triangle else 4
            if elem.node_count != expected_nodes:
                abort(elem.type + " has an invalid node count")
            if elem.formulation != "PlaneStress" and elem.formulation != "PlaneStrain":
                abort("fourNodeQuad requires PlaneStress or PlaneStrain formulation")
            if elem.material < 0 or elem.material >= len(typed_materials_by_id):
                abort("material not found")
            if typed_materials_by_id[elem.material].type == "PlaneStrain":
                elem.material = typed_materials_by_id[elem.material].base_material
                elem.formulation = "PlaneStrain"
            var mat = typed_materials_by_id[elem.material]
            if mat.id < 0:
                abort("material not found")
            if (
                mat.bounding_cam_clay
                or mat.j2_cyclic_bounding_surface
                or mat.cyc_liq_cp
                or mat.cyc_liq_cpsp
            ):
                if is_triangle or elem.formulation != "PlaneStrain":
                    abort("soil material requires PlaneStrain quad")
            elif mat.pimy_index >= 0 or mat.pdmy_index >= 0 or mat.pm4sand or mat.manzari:
                if is_triangle or elem.formulation != "PlaneStrain" or mat.soil_dimensions != 2:
                    abort("fourNodeQuad soil material requires 2D PlaneStrain")
            elif mat.type != "ElasticIsotropic":
                abort("fourNodeQuad requires ElasticIsotropic or a supported soil material")
            if elem.thickness <= 0.0:
                abort(elem.type + " requires thickness > 0")
            elem.dof_count = 2 * expected_nodes
            var node_indices: List[_] = [
                elem.node_index_1,
                elem.node_index_2,
                elem.node_index_3,
                elem.node_index_4,
            ]
            for local_node in range(expected_nodes):
                if typed_nodes[node_indices[local_node]].ndf != 2:
                    abort(elem.type + " requires two DOFs at each node")
                for d in range(2):
                    _set_elem_dof(
                        elem,
                        2 * local_node + d,
                        node_dof_index(node_indices[local_node], d + 1, ndf),
                    )
        elif elem.type_tag == ElementTypeTag.Shell:
            if ndm != 3 or ndf != 6:
                abort("shell requires ndm=3, ndf=6")
            var expected_nodes = 3 if elem.type == "ShellDKGT" else 4
            if elem.type in ["ShellNLDKGT", "ShellNLDKGTThermal", "ASDShellT3"]:
                expected_nodes = 3
            elif elem.type == "ShellMITC9":
                expected_nodes = 9
            if elem.node_count != expected_nodes:
                abort("incorrect node count for shell element")
            if elem.section < 0 or elem.section >= len(typed_sections_by_id):
                abort("section not found")
            var sec = typed_sections_by_id[elem.section]
            if sec.id < 0:
                abort("section not found")
            if (
                sec.type != "ElasticMembranePlateSection"
                and sec.type != "LayeredShellSection"
                and sec.type != "PlateFiber"
            ):
                abort(
                    "shell requires ElasticMembranePlateSection, LayeredShellSection or PlateFiber"
                )
            if (
                elem.type in ["ShellMITC4Thermal", "ShellNLDKGQThermal", "ShellNLDKGTThermal"]
                and not sec.thermal_shell
            ):
                abort(elem.type + " requires a thermal section")
            elem.dof_count = 6 * expected_nodes
            for d in range(6):
                _set_elem_dof(elem, d, node_dof_index(elem.node_index_1, d + 1, ndf))
                _set_elem_dof(elem, d + 6, node_dof_index(elem.node_index_2, d + 1, ndf))
                _set_elem_dof(elem, d + 12, node_dof_index(elem.node_index_3, d + 1, ndf))
                if expected_nodes >= 4:
                    _set_elem_dof(elem, d + 18, node_dof_index(elem.node_index_4, d + 1, ndf))
        else:
            abort("unsupported element type: " + elem.type)

        typed_elements[i] = elem^

    var generic_copies: List[Tuple[Int, Int]] = []
    for destination in range(elem_count):
        ref copy = typed_elements[destination]
        if copy.type_tag != ElementTypeTag.GenericCopy:
            continue
        var tag = copy.generic_copy_source
        var source = -1
        while tag >= 0 and tag < len(elem_id_to_index):
            source = elem_id_to_index[tag]
            if source < 0 or source >= destination:
                break
            ref original = typed_elements[source]
            if original.node_count != copy.node_count or original.dof_count != copy.dof_count:
                abort("genericCopy nodes and DOFs must match its source")
            if original.type_tag != ElementTypeTag.GenericCopy:
                break
            tag = original.generic_copy_source
        if (
            source < 0
            or source >= destination
            or typed_elements[source].type_tag == ElementTypeTag.GenericCopy
        ):
            abort("genericCopy requires an existing source element")
        generic_copies.append((source, destination))
    node_count = len(typed_nodes)

    var elem_dof_offsets: List[Int] = []
    elem_dof_offsets.resize(elem_count + 1, 0)
    var total_elem_dofs = 0
    for e in range(elem_count):
        elem_dof_offsets[e] = total_elem_dofs
        total_elem_dofs += typed_elements[e].dof_count
    elem_dof_offsets[elem_count] = total_elem_dofs
    var elem_dof_pool: List[Int] = []
    elem_dof_pool.resize(total_elem_dofs, -1)
    for e in range(elem_count):
        var elem = typed_elements[e].copy()
        var offset = elem_dof_offsets[e]
        if (
            elem.type_tag == ElementTypeTag.Continuum
            and not elem.end_contact
            and not elem.pfem
            and not elem.adapter
            and not elem.interface_stiffness
            and not len(elem.interface_material_points)
            and elem.type != "Joint3D"
        ):
            var dofs_per_node = elem.dof_count // elem.node_count
            for n in range(elem.node_count):
                for d in range(dofs_per_node):
                    elem_dof_pool[offset + n * dofs_per_node + d] = node_dof_index(
                        _elem_node(elem, n), d + 1, ndf
                    )
        else:
            for d in range(elem.dof_count):
                elem_dof_pool[offset + d] = _elem_dof(elem, d)

    var node_x: List[Float64] = []
    var node_y: List[Float64] = []
    var node_z: List[Float64] = []
    var node_has_z: List[Bool] = []
    node_x.resize(node_count, 0.0)
    node_y.resize(node_count, 0.0)
    node_z.resize(node_count, 0.0)
    node_has_z.resize(node_count, False)
    var node_constraint_offsets: List[Int] = []
    node_constraint_offsets.resize(node_count + 1, 0)
    var total_node_constraints = 0
    for i in range(node_count):
        var node = typed_nodes[i]
        node_x[i] = node.x
        node_y[i] = node.y
        node_z[i] = node.z
        node_has_z[i] = node.has_z
        node_constraint_offsets[i] = total_node_constraints
        total_node_constraints += node.constraint_count
    node_constraint_offsets[node_count] = total_node_constraints
    var node_constraint_pool: List[Int] = []
    node_constraint_pool.resize(total_node_constraints, 0)
    for i in range(node_count):
        var node = typed_nodes[i]
        var offset = node_constraint_offsets[i]
        for c in range(node.constraint_count):
            node_constraint_pool[offset + c] = node.constraint_dof(c)

    var elem_node_offsets: List[Int] = []
    elem_node_offsets.resize(elem_count + 1, 0)
    var total_elem_nodes = 0
    for e in range(elem_count):
        elem_node_offsets[e] = total_elem_nodes
        total_elem_nodes += typed_elements[e].node_count
    elem_node_offsets[elem_count] = total_elem_nodes
    var elem_node_pool: List[Int] = []
    elem_node_pool.resize(total_elem_nodes, -1)
    for e in range(elem_count):
        var elem = typed_elements[e].copy()
        var offset = elem_node_offsets[e]
        for n in range(elem.node_count):
            elem_node_pool[offset + n] = _elem_node(elem, n)

    var elem_material_offsets: List[Int] = []
    elem_material_offsets.resize(elem_count + 1, 0)
    var total_elem_materials = 0
    for e in range(elem_count):
        elem_material_offsets[e] = total_elem_materials
        var elem = typed_elements[e].copy()
        if elem.material_count > 0:
            total_elem_materials += elem.material_count
        elif elem.material >= 0:
            total_elem_materials += 1
    elem_material_offsets[elem_count] = total_elem_materials
    var elem_material_pool: List[Int] = []
    elem_material_pool.resize(total_elem_materials, -1)
    for e in range(elem_count):
        var elem = typed_elements[e].copy()
        var offset = elem_material_offsets[e]
        if elem.material_count > 0:
            for m in range(elem.material_count):
                elem_material_pool[offset + m] = _elem_material(elem, m)
        elif elem.material >= 0:
            elem_material_pool[offset] = elem.material

    var elem_type_tags: List[Int] = []
    var elem_geom_tags: List[Int] = []
    var elem_section_ids: List[Int] = []
    var shell_elem_instance_offsets: List[Int] = []
    var elem_integration_tags: List[Int] = []
    var elem_num_int_pts: List[Int] = []
    var elem_primary_material_ids: List[Int] = []
    var elem_dof_counts: List[Int] = []
    var elem_area: List[Float64] = []
    var elem_thickness: List[Float64] = []
    var frame2d_elem_indices: List[Int] = []
    var frame3d_elem_indices: List[Int] = []
    var truss_elem_indices: List[Int] = []
    var zero_length_elem_indices: List[Int] = []
    var two_node_link_elem_indices: List[Int] = []
    var zero_length_section_elem_indices: List[Int] = []
    var quad_elem_indices: List[Int] = []
    var shell_elem_indices: List[Int] = []
    elem_type_tags.resize(elem_count, ElementTypeTag.Unknown)
    elem_geom_tags.resize(elem_count, GeomTransfTag.Unknown)
    elem_section_ids.resize(elem_count, -1)
    shell_elem_instance_offsets.resize(elem_count, -1)
    elem_integration_tags.resize(elem_count, BeamIntegrationTag.Unknown)
    elem_num_int_pts.resize(elem_count, 0)
    elem_primary_material_ids.resize(elem_count, -1)
    elem_dof_counts.resize(elem_count, 0)
    elem_area.resize(elem_count, 0.0)
    elem_thickness.resize(elem_count, 0.0)
    for e in range(elem_count):
        var elem = typed_elements[e].copy()
        elem_type_tags[e] = elem.type_tag
        elem_geom_tags[e] = elem.geom_tag
        elem_section_ids[e] = elem.section
        elem_integration_tags[e] = beam_integration_tag(elem.integration)
        elem_num_int_pts[e] = elem.num_int_pts
        elem_primary_material_ids[e] = elem.material
        elem_dof_counts[e] = elem.dof_count
        elem_area[e] = elem.area
        elem_thickness[e] = elem.thickness
        if (
            elem.type_tag == ElementTypeTag.ElasticBeamColumn2d
            or elem.type_tag == ElementTypeTag.ForceBeamColumn2d
            or elem.type_tag == ElementTypeTag.DispBeamColumn2d
        ):
            frame2d_elem_indices.append(e)
        elif (
            elem.type_tag == ElementTypeTag.ElasticBeamColumn3d
            or elem.type_tag == ElementTypeTag.ForceBeamColumn3d
            or elem.type_tag == ElementTypeTag.DispBeamColumn3d
        ):
            frame3d_elem_indices.append(e)
        elif elem.type_tag == ElementTypeTag.Truss:
            truss_elem_indices.append(e)
        elif elem.type_tag == ElementTypeTag.ZeroLength:
            zero_length_elem_indices.append(e)
        elif (
            elem.type_tag == ElementTypeTag.TwoNodeLink
            or elem.type_tag == ElementTypeTag.MVLEM
            or elem.type_tag == ElementTypeTag.MVLEM3D
            or elem.type_tag == ElementTypeTag.SFIMVLEM3D
            or elem.type_tag == ElementTypeTag.SFIMVLEM
            or elem.type_tag == ElementTypeTag.CatenaryCable
            or elem.type_tag == ElementTypeTag.Bearing
        ):
            two_node_link_elem_indices.append(e)
        elif elem.type_tag == ElementTypeTag.ZeroLengthSection:
            zero_length_section_elem_indices.append(e)
        elif (
            elem.type_tag == ElementTypeTag.FourNodeQuad
            or elem.type_tag == ElementTypeTag.Tri31
            or elem.type_tag == ElementTypeTag.QuadUP
            or elem.type_tag == ElementTypeTag.SSPBrickUP
            or elem.type_tag == ElementTypeTag.Acoustic
            or elem.type_tag == ElementTypeTag.SimpleContact3D
            or elem.type_tag == ElementTypeTag.SimpleContact2D
            or elem.type_tag == ElementTypeTag.BeamContact2D
            or elem.type_tag == ElementTypeTag.QuadBeamEmbedContact
            or elem.type_tag == ElementTypeTag.BeamContact3D
            or elem.type_tag == ElementTypeTag.PML
            or elem.type_tag == ElementTypeTag.ASDAbsorbingBoundary
            or elem.type_tag == ElementTypeTag.LysmerTriangle
            or elem.type_tag == ElementTypeTag.ZeroLengthContact2D
            or elem.type_tag == ElementTypeTag.ZeroLengthContact3D
            or elem.type_tag == ElementTypeTag.ZeroLengthContactNTS2D
            or elem.type_tag == ElementTypeTag.ZeroLengthInterface2D
            or elem.type_tag == ElementTypeTag.ZeroLengthContactASDimplex
            or elem.type_tag == ElementTypeTag.PileToe3D
            or elem.type_tag == ElementTypeTag.ASDEmbeddedNode
        ):
            quad_elem_indices.append(e)
        elif elem.type_tag == ElementTypeTag.Shell:
            shell_elem_indices.append(e)

    var uniaxial_states: List[UniMaterialState] = []
    var uniaxial_state_defs: List[Int] = []
    var elem_uniaxial_offsets: List[Int] = []
    var elem_uniaxial_counts: List[Int] = []
    var elem_uniaxial_state_ids: List[Int] = []
    var force_basic_offsets: List[Int] = []
    var force_basic_counts: List[Int] = []
    var force_basic_q: List[Float64] = []
    elem_uniaxial_offsets.resize(elem_count, 0)
    elem_uniaxial_counts.resize(elem_count, 0)
    force_basic_offsets.resize(elem_count, 0)
    force_basic_counts.resize(elem_count, 0)
    var fiber3d_instance_counts: List[Int] = []
    if len(fiber_section3d_defs) > 0:
        fiber3d_instance_counts.resize(len(fiber_section3d_defs), 0)
        for e in range(elem_count):
            ref elem = typed_elements[e]
            if (
                elem.type_tag == ElementTypeTag.ForceBeamColumn3d
                or elem.type_tag == ElementTypeTag.DispBeamColumn3d
                or elem.type_tag == ElementTypeTag.ZeroLengthSection
            ):
                var sec_id = elem.section
                if sec_id >= 0 and sec_id < len(typed_sections_by_id):
                    ref sec = typed_sections_by_id[sec_id]
                    if sec.type == "FiberSection3d":
                        var sec_index = fiber_section3d_index_by_id[sec_id]
                        if sec_index >= 0 and sec_index < len(fiber_section3d_defs):
                            if elem.type_tag == ElementTypeTag.ZeroLengthSection:
                                fiber3d_instance_counts[sec_index] += 1
                            else:
                                fiber3d_instance_counts[sec_index] += elem.num_int_pts
        var fiber_state_bytes = 0
        for s in range(len(fiber_section3d_defs)):
            var instances = fiber3d_instance_counts[s]
            ref sec_def = fiber_section3d_defs[s]
            fiber_state_bytes += instances * (
                sec_def.concrete02_instance_stride * CONCRETE02_BANKED_SLOT_BYTES
                + sec_def.steel02_instance_stride * STEEL02_BANKED_SLOT_BYTES
                + sec_def.concrete01_instance_stride * CONCRETE01_BANKED_SLOT_BYTES
                + sec_def.flat_history.banked_bytes()
            )
        var defer_history = fiber_state_bytes > 0 and fiber_history_defer_for_model(
            fiber_state_bytes
        )
        for s in range(len(fiber_section3d_defs)):
            if fiber3d_instance_counts[s] > 0:
                fiber_section3d_runtime_reserve_instances(
                    fiber_section3d_defs[s], fiber3d_instance_counts[s], defer_history
                )

    var used_nonelastic_uniaxial = False
    for e in continuum_indices:
        if typed_elements[e].adapter:
            ref properties = typed_elements[e].adapter.value()
            if typed_elements[e].type == "genericClient":
                state.domain.assembly.clients.append(RemoteElementClient(e, properties))
            else:
                state.domain.assembly.adapters.append(AdapterChannel(e, properties))
            used_nonelastic_uniaxial = True
    var force_beam_has_nonelastic = False
    for e in range(elem_count):
        var elem = typed_elements[e].copy()
        force_basic_offsets[e] = len(force_basic_q)
        force_basic_counts[e] = 0
        if elem.type_tag == ElementTypeTag.Truss:
            var mat_id = elem.material
            if mat_id >= len(uniaxial_def_by_id) or uniaxial_def_by_id[mat_id] < 0:
                abort("truss requires uniaxial material")
            var def_index = uniaxial_def_by_id[mat_id]
            if elem.truss_material_override:
                def_index = len(uniaxial_defs)
                uniaxial_defs.append(elem.truss_material_override.value())
            var mat_def = uniaxial_defs[def_index]
            if mat_def.mat_type == UniMaterialTypeTag.Viscous:
                abort("Viscous currently requires a zeroLength element")
            var state_index = len(uniaxial_states)
            if elem.actuator:
                ref a = typed_nodes[elem.node_index_1]
                ref b = typed_nodes[elem.node_index_2]
                var dx = b.x - a.x
                var dy = b.y - a.y
                var dz = b.z - a.z
                var length = sqrt(dx * dx + dy * dy + dz * dz)
                var properties = elem.actuator.value()
                if length == 0.0 or properties[0] <= 0 or properties[0] > 65535:
                    abort("actuator requires a nonzero chord and valid port")
                state.domain.assembly.actuators.append(
                    ActuatorChannel(
                        e,
                        state_index,
                        length,
                        properties[2],
                        RemoteTestServer(properties[0], properties[1], 1),
                    )
                )
                used_nonelastic_uniaxial = True
            uniaxial_states.append(UniMaterialState(mat_def))
            uniaxial_state_defs.append(def_index)
            elem_uniaxial_offsets[e] = len(elem_uniaxial_state_ids)
            elem_uniaxial_counts[e] = 1
            elem_uniaxial_state_ids.append(state_index)
            if not uni_mat_is_elastic(mat_def):
                used_nonelastic_uniaxial = True
        elif elem.type_tag == ElementTypeTag.ZeroLength:
            elem_uniaxial_offsets[e] = len(elem_uniaxial_state_ids)
            elem_uniaxial_counts[e] = elem.material_count
            for m in range(elem.material_count):
                var mat_id = _elem_material(elem, m)
                if mat_id >= len(uniaxial_def_by_id) or uniaxial_def_by_id[mat_id] < 0:
                    abort("zeroLength requires uniaxial material")
                var def_index = uniaxial_def_by_id[mat_id]
                var mat_def = uniaxial_defs[def_index]
                var state_index = len(uniaxial_states)
                var point = UniMaterialState(mat_def)
                if elem.vertical_gate and m == 0:
                    point.gate_gap = SIMD[DType.float64, 2](0.0)
                    used_nonelastic_uniaxial = True
                if elem.type == "CoupledZeroLength":
                    if (
                        mat_def.mat_type == UniMaterialTypeTag.Viscous
                        or mat_def.mat_type == UniMaterialTypeTag.ViscousDamper
                        or typed_materials_by_id[mat_id].viscous_coefficient != 0.0
                    ):
                        abort("CoupledZeroLength requires a rate-independent material")
                    point.coupled_force = CoupledForceHistory()
                uniaxial_states.append(point^)
                uniaxial_state_defs.append(def_index)
                elem_uniaxial_state_ids.append(state_index)
                if mat_def.mat_type != UniMaterialTypeTag.Viscous and not uni_mat_is_elastic(
                    mat_def
                ):
                    used_nonelastic_uniaxial = True
        elif elem.type_tag == ElementTypeTag.MVLEM or elem.type_tag == ElementTypeTag.MVLEM3D:
            elem_uniaxial_offsets[e] = len(elem_uniaxial_state_ids)
            var fiber_count = len(elem.wall.fibers)
            elem_uniaxial_counts[e] = 2 * fiber_count + 1
            for m in range(elem_uniaxial_counts[e]):
                var mat_id = elem.material
                if m < fiber_count:
                    mat_id = elem.wall.fibers[m].concrete
                elif m < 2 * fiber_count:
                    mat_id = elem.wall.fibers[m - fiber_count].steel
                if (
                    mat_id < 0
                    or mat_id >= len(uniaxial_def_by_id)
                    or uniaxial_def_by_id[mat_id] < 0
                ):
                    abort("MVLEM requires uniaxial concrete, steel and shear materials")
                var def_index = uniaxial_def_by_id[mat_id]
                var mat_def = uniaxial_defs[def_index]
                elem_uniaxial_state_ids.append(len(uniaxial_states))
                uniaxial_states.append(UniMaterialState(mat_def))
                uniaxial_state_defs.append(def_index)
                if not uni_mat_is_elastic(mat_def):
                    used_nonelastic_uniaxial = True
        elif elem.type_tag == ElementTypeTag.SFIMVLEM or elem.type_tag == ElementTypeTag.SFIMVLEM3D:
            elem_uniaxial_offsets[e] = len(elem_uniaxial_state_ids)
            elem_uniaxial_counts[e] = len(elem.wall.fibers)
            for fiber in elem.wall.fibers:
                ref material = typed_materials_by_id[fiber.concrete]
                if not material.fsam:
                    abort("SFI_MVLEM requires an FSAM material for each panel")
                var panel = material.fsam.value()
                var tags: List[_] = [panel.steel_x, panel.steel_y, panel.concrete]
                var constituents: List[UniMaterialDef] = []
                for tag in tags:
                    var material_index = _remap_compact_index_or_abort(
                        tag, material_index_by_raw_id, "FSAM constituent material"
                    )
                    var definition_index = uniaxial_def_by_id[material_index]
                    if definition_index < 0:
                        abort("FSAM constituents must be uniaxial materials")
                    var definition = uniaxial_defs[definition_index]
                    if definition.components:
                        abort("FSAM requires individual uniaxial constituent materials")
                    constituents.append(definition)
                var concrete = constituents[2]
                if concrete.mat_type != UniMaterialTypeTag.ConcreteCM:
                    abort("FSAM requires a ConcreteCM concrete material")
                var concrete_params = concrete.concrete_cm_params()
                var panel_params = FSAMParameters(
                    panel.density,
                    panel.steel_x_ratio,
                    panel.steel_y_ratio,
                    panel.friction,
                    panel.dowel,
                    concrete_params.Ec,
                    concrete_params.epcc,
                    concrete_params.et,
                    uni_mat_initial_tangent(constituents[0]),
                    uni_mat_initial_tangent(constituents[1]),
                )
                # OpenSees creates two monotonic copies for the rotating
                # uncracked strut, then two cyclic copies per fixed strut.
                constituents[2].p10 = 1.0
                constituents.append(constituents[2])
                for _ in range(4):
                    constituents.append(concrete)
                var definitions = make_parallel_def(
                    constituents, [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
                )
                var panel_state = UniMaterialState()
                var children: List[UniMaterialLeafState] = []
                ref leaf_definitions = definitions.components.value()[]
                for child in leaf_definitions:
                    children.append(UniMaterialLeafState(child.definition))
                panel_state.components = children^
                panel_state.fsam.append(FSAMState(panel_params))
                panel_state.fsam_components = definitions.components
                if elem.type == "SFI_MVLEM":
                    # Domain::addElement calls update() even at zero displacement.
                    # FSAM perturbs zero shear, so the first residual is nonzero.
                    fsam_set_trial_strain(panel_state, PanelVector(0.0))
                elem_uniaxial_state_ids.append(len(uniaxial_states))
                uniaxial_states.append(panel_state^)
                uniaxial_state_defs.append(-1)
            used_nonelastic_uniaxial = True
        elif elem.tfp:
            elem_uniaxial_offsets[e] = len(elem_uniaxial_state_ids)
            elem_uniaxial_counts[e] = 1
            var state = UniMaterialState()
            var history = BearingHistory()
            history.tfp.append(TFPHistory(elem.tfp.value().preload))
            state.bearing_history.append(history^)
            elem_uniaxial_state_ids.append(len(uniaxial_states))
            uniaxial_states.append(state^)
            uniaxial_state_defs.append(-1)
            used_nonelastic_uniaxial = True
        elif elem.bouc_wen_mod:
            elem_uniaxial_offsets[e] = len(elem_uniaxial_state_ids)
            elem_uniaxial_counts[e] = 1
            var state = UniMaterialState()
            var history = BearingHistory(elem.bearing.stiffness)
            ref law = elem.bearing
            var q_yield = (
                1.0
                - law.alpha1
                - law.alpha2 * pow(law.yield_force / law.stiffness, law.exponent - 1.0)
            ) * law.yield_force
            var slope = (1.0 - law.alpha1) * law.stiffness / q_yield
            history.bouc_wen_secant = [[slope, 0.0], [0.0, slope]]
            state.bearing_history.append(history^)
            elem_uniaxial_state_ids.append(len(uniaxial_states))
            uniaxial_states.append(state^)
            uniaxial_state_defs.append(-1)
            used_nonelastic_uniaxial = True
        elif elem.yamamoto_hdr:
            elem_uniaxial_offsets[e] = len(elem_uniaxial_state_ids)
            elem_uniaxial_counts[e] = 1
            var state = UniMaterialState()
            state.bearing_history.append(
                BearingHistory(elem.yamamoto_hdr.value().initial_tangent())
            )
            elem_uniaxial_state_ids.append(len(uniaxial_states))
            uniaxial_states.append(state^)
            uniaxial_state_defs.append(-1)
            used_nonelastic_uniaxial = True
        elif len(elem.rubber_bearing) != 0:
            elem_uniaxial_offsets[e] = len(elem_uniaxial_state_ids)
            elem_uniaxial_counts[e] = 1
            var rubber = RubberBearingHistory(elem.rubber_bearing[0])
            var history = BearingHistory(rubber.initial_tangent[1])
            history.rubber.append(rubber^)
            var state = UniMaterialState()
            state.bearing_history.append(history^)
            elem_uniaxial_state_ids.append(len(uniaxial_states))
            uniaxial_states.append(state^)
            uniaxial_state_defs.append(-1)
            used_nonelastic_uniaxial = True
        elif elem.type == "MultiFP2d" and elem.material_count == 0:
            elem_uniaxial_offsets[e] = len(elem_uniaxial_state_ids)
            elem_uniaxial_counts[e] = 2
            var history = BearingHistory()
            history.multi_fp.append(MultiFP2dHistory(elem.multi_fp[0]))
            var lateral = UniMaterialState()
            lateral.bearing_history.append(history^)
            elem_uniaxial_state_ids.append(len(uniaxial_states))
            uniaxial_states.append(lateral^)
            uniaxial_state_defs.append(-1)
            var stiffness = elem.multi_fp[0].vertical_stiffness
            var vertical = lower_ent(stiffness, 0.0, 0.0)
            elem_uniaxial_state_ids.append(len(uniaxial_states))
            uniaxial_states.append(UniMaterialState(vertical))
            uniaxial_state_defs.append(len(uniaxial_defs))
            uniaxial_defs.append(vertical^)
            used_nonelastic_uniaxial = True
        elif elem.type_tag == ElementTypeTag.Bearing:
            elem_uniaxial_offsets[e] = len(elem_uniaxial_state_ids)
            elem_uniaxial_counts[e] = elem.material_count
            for m in range(elem.material_count):
                var mat_id = _elem_material(elem, m)
                if (
                    mat_id < 0
                    or mat_id >= len(uniaxial_def_by_id)
                    or uniaxial_def_by_id[mat_id] < 0
                ):
                    abort("bearing requires a uniaxial material")
                var def_index = uniaxial_def_by_id[mat_id]
                var state = UniMaterialState(uniaxial_defs[def_index])
                if m == 0:
                    var history = BearingHistory(elem.bearing.stiffness)
                    if elem.type in ["TripleFrictionPendulum", "TripleFrictionPendulumX"]:
                        history.triple.append(
                            TriplePendulumHistory(elem.triple_pendulum, elem.pendulum_friction)
                        )
                    if elem.fp_ptv:
                        history.ptv.append(FPPTVHistory(elem.fp_ptv.value().mu))
                    if elem.type == "MultiFP2d":
                        history.multi_fp.append(MultiFP2dHistory(elem.multi_fp[0]))
                    state.bearing_history.append(history^)
                elem_uniaxial_state_ids.append(len(uniaxial_states))
                uniaxial_states.append(state^)
                uniaxial_state_defs.append(def_index)
            used_nonelastic_uniaxial = True
        elif elem.masonry_panel:
            elem_uniaxial_offsets[e] = len(elem_uniaxial_state_ids)
            elem_uniaxial_counts[e] = 6
            for j in range(6):
                var tag = elem.material_1 if j == 0 or j == 3 else elem.material_2
                if tag < 0 or tag >= len(uniaxial_def_by_id) or uniaxial_def_by_id[tag] < 0:
                    abort(elem.type + " requires two uniaxial materials")
                var definition_id = uniaxial_def_by_id[tag]
                ref definition = uniaxial_defs[definition_id]
                elem_uniaxial_state_ids.append(len(uniaxial_states))
                uniaxial_states.append(UniMaterialState(definition))
                uniaxial_state_defs.append(definition_id)
                used_nonelastic_uniaxial = used_nonelastic_uniaxial or not uni_mat_is_elastic(
                    definition
                )
        elif elem.lehigh_joint:
            elem_uniaxial_offsets[e] = len(elem_uniaxial_state_ids)
            elem_uniaxial_counts[e] = 9
            for tag in elem.joint_materials:
                if tag < 0 or tag >= len(uniaxial_def_by_id) or uniaxial_def_by_id[tag] < 0:
                    abort("LehighJoint2D requires nine uniaxial materials")
                var definition_id = uniaxial_def_by_id[tag]
                ref definition = uniaxial_defs[definition_id]
                elem_uniaxial_state_ids.append(len(uniaxial_states))
                uniaxial_states.append(UniMaterialState(definition))
                uniaxial_state_defs.append(definition_id)
                used_nonelastic_uniaxial = used_nonelastic_uniaxial or not uni_mat_is_elastic(
                    definition
                )
        elif elem.type == "N4BiaxialTruss":
            if elem.material < 0 or uniaxial_def_by_id[elem.material] < 0:
                abort("N4BiaxialTruss requires uniaxial material")
            var definition = uniaxial_def_by_id[elem.material]
            elem_uniaxial_offsets[e] = len(elem_uniaxial_state_ids)
            elem_uniaxial_counts[e] = 2
            for _ in range(2):
                elem_uniaxial_state_ids.append(len(uniaxial_states))
                uniaxial_states.append(UniMaterialState(uniaxial_defs[definition]))
                uniaxial_state_defs.append(definition)
            used_nonelastic_uniaxial = used_nonelastic_uniaxial or not uni_mat_is_elastic(
                uniaxial_defs[definition]
            )
        elif elem.spring_count > 0:
            var count = elem.spring_count
            var normal = elem.type == "multipleNormalSpring"
            if normal:
                count *= count
            if len(elem.spring_materials) not in [1, count]:
                abort(elem.type + " has an invalid spring material count")
            elem_uniaxial_offsets[e] = len(elem_uniaxial_state_ids)
            elem_uniaxial_counts[e] = count
            for m in range(count):
                var material = elem.spring_materials[0 if len(elem.spring_materials) == 1 else m]
                if material < 0 or uniaxial_def_by_id[material] < 0:
                    abort(elem.type + " requires uniaxial material")
                var definition = uniaxial_def_by_id[material]
                var material_state = UniMaterialState(uniaxial_defs[definition])
                # The OpenSees normal-spring commit and revert loops stop at nDivide.
                material_state.trial_only = normal and m >= elem.spring_count
                elem_uniaxial_state_ids.append(len(uniaxial_states))
                uniaxial_states.append(material_state^)
                uniaxial_state_defs.append(definition)
            used_nonelastic_uniaxial = True
        elif elem.gnl_beam:
            var definition = UniMaterialDef(UniMaterialTypeTag.Elastic, 0.0, 0.0, 0.0, 0.0)
            elem_uniaxial_offsets[e] = len(elem_uniaxial_state_ids)
            elem_uniaxial_counts[e] = 1
            elem_uniaxial_state_ids.append(len(uniaxial_states))
            uniaxial_state_defs.append(len(uniaxial_defs))
            var state = UniMaterialState(definition)
            state.gnl_beam.resize(4, GnlVector(fill=0.0))
            uniaxial_defs.append(definition^)
            uniaxial_states.append(state^)
            used_nonelastic_uniaxial = used_nonelastic_uniaxial or not elem.gnl_beam.value()[2]
        elif elem.py_macro:
            var definition = UniMaterialDef(UniMaterialTypeTag.Elastic, 0.0, 0.0, 0.0, 0.0)
            elem_uniaxial_offsets[e] = len(elem_uniaxial_state_ids)
            elem_uniaxial_counts[e] = 1
            elem_uniaxial_state_ids.append(len(uniaxial_states))
            uniaxial_state_defs.append(len(uniaxial_defs))
            var state = UniMaterialState(definition)
            state.py_macro.append(PyMacroHistory())
            uniaxial_defs.append(definition^)
            uniaxial_states.append(state^)
            used_nonelastic_uniaxial = True
        elif elem.component_hinges:
            elem_uniaxial_offsets[e] = len(elem_uniaxial_state_ids)
            elem_uniaxial_counts[e] = 2
            for m in range(2):
                var stiffness = (
                    elem.component_hinges.value()[0] if m == 0 else elem.component_hinges.value()[1]
                )
                var definition = UniMaterialDef(
                    UniMaterialTypeTag.Elastic, stiffness, 0.0, 0.0, 0.0
                )
                var state = UniMaterialState(definition)
                if m == 0:
                    state.component.resize(4, SIMD[DType.float64, 4](0.0))
                elem_uniaxial_state_ids.append(len(uniaxial_states))
                uniaxial_states.append(state^)
                uniaxial_state_defs.append(len(uniaxial_defs))
                uniaxial_defs.append(definition^)
            used_nonelastic_uniaxial = True
        elif elem.type_tag == ElementTypeTag.TwoNodeLink:
            elem_uniaxial_offsets[e] = len(elem_uniaxial_state_ids)
            elem_uniaxial_counts[e] = elem.material_count
            for m in range(elem.material_count):
                var mat_id = _elem_material(elem, m)
                if mat_id >= len(uniaxial_def_by_id) or uniaxial_def_by_id[mat_id] < 0:
                    abort("twoNodeLink requires uniaxial material")
                var def_index = uniaxial_def_by_id[mat_id]
                var mat_def = uniaxial_defs[def_index]
                if mat_def.mat_type == UniMaterialTypeTag.Viscous:
                    abort("Viscous currently requires a zeroLength element")
                var state_index = len(uniaxial_states)
                var state = UniMaterialState(mat_def)
                if elem.component_stiffness and m == 0:
                    # Trial and committed end rotations, then trial and committed basic forces.
                    state.component.resize(4, SIMD[DType.float64, 4](0.0))
                uniaxial_states.append(state^)
                uniaxial_state_defs.append(def_index)
                elem_uniaxial_state_ids.append(state_index)
                if not uni_mat_is_elastic(mat_def):
                    used_nonelastic_uniaxial = True
        elif elem.type_tag == ElementTypeTag.ForceBeamColumn2d:
            force_basic_offsets[e] = len(force_basic_q)
            var sec_id = elem.section
            elem_uniaxial_offsets[e] = len(elem_uniaxial_state_ids)
            var sec = typed_sections_by_id[sec_id]
            var beam_col_type = elem.type
            var has_material_hinges = (
                sec.hinge_radau.is_defined() and sec.type != "ElasticSection2d"
            )
            var elastic_compatibility = elem.uses_elastic_force_compatibility(sec)
            if elastic_compatibility:
                _ensure_id_slot(fiber_section_index_by_id, sec_id)
                if fiber_section_index_by_id[sec_id] < 0:
                    # ElasticSection2d has exact diagonal flexibility and no material history.
                    var definition = FiberSection2dDef()
                    definition.reference_order = True
                    definition.set_elastic_rigidity(sec.E * sec.A, sec.E * sec.I)
                    fiber_section_index_by_id[sec_id] = len(fiber_section_defs)
                    fiber_section_defs.append(definition^)
            if (
                elastic_compatibility
                or sec.type == "FiberSection2d"
                or sec.hinge_radau.is_defined()
            ):
                force_basic_counts[e] = force_beam_column2d_fiber_state_count(elem.num_int_pts)
                if sec.mixed_fiber or sec.mixed_point_count > 0:
                    force_basic_counts[e] += mixed_beam_history_size(3, elem.num_int_pts)
            elif sec.type == "ElasticSection2d":
                force_basic_counts[
                    e
                ] = (
                    CBDI_2D_STATE_SIZE if elem.cbdi.enabled() else 6 if sec.mixed_geom_nonlinear else 3
                )
            else:
                abort(beam_col_type + " requires FiberSection2d or ElasticSection2d")
            for _ in range(force_basic_counts[e]):
                force_basic_q.append(0.0)
            if has_material_hinges:
                var hinge = sec.hinge_radau
                elem_uniaxial_counts[e] = 4
                ref hinge_layout = fiber_section_defs[fiber_section_index_by_id[sec_id]]
                for end in range(2):
                    var end_id = hinge.section_i if end == 0 else hinge.section_j
                    ref end_section = typed_sections_by_id[end_id]
                    if end_section.orbison:
                        hinge_layout.hinge_yield_indices[elem_uniaxial_offsets[e] + end * 2] = len(
                            hinge_layout.yield_points
                        )
                        hinge_layout.yield_points.append(
                            BeamYieldPoint(end_section.orbison.value())
                        )
                        used_nonelastic_uniaxial = True
                        force_beam_has_nonelastic = True
                for def_index in [hinge.axial_i, hinge.flexural_i, hinge.axial_j, hinge.flexural_j]:
                    var material = uniaxial_defs[def_index]
                    elem_uniaxial_state_ids.append(len(uniaxial_states))
                    uniaxial_states.append(UniMaterialState(material))
                    uniaxial_state_defs.append(def_index)
                    if not uni_mat_is_elastic(material):
                        used_nonelastic_uniaxial = True
                        force_beam_has_nonelastic = True
            elif sec.type == "FiberSection2d":
                var sec_index = fiber_section_index_by_id[sec_id]
                if sec_index < 0 or sec_index >= len(fiber_section_defs):
                    abort(beam_col_type + " fiber section not found")
                ref sec_def = fiber_section_defs[sec_index]
                var num_int_pts = elem.num_int_pts
                if len(sec_def.mixed_points) != 0:
                    elem_uniaxial_counts[e] = _allocate_mixed_section_fiber_states(
                        sec_def.mixed_points,
                        num_int_pts,
                        sec_def.elastic_force_points,
                        uniaxial_defs,
                        uniaxial_states,
                        uniaxial_state_defs,
                        elem_uniaxial_state_ids,
                        force_beam_has_nonelastic,
                        used_nonelastic_uniaxial,
                    )
                    continue
                var state_count = num_int_pts * sec_def.fiber_count
                elem_uniaxial_offsets[e] = fiber_section2d_runtime_alloc_instances(
                    sec_def, num_int_pts
                )
                elem_uniaxial_counts[e] = state_count
                for _ in range(state_count):
                    elem_uniaxial_state_ids.append(-1)
                if sec_def.yield_section or (
                    sec_def.nd_section and sec_def.nd_section.value().nonlinear
                ):
                    used_nonelastic_uniaxial = True
                    force_beam_has_nonelastic = True
                for i in range(sec_def.nonlinear_count):
                    var mat_def = sec_def.nonlinear_mat_defs[i]
                    if not uni_mat_is_elastic(mat_def):
                        used_nonelastic_uniaxial = True
                        force_beam_has_nonelastic = True
            elif sec.type == "ElasticSection2d":
                elem_uniaxial_counts[e] = 0
            else:
                abort(beam_col_type + " requires FiberSection2d or ElasticSection2d")
        elif elem.type_tag == ElementTypeTag.DispBeamColumn2d:
            var sec_id = elem.section
            elem_uniaxial_offsets[e] = len(elem_uniaxial_state_ids)
            var sec = typed_sections_by_id[sec_id]
            var beam_col_type = elem.type
            if sec.type == "FiberSection2d":
                var sec_index = fiber_section_index_by_id[sec_id]
                if sec_index < 0 or sec_index >= len(fiber_section_defs):
                    abort(beam_col_type + " fiber section not found")
                ref sec_def = fiber_section_defs[sec_index]
                var num_int_pts = elem.num_int_pts
                var state_count = num_int_pts * sec_def.fiber_count
                elem_uniaxial_offsets[e] = fiber_section2d_runtime_alloc_instances(
                    sec_def, num_int_pts
                )
                if elem.axial_equilibrium:
                    var first = (
                        elem_uniaxial_offsets[e] - sec_def.runtime_state_offset_base
                    ) // sec_def.fiber_count
                    sec_def.axial_equilibrium.resize(first + num_int_pts, AxialEquilibriumPoint())
                    var tolerance, iterations = elem.axial_equilibrium.value()
                    for point in range(first, first + num_int_pts):
                        sec_def.axial_equilibrium[point].tolerance = tolerance
                        sec_def.axial_equilibrium[point].iterations = iterations
                    used_nonelastic_uniaxial = True
                    force_beam_has_nonelastic = True
                elem_uniaxial_counts[e] = state_count
                for _ in range(state_count):
                    elem_uniaxial_state_ids.append(-1)
                if sec_def.yield_section or (
                    sec_def.nd_section and sec_def.nd_section.value().nonlinear
                ):
                    used_nonelastic_uniaxial = True
                    force_beam_has_nonelastic = True
                for i in range(sec_def.nonlinear_count):
                    var mat_def = sec_def.nonlinear_mat_defs[i]
                    if not uni_mat_is_elastic(mat_def):
                        used_nonelastic_uniaxial = True
                        force_beam_has_nonelastic = True
            elif sec.type == "ElasticSection2d":
                elem_uniaxial_counts[e] = 0
            else:
                abort(beam_col_type + " requires FiberSection2d or ElasticSection2d")
        elif (
            elem.type_tag == ElementTypeTag.ForceBeamColumn3d
            or elem.type_tag == ElementTypeTag.DispBeamColumn3d
        ):
            if elem.type_tag == ElementTypeTag.ForceBeamColumn3d:
                force_basic_offsets[e] = len(force_basic_q)
            var sec_id = elem.section
            elem_uniaxial_offsets[e] = len(elem_uniaxial_state_ids)
            var sec = typed_sections_by_id[sec_id]
            var beam_col_type = elem.type
            if sec.type == "FiberSection3d":
                var sec_index = fiber_section3d_index_by_id[sec_id]
                if sec_index < 0 or sec_index >= len(fiber_section3d_defs):
                    abort(beam_col_type + " fiber section not found")
                ref sec_def = fiber_section3d_defs[sec_index]
                var num_int_pts = elem.num_int_pts
                var state_count = num_int_pts * sec_def.fiber_count
                if elem.type_tag == ElementTypeTag.ForceBeamColumn3d:
                    force_basic_counts[e] = force_beam_column3d_fiber_state_count(num_int_pts)
                    if sec.mixed_fiber or sec.mixed_point_count > 0:
                        force_basic_counts[e] += mixed_beam_history_size(5, num_int_pts)
                    for _ in range(force_basic_counts[e]):
                        force_basic_q.append(0.0)
                if len(sec_def.mixed_points) != 0:
                    elem_uniaxial_counts[e] = _allocate_mixed_section_fiber_states(
                        sec_def.mixed_points,
                        num_int_pts,
                        sec_def.elastic_force_points,
                        uniaxial_defs,
                        uniaxial_states,
                        uniaxial_state_defs,
                        elem_uniaxial_state_ids,
                        force_beam_has_nonelastic,
                        used_nonelastic_uniaxial,
                    )
                    continue
                elem_uniaxial_offsets[e] = fiber_section3d_runtime_alloc_instances(
                    sec_def, num_int_pts
                )
                if elem.type == "mixedBeamColumnAsym3d":
                    sec_def.nd_section.value().register_mixed_asym(elem_uniaxial_offsets[e])
                elem_uniaxial_counts[e] = state_count
                if sec_def.nd_section and sec_def.nd_section.value().nonlinear:
                    used_nonelastic_uniaxial = True
                    force_beam_has_nonelastic = True
                if sec_def.has_nonelastic:
                    used_nonelastic_uniaxial = True
                    if elem.type_tag == ElementTypeTag.ForceBeamColumn3d:
                        force_beam_has_nonelastic = True
            elif sec.type == "ElasticSection3d":
                elem_uniaxial_counts[e] = 0
            else:
                abort(beam_col_type + " requires ElasticSection3d or FiberSection3d")
        elif elem.type_tag == ElementTypeTag.ZeroLengthSection:
            var sec_id = elem.section
            elem_uniaxial_offsets[e] = len(elem_uniaxial_state_ids)
            var sec = typed_sections_by_id[sec_id]
            if sec.elliptical or sec.iso2spring or sec.hinge or sec.orbison or sec.soil_footing:
                elem_uniaxial_counts[e] = 0
                used_nonelastic_uniaxial = True
            elif sec.type == "FiberSection2d":
                var sec_index = fiber_section_index_by_id[sec_id]
                if sec_index < 0 or sec_index >= len(fiber_section_defs):
                    abort("zeroLengthSection fiber section not found")
                ref sec_def = fiber_section_defs[sec_index]
                var state_count = sec_def.fiber_count
                elem_uniaxial_offsets[e] = fiber_section2d_runtime_alloc_instances(sec_def, 1)
                elem_uniaxial_counts[e] = state_count
                for _ in range(state_count):
                    elem_uniaxial_state_ids.append(-1)
                for i in range(sec_def.nonlinear_count):
                    var mat_def = sec_def.nonlinear_mat_defs[i]
                    if not uni_mat_is_elastic(mat_def):
                        used_nonelastic_uniaxial = True
            elif sec.type == "FiberSection3d":
                var sec_index = fiber_section3d_index_by_id[sec_id]
                if sec_index < 0 or sec_index >= len(fiber_section3d_defs):
                    abort("zeroLengthSection 3D fiber section not found")
                ref sec_def = fiber_section3d_defs[sec_index]
                var state_count = sec_def.fiber_count
                elem_uniaxial_offsets[e] = fiber_section3d_runtime_alloc_instances(sec_def, 1)
                elem_uniaxial_counts[e] = state_count
                for _ in range(state_count):
                    elem_uniaxial_state_ids.append(-1)
                if sec_def.has_nonelastic:
                    used_nonelastic_uniaxial = True
            elif sec.type == "AggregatorSection2d":
                var expected_state_count = _aggregator_section2d_expected_state_count(sec)
                elem_uniaxial_counts[e] = expected_state_count
                var mat_slots: List[_] = [
                    sec.axial_material,
                    sec.shear_y_material,
                    sec.flexural_material,
                ]
                for s_idx in range(len(mat_slots)):
                    var mat_id = mat_slots[s_idx]
                    if mat_id < 0:
                        continue
                    if mat_id >= len(uniaxial_def_by_id) or uniaxial_def_by_id[mat_id] < 0:
                        abort("AggregatorSection2d material must be uniaxial")
                    var def_index = uniaxial_def_by_id[mat_id]
                    var mat_def = uniaxial_defs[def_index]
                    var state_index = len(uniaxial_states)
                    uniaxial_states.append(UniMaterialState(mat_def))
                    uniaxial_state_defs.append(def_index)
                    elem_uniaxial_state_ids.append(state_index)
                    if not uni_mat_is_elastic(mat_def):
                        used_nonelastic_uniaxial = True
            elif sec.type == "AggregatorSection3d":
                var expected_state_count = _aggregator_section3d_expected_state_count(sec)
                elem_uniaxial_counts[e] = expected_state_count
                var mat_slots: List[_] = [
                    sec.axial_material,
                    sec.shear_y_material,
                    sec.shear_z_material,
                    sec.torsion_material,
                    sec.moment_y_material,
                    sec.flexural_material,
                ]
                for s_idx in range(len(mat_slots)):
                    var mat_id = mat_slots[s_idx]
                    if mat_id < 0:
                        continue
                    if mat_id >= len(uniaxial_def_by_id) or uniaxial_def_by_id[mat_id] < 0:
                        abort("AggregatorSection3d material must be uniaxial")
                    var def_index = uniaxial_def_by_id[mat_id]
                    var mat_def = uniaxial_defs[def_index]
                    var state_index = len(uniaxial_states)
                    uniaxial_states.append(UniMaterialState(mat_def))
                    uniaxial_state_defs.append(def_index)
                    elem_uniaxial_state_ids.append(state_index)
                    if not uni_mat_is_elastic(mat_def):
                        used_nonelastic_uniaxial = True
            elif sec.type == "ElasticSection2d" or sec.type == "ElasticSection3d":
                elem_uniaxial_counts[e] = 0
            else:
                abort(
                    "zeroLengthSection requires FiberSection2d/3d, ElasticSection2d/3d, or"
                    " AggregatorSection2d/3d"
                )
        else:
            elem_uniaxial_offsets[e] = len(elem_uniaxial_state_ids)
            elem_uniaxial_counts[e] = 0

    var layered_shell_instance_counts: List[Int] = []
    layered_shell_instance_counts.resize(len(layered_shell_section_defs), 0)
    for e in range(elem_count):
        var elem = typed_elements[e].copy()
        if elem.type_tag != ElementTypeTag.Shell:
            continue
        var sec_id = elem.section
        if sec_id < 0 or sec_id >= len(typed_sections_by_id):
            abort("shell section not found")
        var sec = typed_sections_by_id[sec_id]
        if sec.type != "LayeredShellSection":
            continue
        if sec_id >= len(layered_shell_section_index_by_id):
            abort("LayeredShellSection index mapping missing")
        var sec_index = layered_shell_section_index_by_id[sec_id]
        if sec_index < 0 or sec_index >= len(layered_shell_section_defs):
            abort("LayeredShellSection definition not found")
        shell_elem_instance_offsets[e] = layered_shell_instance_counts[sec_index]
        var point_count = 4
        if elem.type == "ShellMITC9":
            point_count = 9
        elif elem.type == "ASDShellT3":
            point_count = 3
        layered_shell_instance_counts[sec_index] += point_count
    var first_shell_rebar_state = len(uniaxial_states)
    var shell_rebars = ShellRebarBank()
    if layered_shell_runtime_alloc_instances(
        layered_shell_section_defs,
        layered_shell_instance_counts,
        uniaxial_defs,
        uniaxial_states,
        uniaxial_state_defs,
        layered_shell_section_uniaxial_offsets,
        shell_rebars,
    ):
        used_nonelastic_uniaxial = True
    # Only rebar with a generic material state joins the uniaxial list.
    for state_id in range(first_shell_rebar_state, len(uniaxial_states)):
        elem_uniaxial_state_ids.append(state_id)

    var shell_cache = SurfaceAssemblyCache()
    shell_cache.shell.rebars = shell_rebars^
    for i in range(len(uniaxial_states)):
        ref state = uniaxial_states[i]
        var pinching = len(state.pinching_limit_state) != 0
        if not len(state.limit_state) and not pinching:
            continue
        ref definition = uniaxial_defs[uniaxial_state_defs[i]]
        ref values = definition.parameters.value()[]
        var offset = 25 if pinching else 0
        var element = Int(values[offset + 8])
        if element < 0 or element >= len(elem_id_to_index) or elem_id_to_index[element] < 0:
            raise Error("ThreePoint limit curve references an unknown element")
        var reference_index = elem_id_to_index[element]
        ref reference = typed_elements[reference_index]
        var drift_mode = values[offset + 9] == 2.0
        var rotation_mode = definition.p4 == 3.0
        if (not drift_mode or values[offset + 10] != 0.0 or definition.p4 != 0.0) and (
            reference.type_tag != ElementTypeTag.ElasticBeamColumn2d
            or reference.geom_tag != GeomTransfTag.Linear
        ):
            raise Error(
                "ThreePoint chord rotation and column-force modes require a planar linear elastic"
                " beam-column"
            )
        var first_dof = -1
        var second_dof = -1
        var inverse_length = 0.0
        if drift_mode:
            var first = Int(values[offset + 11])
            var second = Int(values[offset + 12])
            var dof = Int(values[offset + 13])
            var axis = Int(values[offset + 14]) - 1
            if (
                first < 0
                or first >= len(id_to_index)
                or id_to_index[first] < 0
                or second < 0
                or second >= len(id_to_index)
                or id_to_index[second] < 0
            ):
                raise Error("ThreePoint limit curve references an unknown drift node")
            if dof < 1 or dof > ndf or axis < 0 or axis >= ndm:
                raise Error("The ThreePoint limit curve drift directions are out of range")
            var i_node = id_to_index[first]
            var j_node = id_to_index[second]
            ref node_i = typed_nodes[i_node]
            ref node_j = typed_nodes[j_node]
            var length = abs(node_j.x - node_i.x)
            if axis == 1:
                length = abs(node_j.y - node_i.y)
            elif axis == 2:
                length = abs(node_j.z - node_i.z)
            first_dof = node_dof_index(i_node, dof, ndf)
            second_dof = node_dof_index(j_node, dof, ndf)
            inverse_length = 1.0 if rotation_mode else (1.0 / length if length > 0.0 else 0.0)
        if pinching:
            var top = Int(definition.p1)
            var bottom = Int(definition.p2)
            var flex_axis = Int(definition.p3)
            if (
                top < 0
                or top >= len(id_to_index)
                or id_to_index[top] < 0
                or bottom < 0
                or bottom >= len(id_to_index)
                or id_to_index[bottom] < 0
                or flex_axis < 1
                or flex_axis > ndf
            ):
                raise Error("PinchingLimitState flex nodes or drift axis are invalid")
            ref history = state.pinching_limit_state[0]
            history.flex_i = node_dof_index(id_to_index[top], flex_axis, ndf)
            history.flex_j = node_dof_index(id_to_index[bottom], flex_axis, ndf)
            history.drift_i = first_dof
            history.drift_j = second_dof
            history.drift_inverse_length = inverse_length
            history.reference_element = reference_index
            var column_offset = 54 if rotation_mode else 40
            if len(values) > column_offset:
                var column = Int(values[column_offset])
                if column < 0 or column >= len(elem_id_to_index) or elem_id_to_index[column] < 0:
                    raise Error("unknown PinchingLimitState calibration element")
                var index = elem_id_to_index[column]
                if typed_elements[index].type_tag != ElementTypeTag.ElasticBeamColumn2d:
                    raise Error(
                        "PinchingLimitState calibration requires a planar elastic beam-column"
                    )
                history.calibration_element = index
            shell_cache.pinching_limit_state_indices.append(i)
        else:
            state.limit_state[0].first_dof = first_dof
            state.limit_state[0].second_dof = second_dof
            state.limit_state[0].inverse_length = inverse_length
            state.limit_state[0].reference_element = reference_index
            shell_cache.limit_state_indices.append(i)
    var has_asd_concrete_1d = False
    for definition in uniaxial_defs:
        has_asd_concrete_1d = (
            has_asd_concrete_1d
            or definition.mat_type == UniMaterialTypeTag.ASDConcrete1D
            or definition.mat_type == UniMaterialTypeTag.ASDSteel1D
        )
    if has_asd_concrete_1d:
        for e in range(len(typed_elements)):
            ref elem = typed_elements[e]
            if (
                elem.type_tag
                not in [ElementTypeTag.Truss, ElementTypeTag.ZeroLength, ElementTypeTag.TwoNodeLink]
                or elem_uniaxial_counts[e] == 0
            ):
                continue
            ref a = typed_nodes[elem.node_index_1]
            ref b = typed_nodes[elem.node_index_2]
            var dx = b.x - a.x
            var dy = b.y - a.y
            var dz = b.z - a.z
            var length = sqrt(dx * dx + dy * dy + dz * dz)
            var offset = elem_uniaxial_offsets[e]
            for i in range(elem_uniaxial_counts[e]):
                var state_id = elem_uniaxial_state_ids[offset + i]
                if state_id >= 0:
                    configure_asd_concrete_1d_length(uniaxial_states[state_id], length)
        for i in range(len(uniaxial_states)):
            if asd_concrete_1d_controlled(uniaxial_states[i]):
                shell_cache.asd_concrete_1d_indices.append(i)
    shell_cache.coupled_sections.prepare(typed_elements, typed_sections_by_id)
    for definition in uniaxial_defs:
        if (
            definition.mat_type == UniMaterialTypeTag.PyLiq1
            or definition.mat_type == UniMaterialTypeTag.TzLiq1
            or definition.mat_type == UniMaterialTypeTag.QzLiq1
        ):
            shell_cache.has_liquefied_springs = True
            if definition.p8 >= 0.0 and not shell_cache.has_liq_stress_series:
                shell_cache.liq_time_series = input.time_series.copy()
                shell_cache.liq_series_values = input.time_series_values.copy()
                shell_cache.liq_series_times = input.time_series_times.copy()
                shell_cache.has_liq_stress_series = True
    for e in range(len(typed_elements)):
        if (
            typed_elements[e].type_tag == ElementTypeTag.SFIMVLEM
            or typed_elements[e].type_tag == ElementTypeTag.SFIMVLEM3D
        ):
            shell_cache.sfi_wall_indices.append(e)
    swap(shell_cache.pimy_definitions, input.pimy_definitions)
    swap(shell_cache.pdmy_definitions, input.pdmy_definitions)
    shell_cache.prepare_quads(
        quad_elem_indices,
        typed_elements,
        typed_nodes,
        typed_materials_by_id,
        elem_node_offsets,
        elem_node_pool,
        ndm,
    )
    shell_cache.continuum.prepare(
        continuum_indices,
        typed_elements,
        typed_nodes,
        typed_materials_by_id,
        typed_sections_by_id,
        shell_layers,
        section_fibers,
        elem_node_offsets,
        elem_node_pool,
        elem_dof_offsets,
        elem_dof_pool,
        shell_cache.pimy_definitions,
        shell_cache.pdmy_definitions,
        uniaxial_defs,
        uniaxial_def_by_id,
        interaction_sections,
        fiber_section_defs,
        fiber_section_index_by_id,
        fiber_section3d_defs,
        fiber_section3d_index_by_id,
    )
    if len(state.domain.assembly.clients):
        var needs_remote_mass = analysis_input.type_tag in [
            AnalysisTypeTag.ModalEigen,
            AnalysisTypeTag.TransientLinear,
            AnalysisTypeTag.TransientNonlinear,
        ]
        for stage in input.stages:
            needs_remote_mass = needs_remote_mass or stage.analysis.type_tag in [
                AnalysisTypeTag.ModalEigen,
                AnalysisTypeTag.TransientLinear,
                AnalysisTypeTag.TransientNonlinear,
            ]
        if needs_remote_mass:
            for i in range(len(state.domain.assembly.clients)):
                ref client = state.domain.assembly.clients[i]
                ref entry = shell_cache.continuum.entries[
                    shell_cache.continuum.index_by_element[client.element]
                ]
                entry.element.mass = client.request_matrix(
                    15, typed_elements[client.element].adapter.value(), len(entry.dofs)
                )
    shell_cache.shell.prepare(
        shell_elem_indices,
        typed_elements,
        typed_nodes,
        typed_sections_by_id,
        layered_shell_section_defs,
        layered_shell_section_index_by_id,
        layered_shell_section_uniaxial_offsets,
        shell_elem_instance_offsets,
        uniaxial_defs,
    )
    for e in shell_elem_indices:
        ref elem = typed_elements[e]
        if elem.type != "ASDShellT3" or elem.damping_tag < 0:
            continue
        var index = _find_damping_input(dampings, elem.damping_tag)
        if index < 0:
            abort("ASDShellT3 damping tag not found")
        ref input = dampings[index]
        if len(input.filters):
            abort("ASDShellT3 frequency-dependent damping is unsupported")
        ref entry = shell_cache.shell.entries[shell_cache.shell.entry_by_element[e]]
        shell_cache.shell.asd_triangles[entry.asd_triangle_index].damping.append(
            ASDT3SecStif(
                input.beta, input.activate_time, input.deactivate_time, input.factor_ts_index
            )
        )
        shell_cache.shell.has_damped_asd_t3 = True

    var total_dofs = node_count * ndf
    var F_total: List[Float64] = []
    F_total.resize(total_dofs, 0.0)
    var elem_load_offsets: List[Int] = []
    var elem_load_pool: List[Int] = []
    _build_element_load_index(
        element_loads,
        typed_elements,
        elem_id_to_index,
        ndm,
        ndf,
        elem_load_offsets,
        elem_load_pool,
    )

    for i in range(len(nodal_loads)):
        var load = nodal_loads[i]
        var node_id = load.node
        var dof = load.dof
        require_dof_in_range(dof, ndf, "load")
        var idx = node_dof_index(id_to_index[node_id], dof, ndf)
        F_total[idx] += load.value

    var M_total: List[Float64] = []
    M_total.resize(total_dofs, 0.0)
    var M_rayleigh_total: List[Float64] = []
    M_rayleigh_total.resize(total_dofs, 0.0)
    for i in range(len(masses)):
        var mass = masses[i]
        var node_id = mass.node
        var dof = mass.dof
        require_dof_in_range(dof, ndf, "mass")
        var idx = node_dof_index(id_to_index[node_id], dof, ndf)
        M_total[idx] += mass.value
        M_rayleigh_total[idx] += mass.value
    var generic_lumped_mass: Dict[Int, List[Float64]] = {}
    for e in range(elem_count):
        ref mass_elem = typed_elements[e]
        var before_copy_mass = _snapshot_copy_mass(
            e,
            generic_copies,
            elem_dof_offsets,
            elem_dof_pool,
            M_total,
        )
        if mass_elem.type in ["AV3D4", "VS3D4"]:
            _capture_copy_mass(
                e,
                elem_dof_offsets,
                elem_dof_pool,
                M_total,
                before_copy_mass^,
                generic_lumped_mass,
            )
            continue
        if mass_elem.acoustic_matrices:
            var dofs: List[Int] = []
            var directions: List[Int] = []
            for i in range(elem_dof_offsets[e], elem_dof_offsets[e + 1]):
                var dof = elem_dof_pool[i]
                dofs.append(dof)
                directions.append(dof % ndf)
            shell_cache.frame_masses.append(
                FrameMass(
                    e,
                    dofs^,
                    mass_elem.acoustic_matrices.value().mass.copy(),
                    uniform_excitation=mass_elem.type not in ["AC3D8", "ASI3D8"],
                    rayleigh=False,
                    excitation_components=directions^,
                )
            )
            _capture_copy_mass(
                e,
                elem_dof_offsets,
                elem_dof_pool,
                M_total,
                before_copy_mass^,
                generic_lumped_mass,
            )
            continue
        if mass_elem.type == "inerter":
            var values = matrix_link_inertance(mass_elem, typed_nodes, ndf, ndm)
            var dofs: List[Int] = []
            for i in range(elem_dof_offsets[e], elem_dof_offsets[e + 1]):
                dofs.append(elem_dof_pool[i])
            shell_cache.frame_masses.append(
                FrameMass(e, dofs^, values^, uniform_excitation=False, rayleigh=False)
            )
            _accumulate_two_node_link_lumped_mass(mass_elem, ndm, ndf, M_total)
            if mass_elem.do_rayleigh:
                _accumulate_two_node_link_lumped_mass(mass_elem, ndm, ndf, M_rayleigh_total)
            _capture_copy_mass(
                e,
                elem_dof_offsets,
                elem_dof_pool,
                M_total,
                before_copy_mass^,
                generic_lumped_mass,
            )
            continue
        if len(mass_elem.n4_biaxial) != 0 and mass_elem.rho != 0.0:
            var dofs: List[Int] = []
            var components: List[Int] = []
            var width = mass_elem.dof_count
            var values = List[Float64](length=width * width, fill=0.0)
            var lump = 0.5 * mass_elem.rho * mass_elem.n4_biaxial[0].length
            for i in range(width):
                dofs.append(_elem_dof(mass_elem, i))
                components.append(i % ndf)
                if i % ndf < ndm:
                    values[i * width + i] = lump
            shell_cache.frame_masses.append(
                FrameMass(
                    e,
                    dofs^,
                    values^,
                    rayleigh=mass_elem.do_rayleigh,
                    excitation_components=components^,
                )
            )
            _capture_copy_mass(
                e,
                elem_dof_offsets,
                elem_dof_pool,
                M_total,
                before_copy_mass^,
                generic_lumped_mass,
            )
            continue
        if mass_elem.type == "InertiaTruss":
            ref a = typed_nodes[mass_elem.node_index_1]
            ref b = typed_nodes[mass_elem.node_index_2]
            var direction = inertia_truss_direction(b.x - a.x, b.y - a.y, b.z - a.z)
            var values = inertia_truss_mass(ndm, ndf, mass_elem.element_mass, direction)
            var dofs: List[Int] = []
            for i in range(elem_dof_offsets[e], elem_dof_offsets[e + 1]):
                dofs.append(elem_dof_pool[i])
            shell_cache.frame_masses.append(
                FrameMass(e, dofs^, values^, uniform_excitation=False, rayleigh=False)
            )
            _capture_copy_mass(
                e,
                elem_dof_offsets,
                elem_dof_pool,
                M_total,
                before_copy_mass^,
                generic_lumped_mass,
            )
            continue
        if mass_elem.component_stiffness and mass_elem.use_cmass and mass_elem.rho > 0.0:
            if analysis_input.type_tag == AnalysisTypeTag.TransientLinear:
                abort("componentElement2d consistent mass requires the nonlinear transient driver")
            # Keep the lumped term below for ground excitation. Add the
            # difference here so eigen, Rayleigh and the tangent see getMass().
            var correction = _planar_beam_consistent_mass(mass_elem, typed_nodes)
            var lump = 0.5 * mass_elem.element_mass
            for dof in [0, 1, 3, 4]:
                correction[7 * dof] -= lump
            var dofs: List[Int] = []
            for i in range(elem_dof_offsets[e], elem_dof_offsets[e + 1]):
                dofs.append(elem_dof_pool[i])
            shell_cache.frame_masses.append(
                FrameMass(e, dofs^, correction^, uniform_excitation=False)
            )
        var timoshenko_with_mass = (
            mass_elem.rho > 0.0
            and (
                mass_elem.type_tag == ElementTypeTag.ElasticBeamColumn2d
                or mass_elem.type_tag == ElementTypeTag.ElasticBeamColumn3d
            )
            and typed_sections_by_id[mass_elem.section].timoshenko
        )
        var beam_mass_without_excitation = (
            mass_elem.rho != 0.0
            and (
                mass_elem.type_tag == ElementTypeTag.ForceBeamColumn2d
                or mass_elem.type_tag == ElementTypeTag.ForceBeamColumn3d
            )
            and (
                (
                    typed_sections_by_id[mass_elem.section].elastic_force
                    and not typed_sections_by_id[mass_elem.section].spatial_hinge
                )
                or typed_sections_by_id[mass_elem.section].mixed_elastic
                or typed_sections_by_id[mass_elem.section].mixed_fiber
            )
        )
        var planar_consistent_mass = (
            mass_elem.rho > 0.0
            and mass_elem.use_cmass
            and not timoshenko_with_mass
            and mass_elem.type_tag
            in [ElementTypeTag.ElasticBeamColumn2d, ElementTypeTag.DispBeamColumn2d]
        )
        var modified_beam_mass = (
            mass_elem.rho != 0.0
            and mass_elem.type_tag
            in [ElementTypeTag.ElasticBeamColumn2d, ElementTypeTag.ElasticBeamColumn3d]
            and Bool(typed_sections_by_id[mass_elem.section].bending_z)
        )
        var spatial_modified_mass = modified_beam_mass and ndm == 3 and mass_elem.use_cmass
        var truss_with_mass = mass_elem.rho != 0.0 and mass_elem.type_tag == ElementTypeTag.Truss
        if (
            timoshenko_with_mass
            or beam_mass_without_excitation
            or planar_consistent_mass
            or truss_with_mass
            or modified_beam_mass
        ):
            var dofs: List[Int] = []
            for i in range(elem_dof_offsets[e], elem_dof_offsets[e + 1]):
                dofs.append(elem_dof_pool[i])
            var values: List[Float64] = []
            if planar_consistent_mass:
                values = _planar_beam_consistent_mass(mass_elem, typed_nodes)
            elif spatial_modified_mass or (timoshenko_with_mass and mass_elem.use_cmass):
                values = consistent_beam_mass(
                    mass_elem,
                    typed_sections_by_id[mass_elem.section],
                    typed_nodes[mass_elem.node_index_1],
                    typed_nodes[mass_elem.node_index_2],
                    len(dofs),
                    euler_bernoulli=spatial_modified_mass,
                )
            else:
                ref a = typed_nodes[mass_elem.node_index_1]
                ref b = typed_nodes[mass_elem.node_index_2]
                var shift = mass_elem.truss_reference_shift
                var dx = b.x - a.x + shift[0]
                var dy = b.y - a.y + shift[1]
                var dz = b.z - a.z + shift[2]
                var lump = lumped_beam_end_mass(mass_elem.rho, sqrt(dx * dx + dy * dy + dz * dz))
                var width = len(dofs)
                values.resize(width * width, 0.0)
                for d in range(ndm):
                    var other = d + width // 2
                    if truss_with_mass and mass_elem.use_cmass:
                        values[d * width + d] = 2.0 * lump / 3.0
                        values[other * width + other] = 2.0 * lump / 3.0
                        values[d * width + other] = lump / 3.0
                        values[other * width + d] = lump / 3.0
                    else:
                        values[d * width + d] = lump
                        values[other * width + other] = lump
            shell_cache.frame_masses.append(
                FrameMass(
                    e,
                    dofs^,
                    values^,
                    timoshenko_with_mass
                    or planar_consistent_mass
                    or (
                        truss_with_mass
                        and not (mass_elem.type == "corotTruss" and mass_elem.truss_aux)
                    )
                    or modified_beam_mass,
                    mass_elem.do_rayleigh if truss_with_mass else not mass_elem.exclude_frame_rayleigh,
                    not truss_with_mass
                    and (not modified_beam_mass or mass_elem.type == "componentElement2d"),
                )
            )
        else:
            _accumulate_beam_element_lumped_mass(
                typed_elements[e], typed_elements[e].rho, typed_nodes, ndf, M_total
            )
            _accumulate_beam_element_lumped_mass(
                typed_elements[e],
                typed_elements[e].rho,
                typed_nodes,
                ndf,
                M_rayleigh_total,
            )
        if (
            typed_elements[e].type_tag == ElementTypeTag.TwoNodeLink
            or typed_elements[e].type == "twoNodeLinkSection"
            or typed_elements[e].type_tag == ElementTypeTag.Bearing
        ):
            _accumulate_two_node_link_lumped_mass(typed_elements[e], ndm, ndf, M_total)
            if typed_elements[e].do_rayleigh:
                _accumulate_two_node_link_lumped_mass(typed_elements[e], ndm, ndf, M_rayleigh_total)
        _capture_copy_mass(
            e,
            elem_dof_offsets,
            elem_dof_pool,
            M_total,
            before_copy_mass^,
            generic_lumped_mass,
        )

    for elem in typed_elements:
        if elem.type_tag != ElementTypeTag.CatenaryCable:
            continue
        var mass = 0.5 * elem.cable.length * elem.cable.density
        for dof in range(6):
            M_total[_elem_dof(elem, dof)] += mass

    for elem in typed_elements:
        if elem.type_tag != ElementTypeTag.SFIMVLEM:
            continue
        var mass = 0.0
        if elem.type == "E_SFI":
            mass = 0.5 * elem.element_mass
        else:
            for fiber in elem.wall.fibers:
                mass += (
                    typed_materials_by_id[fiber.concrete].fsam.value().density * fiber.concrete_area
                )
            mass *= 0.5 * elem.wall.height
        for node in [elem.node_index_1, elem.node_index_2]:
            for dof in range(1, 3):
                var index = node_dof_index(node, dof, ndf)
                M_total[index] += mass
                M_rayleigh_total[index] += mass

    shell_cache.continuum.accumulate_lumped_mass(M_total, M_rayleigh_total)
    for e in quad_elem_indices:
        var elem = typed_elements[e].copy()
        var before_copy_mass = _snapshot_copy_mass(
            e,
            generic_copies,
            elem_dof_offsets,
            elem_dof_pool,
            M_total,
        )
        if (
            elem.type_tag == ElementTypeTag.QuadUP
            or elem.type_tag == ElementTypeTag.SSPBrickUP
            or elem.type_tag == ElementTypeTag.Acoustic
            or elem.type_tag == ElementTypeTag.SimpleContact3D
            or elem.type_tag == ElementTypeTag.SimpleContact2D
            or elem.type_tag == ElementTypeTag.BeamContact2D
            or elem.type_tag == ElementTypeTag.QuadBeamEmbedContact
            or elem.type_tag == ElementTypeTag.BeamContact3D
            or elem.type_tag == ElementTypeTag.PML
            or elem.type_tag == ElementTypeTag.ASDAbsorbingBoundary
            or elem.type_tag == ElementTypeTag.LysmerTriangle
            or elem.type_tag == ElementTypeTag.ZeroLengthContact2D
            or elem.type_tag == ElementTypeTag.ZeroLengthContact3D
            or elem.type_tag == ElementTypeTag.ZeroLengthContactNTS2D
            or elem.type_tag == ElementTypeTag.ZeroLengthInterface2D
            or elem.type_tag == ElementTypeTag.ZeroLengthContactASDimplex
            or elem.type_tag == ElementTypeTag.PileToe3D
            or elem.type_tag == ElementTypeTag.ASDEmbeddedNode
        ):
            _capture_copy_mass(
                e,
                elem_dof_offsets,
                elem_dof_pool,
                M_total,
                before_copy_mass^,
                generic_lumped_mass,
            )
            continue
        if elem.type_tag == ElementTypeTag.Tri31:
            var rho = typed_materials_by_id[elem.material].rho
            if rho != 0.0:
                var n1 = typed_nodes[elem.node_index_1]
                var n2 = typed_nodes[elem.node_index_2]
                var n3 = typed_nodes[elem.node_index_3]
                var twice_area = (n1.x - n3.x) * (n2.y - n3.y) - (n2.x - n3.x) * (n1.y - n3.y)
                var lumped = rho * elem.thickness * twice_area / 6.0
                for node_idx in [elem.node_index_1, elem.node_index_2, elem.node_index_3]:
                    for d in range(1, 3):
                        var global_dof = node_dof_index(node_idx, d, ndf)
                        M_total[global_dof] += lumped
                        M_rayleigh_total[global_dof] += lumped
            _capture_copy_mass(
                e,
                elem_dof_offsets,
                elem_dof_pool,
                M_total,
                before_copy_mass^,
                generic_lumped_mass,
            )
            continue
        ref quad = shell_cache.quads[shell_cache.quad_index[e]]
        for i in range(8):
            var dof = _elem_dof(typed_elements[e], i)
            M_total[dof] += quad.mass[i]
            M_rayleigh_total[dof] += quad.mass[i]
        _capture_copy_mass(
            e,
            elem_dof_offsets,
            elem_dof_pool,
            M_total,
            before_copy_mass^,
            generic_lumped_mass,
        )

    for e in range(elem_count):
        ref elem = typed_elements[e]
        if (
            elem.type_tag == ElementTypeTag.MVLEM3D or elem.type_tag == ElementTypeTag.SFIMVLEM3D
        ) and elem.wall3d[0].node_mass != 0.0:
            var dofs = Array[Int, 4](fill=0)
            var weights = Array[Float64, 16](fill=0.0)
            for n in range(4):
                dofs[n] = _elem_dof(elem, 6 * n)
                weights[5 * n] = elem.wall3d[0].node_mass
            shell_cache.shell.masses.append(
                ShellMass(
                    e,
                    dofs^,
                    weights^,
                    4,
                    0.0,
                    Optional(elem.wall3d[0].mass_metric()),
                    extra_dofs=elem.dof_count - 24,
                )
            )
            shell_cache.shell.has_massive_wall = True

    for e in range(elem_count):
        var elem = typed_elements[e].copy()
        var before_copy_mass = _snapshot_copy_mass(
            e,
            generic_copies,
            elem_dof_offsets,
            elem_dof_pool,
            M_total,
        )
        if elem.type_tag != ElementTypeTag.Shell:
            _capture_copy_mass(
                e,
                elem_dof_offsets,
                elem_dof_pool,
                M_total,
                before_copy_mass^,
                generic_lumped_mass,
            )
            continue
        if elem.section < 0 or elem.section >= len(typed_sections_by_id):
            abort("shell section not found")
        var sec = typed_sections_by_id[elem.section]
        var rho_area = 0.0
        if sec.type == "ElasticMembranePlateSection" or sec.type == "PlateFiber":
            rho_area = sec.rho * sec.h
        elif sec.type == "LayeredShellSection":
            if elem.section >= len(layered_shell_section_index_by_id):
                abort("LayeredShellSection index mapping missing")
            var sec_index = layered_shell_section_index_by_id[elem.section]
            if sec_index < 0 or sec_index >= len(layered_shell_section_defs):
                abort("LayeredShellSection definition not found")
            rho_area = layered_shell_section_defs[sec_index].rho_area
        if rho_area == 0.0:
            _capture_copy_mass(
                e,
                elem_dof_offsets,
                elem_dof_pool,
                M_total,
                before_copy_mass^,
                generic_lumped_mass,
            )
            continue
        if elem.type == "ShellMITC9":
            var dofs: List[Int] = []
            var weights: List[Float64] = []
            weights.resize(81, 0.0)
            var points = shell9_points(elem, typed_nodes)
            for i in range(9):
                dofs.append(_elem_dof(elem, 6 * i))
                for j in range(9):
                    for gp in range(9):
                        ref point = points[gp]
                        weights[9 * i + j] += (
                            point.volume * rho_area * point.shape[i] * point.shape[j]
                        )
            shell_cache.shell.masses.append(ShellMass(e, dofs^, weights^, rho_area))
            _capture_copy_mass(
                e,
                elem_dof_offsets,
                elem_dof_pool,
                M_total,
                before_copy_mass^,
                generic_lumped_mass,
            )
            continue

        var n1 = typed_nodes[elem.node_index_1]
        var n2 = typed_nodes[elem.node_index_2]
        var n3 = typed_nodes[elem.node_index_3]
        var dofs = Array[Int, 4](fill=0)
        dofs[0] = node_dof_index(elem.node_index_1, 1, ndf)
        dofs[1] = node_dof_index(elem.node_index_2, 1, ndf)
        dofs[2] = node_dof_index(elem.node_index_3, 1, ndf)
        if elem.node_count == 3:
            var ax = n2.x - n1.x
            var ay = n2.y - n1.y
            var az = n2.z - n1.z
            var bx = n3.x - n1.x
            var by = n3.y - n1.y
            var bz = n3.z - n1.z
            var cx = ay * bz - az * by
            var cy = az * bx - ax * bz
            var cz = ax * by - ay * bx
            var area = 0.5 * sqrt(cx * cx + cy * cy + cz * cz)
            if elem.type == "ASDShellT3":
                for node in range(3):
                    for d in range(3):
                        M_total[dofs[node] + d] += rho_area * area / 3.0
                        M_rayleigh_total[dofs[node] + d] += rho_area * area / 3.0
                _capture_copy_mass(
                    e,
                    elem_dof_offsets,
                    elem_dof_pool,
                    M_total,
                    before_copy_mass^,
                    generic_lumped_mass,
                )
                continue
            var weights = shell_triangle_mass(area, rho_area)
            shell_cache.shell.masses.append(ShellMass(e, dofs^, weights^, 3, rho_area))
            _capture_copy_mass(
                e,
                elem_dof_offsets,
                elem_dof_pool,
                M_total,
                before_copy_mass^,
                generic_lumped_mass,
            )
            continue
        var n4 = typed_nodes[elem.node_index_4]
        dofs[3] = node_dof_index(elem.node_index_4, 1, ndf)
        var weights = shell_quad_mass(
            [n1.x, n2.x, n3.x, n4.x],
            [n1.y, n2.y, n3.y, n4.y],
            [n1.z, n2.z, n3.z, n4.z],
            rho_area,
        )
        if elem.type == "ASDShellQ4":
            for i in range(4):
                var lumped = 0.0
                for j in range(4):
                    lumped += weights[4 * i + j]
                for d in range(3):
                    M_total[dofs[i] + d] += lumped
                    M_rayleigh_total[dofs[i] + d] += lumped
        else:
            shell_cache.shell.masses.append(ShellMass(e, dofs^, weights^, 4, rho_area))
        _capture_copy_mass(
            e,
            elem_dof_offsets,
            elem_dof_pool,
            M_total,
            before_copy_mass^,
            generic_lumped_mass,
        )

    var source_frame_mass_count = len(shell_cache.frame_masses)
    for pair in generic_copies:
        var source = pair[0]
        var destination = pair[1]
        ref donor = typed_elements[source]
        var width = donor.dof_count
        var values = List[Float64](length=width * width, fill=0.0)
        if source in generic_lumped_mass:
            for i in range(width):
                values[i * width + i] += generic_lumped_mass[source][i]
        for i in range(source_frame_mass_count):
            ref mass = shell_cache.frame_masses[i]
            if mass.element != source:
                continue
            if len(mass.matrix) != len(values):
                abort("genericCopy source mass has an unsupported layout")
            for j in range(len(values)):
                values[j] += mass.matrix[j]
        if shell_cache.continuum.contains(source):
            ref entry = shell_cache.continuum.entries[
                shell_cache.continuum.index_by_element[source]
            ]
            for i in range(len(entry.element.mass)):
                values[i] += entry.element.mass[i]
            for i in range(len(entry.element.lumped_mass)):
                values[i * width + i] += entry.element.lumped_mass[i]
        for mass in shell_cache.shell.masses:
            if mass.element != source:
                continue
            for i in range(mass.node_count):
                for j in range(mass.node_count):
                    var weight = mass.weight(i, j)
                    for d in range(3):
                        if mass.translation_metric:
                            for k in range(3):
                                values[(6 * i + d) * width + 6 * j + k] += (
                                    weight * mass.translation_metric.value()[3 * d + k]
                                )
                        else:
                            values[(6 * i + d) * width + 6 * j + d] += weight
        if donor.type_tag == ElementTypeTag.CatenaryCable:
            for i in range(width):
                values[i * width + i] += 0.5 * donor.cable.length * donor.cable.density
        if donor.type_tag == ElementTypeTag.SFIMVLEM:
            var a = 0.0
            if donor.type == "E_SFI":
                a = 0.5 * donor.element_mass
            else:
                for fiber in donor.wall.fibers:
                    a += (
                        typed_materials_by_id[fiber.concrete].fsam.value().density
                        * fiber.concrete_area
                    )
                a *= 0.5 * donor.wall.height
            for i in [0, 1, 3, 4]:
                values[i * width + i] += a
        var has_mass = False
        for value in values:
            has_mass = has_mass or value != 0.0
        if has_mass:
            var dofs: List[Int] = []
            for j in range(elem_dof_offsets[destination], elem_dof_offsets[destination + 1]):
                dofs.append(elem_dof_pool[j])
            shell_cache.frame_masses.append(
                FrameMass(destination, dofs^, values^, rayleigh=donor.do_rayleigh)
            )

    var root_uses_penalty = analysis_input.constraints_tag == ConstraintHandlerTag.Penalty
    var uses_penalty = root_uses_penalty
    var has_stage_support_motions = False
    for stage in input.stages:
        if stage.analysis.constraints_tag == ConstraintHandlerTag.Penalty:
            uses_penalty = True
        if len(stage.analysis.supplemental.support_motions) > 0:
            has_stage_support_motions = True
    if root_uses_penalty and (
        analysis_input.type_tag != AnalysisTypeTag.Staged
        and analysis_input.type_tag != AnalysisTypeTag.TransientNonlinear
        and analysis_input.type_tag != AnalysisTypeTag.StaticNonlinear
    ):
        abort("Penalty requires static or transient nonlinear analysis")
    var constrained: List[Bool] = []
    constrained.resize(total_dofs, False)
    for i in range(node_count):
        var node = typed_nodes[i]
        if node.ndf < 1 or node.ndf > ndf:
            abort("node ndf must be in 1..model ndf")
        for dof in range(node.ndf + 1, ndf + 1):
            constrained[node_dof_index(i, dof, ndf)] = True
        if (
            state.model.assembly.lagrange_overlay_node_start >= 0
            and i >= state.model.assembly.lagrange_overlay_node_start
        ):
            for dof in range(1, node.ndf + 1):
                constrained[node_dof_index(i, dof, ndf)] = True
        if uses_penalty:
            for j in range(node.constraint_count):
                var dof = node.constraint_dof(j)
                require_dof_in_range(dof, node.ndf, "penalty constraint")
                state.penalty_sp_dofs.append(node_dof_index(i, dof, ndf))
        if root_uses_penalty:
            continue
        for j in range(node.constraint_count):
            var dof = node.constraint_dof(j)
            require_dof_in_range(dof, node.ndf, "constraint")
            constrained[node_dof_index(i, dof, ndf)] = True

    _write_run_progress(progress_path, "loading", "case", 0, 0, 4, load_step_count)

    var analysis_type = analysis_input.type
    var analysis_type_tag = analysis_input.type_tag
    var constraints_handler = analysis_input.constraints
    var constraints_handler_tag = analysis_input.constraints_tag
    var sp_analysis = analysis_input
    var sp_pattern = input.pattern
    for stage in input.stages:
        if analysis_type_tag == AnalysisTypeTag.Staged and (
            stage.analysis.tcl_static_plain_handler
            or stage.analysis.constraints_tag == ConstraintHandlerTag.Plain
        ):
            # Plain patterned SPs are removed from the equation set at the
            # stage boundary, where their committed displacements are known.
            continue
        if len(input.stages) == 1:
            sp_analysis = stage.analysis
            if stage.pattern.has_pattern:
                sp_pattern = stage.pattern
        elif len(stage.pattern.sp_constraints) > 0 and stage.analysis.constraints_tag not in [
            ConstraintHandlerTag.Penalty,
            ConstraintHandlerTag.Lagrange,
        ]:
            abort("sp constraints require a single static LoadControl analysis")
    if (
        len(sp_pattern.sp_constraints) > 0
        and sp_analysis.constraints_tag
        not in [ConstraintHandlerTag.Penalty, ConstraintHandlerTag.Lagrange]
        and not (
            analysis_type_tag == AnalysisTypeTag.Staged
            and (
                sp_analysis.tcl_static_plain_handler
                or sp_analysis.constraints_tag == ConstraintHandlerTag.Plain
            )
        )
    ):
        if (
            sp_analysis.type_tag != AnalysisTypeTag.StaticNonlinear
            or (
                sp_analysis.integrator_tag != IntegratorTypeTag.Unknown
                and sp_analysis.integrator_tag != IntegratorTypeTag.LoadControl
            )
            or sp_analysis.constraints_tag
            not in [ConstraintHandlerTag.Transformation, ConstraintHandlerTag.Auto]
        ):
            abort("sp constraints require static LoadControl and Transformation")
        if sp_pattern.type_tag != PatternTypeTag.Plain:
            abort("sp constraints require a Plain pattern")
        for sp in sp_pattern.sp_constraints:
            if sp.node < 0 or sp.node >= len(id_to_index) or id_to_index[sp.node] < 0:
                abort("sp constraint node not found")
            var node_index = id_to_index[sp.node]
            require_dof_in_range(sp.dof, typed_nodes[node_index].ndf, "sp constraint")
            var dof_index = node_dof_index(node_index, sp.dof, ndf)
            constrained[dof_index] = True
            state.model.prescribed_dofs.append(dof_index)
            state.model.prescribed_values.append(sp.value)
    if constraints_handler_tag == ConstraintHandlerTag.Unknown:
        abort("unsupported constraints handler: " + constraints_handler)
    var numberer_tag = analysis_input.numberer_tag
    if numberer_tag == NumbererTag.Unknown:
        numberer_tag = NumbererTag.RCM
    if numberer_tag not in [
        NumbererTag.RCM,
        NumbererTag.Plain,
        NumbererTag.AMD,
    ] and not is_parallel_numberer(numberer_tag):
        abort("unsupported analysis numberer tag")
    var steps = analysis_input.steps
    var modal_num_modes = 0
    if analysis_type_tag == AnalysisTypeTag.ModalEigen:
        modal_num_modes = analysis_input.num_modes
        if modal_num_modes < 1:
            abort("modal_eigen requires num_modes >= 1")
    if steps < 1:
        abort("analysis steps must be >= 1")
    var force_beam_mode = analysis_input.force_beam_mode
    var force_beam_mode_tag = analysis_input.force_beam_mode_tag
    if force_beam_mode_tag == ForceBeamModeTag.Unknown:
        abort(
            "unsupported force_beam_mode: "
            + force_beam_mode
            + " (expected auto|linear_if_elastic|nonlinear)"
        )
    if has_force_beam_column2d:
        if (
            analysis_type_tag != AnalysisTypeTag.StaticLinear
            and analysis_type_tag != AnalysisTypeTag.StaticNonlinear
            and analysis_type_tag != AnalysisTypeTag.TransientNonlinear
            and analysis_type_tag != AnalysisTypeTag.Staged
        ):
            abort(
                "forceBeamColumn2d/dispBeamColumn2d requires static_linear, "
                "static_nonlinear, transient_nonlinear, or staged analysis"
            )
        if analysis_type_tag == AnalysisTypeTag.TransientNonlinear:
            if force_beam_mode_tag != ForceBeamModeTag.Auto:
                abort(
                    "force_beam_mode is only supported for static forceBeamColumn2d/"
                    "dispBeamColumn2d analyses"
                )
        elif analysis_type_tag == AnalysisTypeTag.Staged:
            if force_beam_mode_tag != ForceBeamModeTag.Auto:
                abort(
                    "force_beam_mode is only supported for non-staged static forceBeamColumn2d/"
                    "dispBeamColumn2d analyses"
                )
        else:
            if force_beam_mode_tag == ForceBeamModeTag.Nonlinear:
                if analysis_type_tag != AnalysisTypeTag.StaticNonlinear:
                    abort("force_beam_mode=nonlinear requires static_nonlinear analysis")
            elif force_beam_mode_tag == ForceBeamModeTag.LinearIfElastic:
                if force_beam_has_nonelastic:
                    if analysis_type_tag != AnalysisTypeTag.StaticNonlinear:
                        abort(
                            "forceBeamColumn2d/dispBeamColumn2d "
                            "with non-elastic fibers "
                            "requires static_nonlinear analysis"
                        )
                elif analysis_type_tag != AnalysisTypeTag.StaticLinear:
                    abort(
                        "force_beam_mode=linear_if_elastic requires static_linear "
                        "analysis for elastic forceBeamColumn2d/dispBeamColumn2d"
                    )
            elif analysis_type_tag == AnalysisTypeTag.StaticLinear and force_beam_has_nonelastic:
                abort(
                    "forceBeamColumn2d/dispBeamColumn2d with "
                    "non-elastic fibers requires "
                    "static_nonlinear analysis"
                )
    if (
        analysis_type_tag != AnalysisTypeTag.StaticNonlinear
        and analysis_type_tag != AnalysisTypeTag.TransientNonlinear
        and analysis_type_tag != AnalysisTypeTag.ModalEigen
        and analysis_type_tag != AnalysisTypeTag.Staged
        and used_nonelastic_uniaxial
    ):
        abort("nonlinear materials require static_nonlinear or transient_nonlinear analysis")

    var system_tag = analysis_input.system_tag
    if system_tag == AnalysisSystemTag.Unknown:
        abort("unsupported analysis system tag")
    var sparse_sym_ordering = analysis_input.sparse_sym_ordering

    var rep_dof: List[Int] = []
    rep_dof.resize(total_dofs, 0)
    var mpc_row_count: List[Int] = []
    mpc_row_count.resize(total_dofs, 1)
    var mpc_row_dof_1: List[Int] = []
    mpc_row_dof_1.resize(total_dofs, 0)
    var mpc_row_dof_2: List[Int] = []
    mpc_row_dof_2.resize(total_dofs, -1)
    var mpc_row_dof_3: List[Int] = []
    mpc_row_dof_3.resize(total_dofs, -1)
    var mpc_row_coeff_1: List[Float64] = []
    mpc_row_coeff_1.resize(total_dofs, 1.0)
    var mpc_row_coeff_2: List[Float64] = []
    mpc_row_coeff_2.resize(total_dofs, 0.0)
    var mpc_row_coeff_3: List[Float64] = []
    mpc_row_coeff_3.resize(total_dofs, 0.0)
    var mpc_slave_dof: List[Bool] = []
    mpc_slave_dof.resize(total_dofs, False)
    for i in range(total_dofs):
        rep_dof[i] = i
        mpc_row_dof_1[i] = i

    for arm in shell_cache.continuum.joint3d_arms:
        if arm.mode != 0 and (
            constraints_handler_tag != ConstraintHandlerTag.Transformation
            or analysis_type_tag not in [AnalysisTypeTag.StaticNonlinear, AnalysisTypeTag.Staged]
        ):
            abort("Moving Joint3D constraints require static nonlinear Transformation analysis")
    var has_transformation_mpc = False
    var has_lagrange_equations = (
        constraints_handler_tag == ConstraintHandlerTag.Lagrange
        and len(input.equation_constraints) != 0
    )
    if len(mp_constraints) > 0 or len(joint3d_centers) != 0 or has_lagrange_equations:
        if (
            constraints_handler_tag != ConstraintHandlerTag.Transformation
            and constraints_handler_tag != ConstraintHandlerTag.Lagrange
            and constraints_handler_tag != ConstraintHandlerTag.Penalty
        ):
            abort("[load-fail] mp_constraints require Transformation, Lagrange, or Penalty")
        has_transformation_mpc = not root_uses_penalty
    var node_is_mpc_constrained: List[Bool] = []
    node_is_mpc_constrained.resize(len(id_to_index), False)
    for i in range(len(mp_constraints)):
        var mpc = mp_constraints[i]
        var constrained_node = mpc.constrained_node
        if constrained_node >= 0 and constrained_node < len(node_is_mpc_constrained):
            node_is_mpc_constrained[constrained_node] = True
    for i in range(len(mp_constraints)):
        var mpc = mp_constraints[i]
        var mpc_type = mpc.type
        var equality = mpc_type in ["equalDOF", "equalDOF_Mixed"]
        if not equality and mpc_type not in ["rigidDiaphragm", "joint2d"]:
            abort("[load-fail] unsupported mp constraint type: " + mpc_type)
        var retained_node = mpc.retained_node
        var constrained_node = mpc.constrained_node
        if retained_node >= len(id_to_index) or id_to_index[retained_node] < 0:
            abort("[load-fail] " + mpc_type + " retained_node not found")
        if constrained_node >= len(id_to_index) or id_to_index[constrained_node] < 0:
            abort("[load-fail] " + mpc_type + " constrained_node not found")
        if not equality and node_is_mpc_constrained[retained_node]:
            abort("[load-fail] " + mpc_type + " retained_node cannot also be constrained")
        var retained_idx = id_to_index[retained_node]
        var constrained_idx = id_to_index[constrained_node]
        if equality:
            if mpc.dof_count == 0:
                continue
            for j in range(mpc.dof_count):
                var dof = _mp_constraint_dof(mpc, j)
                var retained_no = mpc.retained_dofs[j] if mpc_type == "equalDOF_Mixed" else dof
                require_dof_in_range(retained_no, typed_nodes[retained_idx].ndf, mpc_type)
                require_dof_in_range(dof, typed_nodes[constrained_idx].ndf, mpc_type)
                var retained_dof = node_dof_index(retained_idx, retained_no, ndf)
                var constrained_dof = node_dof_index(constrained_idx, dof, ndf)
                if uses_penalty:
                    state.model.penalty_mp_rows.dofs.append(retained_dof)
                    state.model.penalty_mp_rows.coefficients.append(-1.0)
                    state.model.penalty_mp_rows.dofs.append(constrained_dof)
                    state.model.penalty_mp_rows.coefficients.append(1.0)
                    state.model.penalty_mp_rows.offsets.append(
                        len(state.model.penalty_mp_rows.dofs)
                    )
                if root_uses_penalty:
                    continue
                if mpc_slave_dof[constrained_dof]:
                    abort("[load-fail] equalDOF constrained dof already controlled")
                rep_dof[constrained_dof] = retained_dof
                mpc_row_count[constrained_dof] = 1
                mpc_row_dof_1[constrained_dof] = retained_dof
                mpc_row_dof_2[constrained_dof] = -1
                mpc_row_dof_3[constrained_dof] = -1
                mpc_row_coeff_1[constrained_dof] = 1.0
                mpc_row_coeff_2[constrained_dof] = 0.0
                mpc_row_coeff_3[constrained_dof] = 0.0
                mpc_slave_dof[constrained_dof] = True
        else:
            var rigid_requires_3d = ndm == 3 and ndf == 6
            var rigid_requires_2d = ndm == 2 and ndf == 3
            if not rigid_requires_3d and not rigid_requires_2d:
                abort("[load-fail] rigidDiaphragm requires a 3D/6DOF or 2D/3DOF model")
            if mpc.rigid_perp_dirn < 1 or mpc.rigid_perp_dirn > 3:
                abort("[load-fail] rigidDiaphragm perp_dirn must be in 1..3")
            if mpc.rigid_constrained_dof_count == 0 or mpc.rigid_retained_dof_count == 0:
                abort("[load-fail] rigidDiaphragm requires constrained_dofs and retained_dofs")
            if mpc.rigid_matrix_row_count != mpc.rigid_constrained_dof_count:
                abort("[load-fail] rigidDiaphragm matrix rows must match constrained_dofs")
            if mpc.rigid_matrix_col_count != mpc.rigid_retained_dof_count:
                abort("[load-fail] rigidDiaphragm matrix columns must match retained_dofs")
            var first_penalty_row = len(state.model.penalty_mp_rows.offsets) - 1
            for row in range(mpc.rigid_constrained_dof_count):
                var constrained_dof_no = _mp_constraint_rigid_constrained_dof(mpc, row)
                require_dof_in_range(constrained_dof_no, ndf, "rigidDiaphragm")
                var constrained_dof = node_dof_index(constrained_idx, constrained_dof_no, ndf)
                if uses_penalty:
                    require_dof_in_range(
                        constrained_dof_no, typed_nodes[constrained_idx].ndf, "rigidDiaphragm"
                    )
                    state.model.penalty_mp_rows.dofs.append(constrained_dof)
                    state.model.penalty_mp_rows.coefficients.append(-1.0)
                if mpc_slave_dof[constrained_dof]:
                    abort("[load-fail] rigidDiaphragm constrained dof already controlled")
                mpc_row_count[constrained_dof] = mpc.rigid_retained_dof_count
                mpc_row_dof_2[constrained_dof] = -1
                mpc_row_dof_3[constrained_dof] = -1
                mpc_row_coeff_2[constrained_dof] = 0.0
                mpc_row_coeff_3[constrained_dof] = 0.0
                for col in range(mpc.rigid_retained_dof_count):
                    var retained_dof_no = _mp_constraint_rigid_retained_dof(mpc, col)
                    require_dof_in_range(retained_dof_no, ndf, "rigidDiaphragm")
                    var master = retained_idx
                    if mpc_type == "joint2d" and retained_dof_no == 3:
                        master = id_to_index[mpc.joint_rotation_node]
                    var retained_dof = node_dof_index(master, retained_dof_no, ndf)
                    var coeff = _mp_constraint_rigid_matrix_entry(mpc, row, col)
                    if uses_penalty and coeff != 0.0:
                        require_dof_in_range(
                            retained_dof_no, typed_nodes[master].ndf, "rigidDiaphragm"
                        )
                        state.model.penalty_mp_rows.dofs.append(retained_dof)
                        state.model.penalty_mp_rows.coefficients.append(coeff)
                    if col == 0:
                        mpc_row_dof_1[constrained_dof] = retained_dof
                        mpc_row_coeff_1[constrained_dof] = coeff
                        rep_dof[constrained_dof] = retained_dof
                    elif col == 1:
                        mpc_row_dof_2[constrained_dof] = retained_dof
                        mpc_row_coeff_2[constrained_dof] = coeff
                    else:
                        mpc_row_dof_3[constrained_dof] = retained_dof
                        mpc_row_coeff_3[constrained_dof] = coeff
                if uses_penalty:
                    state.model.penalty_mp_rows.offsets.append(
                        len(state.model.penalty_mp_rows.dofs)
                    )
                if not root_uses_penalty:
                    mpc_slave_dof[constrained_dof] = True
                    constrained[constrained_dof] = True

            if uses_penalty and mpc_type == "rigidDiaphragm":
                var dofs: List[Int] = []
                for row in range(mpc.rigid_constrained_dof_count):
                    dofs.append(
                        node_dof_index(
                            constrained_idx, _mp_constraint_rigid_constrained_dof(mpc, row), ndf
                        )
                    )
                for col in range(mpc.rigid_retained_dof_count):
                    dofs.append(
                        node_dof_index(
                            retained_idx, _mp_constraint_rigid_retained_dof(mpc, col), ndf
                        )
                    )
                state.model.penalty_mp_rows.append_block(first_penalty_row, dofs^)

    var equation_rows = Dict[Int, List[Tuple[Int, Float64]]]()
    if uses_penalty or has_lagrange_equations:
        for equation in input.equation_constraints:
            var dependent_node = id_to_index[equation.node]
            var dependent = node_dof_index(dependent_node, equation.dof, ndf)
            var terms: List[Tuple[Int, Float64]] = []
            for term in equation.retained:
                var master = node_dof_index(id_to_index[term[0]], term[1], ndf)
                terms.append((master, term[2]))
            if uses_penalty:
                state.model.penalty_mp_rows.dofs.append(dependent)
                state.model.penalty_mp_rows.coefficients.append(-1.0)
                for term in terms:
                    state.model.penalty_mp_rows.dofs.append(term[0])
                    state.model.penalty_mp_rows.coefficients.append(term[1])
                state.model.penalty_mp_rows.offsets.append(len(state.model.penalty_mp_rows.dofs))
            if has_lagrange_equations:
                if mpc_slave_dof[dependent]:
                    abort("equationConstraint constrained DOF already controlled")
                mpc_row_count[dependent] = len(terms)
                rep_dof[dependent] = terms[0][0]
                mpc_slave_dof[dependent] = True
                constrained[dependent] = True
                equation_rows[dependent] = terms^

    var joint3d_dof_rows = Dict[Int, Array[Int, 8]]()
    var joint3d_coeff_rows = Dict[Int, Array[Float64, 8]]()
    for elem in typed_elements:
        if elem.type != "Joint3D":
            continue
        var center = _elem_node(elem, 6)
        var auxiliary = _elem_node(elem, 7)
        var reference = joint3d_point(typed_nodes[center])
        for arm in range(6):
            var exterior = _elem_node(elem, arm)
            var rotation_arm = 5 if arm < 2 else (1 if arm < 4 else 3)
            var translation_arm = 3 if arm < 2 else (5 if arm < 4 else 1)
            var rotation = 2 if arm < 2 else (0 if arm < 4 else 1)
            var translation = 1 if arm < 2 else (2 if arm < 4 else 0)
            var transform = joint_arm_matrix(
                joint3d_point(typed_nodes[exterior]) - reference,
                joint3d_point(typed_nodes[_elem_node(elem, rotation_arm)]) - reference,
                joint3d_point(typed_nodes[_elem_node(elem, translation_arm)]) - reference,
            )
            for i in range(6):
                var constrained_dof = node_dof_index(exterior, i + 1, ndf)
                if mpc_slave_dof[constrained_dof]:
                    abort("Joint3D exterior DOF already has a multipoint constraint")
                var masters = Array[Int, 8](fill=0)
                for j in range(6):
                    masters[j] = node_dof_index(center, j + 1, ndf)
                masters[6] = node_dof_index(auxiliary, rotation + 1, ndf)
                masters[7] = node_dof_index(auxiliary, translation + 1, ndf)
                if uses_penalty:
                    state.model.penalty_mp_rows.dofs.append(constrained_dof)
                    state.model.penalty_mp_rows.coefficients.append(-1.0)
                    for j in range(8):
                        if transform[i][j] != 0.0:
                            state.model.penalty_mp_rows.dofs.append(masters[j])
                            state.model.penalty_mp_rows.coefficients.append(transform[i][j])
                    state.model.penalty_mp_rows.offsets.append(
                        len(state.model.penalty_mp_rows.dofs)
                    )
                if not root_uses_penalty:
                    joint3d_dof_rows[constrained_dof] = masters^
                    joint3d_coeff_rows[constrained_dof] = transform[i].copy()
                    mpc_row_count[constrained_dof] = 8
                    rep_dof[constrained_dof] = node_dof_index(center, i + 1, ndf)
                    mpc_slave_dof[constrained_dof] = True
                    constrained[constrained_dof] = True
            node_is_mpc_constrained[typed_nodes[exterior].id] = True

    # TransformationDOF_Group::doneID indexes a retained group's ID by
    # nodal DOF. For a transformed group that ID lists local free slots
    # first, then the equation slots of the group's own retained node.
    var group_slot_dof: List[Int] = []
    group_slot_dof.resize(total_dofs, -1)
    if constraints_handler_tag == ConstraintHandlerTag.Transformation:
        for node in range(node_count):
            var tag = typed_nodes[node].id
            if tag < 0 or not node_is_mpc_constrained[tag]:
                continue
            var base = node * ndf
            var slot = base
            for dof in range(base, base + typed_nodes[node].ndf):
                if not mpc_slave_dof[dof]:
                    group_slot_dof[slot] = dof
                    slot += 1
            for dof in range(base, base + typed_nodes[node].ndf):
                if mpc_slave_dof[dof]:
                    group_slot_dof[slot] = dof
                    slot += 1
    for i in equation_rows.keys():
        for j in range(len(equation_rows[i])):
            if mpc_slave_dof[equation_rows[i][j][0]]:
                abort("chained Lagrange equationConstraint is unsupported")
    for i in range(total_dofs):
        if (
            i in equation_rows
            or not mpc_slave_dof[i]
            or mpc_row_count[i] != 1
            or not mpc_slave_dof[rep_dof[i]]
        ):
            continue
        var retained = rep_dof[i]
        var next_dof = group_slot_dof[retained]
        var hops = 0
        while next_dof >= 0 and mpc_slave_dof[next_dof]:
            if mpc_row_count[next_dof] != 1 or hops == total_dofs:
                abort("[load-fail] unsupported chained MPC equation")
            retained = rep_dof[next_dof]
            next_dof = group_slot_dof[retained]
            hops += 1
        if next_dof >= 0:
            retained = next_dof
        if mpc_slave_dof[retained]:
            abort("[load-fail] equalDOF retained dof cannot also be constrained")
        mpc_row_dof_1[i] = retained
    for dof in state.model.prescribed_dofs:
        if mpc_slave_dof[dof]:
            abort("sp constraint cannot prescribe an MPC slave DOF")

    var mpc_row_offsets: List[Int] = []
    mpc_row_offsets.resize(total_dofs + 1, 0)
    var mpc_pool_count = 0
    for i in range(total_dofs):
        mpc_row_offsets[i] = mpc_pool_count
        if constrained[i] and not mpc_slave_dof[i]:
            continue
        mpc_pool_count += mpc_row_count[i]
    mpc_row_offsets[total_dofs] = mpc_pool_count

    var mpc_dof_pool: List[Int] = []
    mpc_dof_pool.resize(mpc_pool_count, -1)
    var mpc_coeff_pool: List[Float64] = []
    mpc_coeff_pool.resize(mpc_pool_count, 0.0)
    for i in range(total_dofs):
        if constrained[i] and not mpc_slave_dof[i]:
            continue
        var base = mpc_row_offsets[i]
        var count = mpc_row_count[i]
        if i in equation_rows:
            for j in range(count):
                mpc_dof_pool[base + j] = equation_rows[i][j][0]
                mpc_coeff_pool[base + j] = equation_rows[i][j][1]
            continue
        if i in joint3d_dof_rows:
            for j in range(count):
                mpc_dof_pool[base + j] = joint3d_dof_rows[i][j]
                mpc_coeff_pool[base + j] = joint3d_coeff_rows[i][j]
            continue
        if count > 0:
            mpc_dof_pool[base] = mpc_row_dof_1[i]
            mpc_coeff_pool[base] = mpc_row_coeff_1[i]
        if count > 1:
            mpc_dof_pool[base + 1] = mpc_row_dof_2[i]
            mpc_coeff_pool[base + 1] = mpc_row_coeff_2[i]
        if count > 2:
            mpc_dof_pool[base + 2] = mpc_row_dof_3[i]
            mpc_coeff_pool[base + 2] = mpc_row_coeff_3[i]

    var joint2d_static = (
        (len(shell_cache.continuum.joint2d_arms) > 0 or len(shell_cache.continuum.joint3d_arms) > 0)
        and (
            analysis_type_tag == AnalysisTypeTag.StaticNonlinear
            or analysis_type_tag == AnalysisTypeTag.Staged
        )
        and constraints_handler_tag == ConstraintHandlerTag.Transformation
    )
    if (
        not root_uses_penalty
        and not joint2d_static
        and state.model.assembly.lagrange_overlay_node_start < 0
    ):
        F_total = _collapse_vector_by_mpc(F_total, mpc_row_offsets, mpc_dof_pool, mpc_coeff_pool)

    var active_index_by_dof: List[Int] = []
    active_index_by_dof.resize(total_dofs, -1)
    var free_count = 0
    for i in range(total_dofs):
        if mpc_slave_dof[i]:
            constrained[i] = True
            continue
        if constrained[i]:
            continue
        active_index_by_dof[i] = free_count
        free_count += 1

    if free_count == 0 and not recording_only:
        abort("no free dofs")

    var system_is_banded = (
        system_tag == AnalysisSystemTag.BandGeneral
        or system_tag == AnalysisSystemTag.BandSPD
        or system_tag == AnalysisSystemTag.ProfileSPD
    )
    var use_banded_linear = False
    var use_banded_nonlinear = False
    if not has_transformation_mpc:
        if analysis_type_tag == AnalysisTypeTag.StaticLinear and system_is_banded:
            use_banded_linear = True
        elif analysis_type_tag == AnalysisTypeTag.StaticNonlinear and system_is_banded:
            use_banded_nonlinear = True

    var free: List[Int] = []
    var free_index: List[Int] = []
    var use_sparse_sym_graph_ordering = (
        system_tag == AnalysisSystemTag.SparseSYM and sparse_sym_ordering != 0
    )
    var use_opensees_rcm = numberer_tag == NumbererTag.RCM and (
        len(state.model.assembly.lagrange_groups) > 0
        or (system_tag == AnalysisSystemTag.SuperLU and has_transformation_mpc)
    )
    if (
        use_opensees_rcm
        or use_banded_linear
        or use_banded_nonlinear
        or use_sparse_sym_graph_ordering
        or numberer_tag == NumbererTag.AMD
    ):
        var node_order: List[Int] = []
        var use_adjacency_ordering = (
            numberer_tag in [NumbererTag.RCM, NumbererTag.AMD] or use_sparse_sym_graph_ordering
        )
        if use_opensees_rcm:
            node_order = opensees_rcm_node_order(typed_elements, node_count, [], ndf)
        elif use_adjacency_ordering:
            var adjacency = build_node_adjacency_typed(typed_elements, node_count)
            if numberer_tag == NumbererTag.AMD:
                for i in range(len(adjacency)):
                    sort(adjacency[i])
                node_order = amd_order(adjacency)
            elif use_sparse_sym_graph_ordering:
                if sparse_sym_ordering == 1:
                    node_order = min_degree_order(adjacency)
                elif sparse_sym_ordering == 2:
                    # Provisional ND approximation until a dedicated nested-dissection
                    # ordering is implemented.
                    node_order = rcm_order(adjacency)
                else:
                    node_order = rcm_order(adjacency)
            else:
                node_order = rcm_order(adjacency)
        if len(node_order) == 0:
            node_order.resize(node_count, 0)
            for i in range(node_count):
                node_order[i] = i
        free_index.resize(total_dofs, -1)
        for i in range(len(node_order)):
            var node_idx = node_order[i]
            for dof in range(1, ndf + 1):
                var idx = node_dof_index(node_idx, dof, ndf)
                if mpc_slave_dof[idx]:
                    continue
                if not constrained[idx]:
                    free_index[idx] = len(free)
                    free.append(idx)
    else:
        free_index.resize(total_dofs, -1)
        for i in range(total_dofs):
            if mpc_slave_dof[i]:
                continue
            if not constrained[i]:
                free_index[i] = len(free)
                free.append(i)

    var elem_free_offsets = elem_dof_offsets.copy()
    var elem_free_pool: List[Int] = []
    elem_free_pool.resize(len(elem_dof_pool), -1)
    for e in range(elem_count):
        var offset = elem_dof_offsets[e]
        var count = elem_dof_offsets[e + 1] - offset
        for d in range(count):
            elem_free_pool[offset + d] = free_index[elem_dof_pool[offset + d]]

    var frequency_damping: List[FrequencyDampingHistory] = []
    for i in range(len(typed_elements)):
        ref elem = typed_elements[i]
        if elem.type_tag == ElementTypeTag.ZeroLength and elem.damping_tag >= 0:
            var index = _find_damping_input(dampings, elem.damping_tag)
            if index < 0:
                abort("zeroLength damping not found")
            var count = len(dampings[index].filters)
            if count:
                if len(frequency_damping) == 0:
                    frequency_damping.resize(
                        len(elem_uniaxial_state_ids), FrequencyDampingHistory()
                    )
                var offset = elem_uniaxial_offsets[i]
                for m in range(elem_uniaxial_counts[i]):
                    frequency_damping[offset + m].low_pass.resize(count, 0.0)
    var ts_index = -1
    var pattern_type = "Plain"
    var pattern_type_tag = PatternTypeTag.Plain
    var uniform_excitations: List[UniformExcitationInput] = []
    var supports_linear_transient_fast_path = (
        not used_nonelastic_uniaxial
        and not shell_cache.has_soil_materials()
        and len(shell_cache.continuum.nonlinear) == 0
    )
    if supports_linear_transient_fast_path:
        for i in range(len(typed_elements)):
            if not _element_supports_linear_transient_fast_path(
                typed_elements[i], typed_sections_by_id
            ):
                supports_linear_transient_fast_path = False
                break
    if pattern_input.has_pattern:
        pattern_type = pattern_input.type
        pattern_type_tag = pattern_input.type_tag
        if (
            pattern_type_tag != PatternTypeTag.Plain
            and pattern_type_tag != PatternTypeTag.UniformExcitation
        ):
            abort("unsupported pattern type: " + pattern_type)
    if len(time_series) > 0 or pattern_input.has_pattern:
        if not pattern_input.has_pattern:
            if recording_only:
                # The pre-analysis record snapshot retains series for recorder
                # offsets. Sampling does not apply a load pattern.
                pass
            elif (
                analysis_type_tag == AnalysisTypeTag.Staged
                and len(input.stages) == 1
                and input.stages[0].analysis.type_tag == AnalysisTypeTag.ModalEigen
            ):
                # A standalone modal stage assembles the current tangent and
                # mass without applying any load pattern.
                pass
            elif analysis_type_tag == AnalysisTypeTag.Staged and (
                shell_cache.has_coupled_elements() or has_stage_support_motions
            ):
                # Stage patterns and support motions resolve their own series.
                pass
            elif len(time_series) == 1:
                var ts_tag = time_series[0].tag
                ts_index = find_time_series_input(time_series, ts_tag)
                if ts_index < 0:
                    abort("time_series tag not found")
            elif (
                analysis_type_tag == AnalysisTypeTag.Staged
                and len(nodal_loads) == 0
                and len(element_loads) == 0
            ):
                # A ground motion can register several series before its first
                # imposedMotion. No root load needs a series in this case.
                pass
            else:
                abort("pattern missing for multiple time_series")
        elif pattern_type_tag == PatternTypeTag.Plain:
            if not pattern_input.has_time_series:
                abort("pattern missing time_series")
            var ts_tag = pattern_input.time_series
            ts_index = find_time_series_input(time_series, ts_tag)
            if ts_index < 0:
                abort("time_series tag not found")
        else:
            if (
                analysis_type_tag != AnalysisTypeTag.TransientLinear
                and analysis_type_tag != AnalysisTypeTag.TransientNonlinear
                and analysis_type_tag != AnalysisTypeTag.Staged
            ):
                abort("UniformExcitation requires transient analysis")
            uniform_excitations = resolve_uniform_excitations(
                pattern_input.excitations, time_series, ndm, ndf
            )
            if len(nodal_loads) > 0 or len(element_loads) > 0:
                abort("UniformExcitation does not support nodal/element loads")

    var rayleigh_alpha_m = 0.0
    var rayleigh_beta_k = 0.0
    var rayleigh_beta_k_init = 0.0
    var rayleigh_beta_k_comm = 0.0
    if rayleigh_input.has_rayleigh:
        rayleigh_alpha_m = rayleigh_input.alpha_m
        rayleigh_beta_k = rayleigh_input.beta_k
        rayleigh_beta_k_init = rayleigh_input.beta_k_init
        rayleigh_beta_k_comm = rayleigh_input.beta_k_comm

    _write_run_progress(progress_path, "loading", "case", 0, 0, 5, load_step_count)

    state.model.assembly.ndm = ndm
    state.model.assembly.ndf = ndf
    swap(state.model.assembly.typed_nodes, input.nodes)
    for node in joint3d_centers.keys():
        state.model.assembly.joint3d_auxiliary[id_to_index[node]] = id_to_index[
            joint3d_centers[node]
        ]
    state.model.assembly.node_count = node_count
    state.model.assembly.id_to_index = id_to_index^
    state.model.assembly.node_x = node_x^
    state.model.assembly.node_y = node_y^
    state.model.assembly.node_z = node_z^
    state.node_has_z = node_has_z^
    state.node_constraint_offsets = node_constraint_offsets^
    state.node_constraint_pool = node_constraint_pool^
    state.model.assembly.typed_sections_by_id = typed_sections_by_id^
    state.model.assembly.typed_materials_by_id = typed_materials_by_id^
    state.model.assembly.material_tags = material_tags^
    state.model.assembly.uniaxial_defs = uniaxial_defs^
    state.model.assembly.uniaxial_state_defs = uniaxial_state_defs^
    state.domain.assembly.uniaxial_states = uniaxial_states^
    state.domain.assembly.frequency_damping = frequency_damping^
    state.domain.assembly.fiber_section_defs = fiber_section_defs^
    state.model.assembly.fiber_section_cells = fiber_section_cells^
    state.model.assembly.fiber_section_index_by_id = fiber_section_index_by_id^
    state.domain.assembly.fiber_section3d_defs = fiber_section3d_defs^
    state.domain.assembly.identify_td_concrete_states()
    state.model.assembly.fiber_section3d_cells = fiber_section3d_cells^
    state.model.assembly.fiber_section3d_index_by_id = fiber_section3d_index_by_id^
    state.model.assembly.layered_shell_section_defs = layered_shell_section_defs^
    swap(state.model.assembly.typed_elements, input.elements)
    state.elem_count = elem_count
    swap(state.element_loads, input.element_loads)
    state.model.assembly.generic_copies = generic_copies^
    state.model.assembly.elem_id_to_index = elem_id_to_index^
    state.elem_load_offsets = elem_load_offsets^
    state.elem_load_pool = elem_load_pool^
    state.model.assembly.elem_dof_offsets = elem_dof_offsets^
    state.model.assembly.elem_dof_pool = elem_dof_pool^
    state.model.elem_free_offsets = elem_free_offsets^
    state.model.elem_free_pool = elem_free_pool^
    state.model.assembly.elem_node_offsets = elem_node_offsets^
    state.model.assembly.elem_node_pool = elem_node_pool^
    state.elem_material_offsets = elem_material_offsets^
    state.elem_material_pool = elem_material_pool^
    state.model.assembly.elem_primary_material_ids = elem_primary_material_ids^
    state.model.assembly.elem_type_tags = elem_type_tags^
    state.model.assembly.elem_geom_tags = elem_geom_tags^
    state.model.assembly.elem_section_ids = elem_section_ids^
    state.domain.assembly.shell_cache = shell_cache^
    state.model.assembly.elem_integration_tags = elem_integration_tags^
    state.model.assembly.elem_num_int_pts = elem_num_int_pts^
    state.elem_dof_counts = elem_dof_counts^
    state.model.assembly.elem_area = elem_area^
    state.model.assembly.elem_thickness = elem_thickness^
    state.model.assembly.frame2d_elem_indices = frame2d_elem_indices^
    state.model.assembly.frame3d_elem_indices = frame3d_elem_indices^
    state.model.assembly.truss_elem_indices = truss_elem_indices^
    state.model.assembly.zero_length_elem_indices = zero_length_elem_indices^
    state.model.assembly.two_node_link_elem_indices = two_node_link_elem_indices^
    state.model.assembly.zero_length_section_elem_indices = zero_length_section_elem_indices^
    state.model.assembly.quad_elem_indices = quad_elem_indices^
    state.model.assembly.shell_elem_indices = shell_elem_indices^
    state.model.assembly.elem_uniaxial_offsets = elem_uniaxial_offsets^
    state.model.assembly.elem_uniaxial_counts = elem_uniaxial_counts^
    state.model.assembly.elem_uniaxial_state_ids = elem_uniaxial_state_ids^
    state.model.assembly.force_basic_offsets = force_basic_offsets^
    state.model.assembly.force_basic_counts = force_basic_counts^
    state.domain.assembly.force_basic_q = force_basic_q^
    state.model.total_dofs = total_dofs
    state.F_total = F_total^
    state.model.constrained = constrained^
    state.analysis = analysis_input
    state.analysis_type = analysis_type
    state.analysis_type_tag = analysis_type_tag
    state.steps = steps
    state.modal_num_modes = modal_num_modes
    state.constraints_handler = constraints_handler
    state.constraints_handler_tag = constraints_handler_tag
    state.use_banded_linear = use_banded_linear
    state.use_banded_nonlinear = use_banded_nonlinear
    state.model.has_transformation_mpc = has_transformation_mpc
    state.supports_linear_transient_fast_path = supports_linear_transient_fast_path
    state.model.free = free^
    state.model.free_index = free_index^
    state.rep_dof = rep_dof^
    state.model.mpc_row_offsets = mpc_row_offsets^
    state.model.mpc_dof_pool = mpc_dof_pool^
    state.model.mpc_coeff_pool = mpc_coeff_pool^
    state.model.mpc_slave_dof = mpc_slave_dof^
    state.active_index_by_dof = active_index_by_dof^
    state.model.M_total = M_total^
    state.model.M_rayleigh_total = M_rayleigh_total^
    state.model.nodal_masses = masses.copy()
    state.rayleigh = rayleigh_input
    swap(
        state.analysis_integrator_targets_pool,
        input.analysis_integrator_targets_pool,
    )
    swap(state.analysis_solver_chain_pool, input.analysis_solver_chain_pool)
    swap(state.model.time_series, input.time_series)
    swap(state.model.time_series_values, input.time_series_values)
    swap(state.model.time_series_times, input.time_series_times)
    swap(state.model.dampings, input.dampings)
    swap(state.stages, input.stages)
    state.ts_index = ts_index
    state.pattern_type = pattern_type
    state.pattern_type_tag = pattern_type_tag
    state.uniform_excitations = uniform_excitations^
    state.rayleigh_alpha_m = rayleigh_alpha_m
    state.rayleigh_beta_k = rayleigh_beta_k
    state.rayleigh_beta_k_init = rayleigh_beta_k_init
    state.rayleigh_beta_k_comm = rayleigh_beta_k_comm
    swap(state.model.recorder_nodes_pool, input.recorder_nodes_pool)
    swap(state.model.recorder_elements_pool, input.recorder_elements_pool)
    swap(state.model.recorder_dofs_pool, input.recorder_dofs_pool)
    swap(state.model.recorder_modes_pool, input.recorder_modes_pool)
    swap(state.model.recorder_sections_pool, input.recorder_sections_pool)
    state.recorder_material_by_id.resize(len(material_index_by_raw_id), -1)
    for raw_id in range(len(material_index_by_raw_id)):
        var compact = material_index_by_raw_id[raw_id]
        if compact >= 0:
            state.recorder_material_by_id[raw_id] = uniaxial_def_by_id[compact]
    state.model.assembly.fiber_response_material_by_tag = state.recorder_material_by_id.copy()
    state.material_index_by_raw_id = material_index_by_raw_id^
    state.nd_material_alias = nd_material_alias^
    remap_fiber_recorder_materials(input.recorders, state.recorder_material_by_id)
    swap(state.model.recorders, input.recorders)
    _write_run_progress(progress_path, "loading", analysis_type, 0, 0, 6, load_step_count)

    return state^
