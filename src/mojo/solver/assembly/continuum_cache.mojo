from solver.threads import assembly_batch_capacity, positive_hint
from tuning.assembly import (
    CONTINUUM_BATCH_SIZE,
    CONTINUUM_MINIMUM_WORK,
    CONTINUUM_NONLINEAR_POINT_WORK,
)
from elements.iga_shell import IGAShellInput
from elements.pfem2d import PFEMTriangle
from sections.nd_fiber import NDFiberSection
from sections.fiber2d import FiberSection2dDef
from elements.inelastic_ys_beam2d import InelasticYSBeam2d
from elements.gradient_beam2d import GradientBeam
from elements.beam_integration import beam_integration_rule
from sections.fiber3d import FiberSection3dDef
from elements.elastic_warping_beam2d import ElasticWarpingBeam2d
from elements.warping_beam3d import (
    WarpingBeam3d,
    WarpingFiberPoint,
    WarpingFiberSection,
    elastic_warping_stiffness,
)
from elements.corotational3d import WarpingMatrix
from elements.utils import _beam3d_local_axes_from_vecxz
from std.utils import StaticTuple
from tag_types import UniMaterialTypeTag
from std.math import sqrt
from elements.kikuchi_bearing import KikuchiBearing
from elements.link import link_orientation_matrix
from elements.beam_end_contact import BeamEndContact, EndPoint
from elements.zero_length_rocking import ZeroLengthRocking
from sections.interaction import InteractionSection
from elements.interaction_beam import InteractionBeam
from solver.run_case.joint2d_transform import Joint2DArm
from elements.composite_3d import Composite3DNode, Composite3DPoint, make_orthotropic_map
from elements.joint2d import Joint2D, Joint2DSpring
from elements.rocking_bc import RockingBC
from elements.beam_gt import BeamGT
from elements.wheel_rail import WheelRail
from elements.inno3d_joint import Inno3DJoint
from elements.joint3d import Joint3D, Joint3DArm
from elements.beam_column_joint import BeamColumnJoint
from elements.zero_length_nd import prepare_zero_length_nd
from sections.membrane_section import (
    MembraneSection,
    make_membrane_section,
    make_layered_plane_stress_material,
)
from materials import UniMaterialDef
from std.collections import Array, List
from materials.manzari_dafalias import ManzariState
from elements.manzari_response import manzari_parameter
from materials.pm4sand import PM4SandState, pm4sand_parameter
from elements.continuum import (
    pm4sand_continuum_tangent,
    ContinuumElement,
    prepare_surface_pressure,
    prepare_mefi,
    prepare_massless_link,
    prepare_interface_material,
    prepare_fiber_overlay,
    ContinuumSoil,
    ContinuumTangent,
    continuum_soil_tangent,
    continuum_plane_tangent,
    ContinuumVector,
    isotropic_continuum_tangent,
    prepare_continuum,
    prepare_joint_element,
    prepare_joint2d_element,
)
from materials.elastic_orthotropic import (
    elastic_orthotropic_tangent,
    elastic_orthotropic_plane_stress_tangent,
)
from materials.asd_concrete_3d import asd_characteristic_length
from materials.j2_plasticity import J2History, J2Vector, j2_trial
from materials.plastic_damage_plane_stress import plane_damage_initial_tangent
from materials.multi_yield import SoilVector
from materials.fluid_solid_porous import FluidSolidPorousPoints
from materials.soil_material_points import SoilMaterialPoints
from materials.pressure_depend_multi_yield import (
    PressureDependMultiYieldDef,
    PressureDependMultiYieldState,
)
from materials.pressure_independ_multi_yield import (
    PressureIndependMultiYieldDef,
    PressureIndependMultiYieldState,
)
from solver.parallel import unsafe_untrack
from solver.assembly.parallel_elements import ParallelElementWork
from solver.run_case.initial_nd_input import initial_nd_chain
from solver.run_case.input_types import (
    ElementInput,
    ElementLoadInput,
    FiberInput,
    MaterialInput,
    NodeInput,
    RayleighInput,
    SectionInput,
    ShellLayerInput,
)
from solver.sparse_pattern import ElementMatrixSink, NullMatrixSink, SparseAssembler
from std.os import abort


def _prepare_material_continuum(
    elem: ElementInput,
    coords: List[ContinuumVector],
    materials: List[MaterialInput],
    pimy: List[PressureIndependMultiYieldDef],
    pdmy: List[PressureDependMultiYieldDef],
    uniaxial_defs: List[UniMaterialDef],
    uniaxial_def_by_id: List[Int],
) -> Tuple[ContinuumElement, Bool, ContinuumVector]:
    var chain = initial_nd_chain(elem.material, materials)
    ref mat = materials[chain[0]]
    var components = 3 if elem.dof_count == 2 * elem.node_count or elem.type == "quad3d" else 6
    if elem.type == "zeroLengthND":
        components = 3 if elem.dof_count == 6 else 6
    if elem.type in ["bbarQuad", "nineNodeMixedQuad"]:
        components = 6
    var tangent = isotropic_continuum_tangent(
        mat.E, mat.nu, components, elem.formulation == "PlaneStrain"
    )
    var layered_plane_stress: Optional[MembraneSection] = None
    if (
        len(mat.plane_stress_layers) > 0
        or mat.type == "PlaneStressRebarMaterial"
        or mat.rc_plane_stress
        or mat.von_papa
    ):
        var material = make_layered_plane_stress_material(
            elem.material,
            materials,
            uniaxial_defs,
            uniaxial_def_by_id,
        )
        var initial = material.initial_tangent()
        for a in range(3):
            for b in range(3):
                tangent[6 * a + b] = initial[3 * a + b]
        layered_plane_stress = material^
    if mat.type == "ElasticOrthotropicPlaneStress":
        tangent = continuum_plane_tangent(elastic_orthotropic_plane_stress_tangent(mat.orthotropic))
    if mat.type == "ElasticOrthotropic":
        tangent = elastic_orthotropic_tangent(mat.orthotropic)
        if components == 3:
            tangent = continuum_plane_tangent(tangent)
    if mat.asd_concrete:
        tangent = mat.asd_concrete.value().initial_tangent()
    if mat.concrete_damage:
        tangent = mat.concrete_damage.value().initial_tangent()
        if components == 3:
            tangent = continuum_plane_tangent(
                plane_damage_initial_tangent(mat.concrete_damage.value())
            )
    if mat.j2:
        if mat.j2.value().kinematic:
            tangent = ContinuumTangent(fill=0.0)
        else:
            var initial = j2_trial(mat.j2.value(), J2History(), J2Vector(fill=0.0))
            tangent = (
                continuum_plane_tangent(initial.tangent) if components
                == 3 else initial.tangent.copy()
            )
    if mat.uvc:
        tangent = mat.uvc.value().initial_tangent()
    if mat.linear_cap:
        tangent = mat.linear_cap.value().initial_tangent()
    if mat.mcp:
        tangent = mat.mcp.value().initial_tangent()
        if components == 3:
            tangent = continuum_plane_tangent(tangent)
    if mat.asd_plastic:
        tangent = mat.asd_plastic.value().initial_tangent()
    if mat.cap_plasticity:
        tangent = ContinuumTangent(fill=0.0)
    if mat.ggmax:
        tangent = mat.ggmax.value().tangent(1.0)
        if components == 3:
            tangent = continuum_plane_tangent(tangent)
    if mat.drucker_prager:
        tangent = mat.drucker_prager.value().elastic_tangent()
    var soil: Optional[ContinuumSoil] = None
    if (
        mat.bounding_cam_clay
        or mat.j2_cyclic_bounding_surface
        or mat.pressure_dependent_elastic
        or mat.cyc_liq_cp
        or mat.cyc_liq_cpsp
    ):
        tangent = ContinuumTangent(fill=0.0)
        if mat.j2_cyclic_bounding_surface:
            tangent = continuum_soil_tangent(
                mat.j2_cyclic_bounding_surface.value().initial_tangent(), components
            )
        if mat.pressure_dependent_elastic:
            ref definition = mat.pressure_dependent_elastic.value()
            tangent = continuum_soil_tangent(definition.tangent(definition.modulus), components)
        if mat.cyc_liq_cp:
            tangent = continuum_soil_tangent(mat.cyc_liq_cp.value().initial_tangent(), components)
        if mat.cyc_liq_cpsp:
            tangent = continuum_soil_tangent(mat.cyc_liq_cpsp.value().initial_tangent(), components)
        soil = ContinuumSoil(
            elem.material,
            0,
            SoilMaterialPoints(
                mat.bounding_cam_clay,
                mat.j2_cyclic_bounding_surface,
                pressure_elastic_definition=mat.pressure_dependent_elastic,
                cyc_liq_cp_definition=mat.cyc_liq_cp,
                cyc_liq_cpsp_definition=mat.cyc_liq_cpsp,
                plane_strain=components == 3,
            ),
            FluidSolidPorousPoints(),
            None,
            None,
            [],
            [],
            None,
            [],
            None,
            [],
        )
    elif mat.manzari:
        var initial = ManzariState(mat.manzari.value())
        tangent = continuum_soil_tangent(initial.tangent(initial=True), components)
        soil = ContinuumSoil(
            elem.material,
            1,
            SoilMaterialPoints(),
            FluidSolidPorousPoints(),
            None,
            None,
            [],
            [],
            None,
            [],
            mat.manzari,
            [],
        )
    elif mat.pm4sand:
        var initial = PM4SandState(mat.pm4sand.value())
        tangent = continuum_soil_tangent(pm4sand_continuum_tangent(initial), components)
        soil = ContinuumSoil(
            elem.material,
            0,
            SoilMaterialPoints(),
            FluidSolidPorousPoints(),
            None,
            None,
            [],
            [],
            mat.pm4sand,
            [],
            None,
            [],
        )
    elif mat.pimy_index >= 0:
        ref definition = pimy[mat.pimy_index]
        var initial = PressureIndependMultiYieldState(definition).initial_tangent()
        tangent = continuum_soil_tangent(initial, components)
        soil = ContinuumSoil(
            elem.material,
            0,
            SoilMaterialPoints(),
            FluidSolidPorousPoints(),
            definition.copy(),
            None,
            [],
            [],
            None,
            [],
            None,
            [],
        )
    elif mat.pdmy_index >= 0:
        ref definition = pdmy[mat.pdmy_index]
        var initial = PressureDependMultiYieldState(definition)
        tangent = continuum_soil_tangent(
            initial.tangent(definition, 0, 3, initial=True), components
        )
        soil = ContinuumSoil(
            elem.material,
            0,
            SoilMaterialPoints(),
            FluidSolidPorousPoints(),
            None,
            definition.copy(),
            [],
            [],
            None,
            [],
            None,
            [],
        )
    if mat.type == "FluidSolidPorous" and soil:
        soil.value().material = mat.base_material
        soil.value().porous = FluidSolidPorousPoints(
            elem.material, mat.soil_dimensions, mat.porous_bulk, mat.porous_atmospheric
        )
    var material_density = (
        layered_plane_stress.value().density() if layered_plane_stress else mat.rho
    )
    var density = elem.quad_density if elem.quad_density != 0.0 else material_density
    var body = ContinuumVector(elem.quad_body_x, elem.quad_body_y, elem.continuum_body_z, 0.0)
    if elem.type == "20NodeBrick":
        body *= density
    var solid: ContinuumElement
    if len(elem.interface_material_points):
        solid = prepare_interface_material(
            elem.dof_count, elem.interface_material_points, tangent, soil^
        )
    elif elem.type == "zeroLengthND":
        solid = prepare_zero_length_nd(elem, tangent, soil^)
        if elem.material_1 >= 0:
            solid.set_parallel_spring(uniaxial_defs[uniaxial_def_by_id[elem.material_1]])
    else:
        solid = prepare_continuum(
            elem.type,
            coords,
            elem.thickness,
            density,
            body,
            elem.quad_pressure,
            tangent,
            soil^,
            Bool(mat.j2)
            or Bool(mat.concrete_damage)
            or Bool(mat.asd_concrete)
            or Bool(mat.ggmax)
            or Bool(mat.linear_cap)
            or Bool(mat.cap_plasticity)
            or Bool(mat.asd_plastic)
            or Bool(mat.mcp)
            or Bool(mat.uvc)
            or Bool(layered_plane_stress),
            skip_stabilization=Bool(mat.j2) and Bool(mat.j2.value().kinematic),
        )
    if mat.asd_concrete:
        var length = asd_characteristic_length(coords)
        solid.set_asd(mat.asd_concrete.value(), length)
    if mat.concrete_damage:
        solid.set_concrete_damage(mat.concrete_damage.value(), components == 3)
    if mat.drucker_prager:
        solid.set_drucker_prager(mat.drucker_prager.value())
    if mat.j2:
        solid.set_j2(mat.j2.value(), elem.formulation == "PlaneStress")
    if mat.uvc:
        solid.set_uvc(mat.uvc.value())
    if mat.linear_cap:
        solid.set_linear_cap(mat.linear_cap.value())
    if mat.mcp:
        solid.set_mcp(mat.mcp.value())
    if mat.asd_plastic:
        solid.set_asd_plastic(mat.asd_plastic.value())
    if mat.cap_plasticity:
        solid.set_cap_plasticity(mat.cap_plasticity.value())
    if mat.ggmax:
        solid.set_ggmax(mat.ggmax.value())
    if layered_plane_stress:
        solid.membrane_points.resize(len(solid.strains), layered_plane_stress.value())
    if len(chain[1]) > 0:
        solid.set_initial_nd(
            chain[1], Bool(mat.pressure_dependent_elastic) or Bool(mat.asd_concrete)
        )
    var controls_asd = (
        Bool(mat.asd_concrete)
        and mat.asd_concrete.value().implex
        and mat.asd_concrete.value().implex_control
        and elem.type not in ["stdBrick", "bbarBrick", "bbarBrickWithSensitivity", "SSPbrick"]
    )
    return (solid^, controls_asd, body)


def _build_composite3d(
    elem: ElementInput,
    material: Int,
    coords: List[ContinuumVector],
    materials: List[MaterialInput],
    pimy: List[PressureIndependMultiYieldDef],
    pdmy: List[PressureDependMultiYieldDef],
    uniaxial_defs: List[UniMaterialDef],
    uniaxial_def_by_id: List[Int],
    depth: Int,
    mut point: Composite3DPoint,
) -> Int:
    if depth >= len(materials):
        abort("cyclic composite 3D material reference")
    var chain = initial_nd_chain(material, materials)
    ref definition = materials[chain[0]]
    var node = Composite3DNode()
    if definition.composite_3d:
        ref composite = definition.composite_3d.value()
        for child in composite.materials:
            node.children.append(
                _build_composite3d(
                    elem,
                    child,
                    coords,
                    materials,
                    pimy,
                    pdmy,
                    uniaxial_defs,
                    uniaxial_def_by_id,
                    depth + 1,
                    point,
                )
            )
        node.weights = composite.weights.copy()
        node.series = composite.series
        node.max_iterations = composite.max_iterations
        node.relative_tolerance = composite.relative_tolerance
        node.absolute_tolerance = composite.absolute_tolerance
        node.verbose = composite.verbose
        node.strain_limits = composite.strain_limits
        if composite.orthotropic:
            node.orthotropic = make_orthotropic_map(
                composite.orthotropic.value(),
                point.nodes[node.children[0]].initial,
            )
        if len(chain[1]) > 0:
            var strain_offset = J2Vector(fill=0.0)
            for index in range(len(chain[1]) - 1, -1, -1):
                for i in range(6):
                    strain_offset[i] += chain[1][index].strain[i]
            node.strain_offset = strain_offset^
    else:
        ref base = definition
        if not (
            base.type in ["ElasticIsotropic", "IncrementalElasticIsotropic3D", "ElasticOrthotropic"]
            or (
                base.j2
                and base.type not in ["PlaneStressSimplifiedJ2", "J2BeamFiber", "J2PlateFibre"]
            )
            or Bool(base.asd_concrete)
            or base.type == "PlasticDamageConcrete3d"
            or Bool(base.drucker_prager)
            or Bool(base.ggmax)
            or (base.uvc and not base.uvc.value().plane_stress)
            or Bool(base.pressure_dependent_elastic)
            or Bool(base.bounding_cam_clay)
            or Bool(base.j2_cyclic_bounding_surface)
            or Bool(base.cyc_liq_cp)
            or Bool(base.cyc_liq_cpsp)
            or Bool(base.manzari)
            or base.pimy_index >= 0
            or base.pdmy_index >= 0
        ):
            abort("composite 3D constituent cannot create a three-dimensional point: " + base.type)
        var child_element = elem.copy()
        child_element.material = material
        var prepared = _prepare_material_continuum(
            child_element,
            coords,
            materials,
            pimy,
            pdmy,
            uniaxial_defs,
            uniaxial_def_by_id,
        )
        var probe = prepared[0].constitutive_probe()
        for i in range(probe.components):
            var row = 3 if probe.components == 3 and i == 2 else i
            for j in range(probe.components):
                var col = 3 if probe.components == 3 and j == 2 else j
                node.initial[6 * row + col] = probe.tangent[6 * i + j]
        node.tangent = node.initial.copy()
        node.leaf = len(point.leaves)
        node.density = base.rho
        point.leaves.append(probe^)
    var index = len(point.nodes)
    point.nodes.append(node^)
    point.initialize(index)
    return index


struct ContinuumAssemblyEntry(Copyable, Movable):
    var index: Int
    var dofs: List[Int]
    var element: ContinuumElement
    var composite_points: List[Composite3DPoint]
    var iga_shell: Optional[IGAShellInput]
    var iga_trial: List[Float64]
    var multiplier_dofs: Int
    var preserve_material_trial: Bool
    var brick_excitation: List[Float64]
    var integrate_elastic_brick_force: Bool
    var read_drucker_prager: Bool

    def __init__(
        out self,
        index: Int,
        var dofs: List[Int],
        var element: ContinuumElement,
        var composite_points: List[Composite3DPoint],
    ):
        self.index = index
        self.dofs = dofs^
        self.element = element^
        self.composite_points = composite_points^
        self.iga_shell = None
        self.iga_trial = []
        self.multiplier_dofs = 0
        self.preserve_material_trial = False
        self.brick_excitation = []
        self.integrate_elastic_brick_force = False
        self.read_drucker_prager = False

    def evaluate(mut self, u: List[Float64], tangent: Bool, dt: Float64) -> List[Float64]:
        if self.iga_shell:
            if self.iga_shell.value().nonlinear_geometry:
                var force = self.iga_shell.value().response(u, tangent, self.element.stiffness)
                for i in range(len(force)):
                    force[i] -= self.element.body_force[i]
                return force^
            self.iga_trial = u.copy()
        if len(self.composite_points) == 0:
            if self.multiplier_dofs > 0:
                return self.lagrange_force(u)
            if self.read_drucker_prager:
                return self.element.read_drucker_prager_trial(u, tangent)
            if self.integrate_elastic_brick_force:
                return self.element.elastic_brick_resisting_force(u)
            return self.element.evaluate(u, tangent, dt)
        var force = self.element.begin_composite_trial(u)
        if tangent:
            self.element.reset_composite_stiffness()
        for p in range(len(self.composite_points)):
            ref point = self.composite_points[p]
            var index = len(point.nodes) - 1
            _ = point.evaluate(index, self.element.composite_strain(p, u), dt)
            ref result = point.nodes[index]
            self.element.assemble_composite_point(p, result.stress, result.tangent, tangent, force)
        self.element.trial_force = force.copy()
        return force^

    def lagrange_force(self, u: List[Float64]) -> List[Float64]:
        var count = len(u)
        var physical = count - self.multiplier_dofs
        var result = List[Float64](length=count, fill=0.0)
        for row in range(physical):
            for column in range(physical, count):
                result[row] += self.element.stiffness[row * count + column] * u[column]
        return result^

    def gather(self, u: List[Float64]) -> List[Float64]:
        var local: List[Float64] = []
        for d in self.dofs:
            local.append(u[d])
        return local^

    def add_force(mut self, u: List[Float64], tangent: Bool, mut force: List[Float64], dt: Float64):
        var local = self.evaluate(self.gather(u), tangent, dt)
        for a in range(len(self.dofs)):
            force[self.dofs[a]] += local[a]


@fieldwise_init
struct ContinuumBodyLoad(Copyable, Movable):
    var entry: Int
    var force: List[Float64]


@fieldwise_init
struct _ContinuumComputeContext(ImplicitlyCopyable):
    var entries: Pointer[ContinuumAssemblyEntry, MutUntrackedOrigin]
    var u: Pointer[List[Float64], ImmUntrackedOrigin]
    var tangent: Bool
    var dt: Float64


def _compute_continuum(
    ctx: _ContinuumComputeContext,
    i: Int,
    _worker: Int,
    _matrix: Pointer[Float64, MutUntrackedOrigin],
    force: Pointer[Float64, MutUntrackedOrigin],
    _scratch: Pointer[Float64, MutUntrackedOrigin],
):
    ref entry = ctx.entries[unsafe_offset=i]
    var local = entry.evaluate(entry.gather(ctx.u[]), ctx.tangent, ctx.dt)
    var values = local.unsafe_ptr()
    for a in range(entry.element.dofs):
        force[unsafe_offset=a] = values[unsafe_offset=a]


@fieldwise_init
struct _ContinuumScatterContext[S: ElementMatrixSink](ImplicitlyCopyable):
    var entries: Pointer[List[ContinuumAssemblyEntry], ImmUntrackedOrigin]
    var forces: Pointer[List[Float64], ImmUntrackedOrigin]
    var force_out: Pointer[List[Float64], MutUntrackedOrigin]
    var dense_sink: Pointer[List[List[Float64]], MutUntrackedOrigin]
    var matrix_sink: Pointer[Self.S, MutUntrackedOrigin]
    var free_offsets: Pointer[List[Int], ImmUntrackedOrigin]
    var free_pool: Pointer[List[Int], ImmUntrackedOrigin]
    var tangent: Bool


def _scatter_continuum[
    S: ElementMatrixSink, dense: Bool
](ctx: _ContinuumScatterContext[S], i: Int, _matrix_offset: Int, force_offset: Int):
    """Add entry i's force, then its stiffness, which the entry holds itself."""
    ref entry = ctx.entries[][i]
    ref force = ctx.force_out[]
    var local_force = ctx.forces[].unsafe_ptr().unsafe_offset(force_offset)
    var dofs = entry.element.dofs
    for a in range(dofs):
        force[entry.dofs[a]] += local_force[unsafe_offset=a]

    comptime if dense:
        ref K = ctx.dense_sink[]
        for a in range(dofs):
            for b in range(dofs):
                K[entry.dofs[a]][entry.dofs[b]] += entry.element.stiffness[a * dofs + b]
    else:
        if ctx.tangent:
            ctx.matrix_sink[].add_element_matrix_flat(
                entry.index,
                ctx.free_pool[],
                ctx.free_offsets[][entry.index],
                dofs,
                entry.element.stiffness,
            )


struct ContinuumAssemblyCache(Movable):
    var material_dt: Float64
    var excitation_bricks: List[Int]
    var drucker_prager_bricks: List[Int]
    var rocking_entries: List[Int]
    var nonlinear: List[Int]
    var beam_gt_entries: List[Int]
    var asd_controlled: List[Int]
    var joint2d_arms: List[Joint2DArm]
    var joint3d_arms: List[Joint3DArm]
    var accumulated_joint_deformation: List[Float64]
    var index_by_element: List[Int]
    var entries: List[ContinuumAssemblyEntry]
    var interaction_beams: List[Int]
    var pressure_surfaces: List[ContinuumBodyLoad]
    var body_load_bricks: List[ContinuumBodyLoad]
    var work: ParallelElementWork

    def __init__(out self):
        self.material_dt = 0.0
        self.excitation_bricks = []
        self.drucker_prager_bricks = []
        self.rocking_entries = []
        self.nonlinear = []
        self.beam_gt_entries = []
        self.asd_controlled = []
        self.joint2d_arms = []
        self.joint3d_arms = []
        self.accumulated_joint_deformation = []
        self.index_by_element = []
        self.entries = []
        self.interaction_beams = []
        self.pressure_surfaces = []
        self.body_load_bricks = []
        self.work = ParallelElementWork()

    def record_response(
        mut self,
        element: Int,
        response: String,
        component: Int,
        material_response: String,
        u: List[Float64],
    ) -> List[Float64]:
        var index = self.index_by_element[element]
        if index < 0:
            abort("continuum response requires a continuum element")
        ref entry = self.entries[index]
        if entry.element.inelastic_ys_beam:
            return List[Float64](length=6, fill=0.0)
        if entry.element.gradient_beam:
            return entry.element.gradient_beam.value().record(response, component)
        if entry.element.warping_beam3d:
            return entry.element.warping_beam3d.value().record(response, component)
        if entry.element.elastic_warping_beam:
            return entry.element.elastic_warping_beam.value().record(
                entry.gather(u), response, component
            )
        if entry.element.kikuchi:
            return entry.element.kikuchi.value().response(response)
        if entry.element.end_contact:
            ref force = entry.element.end_contact.value().force
            if response in ["force", "forces"]:
                return [-force[6], -force[7], -force[8]]
            return [-force[0], -force[1], -force[2], -force[3], -force[4], -force[5]]
        if entry.element.rocking and response == "basicDeformation":
            var output: List[Float64] = [entry.element.rocking.value().rotation]
            if len(entry.dofs) == 12:
                output.resize(3, 0)
            return output^
        if entry.element.interaction:
            ref beam = entry.element.interaction.value()
            if response == "localForce":
                var local = beam.local(beam.force)
                local[0] = -local[0]
                local[4] = -local[4]
                return local^
            if response == "basicDeformation":
                return beam.local(entry.gather(u))
            if component < 1 or component > len(beam.sections):
                return []
            ref section = beam.sections[component - 1]
            if response == "sectionForce":
                return [section.force[0], section.force[1], section.force[2]]
            elif response == "sectionDeformation":
                return [section.strain[0], section.strain[1], section.strain[2]]
            elif response == "forceAndDeformation":
                return [
                    section.strain[0],
                    section.strain[1],
                    section.strain[2],
                    section.force[0],
                    section.force[1],
                    section.force[2],
                ]
            var fields: List[String] = [
                "sigmaY",
                "tau",
                "alpha",
                "iter",
                "eX",
                "eY",
                "e1",
                "e2",
                "sX",
                "sY",
                "s1",
                "s2",
            ]
            for j in range(len(fields)):
                if fields[j] == response:
                    var values = List[Float64]()
                    for strip in section.strips:
                        values.append(strip.outputs[j])
                    return values^
        if entry.element.overlay and response == "axialForce":
            return [entry.element.overlay.value().axial_force()]
        if entry.element.beam_column_joint:
            return entry.element.beam_column_joint.value().record(
                response, component, material_response, self.accumulated_joint_deformation
            )
        if entry.element.joint3d:
            return entry.element.joint3d.value().record(response, entry.gather(u))
        if entry.element.inno3d:
            return entry.element.inno3d.value().record(response, component, material_response)
        if entry.element.rocking_bc:
            return entry.element.rocking_bc.value().record(response)
        if entry.element.beam_gt:
            return entry.element.beam_gt.value().record(response)
        if entry.element.wheel_rail:
            return entry.element.wheel_rail.value().record(response)
        if entry.element.joint2d:
            return entry.element.joint2d.value().record(
                response, component, material_response, entry.gather(u)
            )
        if response == "simplifiedJ2":
            return entry.element.record_simplified_j2(material_response, component)
        if response == "capPlasticity":
            if not entry.element.cap_plasticity or not 0 <= component < len(
                entry.element.cap_plasticity_points
            ):
                abort("CapPlasticity recorder requires a CapPlasticity integration point")
            ref point = entry.element.cap_plasticity_points[component]
            if material_response == "k":
                return [point.k]
            var values: List[Float64] = []
            if material_response in ["tangent", "Tangent"]:
                for i in range(36):
                    values.append(point.tangent[i])
                return values^
            var plastic = material_response in ["plasticStrain", "plasticStrains"]
            for i in range(6):
                values.append(point.plastic[i] if plastic else point.stress[i])
            if not plastic:
                values.append(point.k)
            return values^
        if response.startswith("zeroLengthND "):
            return entry.element.record_zero_length_nd(
                String(response[byte=13:]), component, entry.gather(u)
            )
        if response == "material":
            return entry.element.record_point_material(
                material_response, component, entry.gather(u)
            )
        abort("continuum response is unsupported for this element")

    def prepare(
        mut self,
        indices: List[Int],
        elements: List[ElementInput],
        nodes: List[NodeInput],
        materials: List[MaterialInput],
        sections: List[SectionInput],
        shell_layers: List[ShellLayerInput],
        fibers: List[FiberInput],
        node_offsets: List[Int],
        node_pool: List[Int],
        dof_offsets: List[Int],
        dof_pool: List[Int],
        pimy: List[PressureIndependMultiYieldDef],
        pdmy: List[PressureDependMultiYieldDef],
        uniaxial_defs: List[UniMaterialDef],
        uniaxial_def_by_id: List[Int],
        interaction_sections: Dict[Int, InteractionSection],
        fiber_section_defs: List[FiberSection2dDef],
        fiber_section_index_by_id: List[Int],
        fiber_section3d_defs: List[FiberSection3dDef],
        fiber_section3d_index_by_id: List[Int],
    ) raises:
        if len(indices) == 0:
            return
        self.index_by_element.resize(len(elements), -1)
        var max_dofs = 0
        for i in indices:
            ref elem = elements[i]
            var coords: List[ContinuumVector] = []
            for a in range(node_offsets[i], node_offsets[i + 1]):
                ref node = nodes[node_pool[a]]
                coords.append(ContinuumVector(node.x, node.y, node.z, 0.0))
            var dofs: List[Int] = []
            for a in range(dof_offsets[i], dof_offsets[i + 1]):
                dofs.append(dof_pool[a])
            if elem.interface_stiffness:
                var solid = prepare_massless_link(elem.dof_count)
                solid.stiffness = elem.interface_stiffness.value().copy()
                self.index_by_element[i] = len(self.entries)
                max_dofs = max(max_dofs, elem.dof_count)
                var entry = ContinuumAssemblyEntry(i, dofs^, solid^, [])
                if elem.type == "EmbeddedBeamInterfaceL":
                    # The element lists a six-DOF multiplier after each six-DOF beam node group.
                    for a in range(node_offsets[i], node_offsets[i + 1]):
                        if nodes[node_pool[a]].ndf == 6:
                            entry.multiplier_dofs += 3
                self.entries.append(entry^)
                continue
            if elem.iga_shell:
                var shell = elem.iga_shell.value().copy()
                var solid = prepare_massless_link(elem.dof_count)
                shell.stiffness([], solid.stiffness)
                shell.mass_and_gravity(solid.mass, solid.body_force)
                self.index_by_element[i] = len(self.entries)
                self.nonlinear.append(len(self.entries))
                max_dofs = max(max_dofs, elem.dof_count)
                var entry = ContinuumAssemblyEntry(i, dofs^, solid^, [])
                entry.iga_shell = shell^
                self.entries.append(entry^)
                continue
            if elem.adapter:
                ref props = elem.adapter.value()
                var solid = prepare_massless_link(elem.dof_count)
                if len(props.mass):
                    solid.mass.resize(elem.dof_count * elem.dof_count, 0.0)
                var width = len(props.directions)
                for j in range(width):
                    for k in range(width):
                        var index = props.directions[j] * elem.dof_count + props.directions[k]
                        if len(props.stiffness):
                            solid.stiffness[index] += props.stiffness[j * width + k]
                        if len(props.mass):
                            solid.mass[index] += props.mass[j * width + k]
                self.index_by_element[i] = len(self.entries)
                max_dofs = max(max_dofs, elem.dof_count)
                self.entries.append(ContinuumAssemblyEntry(i, dofs^, solid^, []))
                continue
            if elem.type in ["Quad4FiberOverlay", "Brick8FiberOverlay"]:
                var solid = prepare_fiber_overlay(
                    coords,
                    elem.overlay_betas,
                    elem.area,
                    uniaxial_defs[uniaxial_def_by_id[elem.material]],
                )
                self.index_by_element[i] = len(self.entries)
                self.nonlinear.append(len(self.entries))
                max_dofs = max(max_dofs, elem.dof_count)
                self.entries.append(ContinuumAssemblyEntry(i, dofs^, solid^, []))
                continue
            if elem.end_contact:
                ref props = elem.end_contact.value()
                ref reference = nodes[props.reference_node]
                var solid = prepare_massless_link(elem.dof_count)
                var contact = BeamEndContact(
                    props, coords[0], EndPoint(reference.x, reference.y, reference.z, 0), coords[1]
                )
                _ = contact.update(
                    List[Float64](length=elem.dof_count, fill=0), True, solid.stiffness
                )
                solid.end_contact = contact^
                self.index_by_element[i] = len(self.entries)
                self.nonlinear.append(len(self.entries))
                max_dofs = max(max_dofs, elem.dof_count)
                self.entries.append(ContinuumAssemblyEntry(i, dofs^, solid^, []))
                continue
            if elem.pfem:
                var solid = prepare_massless_link(elem.dof_count)
                var x = SIMD[DType.float64, 4](coords[0][0], coords[2][0], coords[4][0], 0.0)
                var y = SIMD[DType.float64, 4](coords[0][1], coords[2][1], coords[4][1], 0.0)
                var z = SIMD[DType.float64, 4](0.0)
                if elem.type == "PFEMElement3DBubble":
                    x[3] = coords[6][0]
                    y[3] = coords[6][1]
                    z = SIMD[DType.float64, 4](
                        coords[0][2], coords[2][2], coords[4][2], coords[6][2]
                    )
                solid.pfem = PFEMTriangle(elem.pfem.value(), x, y, elem.dof_count, z)
                self.index_by_element[i] = len(self.entries)
                self.nonlinear.append(len(self.entries))
                max_dofs = max(max_dofs, elem.dof_count)
                self.entries.append(ContinuumAssemblyEntry(i, dofs^, solid^, []))
                continue
            if elem.inelastic_ys_beam:
                var beam = InelasticYSBeam2d(
                    elem.inelastic_ys_beam.value(),
                    coords[1][0] - coords[0][0],
                    coords[1][1] - coords[0][1],
                )
                var solid = prepare_massless_link(6)
                _ = beam.evaluate(List[Float64](length=6, fill=0.0), True, solid.stiffness)
                solid.inelastic_ys_beam = beam^
                self.index_by_element[i] = len(self.entries)
                self.nonlinear.append(len(self.entries))
                max_dofs = max(max_dofs, 6)
                self.entries.append(ContinuumAssemblyEntry(i, dofs^, solid^, []))
                continue
            if elem.gradient_beam:
                var sections2d: List[FiberSection2dDef] = []
                var sections3d: List[FiberSection3dDef] = []
                var torsion: List[Float64] = []
                for id in elem.gradient_sections:
                    if elem.dof_count == 6:
                        sections2d.append(fiber_section_defs[fiber_section_index_by_id[id]].copy())
                    else:
                        sections3d.append(
                            fiber_section3d_defs[fiber_section3d_index_by_id[id]].copy()
                        )
                        torsion.append(sections[id].G * sections[id].J)
                var xis: List[Float64] = []
                var weights: List[Float64] = []
                beam_integration_rule(elem.integration, elem.num_int_pts, xis, weights)
                var delta = coords[1] - coords[0]
                var beam = GradientBeam(
                    sections2d^,
                    sections3d^,
                    torsion^,
                    delta[0],
                    delta[1],
                    delta[2],
                    SIMD[DType.float64, 4](
                        elem.geom_vecxz_1, elem.geom_vecxz_2, elem.geom_vecxz_3, 0.0
                    ),
                    xis^,
                    weights^,
                    elem.gradient_beam.value(),
                )
                var solid = prepare_massless_link(elem.dof_count)
                _ = beam.evaluate(
                    List[Float64](length=elem.dof_count, fill=0.0), True, solid.stiffness
                )
                solid.gradient_beam = beam^
                self.index_by_element[i] = len(self.entries)
                self.nonlinear.append(len(self.entries))
                max_dofs = max(max_dofs, elem.dof_count)
                self.entries.append(ContinuumAssemblyEntry(i, dofs^, solid^, []))
                continue
            if elem.type in ["elasticBeamColumnWarping", "dispBeamColumnWarping"]:
                ref section = sections[elem.section]
                var chord = coords[1] - coords[0]
                var length = sqrt((chord * chord).reduce_add())
                if length == 0.0:
                    abort(elem.type + " has zero length")
                var x = chord / length
                var (yx, yy, yz, zx, zy, zz) = _beam3d_local_axes_from_vecxz(
                    x[0],
                    x[1],
                    x[2],
                    elem.has_geom_vecxz,
                    elem.geom_vecxz_1,
                    elem.geom_vecxz_2,
                    elem.geom_vecxz_3,
                )
                var axes = StaticTuple[Float64, 9](x[0], x[1], x[2], yx, yy, yz, zx, zy, zz)
                var points: List[WarpingFiberSection] = []
                var xis: List[Float64] = []
                var weights: List[Float64] = []
                var elastic = WarpingMatrix(fill=0.0)
                if elem.type == "elasticBeamColumnWarping":
                    var gj = section.G * section.J
                    if gj == 0.0:
                        gj = 1.0e10
                    elastic = elastic_warping_stiffness(
                        length,
                        section.E * section.A,
                        section.E * section.Iy,
                        section.E * section.Iz,
                        gj,
                        elem.warping_constant,
                    )
                else:
                    var section_points: List[WarpingFiberPoint] = []
                    for j in range(
                        section.fiber_offset, section.fiber_offset + section.fiber_count
                    ):
                        ref fiber = fibers[j]
                        var material = uniaxial_def_by_id[fiber.material]
                        if material < 0:
                            abort("FiberWarping requires uniaxial materials")
                        section_points.append(
                            WarpingFiberPoint(
                                fiber.y,
                                fiber.z,
                                fiber.sectorial,
                                fiber.area,
                                uniaxial_defs[material],
                            )
                        )
                    var torsion = UniMaterialDef(
                        UniMaterialTypeTag.Elastic, section.G * section.J, 0.0, 0.0, 0.0
                    )
                    if section.torsion_material >= 0:
                        var material = uniaxial_def_by_id[section.torsion_material]
                        if material < 0:
                            abort("FiberWarping requires a uniaxial torsion material")
                        torsion = uniaxial_defs[material].copy()
                    var point = WarpingFiberSection(section_points^, torsion)
                    for _ in range(elem.num_int_pts):
                        points.append(point.copy())
                    beam_integration_rule(elem.integration, elem.num_int_pts, xis, weights)
                var beam = WarpingBeam3d(axes, length, elastic, points^, xis, weights^)
                var solid = prepare_massless_link(14)
                _ = beam.evaluate(List[Float64](length=14, fill=0.0), True, solid.stiffness)
                solid.warping_beam3d = beam^
                self.index_by_element[i] = len(self.entries)
                self.nonlinear.append(len(self.entries))
                max_dofs = max(max_dofs, 14)
                self.entries.append(ContinuumAssemblyEntry(i, dofs^, solid^, []))
                continue
            if elem.type in ["elasticForceBeamColumnWarping", "forceBeamColumnWarping"]:
                ref sec = sections[elem.section]
                var nd_section: Optional[NDFiberSection] = None
                var ea = sec.E * sec.A
                var ei = sec.E * sec.I
                var ga = sec.shear_rigidity_y
                var gb = sec.G * sec.warping_b
                var gc = sec.G * sec.warping_c
                var ej = sec.E * sec.J
                if sec.nd_fiber_warping:
                    ref definition = fiber_section_defs[fiber_section_index_by_id[elem.section]]
                    ref k = definition.nd_section.value().initial_tangent
                    ea = k[0]
                    ei = k[7]
                    ga = k[14]
                    gb = k[15]
                    gc = k[21]
                    ej = k[28]
                    nd_section = definition.nd_section.value().copy()
                var beam = ElasticWarpingBeam2d(
                    coords[1][0] - coords[0][0],
                    coords[1][1] - coords[0][1],
                    ea,
                    ei,
                    ga,
                    gb,
                    gc,
                    ej,
                    elem.integration,
                    elem.num_int_pts,
                    nd_section^,
                )
                var solid = prepare_massless_link(8)
                _ = beam.evaluate(List[Float64](length=8, fill=0.0), True, solid.stiffness)
                solid.elastic_warping_beam = beam^
                self.index_by_element[i] = len(self.entries)
                self.nonlinear.append(len(self.entries))
                max_dofs = max(max_dofs, 8)
                self.entries.append(ContinuumAssemblyEntry(i, dofs^, solid^, []))
                continue
            if elem.kikuchi:
                var options = elem.kikuchi.value()
                var chord = coords[1] - coords[0]
                if options.height < 0.0:
                    options.height = sqrt((chord * chord).reduce_add())
                var bearing = KikuchiBearing(
                    options,
                    uniaxial_defs[uniaxial_def_by_id[elem.material]],
                    uniaxial_defs[uniaxial_def_by_id[elem.material_1]],
                )
                bearing.axes = link_orientation_matrix(
                    3,
                    coords[0][0],
                    coords[0][1],
                    coords[0][2],
                    coords[1][0],
                    coords[1][1],
                    coords[1][2],
                    elem.has_orient_x,
                    elem.orient_x_1,
                    elem.orient_x_2,
                    elem.orient_x_3,
                    elem.has_orient_y,
                    elem.orient_y_1,
                    elem.orient_y_2,
                    elem.orient_y_3,
                    True,
                )
                var solid = prepare_massless_link(elem.dof_count)
                for d in [0, 1, 2, 6, 7, 8]:
                    solid.lumped_mass[d] = 0.5 * elem.rho
                _ = bearing.evaluate_global(
                    List[Float64](length=12, fill=0.0),
                    True,
                    solid.stiffness,
                )
                solid.kikuchi = bearing^
                self.index_by_element[i] = len(self.entries)
                self.nonlinear.append(len(self.entries))
                max_dofs = max(max_dofs, elem.dof_count)
                self.entries.append(ContinuumAssemblyEntry(i, dofs^, solid^, []))
                continue
            if elem.rocking:
                var solid = prepare_massless_link(elem.dof_count)
                var rocking = ZeroLengthRocking(elem.rocking.value())
                _ = rocking.evaluate(
                    List[Float64](length=elem.dof_count, fill=0), True, solid.stiffness
                )
                solid.rocking = rocking^
                self.index_by_element[i] = len(self.entries)
                self.nonlinear.append(len(self.entries))
                max_dofs = max(max_dofs, elem.dof_count)
                self.entries.append(ContinuumAssemblyEntry(i, dofs^, solid^, []))
                continue
            if elem.type == "dispBeamColumnInt":
                var points = List[InteractionSection]()
                for tag in elem.interaction_sections:
                    points.append(interaction_sections[tag].copy())
                var beam = InteractionBeam(
                    coords[1][0] - coords[0][0] + elem.interaction_offset[0],
                    coords[1][1] - coords[0][1] + elem.interaction_offset[1],
                    elem.interaction_rotation_center,
                    points^,
                )
                var solid = prepare_massless_link(6)
                for d in [0, 1, 3, 4]:
                    solid.lumped_mass[d] = 0.5 * elem.rho * beam.length
                _ = beam.evaluate(List[Float64](length=6, fill=0), True, solid.stiffness)
                self.interaction_beams.append(len(self.entries))
                solid.interaction = beam^
                self.index_by_element[i] = len(self.entries)
                self.nonlinear.append(len(self.entries))
                max_dofs = max(max_dofs, elem.dof_count)
                self.entries.append(ContinuumAssemblyEntry(i, dofs^, solid^, []))
                continue
            if elem.tubular_joint or elem.type == "InertiaTruss":
                var solid = prepare_massless_link(elem.dof_count)
                if elem.tubular_joint:
                    solid.stiffness = elem.tubular_joint.value().stiffness(
                        coords[1][0] - coords[0][0], coords[1][1] - coords[0][1]
                    )
                self.index_by_element[i] = len(self.entries)
                max_dofs = max(max_dofs, elem.dof_count)
                self.entries.append(ContinuumAssemblyEntry(i, dofs^, solid^, []))
                continue
            if elem.type == "MEFI":
                var membranes: List[MembraneSection] = []
                for tag in elem.mefi_sections:
                    membranes.append(
                        make_membrane_section(
                            sections[tag],
                            shell_layers,
                            materials,
                            uniaxial_defs,
                            uniaxial_def_by_id,
                        )
                    )
                var solid = prepare_mefi(coords, elem.mefi_widths, membranes)
                self.index_by_element[i] = len(self.entries)
                self.nonlinear.append(len(self.entries))
                max_dofs = max(max_dofs, elem.dof_count)
                self.entries.append(ContinuumAssemblyEntry(i, dofs^, solid^, []))
                continue
            if elem.type in ["SurfaceLoad", "TriSurfaceLoad"]:
                var solid = prepare_surface_pressure(
                    coords, elem.dof_count // elem.node_count, elem.quad_pressure, elem.quad_density
                )
                self.index_by_element[i] = len(self.entries)
                self.pressure_surfaces.append(
                    ContinuumBodyLoad(len(self.entries), solid.body_force.copy())
                )
                max_dofs = max(max_dofs, elem.dof_count)
                self.entries.append(ContinuumAssemblyEntry(i, dofs^, solid^, []))
                continue
            if elem.type == "Joint3D":
                for arm in range(6):
                    var rotation = 5 if arm < 2 else (1 if arm < 4 else 3)
                    var translation = 3 if arm < 2 else (5 if arm < 4 else 1)
                    self.joint3d_arms.append(
                        Joint3DArm(
                            dofs[6 * arm],
                            dofs[36],
                            dofs[6 * rotation],
                            dofs[6 * translation],
                            coords[arm] - coords[6],
                            coords[rotation] - coords[6],
                            coords[translation] - coords[6],
                            elem.joint_large_displacement,
                        )
                    )
                var springs: List[Joint2DSpring] = []
                for i in range(3):
                    springs.append(
                        Joint2DSpring(
                            42 + i,
                            0,
                            uniaxial_defs[uniaxial_def_by_id[elem.joint_materials[i]]],
                            None,
                        )
                    )
                var solid = prepare_massless_link(elem.dof_count)
                var joint = Joint3D(
                    springs^,
                    coords[1] - coords[0],
                    coords[3] - coords[2],
                    coords[5] - coords[4],
                )
                _ = joint.evaluate(List[Float64](length=45, fill=0.0), True, solid.stiffness)
                solid.joint3d = joint^
                self.index_by_element[i] = len(self.entries)
                self.nonlinear.append(len(self.entries))
                max_dofs = max(max_dofs, elem.dof_count)
                self.entries.append(ContinuumAssemblyEntry(i, dofs^, solid^, []))
                continue
            if elem.type == "Inno3DPnPJoint":
                var springs: List[Joint2DSpring] = []
                for n in range(32):
                    springs.append(
                        Joint2DSpring(
                            0,
                            0,
                            uniaxial_defs[uniaxial_def_by_id[elem.joint_materials[n]]],
                            None,
                        )
                    )
                var solid = prepare_massless_link(elem.dof_count)
                var joint = Inno3DJoint(springs^, coords)
                _ = joint.evaluate(List[Float64](length=30, fill=0.0), True, solid.stiffness)
                solid.inno3d = joint^
                self.index_by_element[i] = len(self.entries)
                self.nonlinear.append(len(self.entries))
                max_dofs = max(max_dofs, elem.dof_count)
                self.entries.append(ContinuumAssemblyEntry(i, dofs^, solid^, []))
                continue
            if elem.rocking_bc:
                var solid = prepare_massless_link(6)
                var rocking = RockingBC(
                    elem.rocking_bc.value(),
                    coords[1][0] - coords[0][0],
                    coords[1][1] - coords[0][1],
                )
                rocking.write_initial_tangent(solid.stiffness)
                solid.rocking_bc = rocking^
                self.rocking_entries.append(len(self.entries))
                self.index_by_element[i] = len(self.entries)
                self.nonlinear.append(len(self.entries))
                max_dofs = max(max_dofs, 6)
                self.entries.append(ContinuumAssemblyEntry(i, dofs^, solid^, []))
                continue
            if elem.beam_gt:
                var chord = coords[1] - coords[0]
                var beam = BeamGT(
                    elem.beam_gt.value(),
                    chord[0],
                    chord[1],
                    uniaxial_defs[uniaxial_def_by_id[elem.material_1]],
                    uniaxial_defs[uniaxial_def_by_id[elem.material_2]],
                    uniaxial_defs[uniaxial_def_by_id[elem.material_3]],
                )
                var solid = prepare_massless_link(6)
                beam.write_tangent(True, solid.stiffness)
                solid.beam_gt = beam^
                self.index_by_element[i] = len(self.entries)
                self.beam_gt_entries.append(len(self.entries))
                self.nonlinear.append(len(self.entries))
                max_dofs = max(max_dofs, 6)
                self.entries.append(ContinuumAssemblyEntry(i, dofs^, solid^, []))
                continue
            if elem.wheel_rail:
                var rail_x: List[Float64] = []
                var rail_y: List[Float64] = []
                for j in range(1, elem.node_count):
                    rail_x.append(coords[j][0])
                    rail_y.append(coords[j][1])
                var solid = prepare_massless_link(elem.dof_count)
                var rail = WheelRail(elem.wheel_rail.value(), rail_x^, rail_y)
                solid.wheel_rail = rail^
                self.index_by_element[i] = len(self.entries)
                self.nonlinear.append(len(self.entries))
                max_dofs = max(max_dofs, elem.dof_count)
                self.entries.append(ContinuumAssemblyEntry(i, dofs^, solid^, []))
                continue
            if elem.type == "Joint2D":
                var springs: List[Joint2DSpring] = []
                for j in range(4):
                    var tag = elem.joint_materials[j]
                    self.joint2d_arms.append(
                        Joint2DArm(
                            dofs[3 * j],
                            dofs[12],
                            coords[j][0] - coords[4][0],
                            coords[j][1] - coords[4][1],
                            elem.joint_large_displacement,
                            tag < 0,
                        )
                    )
                    if tag >= 0:
                        var retained = 17 if j % 2 == 0 else 14
                        springs.append(
                            Joint2DSpring(
                                3 * j + 2,
                                retained,
                                uniaxial_defs[uniaxial_def_by_id[tag]],
                                elem.joint_damage[j].copy() if len(elem.joint_damage) > j else None,
                            )
                        )
                springs.append(
                    Joint2DSpring(
                        17,
                        14,
                        uniaxial_defs[uniaxial_def_by_id[elem.joint_materials[4]]],
                        elem.joint_damage[4].copy() if len(elem.joint_damage) > 4 else None,
                    )
                )
                self.index_by_element[i] = len(self.entries)
                self.nonlinear.append(len(self.entries))
                max_dofs = max(max_dofs, elem.dof_count)
                var solid = prepare_joint2d_element(
                    elem.dof_count,
                    Joint2D(
                        springs^,
                        coords[2][0] - coords[0][0],
                        coords[2][1] - coords[0][1],
                        coords[3][0] - coords[1][0],
                        coords[3][1] - coords[1][1],
                    ),
                )
                self.entries.append(ContinuumAssemblyEntry(i, dofs^, solid^, []))
                continue
            if elem.type == "beamColumnJoint":
                var joint_nodes: List[NodeInput] = []
                for a in range(node_offsets[i], node_offsets[i + 1]):
                    joint_nodes.append(nodes[node_pool[a]])
                var definitions: List[UniMaterialDef] = []
                for j in range(len(elem.joint_materials)):
                    definitions.append(
                        uniaxial_defs[uniaxial_def_by_id[elem.joint_materials[j]]].copy()
                    )
                var joint = BeamColumnJoint(
                    joint_nodes,
                    elem.dof_count // 4,
                    elem.joint_height_factor,
                    elem.joint_width_factor,
                    definitions^,
                )
                self.index_by_element[i] = len(self.entries)
                self.nonlinear.append(len(self.entries))
                max_dofs = max(max_dofs, elem.dof_count)
                self.entries.append(
                    ContinuumAssemblyEntry(
                        i, dofs^, prepare_joint_element(elem.dof_count, joint^), []
                    )
                )
                continue
            self.index_by_element[i] = len(self.entries)
            var solid: ContinuumElement
            var composite_points: List[Composite3DPoint] = []
            var controls_asd = False
            var body: ContinuumVector
            var chain = initial_nd_chain(elem.material, materials)
            if materials[chain[0]].composite_3d:
                var point = Composite3DPoint()
                var root_index = _build_composite3d(
                    elem,
                    chain[0],
                    coords,
                    materials,
                    pimy,
                    pdmy,
                    uniaxial_defs,
                    uniaxial_def_by_id,
                    0,
                    point,
                )
                ref root = point.nodes[root_index]
                var density = elem.quad_density if elem.quad_density != 0.0 else root.density
                body = ContinuumVector(
                    elem.quad_body_x, elem.quad_body_y, elem.continuum_body_z, 0.0
                )
                if elem.type == "20NodeBrick":
                    body *= density
                if len(elem.interface_material_points):
                    solid = prepare_interface_material(
                        elem.dof_count, elem.interface_material_points, root.initial, None
                    )
                else:
                    solid = prepare_continuum(
                        elem.type,
                        coords,
                        elem.thickness,
                        density,
                        body,
                        elem.quad_pressure,
                        continuum_plane_tangent(root.initial) if elem.formulation
                        == "PlaneStress" else root.initial.copy(),
                        None,
                        True,
                    )
                composite_points.resize(len(solid.strains), point)
                if len(chain[1]) > 0:
                    solid.set_initial_nd(chain[1], False)
            else:
                var prepared = _prepare_material_continuum(
                    elem,
                    coords,
                    materials,
                    pimy,
                    pdmy,
                    uniaxial_defs,
                    uniaxial_def_by_id,
                )
                solid = prepared[0].copy()
                controls_asd = prepared[1]
                body = prepared[2]
            if controls_asd:
                self.asd_controlled.append(len(self.entries))
            if len(composite_points) > 0 or solid.is_nonlinear():
                self.nonlinear.append(len(self.entries))
            if elem.type == "20NodeBrick" and (body[0] != 0 or body[1] != 0 or body[2] != 0):
                self.body_load_bricks.append(
                    ContinuumBodyLoad(len(self.entries), solid.body_force.copy())
                )
            max_dofs = max(max_dofs, solid.dofs)
            var entry = ContinuumAssemblyEntry(i, dofs^, solid^, composite_points^)
            entry.preserve_material_trial = len(elem.interface_material_points) > 0
            if (
                elem.type == "stdBrick"
                and entry.element.drucker_prager
                and not entry.element.initial_nd_offsets
            ):
                self.drucker_prager_bricks.append(len(self.entries))
            if elem.type == "stdBrick":
                self.excitation_bricks.append(len(self.entries))
            entry.integrate_elastic_brick_force = (
                elem.type == "stdBrick" and not entry.element.is_nonlinear()
            )
            self.entries.append(entry^)

        self.work = ParallelElementWork(
            min(assembly_batch_capacity(CONTINUUM_BATCH_SIZE, max_dofs), len(indices)),
            0,
            max_dofs,
            0,
            positive_hint["STRUT_CONTINUUM_MIN_WORK", 1 << 30](CONTINUUM_MINIMUM_WORK),
        )
        self.work.plan.cumulative.reserve(len(indices) + 1)
        for i in range(len(self.entries)):
            ref solid = self.entries[i].element
            var matrix_entries = solid.dofs * solid.dofs
            var work = matrix_entries
            if len(self.entries[i].composite_points) > 0 or solid.is_nonlinear():
                work += CONTINUUM_NONLINEAR_POINT_WORK * len(solid.strains) * matrix_entries
            self.work.plan.append(work)
        self.work.finish_plan()

    def use_drucker_prager_trial(mut self, reuse: Bool):
        for i in self.drucker_prager_bricks:
            self.entries[i].read_drucker_prager = reuse

    def use_committed_rocking_tangent(mut self, reuse: Bool):
        for i in self.rocking_entries:
            self.entries[i].element.rocking_bc.value().use_committed_tangent = reuse

    def reuse_committed_rocking_at_driver_start(mut self, u: List[Float64]):
        for i in self.rocking_entries:
            ref entry = self.entries[i]
            ref rocking = entry.element.rocking_bc.value()
            if (
                rocking.transient_commits > 0
                and rocking.trial_time == rocking.committed_time
                and len(entry.dofs) == len(rocking.committed_global_displacement)
            ):
                var matches = True
                for j in range(len(entry.dofs)):
                    matches = (
                        matches and u[entry.dofs[j]] == rocking.committed_global_displacement[j]
                    )
                rocking.use_committed_tangent = matches

    def set_rocking_time(mut self, time: Float64):
        for i in self.rocking_entries:
            self.entries[i].element.rocking_bc.value().trial_time = time

    def set_rocking_dynamic(mut self, dynamic: Bool):
        for i in self.rocking_entries:
            self.entries[i].element.rocking_bc.value().dynamic = dynamic

    def set_rocking_trial_motion(mut self, velocity: List[Float64], acceleration: List[Float64]):
        for i in self.rocking_entries:
            ref entry = self.entries[i]
            var velocity_norm_squared = 0.0
            var acceleration_norm_squared = 0.0
            for dof in entry.dofs:
                velocity_norm_squared += velocity[dof] * velocity[dof]
                acceleration_norm_squared += acceleration[dof] * acceleration[dof]
            entry.element.rocking_bc.value().dynamic = (
                velocity_norm_squared != 0.0 or acceleration_norm_squared != 0.0
            )

    def set_rocking_damping(
        mut self, beta: Float64, rayleigh: RayleighInput, elements: List[ElementInput]
    ):
        for i in self.rocking_entries:
            ref entry = self.entries[i]
            ref rocking = entry.element.rocking_bc.value()
            rocking.stiffness_damping = beta
            for override in rayleigh.element_factors:
                if override.tag == elements[entry.index].id:
                    rocking.stiffness_damping = override.factors[1]
                    break

    def asd_update_failed(self) -> Bool:
        for i in self.rocking_entries:
            if self.entries[i].element.rocking_bc.value().failed:
                return True
        for i in self.asd_controlled:
            if self.entries[i].element.asd_update_failed():
                return True
        return False

    def apply_element_loads(
        mut self,
        loads: List[ElementLoadInput],
        offsets: List[Int],
        pool: List[Int],
    ):
        for index in self.interaction_beams:
            ref entry = self.entries[index]
            ref beam = entry.element.interaction.value()
            var e = entry.index
            for d in range(6):
                beam.fixed_end[d] = 0
            if e + 1 >= len(offsets):
                continue
            for j in range(offsets[e], offsets[e + 1]):
                ref load = loads[pool[j]]
                if load.type == "beamUniform":
                    var shear = beam.length * load.wy
                    beam.add_fixed_end(beam.length * load.wx, shear, beam.length * shear / 12, 0.5)
                elif load.type == "beamPoint":
                    var x = load.x
                    var r = beam.rotation_center
                    var moment = beam.length * load.py * x * (1 - x) * (1 - r - x + 2 * x * r)
                    beam.add_fixed_end(load.px, load.py, moment, x)
        for i in range(len(self.pressure_surfaces)):
            ref pressure = self.pressure_surfaces[i]
            ref entry = self.entries[pressure.entry]
            var e = entry.index
            if e + 1 >= len(offsets) or offsets[e] == offsets[e + 1]:
                continue
            # OpenSees retains the most recently applied load factor across zeroLoad.
            var factor = loads[pool[offsets[e + 1] - 1]].wx
            for d in range(len(pressure.force)):
                entry.element.body_force[d] = factor * pressure.force[d]
        for i in range(len(self.body_load_bricks)):
            ref brick = self.body_load_bricks[i]
            ref entry = self.entries[brick.entry]
            var e = entry.index
            var factors = ContinuumVector(1.0)
            if e + 1 < len(offsets) and offsets[e] < offsets[e + 1]:
                factors = ContinuumVector(0.0)
                for j in range(offsets[e], offsets[e + 1]):
                    ref load = loads[pool[j]]
                    factors += ContinuumVector(load.wx, load.wy, load.wz, 0.0)
            for d in range(len(brick.force)):
                entry.element.body_force[d] = factors[d % 3] * brick.force[d]

    def sync_pfem_node_state(mut self, u: List[Float64], velocity: List[Float64]):
        for i in range(len(self.entries)):
            ref entry = self.entries[i]
            if entry.element.pfem:
                var local_u = entry.gather(u)
                var local_v = entry.gather(velocity)
                ref pfem = entry.element.pfem.value()
                pfem.u = local_u^
                pfem.v = local_v^
                pfem.revert()

    def commit(mut self, velocity: List[Float64] = []):
        for i in self.nonlinear:
            ref entry = self.entries[i]
            if entry.element.rocking:
                var ndf = len(entry.dofs) // 2
                var rate = (
                    velocity[entry.dofs[ndf + 2]]
                    - velocity[entry.dofs[2]] if len(velocity) else 0.0
                )
                entry.element.rocking.value().commit(rate)
            if entry.iga_shell and len(entry.iga_trial):
                # OpenSees uses the last committed geometry in linear KLShell mode.
                entry.iga_shell.value().stiffness(entry.iga_trial, entry.element.stiffness)
                entry.iga_trial.clear()
            if entry.preserve_material_trial:
                continue
            entry.element.commit()
            for p in range(len(entry.composite_points)):
                entry.composite_points[p].commit()

    def update_beam_gt(mut self, displacement: List[Float64]):
        for i in self.beam_gt_entries:
            ref entry = self.entries[i]
            var local = entry.gather(displacement)
            entry.element.beam_gt.value().update(local)

    def revert_trial(mut self):
        for i in self.nonlinear:
            ref entry = self.entries[i]
            if entry.preserve_material_trial:
                continue
            entry.iga_trial.clear()
            entry.element.revert_trial()
            for p in range(len(entry.composite_points)):
                entry.composite_points[p].revert()

    def replace_pdmy03_definition(mut self, material: Int, definition: PressureDependMultiYieldDef):
        for i in self.nonlinear:
            ref soil = self.entries[i].element.soil
            if soil and soil.value().material == material and soil.value().pdmy:
                soil.value().pdmy = definition.copy()

    def rebuild_pdmy03_points(mut self, element: Int, material: Int, point: Int):
        if self.contains(element):
            ref candidate = self.entries[self.index_by_element[element]].element.soil
            if candidate and candidate.value().material == material and candidate.value().pdmy:
                ref soil = candidate.value()
                ref definition = soil.pdmy.value()
                for i in range(len(soil.dependent)):
                    if point < 0 or point == i:
                        soil.dependent[i].rebuild_03_surfaces(definition)

    def matching_manzari(self, element: Int, material: Int) -> Bool:
        if self.contains(element):
            ref soil = self.entries[self.index_by_element[element]].element.soil
            return soil and soil.value().manzari_definition and soil.value().material == material
        return False

    def broadcast_manzari_stage(mut self, stage: Int, memory: Bool):
        for i in self.nonlinear:
            ref soil = self.entries[i].element.soil
            if (
                soil
                and soil.value().manzari_definition
                and (Bool(soil.value().manzari_definition.value().memory) == memory)
            ):
                soil.value().stage = stage

    def apply_manzari_parameter(
        mut self, element: Int, material: Int, point: Int, name: String, value: Float64
    ):
        if not self.matching_manzari(element, material):
            return
        ref soil = self.entries[self.index_by_element[element]].element.soil.value()
        for i in range(len(soil.manzari)):
            if point < 0 or point == i:
                if name == "stage":
                    soil.manzari[i].elastic_to_plastic()
                else:
                    manzari_parameter(soil.manzari[i], name, value)

    def has_pm4sand_material(self, material: Int) -> Bool:
        for i in self.nonlinear:
            ref soil = self.entries[i].element.soil
            if soil and soil.value().pm4sand_definition and soil.value().material == material:
                return True
        return False

    def stress_density_material(self, element: Int) -> Int:
        if self.contains(element):
            ref soil = self.entries[self.index_by_element[element]].element.soil
            if (
                soil
                and soil.value().pm4sand_definition
                and (soil.value().pm4sand_definition.value().density_model)
            ):
                return soil.value().material
        return -1

    def update_pm4sand_stage(mut self, stage: Int, silt: Bool):
        for i in self.nonlinear:
            ref soil = self.entries[i].element.soil
            if (
                soil
                and soil.value().pm4sand_definition
                and (Bool(soil.value().pm4sand_definition.value().silt) == silt)
            ):
                soil.value().stage = stage

    def apply_pm4sand_parameter(
        mut self, element: Int, material: Int, point: Int, name: String, value: Float64
    ):
        if self.contains(element):
            ref maybe_soil = self.entries[self.index_by_element[element]].element.soil
            if maybe_soil:
                ref soil = maybe_soil.value()
                if soil.material == material:
                    for i in range(len(soil.pm4sand)):
                        if point < 0 or point == i:
                            pm4sand_parameter(soil.pm4sand[i], name, value, soil.stage == 0)

    def update_material_stage(mut self, material: Int, stage: Int):
        for i in self.nonlinear:
            ref soil = self.entries[i].element.soil
            if soil and soil.value().material == material:
                soil.value().stage = stage
            if soil and soil.value().porous.tag == material:
                soil.value().porous.stage = stage

    def liquefied_spring_soil_stress(
        mut self, element: Int, updated: Bool, u: List[Float64]
    ) -> Float64:
        ref entry = self.entries[self.index_by_element[element]]
        if not entry.element.soil or len(entry.element.soil.value().porous.points) != 1:
            abort("liquefied spring requires FluidSolidPorous for SSPquad")
        if updated:
            _ = entry.element.evaluate_soil(entry.gather(u), False)
        ref soil = entry.element.soil.value()
        var stress = (
            soil.independent[0]
            .stress_t.vector() if soil.pimy else soil.dependent[0]
            .stress_t.vector()
        )
        var pressure = soil.porous.points[0].pressure
        if soil.porous.stage != 0:
            stress[0] += pressure
            stress[1] += pressure
        return 0.5 * ((2.0 / 3.0) * stress[0] + (1.0 / 3.0) * stress[1] - pressure)

    def contains(self, index: Int) -> Bool:
        return (
            index >= 0 and index < len(self.index_by_element) and self.index_by_element[index] >= 0
        )

    def assemble_native[
        S: ElementMatrixSink
    ](
        mut self,
        free_offsets: List[Int],
        free_pool: List[Int],
        u: List[Float64],
        mut sink: S,
        mut force: List[Float64],
    ):
        var tangent = sink.accepts_element_matrices()
        var length = len(self.entries)
        if self.work.plan.worker_count(0, length) == 1:
            for i in range(len(self.entries)):
                ref entry = self.entries[i]
                entry.add_force(u, tangent, force, self.material_dt)
                if tangent:
                    sink.add_element_matrix_flat(
                        entry.index,
                        free_pool,
                        free_offsets[entry.index],
                        entry.element.dofs,
                        entry.element.stiffness,
                    )
            return
        var ctx = _ContinuumComputeContext(
            unsafe_untrack(self.entries.unsafe_ptr()),
            unsafe_untrack(Pointer(to=u)),
            tangent,
            self.material_dt,
        )
        var unused_dense: List[List[Float64]] = []
        var scatter = _ContinuumScatterContext[S](
            unsafe_untrack(Pointer(to=self.entries)),
            unsafe_untrack(Pointer(to=self.work.forces)),
            unsafe_untrack(Pointer(to=force)),
            unsafe_untrack(Pointer(to=unused_dense)),
            unsafe_untrack(Pointer(to=sink)),
            unsafe_untrack(Pointer(to=free_offsets)),
            unsafe_untrack(Pointer(to=free_pool)),
            tangent,
        )
        _ = self.work.compute_and_scatter[
            _ContinuumComputeContext,
            _compute_continuum,
            _ContinuumScatterContext[S],
            _scatter_continuum[S, False],
        ](ctx, scatter, length)
        _ = unused_dense^

    def assemble_dense_element(
        mut self,
        index: Int,
        u: List[Float64],
        mut K: List[List[Float64]],
        mut force: List[Float64],
    ):
        ref entry = self.entries[self.index_by_element[index]]
        entry.add_force(u, True, force, self.material_dt)
        var count = len(entry.dofs)
        for a in range(count):
            for b in range(count):
                K[entry.dofs[a]][entry.dofs[b]] += entry.element.stiffness[a * count + b]

    def assemble_dense(
        mut self, u: List[Float64], mut K: List[List[Float64]], mut force: List[Float64]
    ):
        var length = len(self.entries)
        if self.work.plan.worker_count(0, length) == 1:
            for i in range(length):
                self.assemble_dense_element(self.entries[i].index, u, K, force)
            return
        var ctx = _ContinuumComputeContext(
            unsafe_untrack(self.entries.unsafe_ptr()),
            unsafe_untrack(Pointer(to=u)),
            True,
            self.material_dt,
        )
        var unused_sink = NullMatrixSink()
        var unused_free: List[Int] = []
        var scatter = _ContinuumScatterContext[NullMatrixSink](
            unsafe_untrack(Pointer(to=self.entries)),
            unsafe_untrack(Pointer(to=self.work.forces)),
            unsafe_untrack(Pointer(to=force)),
            unsafe_untrack(Pointer(to=K)),
            unsafe_untrack(Pointer(to=unused_sink)),
            unsafe_untrack(Pointer(to=unused_free)),
            unsafe_untrack(Pointer(to=unused_free)),
            True,
        )
        _ = self.work.compute_and_scatter[
            _ContinuumComputeContext,
            _compute_continuum,
            _ContinuumScatterContext[NullMatrixSink],
            _scatter_continuum[NullMatrixSink, True],
        ](ctx, scatter, length)
        _ = unused_sink^
        _ = unused_free^

    def add_nonrayleigh_stiffness(
        self,
        elements: List[ElementInput],
        free_offsets: List[Int],
        free_pool: List[Int],
        mut sink: SparseAssembler,
    ):
        for i in range(len(self.entries)):
            ref entry = self.entries[i]
            if (
                entry.element.rocking_bc
                or elements[entry.index].type == "zeroLengthND"
                or elements[entry.index].type == "beamColumnJoint"
                or elements[entry.index].type == "Joint2D"
                or elements[entry.index].type == "LagrangeConstraint"
                or elements[entry.index].type == "AutoConstraint"
                or entry.element.pfem
            ):
                sink.add_element_matrix_flat(
                    entry.index,
                    free_pool,
                    free_offsets[entry.index],
                    entry.element.dofs,
                    entry.element.stiffness,
                )

    def accumulate_lumped_mass(self, mut mass: List[Float64], mut rayleigh: List[Float64]):
        for i in range(len(self.entries)):
            ref entry = self.entries[i]
            for a in range(len(entry.dofs)):
                var d = entry.dofs[a]
                var value = entry.element.lumped_mass[a]
                mass[d] += value
                rayleigh[d] += value

    def clear_brick_excitation(mut self):
        for index in self.excitation_bricks:
            self.entries[index].brick_excitation.clear()

    def add_brick_excitation(
        mut self,
        direction: Int,
        acceleration: Float64,
        mut inertia: List[Float64],
        influence: List[Float64] = [],
    ):
        # Brick::addInertiaLoadToUnbalance uses all eight nodes, including
        # restrained columns, before the constraints transform the load.
        for index in self.excitation_bricks:
            ref entry = self.entries[index]
            # Staged density updates can create the mass matrix after setup.
            if not len(entry.element.mass):
                continue
            entry.brick_excitation.resize(24, 0.0)
            for row in range(24):
                var load = 0.0
                # The three translation blocks are uncoupled.
                if direction >= 0 and row % 3 != direction:
                    continue
                for col in range(row % 3, 24, 3):
                    var a = acceleration if direction >= 0 else influence[entry.dofs[col]]
                    load += entry.element.mass[row * 24 + col] * a
                entry.brick_excitation[row] += load
                inertia[entry.dofs[row]] -= load

    def add_consistent_mass(
        self,
        mut assembler: SparseAssembler,
        mut mass: List[Float64],
        free_offsets: List[Int],
        free_pool: List[Int],
    ):
        if len(self.entries) == 0:
            return
        swap(assembler.values, mass)
        for i in range(len(self.entries)):
            ref entry = self.entries[i]
            if len(entry.element.mass) > 0:
                assembler.add_element_matrix_flat(
                    entry.index,
                    free_pool,
                    free_offsets[entry.index],
                    entry.element.dofs,
                    entry.element.mass,
                )
        swap(assembler.values, mass)

    def resisting_force(self, index: Int, u: List[Float64]) -> List[Float64]:
        ref entry = self.entries[self.index_by_element[index]]
        if entry.iga_shell and entry.iga_shell.value().nonlinear_geometry:
            var scratch: List[Float64] = []
            var force = entry.iga_shell.value().response(entry.gather(u), False, scratch)
            for i in range(len(force)):
                force[i] -= entry.element.body_force[i]
            return force^
        if entry.element.beam_gt:
            return entry.element.beam_gt.value().global_force()
        if entry.element.pfem:
            return List[Float64](length=entry.element.dofs, fill=0.0)
        if entry.element.inelastic_ys_beam:
            return entry.element.inelastic_ys_beam.value().force(False)
        if entry.element.gradient_beam:
            return entry.element.gradient_beam.value().global_force(
                entry.element.gradient_beam.value().trial.basic
            )
        if entry.element.warping_beam3d:
            return entry.element.warping_beam3d.value().record("force", 0)
        if entry.element.elastic_warping_beam:
            return entry.element.elastic_warping_beam.value().record(entry.gather(u), "force")
        if entry.element.kikuchi:
            return entry.element.kikuchi.value().global_force()
        if entry.element.end_contact:
            return entry.element.end_contact.value().force.copy()
        if entry.element.rocking:
            var rocking = entry.element.rocking.value().copy()
            var scratch = List[Float64]()
            return rocking.evaluate(entry.gather(u), False, scratch)
        if entry.element.interaction:
            return entry.element.interaction.value().force.copy()
        if entry.element.mefi:
            return entry.element.mefi.value().force()
        if entry.element.overlay:
            return entry.element.overlay.value().force(entry.element.dofs)
        var force: List[Float64]
        if len(entry.composite_points) > 0 or entry.element.is_nonlinear():
            force = entry.element.trial_force.copy()
        elif entry.multiplier_dofs > 0:
            return entry.lagrange_force(entry.gather(u))
        elif entry.integrate_elastic_brick_force:
            force = entry.element.elastic_brick_resisting_force(entry.gather(u))
        else:
            return entry.element.resisting_force(entry.gather(u))
        # Only force output needs this term. The solve includes it in the load vector.
        for i in range(len(entry.brick_excitation)):
            force[i] += entry.brick_excitation[i]
        return force^

    def add_modal_mass(
        self,
        free_index: List[Int],
        row_offsets: List[Int],
        dof_pool: List[Int],
        coeff_pool: List[Float64],
        mut mass: List[List[Float64]],
    ):
        for i in range(len(self.entries)):
            ref entry = self.entries[i]
            if len(entry.element.mass) == 0:
                continue
            var count = len(entry.dofs)
            for a in range(count):
                var row = entry.dofs[a]
                for b in range(count):
                    var value = entry.element.mass[a * count + b]
                    if value == 0.0:
                        continue
                    var col = entry.dofs[b]
                    for ia in range(row_offsets[row], row_offsets[row + 1]):
                        var r = free_index[dof_pool[ia]]
                        if r < 0:
                            continue
                        for ib in range(row_offsets[col], row_offsets[col + 1]):
                            var c = free_index[dof_pool[ib]]
                            if c >= 0:
                                mass[r][c] += value * coeff_pool[ia] * coeff_pool[ib]

    def asd_response(
        self, index: Int, point: Int, name: String, average: Bool, args: Array[Float64, 3]
    ) -> List[Float64]:
        if not self.contains(index):
            abort("ASDConcrete3D recorder requires a supported continuum element")
        return self.entries[self.index_by_element[index]].element.asd_response(
            point, name, average, args
        )

    def response(
        self,
        index: Int,
        point: Int,
        stress: Bool,
        components: Int,
        u: List[Float64],
        state: Bool = False,
    ) -> List[Float64]:
        ref entry = self.entries[self.index_by_element[index]]
        if entry.element.mefi:
            return entry.element.mefi.value().response(point, stress)
        var local = entry.gather(u)
        var first = 0 if point < 0 else point
        var last = len(entry.element.strains) if point < 0 else point + 1
        var result: List[Float64] = []
        for p in range(first, last):
            var values: List[Float64] = []
            if len(entry.composite_points) > 0:
                ref point = entry.composite_points[p]
                ref root = point.nodes[point.record_index()]
                for j in range(entry.element.components):
                    var component = 3 if entry.element.components == 3 and j == 2 else j
                    values.append(root.stress[component] if stress else root.strain[component])
            else:
                values = entry.element.response(local, p, stress, state, components)
            var count = len(values)
            if components > 0:
                count = min(count, components)
            for i in range(count):
                result.append(values[i])
        return result^
