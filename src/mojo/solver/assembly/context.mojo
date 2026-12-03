from std.collections import List

from materials import UniMaterialDef, UniMaterialState
from sections import FiberCell, FiberSection2dDef, FiberSection3dDef, LayeredShellSectionDef
from solver.assembly.surface_cache import SurfaceAssemblyCache
from solver.run_case.input_types import (
    ElementInput,
    ElementLoadInput,
    MaterialInput,
    NodeInput,
    SectionInput,
)


# Topology and definitions borrowed by the element sweeps.
struct AssemblyModel(Movable):
    var ndm: Int
    var ndf: Int
    var typed_nodes: List[NodeInput]
    var node_count: Int
    var id_to_index: List[Int]
    var node_x: List[Float64]
    var node_y: List[Float64]
    var node_z: List[Float64]
    var typed_sections_by_id: List[SectionInput]
    var typed_materials_by_id: List[MaterialInput]
    var uniaxial_defs: List[UniMaterialDef]
    var uniaxial_state_defs: List[Int]
    var fiber_section_cells: List[FiberCell]
    var fiber_section_index_by_id: List[Int]
    var fiber_section3d_cells: List[FiberCell]
    var fiber_section3d_index_by_id: List[Int]
    var layered_shell_section_defs: List[LayeredShellSectionDef]
    var typed_elements: List[ElementInput]
    var elem_id_to_index: List[Int]
    var elem_dof_offsets: List[Int]
    var elem_dof_pool: List[Int]
    var elem_node_offsets: List[Int]
    var elem_node_pool: List[Int]
    var elem_primary_material_ids: List[Int]
    var elem_type_tags: List[Int]
    var elem_geom_tags: List[Int]
    var elem_section_ids: List[Int]
    var elem_integration_tags: List[Int]
    var elem_num_int_pts: List[Int]
    var elem_area: List[Float64]
    var elem_thickness: List[Float64]
    var frame2d_elem_indices: List[Int]
    var frame3d_elem_indices: List[Int]
    var truss_elem_indices: List[Int]
    var zero_length_elem_indices: List[Int]
    var two_node_link_elem_indices: List[Int]
    var zero_length_section_elem_indices: List[Int]
    var quad_elem_indices: List[Int]
    var shell_elem_indices: List[Int]
    var elem_uniaxial_offsets: List[Int]
    var elem_uniaxial_counts: List[Int]
    var elem_uniaxial_state_ids: List[Int]
    var force_basic_offsets: List[Int]
    var force_basic_counts: List[Int]

    def __init__(out self):
        self.ndm = 0
        self.ndf = 0
        self.typed_nodes = []
        self.node_count = 0
        self.id_to_index = []
        self.node_x = []
        self.node_y = []
        self.node_z = []
        self.typed_sections_by_id = []
        self.typed_materials_by_id = []
        self.uniaxial_defs = []
        self.uniaxial_state_defs = []
        self.fiber_section_cells = []
        self.fiber_section_index_by_id = []
        self.fiber_section3d_cells = []
        self.fiber_section3d_index_by_id = []
        self.layered_shell_section_defs = []
        self.typed_elements = []
        self.elem_id_to_index = []
        self.elem_dof_offsets = []
        self.elem_dof_pool = []
        self.elem_node_offsets = []
        self.elem_node_pool = []
        self.elem_primary_material_ids = []
        self.elem_type_tags = []
        self.elem_geom_tags = []
        self.elem_section_ids = []
        self.elem_integration_tags = []
        self.elem_num_int_pts = []
        self.elem_area = []
        self.elem_thickness = []
        self.frame2d_elem_indices = []
        self.frame3d_elem_indices = []
        self.truss_elem_indices = []
        self.zero_length_elem_indices = []
        self.two_node_link_elem_indices = []
        self.zero_length_section_elem_indices = []
        self.quad_elem_indices = []
        self.shell_elem_indices = []
        self.elem_uniaxial_offsets = []
        self.elem_uniaxial_counts = []
        self.elem_uniaxial_state_ids = []
        self.force_basic_offsets = []
        self.force_basic_counts = []


# Trial and committed element state. Fiber definitions also own mutable
# constitutive data, so they belong with the runtime state.
comptime SparseStageCachePointer = Pointer[UInt8, MutUntrackedOrigin]


def _empty_sparse_stage_cache(pointer: SparseStageCachePointer):
    _ = pointer


struct SparseStageStorage(Movable):
    """Own the backend's optional cache without importing its solver dependencies."""

    var pointer: Optional[SparseStageCachePointer]
    var destroy: def(SparseStageCachePointer) thin -> None

    def __init__(out self):
        self.pointer = None
        self.destroy = _empty_sparse_stage_cache

    def __deinit__(deinit self):
        if self.pointer:
            self.destroy(self.pointer.unsafe_value())


struct AssemblyState(Movable):
    var uniaxial_states: List[UniMaterialState]
    var fiber_section_defs: List[FiberSection2dDef]
    var fiber_section3d_defs: List[FiberSection3dDef]
    var shell_cache: SurfaceAssemblyCache
    var force_basic_q: List[Float64]
    var sparse_stage_cache: SparseStageStorage

    def __init__(out self):
        self.uniaxial_states = []
        self.fiber_section_defs = []
        self.fiber_section3d_defs = []
        self.shell_cache = SurfaceAssemblyCache()
        self.force_basic_q = []
        self.sparse_stage_cache = SparseStageStorage()


struct ActiveElementLoadState(Movable):
    var element_loads: List[ElementLoadInput]
    var elem_load_offsets: List[Int]
    var elem_load_pool: List[Int]

    def __init__(out self):
        self.element_loads = []
        self.elem_load_offsets = []
        self.elem_load_pool = []


struct AssemblyScratch(Movable):
    var dof_map6: List[Int]
    var dof_map12: List[Int]
    var u_elem6: List[Float64]

    def __init__(out self):
        self.dof_map6 = []
        self.dof_map12 = []
        self.u_elem6 = []
