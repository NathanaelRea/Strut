from solver.assembly.surface_cache import SurfaceAssemblyCache
from solver.sparse_pattern import SparseAssembler, zero_values
from std.collections import List


def _assemble_stabilized_up_stiffness(
    mut assembler: SparseAssembler,
    mut cache: SurfaceAssemblyCache,
    dof_offsets: List[Int],
    free_dof_pool: List[Int],
    mut values: List[Float64],
    mut support_values: List[Float64],
):
    zero_values(values, len(assembler.values))
    zero_values(support_values, len(assembler.support_values))
    swap(assembler.values, values)
    swap(assembler.support_values, support_values)
    var capture_tangent = assembler.capture_tangent_scratch
    assembler.capture_tangent_scratch = False
    var local: List[Float64] = []
    for i in range(len(cache.up_quads)):
        ref entry = cache.up_quads[i]
        if entry.stabilized:
            entry.stabilized_stiffness(cache.pimy_definitions, cache.pdmy_definitions, local)
            assembler.add_element_matrix_flat(
                entry.element,
                free_dof_pool,
                dof_offsets[entry.element],
                entry.dofs,
                local,
            )
    assembler.capture_tangent_scratch = capture_tangent
    swap(assembler.values, values)
    swap(assembler.support_values, support_values)


struct SSPQuadUPRayleigh(Movable):
    var initial: List[Float64]
    var initial_support: List[Float64]
    var committed: List[Float64]
    var committed_support: List[Float64]
    var values: List[Float64]
    var support_values: List[Float64]
    var beta_initial: Float64
    var beta_committed: Float64

    def __init__(out self):
        self.initial = []
        self.initial_support = []
        self.committed = []
        self.committed_support = []
        self.values = []
        self.support_values = []
        self.beta_initial = 0.0
        self.beta_committed = 0.0

    def initialize(
        mut self,
        mut assembler: SparseAssembler,
        mut cache: SurfaceAssemblyCache,
        dof_offsets: List[Int],
        free_dof_pool: List[Int],
        beta_initial: Float64,
        beta_committed: Float64,
    ):
        if beta_initial == 0.0 and beta_committed == 0.0:
            return
        var has_stabilized_quad = False
        for entry in cache.up_quads:
            if entry.stabilized:
                has_stabilized_quad = True
                break
        if not has_stabilized_quad:
            return
        self.beta_initial = beta_initial
        self.beta_committed = beta_committed
        _assemble_stabilized_up_stiffness(
            assembler, cache, dof_offsets, free_dof_pool, self.initial, self.initial_support
        )
        self.committed = self.initial.copy()
        self.committed_support = self.initial_support.copy()
        zero_values(self.values, len(self.initial))
        zero_values(self.support_values, len(self.initial_support))

    def update(
        mut self,
        mut assembler: SparseAssembler,
        mut cache: SurfaceAssemblyCache,
        dof_offsets: List[Int],
        free_dof_pool: List[Int],
    ):
        if len(self.initial) == 0:
            return
        _assemble_stabilized_up_stiffness(
            assembler, cache, dof_offsets, free_dof_pool, self.values, self.support_values
        )
        # OpenSees multiplies all stiffness damping coefficients by the current
        # solid tangent. Adjust only this element's cached stiffness terms.
        for i in range(len(self.values)):
            var current = self.values[i]
            self.values[i] = self.beta_initial * (
                current - self.initial[i]
            ) + self.beta_committed * (current - self.committed[i])
        for i in range(len(self.support_values)):
            var current = self.support_values[i]
            self.support_values[i] = self.beta_initial * (
                current - self.initial_support[i]
            ) + self.beta_committed * (current - self.committed_support[i])

    def capture_committed(
        mut self,
        mut assembler: SparseAssembler,
        mut cache: SurfaceAssemblyCache,
        dof_offsets: List[Int],
        free_dof_pool: List[Int],
    ):
        if self.beta_committed != 0.0:
            _assemble_stabilized_up_stiffness(
                assembler,
                cache,
                dof_offsets,
                free_dof_pool,
                self.committed,
                self.committed_support,
            )
