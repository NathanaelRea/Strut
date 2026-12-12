from solver.run_case.input_types import NodalLoadInput
from std.collections import List, Set
from std.os import abort


struct QuadStageDomain(Movable):
    var elements: List[Int]
    var beams: List[Int]
    var free: List[Int]
    var free_index: List[Int]
    var constrained: List[Bool]
    var removed_nodes: List[Bool]
    var removed_elements: List[Bool]

    def __init__(
        out self,
        elements: List[Int],
        beams: List[Int],
        free: List[Int],
        free_index: List[Int],
        constrained: List[Bool],
    ):
        self.elements = elements.copy()
        self.beams = beams.copy()
        self.free = free.copy()
        self.free_index = free_index.copy()
        self.constrained = constrained.copy()
        self.removed_nodes = []
        self.removed_elements = []

    def apply_removals(
        mut self,
        nodes: List[Int],
        elements: List[Int],
        active_elements: List[Int],
        active_beams: List[Int],
        node_indices: List[Int],
        element_indices: List[Int],
        elem_node_offsets: List[Int],
        elem_node_pool: List[Int],
        base_free: List[Int],
        base_constrained: List[Bool],
        ndf: Int,
    ) raises:
        var node_count = len(base_constrained) // ndf
        self.removed_nodes.resize(node_count, False)
        self.removed_elements.resize(len(elem_node_offsets) - 1, False)
        for id in elements:
            if id < 0 or id >= len(element_indices) or element_indices[id] < 0:
                abort("staged removal refers to an unknown element")
            self.removed_elements[element_indices[id]] = True
        for id in nodes:
            if id < 0 or id >= len(node_indices) or node_indices[id] < 0:
                abort("staged removal refers to an unknown node")
            self.removed_nodes[node_indices[id]] = True

        self.elements = self.surviving_elements(active_elements, elem_node_offsets, elem_node_pool)
        self.beams = self.surviving_elements(active_beams, elem_node_offsets, elem_node_pool)

        self.apply_sp_constraints([], node_indices, base_free, base_constrained, ndf)

    def apply_sp_constraints(
        mut self,
        constraints: List[NodalLoadInput],
        node_indices: List[Int],
        base_free: List[Int],
        base_constrained: List[Bool],
        ndf: Int,
    ) raises:
        self.free.clear()
        self.free_index = []
        self.free_index.resize(len(base_constrained), -1)
        self.constrained = base_constrained.copy()
        for node in range(len(self.removed_nodes)):
            if self.removed_nodes[node]:
                for dof in range(ndf):
                    self.constrained[node * ndf + dof] = True
        var sp_dofs = Set[Int]()
        for sp in constraints:
            if (
                sp.node < 0
                or sp.node >= len(node_indices)
                or node_indices[sp.node] < 0
                or sp.dof < 1
                or sp.dof > ndf
            ):
                raise Error("invalid staged Plain SP constraint")
            var dof = node_indices[sp.node] * ndf + sp.dof - 1
            self.constrained[dof] = True
            sp_dofs.add(dof)
        for dof in base_free:
            if dof not in sp_dofs and (
                len(self.removed_nodes) == 0 or not self.removed_nodes[dof // ndf]
            ):
                self.free_index[dof] = len(self.free)
                self.free.append(dof)

    def surviving_elements(
        self, active_elements: List[Int], offsets: List[Int], node_pool: List[Int]
    ) -> List[Int]:
        var surviving: List[Int] = []
        for element in active_elements:
            if self.removed_elements[element]:
                continue
            for i in range(offsets[element], offsets[element + 1]):
                if self.removed_nodes[node_pool[i]]:
                    abort("remove all attached elements before removing a node")
            surviving.append(element)
        return surviving^


def last_structural_row(
    elements: List[Int],
    offsets: List[Int],
    dofs: List[Int],
    equations: List[Int],
    size: Int,
) -> List[Int]:
    var rows: List[Int] = []
    for column in range(size):
        rows.append(column)
    for element in elements:
        var first = offsets[element]
        var last = offsets[element + 1]
        var maximum = -1
        for i in range(first, last):
            maximum = max(maximum, equations[dofs[i]])
        for i in range(first, last):
            var column = equations[dofs[i]]
            if column >= 0:
                rows[column] = max(rows[column], maximum)
    return rows^
