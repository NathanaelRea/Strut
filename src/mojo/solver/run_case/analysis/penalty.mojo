from std.collections import List

from solver.sparse_pattern import SparsePattern
from solver.dof import node_dof_index, require_dof_in_range
from solver.run_case.input_types import NodeInput, SupportMotionInput
from solver.time_series import TimeSeriesInput, eval_time_series_input, find_time_series_input
from std.os import abort


@fieldwise_init
struct PenaltyEqualDof(Movable):
    var retained_node: Int
    var constrained_node: Int
    var dofs: List[Int]
    var retained_displacement: List[Float64]
    var constrained_displacement: List[Float64]


@fieldwise_init
struct PenaltyMPBlock(Movable):
    var first_row: Int
    var row_count: Int
    var dofs: List[Int]
    var gram: List[Float64]


struct PenaltyMPRows(Movable):
    var offsets: List[Int]
    var dofs: List[Int]
    var coefficients: List[Float64]
    var initial_displacements: List[Float64]
    var blocks: List[PenaltyMPBlock]

    def __init__(out self):
        self.offsets = [0]
        self.dofs = []
        self.coefficients = []
        self.initial_displacements = []
        self.blocks = []

    def append_block(mut self, first_row: Int, var dofs: List[Int]):
        # Use the OpenSees FE's constrained-then-retained column order.
        var row_count = len(self.offsets) - 1 - first_row
        var width = len(dofs)
        var gram = List[Float64](length=width * width, fill=0.0)
        var row = List[Float64](length=width, fill=0.0)
        for r in range(first_row, first_row + row_count):
            for i in range(width):
                row[i] = 0.0
            for p in range(self.offsets[r], self.offsets[r + 1]):
                for i in range(width):
                    if dofs[i] == self.dofs[p]:
                        row[i] = self.coefficients[p]
                        break
            for i in range(width):
                for j in range(width):
                    gram[i * width + j] += row[i] * row[j]
        self.blocks.append(PenaltyMPBlock(first_row, row_count, dofs^, gram^))

    def append_equality(
        mut self, retained: Int, constrained: Int, retained_u: Float64, constrained_u: Float64
    ):
        self.initial_displacements.resize(len(self.dofs), 0.0)
        self.dofs.append(retained)
        self.coefficients.append(-1.0)
        self.initial_displacements.append(retained_u)
        self.dofs.append(constrained)
        self.coefficients.append(1.0)
        self.initial_displacements.append(constrained_u)
        self.offsets.append(len(self.dofs))

    def append_pattern(self, mut offsets: List[Int], mut pool: List[Int]):
        var first = len(pool)
        for dof in self.dofs:
            pool.append(dof)
        for row in range(1, len(self.offsets)):
            offsets.append(first + self.offsets[row])

    def reordering_edges(self) -> List[Int]:
        var edges: List[Int] = []
        for row in range(len(self.offsets) - 1):
            var first = self.offsets[row]
            var last = self.offsets[row + 1]
            for i in range(first, last):
                for j in range(i + 1, last):
                    edges.append(self.dofs[i])
                    edges.append(self.dofs[j])
        return edges^


@fieldwise_init
struct PenaltyMPBlockTangent(Movable):
    var first_row: Int
    var row_count: Int
    var equations: List[Int]
    var tangent: List[Float64]


struct PenaltyConstraints(Movable):
    var sp_equations: List[Int]
    var mp_equations: List[Int]
    var mp_offsets: List[Int]
    var mp_coefficients: List[Float64]
    var mp_initial_displacements: List[Float64]
    var mp_block_tangents: List[PenaltyMPBlockTangent]
    var stiffness: List[Float64]
    var sp_values: List[Float64]
    var sp_target: List[Float64]
    var motion_equations: List[Int]
    var motion_series: List[Int]
    var motion_factors: List[Float64]
    var alpha_sp: Float64
    var alpha_mp: Float64

    def __init__(out self):
        self.sp_equations = []
        self.mp_equations = []
        self.mp_offsets = []
        self.mp_coefficients = []
        self.mp_initial_displacements = []
        self.mp_block_tangents = []
        self.stiffness = []
        self.sp_values = []
        self.sp_target = []
        self.motion_equations = []
        self.motion_series = []
        self.motion_factors = []
        self.alpha_sp = 0.0
        self.alpha_mp = 0.0

    def prepare(
        mut self,
        pattern: SparsePattern,
        free_index: List[Int],
        sp_dofs: List[Int],
        mp_rows: PenaltyMPRows,
        alpha_sp: Float64,
        alpha_mp: Float64,
        sp_values: List[Float64] = [],
    ):
        self.alpha_sp = alpha_sp
        self.alpha_mp = alpha_mp
        self.sp_values.resize(len(sp_dofs), 0.0)
        self.sp_target.resize(len(sp_dofs), 0.0)
        var offset = len(sp_dofs) - len(sp_values)
        for i in range(len(sp_values)):
            self.sp_values[offset + i] = sp_values[i]
        for dof in sp_dofs:
            var eq = free_index[dof]
            self.sp_equations.append(eq)
        self.mp_offsets = mp_rows.offsets.copy()
        self.mp_coefficients = mp_rows.coefficients.copy()
        self.mp_initial_displacements = mp_rows.initial_displacements.copy()
        self.mp_initial_displacements.resize(len(mp_rows.dofs), 0.0)
        for dof in mp_rows.dofs:
            self.mp_equations.append(free_index[dof])
        # Rigid diaphragms share one FE per master and slave pair. OpenSees
        # sums C^T C in that FE before multiplying by alpha and assembling.
        for block_index in range(len(mp_rows.blocks)):
            ref block = mp_rows.blocks[block_index]
            var equations: List[Int] = []
            for dof in block.dofs:
                equations.append(free_index[dof])
            var tangent: List[Float64] = []
            for coefficient in block.gram:
                tangent.append(coefficient * alpha_mp)
            self.mp_block_tangents.append(
                PenaltyMPBlockTangent(block.first_row, block.row_count, equations^, tangent^)
            )
        var stiffness = List[Float64](length=pattern.value_count(), fill=0.0)
        self.add_tangent_to(pattern, stiffness)
        self.stiffness = stiffness^

    def add_tangent_to(self, pattern: SparsePattern, mut values: List[Float64]):
        for eq in self.sp_equations:
            values[pattern.diag_slot[eq]] += self.alpha_sp
        for eq in self.motion_equations:
            values[pattern.diag_slot[eq]] += self.alpha_sp
        var row = 0
        var block_index = 0
        while row + 1 < len(self.mp_offsets):
            if (
                block_index < len(self.mp_block_tangents)
                and self.mp_block_tangents[block_index].first_row == row
            ):
                ref block = self.mp_block_tangents[block_index]
                var width = len(block.equations)
                for j in range(width):
                    for i in range(width):
                        var value = block.tangent[i * width + j]
                        if value != 0.0:
                            values[
                                pattern.require_slot(block.equations[i], block.equations[j])
                            ] += value
                row += block.row_count
                block_index += 1
                continue
            var first = self.mp_offsets[row]
            var last = self.mp_offsets[row + 1]
            for j in range(first, last):
                for i in range(first, last):
                    var slot = pattern.require_slot(self.mp_equations[i], self.mp_equations[j])
                    values[slot] += (
                        self.alpha_mp * self.mp_coefficients[i] * self.mp_coefficients[j]
                    )
            row += 1

    def add_motions(
        mut self,
        motions: List[SupportMotionInput],
        nodes: List[NodeInput],
        id_to_index: List[Int],
        ndf: Int,
        free_index: List[Int],
        pattern: SparsePattern,
        time_series: List[TimeSeriesInput],
    ):
        for motion in motions:
            if motion.node < 0 or motion.node >= len(id_to_index) or id_to_index[motion.node] < 0:
                abort("imposed-motion node not found")
            var node = id_to_index[motion.node]
            require_dof_in_range(motion.dof, nodes[node].ndf, "imposed motion")
            var eq = free_index[node_dof_index(node, motion.dof, ndf)]
            var series = find_time_series_input(time_series, motion.time_series)
            if motion.time_series >= 0 and series < 0:
                abort("imposed-motion time series not found")
            self.motion_equations.append(eq)
            self.motion_series.append(series)
            self.motion_factors.append(motion.factor)
            self.stiffness[pattern.diag_slot[eq]] += self.alpha_sp
        self.sp_target.resize(len(self.sp_equations) + len(self.motion_equations), 0.0)

    def update_targets(
        mut self,
        time: Float64,
        scale: Float64,
        series: List[TimeSeriesInput],
        values: List[Float64],
        times: List[Float64],
    ) raises:
        for i in range(len(self.sp_values)):
            self.sp_target[i] = scale * self.sp_values[i]
        for i in range(len(self.motion_equations)):
            var index = self.motion_series[i]
            self.sp_target[len(self.sp_values) + i] = 0.0
            if time >= 0.0 and index >= 0:
                self.sp_target[len(self.sp_values) + i] = self.motion_factors[i] * (
                    eval_time_series_input(series[index], time, values, times)
                )

    def subtract_force(
        self,
        u: List[Float64],
        mut residual: List[Float64],
        free: List[Int] = [],
        multiply_mp_before_subtraction: Bool = False,
    ):
        for i in range(len(self.sp_equations)):
            var eq = self.sp_equations[i]
            var dof = free[eq] if len(free) > 0 else eq
            residual[eq] += self.alpha_sp * (self.sp_target[i] - u[dof])
        for i in range(len(self.motion_equations)):
            var eq = self.motion_equations[i]
            var dof = free[eq] if len(free) > 0 else eq
            residual[eq] += self.alpha_sp * (self.sp_target[len(self.sp_equations) + i] - u[dof])
        var row = 0
        var block_index = 0
        while row + 1 < len(self.mp_offsets):
            if (
                block_index < len(self.mp_block_tangents)
                and self.mp_block_tangents[block_index].first_row == row
            ):
                ref block = self.mp_block_tangents[block_index]
                var width = len(block.equations)
                # PenaltyMP_FE::getResidual multiplies the assembled element
                # tangent by the displacement. Multiplication before
                # cancellation matters for large penalty factors.
                for i in range(width):
                    var force = 0.0
                    for j in range(width):
                        var eq = block.equations[j]
                        var dof = free[eq] if len(free) > 0 else eq
                        force -= block.tangent[i * width + j] * u[dof]
                    residual[block.equations[i]] += force
                row += block.row_count
                block_index += 1
                continue
            var first = self.mp_offsets[row]
            var last = self.mp_offsets[row + 1]
            if multiply_mp_before_subtraction:
                # PenaltyMP_FE forms -K(u - u0) from its local tangent.
                for i in range(first, last):
                    var force = 0.0
                    var scale = self.alpha_mp * self.mp_coefficients[i]
                    for j in range(first, last):
                        var eq = self.mp_equations[j]
                        var dof = free[eq] if len(free) > 0 else eq
                        force -= (scale * self.mp_coefficients[j]) * (
                            u[dof] - self.mp_initial_displacements[j]
                        )
                    residual[self.mp_equations[i]] += force
                row += 1
                continue
            var gap = 0.0
            for i in range(first, last):
                var eq = self.mp_equations[i]
                var dof = free[eq] if len(free) > 0 else eq
                gap += self.mp_coefficients[i] * (u[dof] - self.mp_initial_displacements[i])
            var force = self.alpha_mp * gap
            for i in range(first, last):
                residual[self.mp_equations[i]] -= self.mp_coefficients[i] * force
            row += 1
