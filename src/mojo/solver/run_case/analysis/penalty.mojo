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


struct PenaltyMPRows(Movable):
    var offsets: List[Int]
    var dofs: List[Int]
    var coefficients: List[Float64]
    var initial_displacements: List[Float64]

    def __init__(out self):
        self.offsets = [0]
        self.dofs = []
        self.coefficients = []
        self.initial_displacements = []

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


struct PenaltyConstraints(Movable):
    var sp_equations: List[Int]
    var mp_equations: List[Int]
    var mp_offsets: List[Int]
    var mp_coefficients: List[Float64]
    var mp_initial_displacements: List[Float64]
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
        self.stiffness.resize(pattern.value_count(), 0.0)
        for dof in sp_dofs:
            var eq = free_index[dof]
            self.sp_equations.append(eq)
            self.stiffness[pattern.diag_slot[eq]] += alpha_sp
        self.mp_offsets = mp_rows.offsets.copy()
        self.mp_coefficients = mp_rows.coefficients.copy()
        self.mp_initial_displacements = mp_rows.initial_displacements.copy()
        self.mp_initial_displacements.resize(len(mp_rows.dofs), 0.0)
        for dof in mp_rows.dofs:
            self.mp_equations.append(free_index[dof])
        # Add the outer product of each constraint row to form alpha C^T C.
        for row in range(len(self.mp_offsets) - 1):
            var first = self.mp_offsets[row]
            var last = self.mp_offsets[row + 1]
            for i in range(first, last):
                for j in range(first, last):
                    self.stiffness[
                        pattern.require_slot(self.mp_equations[i], self.mp_equations[j])
                    ] += (alpha_mp * self.mp_coefficients[i] * self.mp_coefficients[j])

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
    ):
        for i in range(len(self.sp_equations)):
            var eq = self.sp_equations[i]
            var dof = free[eq] if len(free) > 0 else eq
            residual[eq] += self.alpha_sp * (self.sp_target[i] - u[dof])
        for i in range(len(self.motion_equations)):
            var eq = self.motion_equations[i]
            var dof = free[eq] if len(free) > 0 else eq
            residual[eq] += self.alpha_sp * (self.sp_target[len(self.sp_equations) + i] - u[dof])
        for row in range(len(self.mp_offsets) - 1):
            var first = self.mp_offsets[row]
            var last = self.mp_offsets[row + 1]
            var gap = 0.0
            for i in range(first, last):
                var eq = self.mp_equations[i]
                var dof = free[eq] if len(free) > 0 else eq
                gap += self.mp_coefficients[i] * (u[dof] - self.mp_initial_displacements[i])
            var force = self.alpha_mp * gap
            for i in range(first, last):
                residual[self.mp_equations[i]] -= self.mp_coefficients[i] * force
