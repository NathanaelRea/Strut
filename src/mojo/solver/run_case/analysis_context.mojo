from std.collections import List

from solver.assembly.context import (
    AssemblyModel,
    AssemblyState,
)
from solver.assembly.frame3d_scratch import Frame3dAssemblyScratch
from solver.run_case.analysis.penalty import PenaltyMPRows
from solver.run_case.analysis.transient_state import TransientState
from solver.run_case.input_types import DampingInput, MassInput, RecorderInput
from solver.time_series import TimeSeriesInput


# Model data kept across analysis stages.
struct AnalysisModel(Movable):
    var assembly: AssemblyModel
    var elem_free_offsets: List[Int]
    var elem_free_pool: List[Int]
    var total_dofs: Int
    var constrained: List[Bool]
    var prescribed_dofs: List[Int]
    var prescribed_values: List[Float64]
    var has_transformation_mpc: Bool
    var penalty_mp_rows: PenaltyMPRows
    var free: List[Int]
    var free_index: List[Int]
    var mpc_row_offsets: List[Int]
    var mpc_dof_pool: List[Int]
    var mpc_coeff_pool: List[Float64]
    var mpc_slave_dof: List[Bool]
    var M_total: List[Float64]
    var M_rayleigh_total: List[Float64]
    var nodal_masses: List[MassInput]
    var time_series: List[TimeSeriesInput]
    var time_series_values: List[Float64]
    var time_series_times: List[Float64]
    var dampings: List[DampingInput]
    var recorder_nodes_pool: List[Int]
    var recorder_elements_pool: List[Int]
    var recorder_dofs_pool: List[Int]
    var recorder_modes_pool: List[Int]
    var recorder_sections_pool: List[Int]
    var recorders: List[RecorderInput]

    def set_nodal_mass(mut self, tag: Int, values: List[Float64]) -> Bool:
        ref ids = self.assembly.id_to_index
        if not (0 <= tag < len(ids)) or ids[tag] < 0:
            return False
        var node = ids[tag]
        if len(values) > self.assembly.typed_nodes[node].ndf:
            return False
        var updated: List[MassInput] = []
        var delta = values.copy()
        delta.resize(self.assembly.typed_nodes[node].ndf, 0.0)
        for mass in self.nodal_masses:
            if mass.node == tag:
                delta[mass.dof - 1] -= mass.value
            else:
                updated.append(mass)
        for i in range(len(delta)):
            var dof = self.assembly.node_response_dof(node, i + 1)
            self.M_total[dof] += delta[i]
            self.M_rayleigh_total[dof] += delta[i]
            if i < len(values) and values[i] != 0.0:
                updated.append(MassInput(tag, i + 1, values[i]))
        self.nodal_masses = updated^
        return True

    def __init__(out self):
        self.assembly = AssemblyModel()
        self.elem_free_offsets = []
        self.elem_free_pool = []
        self.total_dofs = 0
        self.constrained = []
        self.prescribed_dofs = []
        self.prescribed_values = []
        self.has_transformation_mpc = False
        self.penalty_mp_rows = PenaltyMPRows()
        self.free = []
        self.free_index = []
        self.mpc_row_offsets = []
        self.mpc_dof_pool = []
        self.mpc_coeff_pool = []
        self.mpc_slave_dof = []
        self.M_total = []
        self.M_rayleigh_total = []
        self.nodal_masses = []
        self.time_series = []
        self.time_series_values = []
        self.time_series_times = []
        self.dampings = []
        self.recorder_nodes_pool = []
        self.recorder_elements_pool = []
        self.recorder_dofs_pool = []
        self.recorder_modes_pool = []
        self.recorder_sections_pool = []
        self.recorders = []


# Mutable state kept across analysis stages.
struct AnalysisDomain(Movable):
    var assembly: AssemblyState
    var u: List[Float64]
    var transient_state: TransientState
    var frame3d_scratch: Frame3dAssemblyScratch

    def __init__(out self):
        self.assembly = AssemblyState()
        self.u = []
        self.transient_state = TransientState(0, 0)
        self.frame3d_scratch = Frame3dAssemblyScratch()
