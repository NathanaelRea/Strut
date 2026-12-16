"""Batched displacement-frame projections and publication of GPU fiber responses."""

from std.collections import List
from std.os import abort
from sections.fiber3d import FiberSection3dDef, FiberSection3dResponse
from sections.fiber_kernels import FiberTrialResponse
from elements.force_beam_column3d import (
    Beam3dVec12,
    Beam3dMat3,
    _beam3d_transform_u_global_to_local_static,
)
from elements.beam_column3d_nonlinear import _section_kinematics_at_xi_static
from solver.parallel import unsafe_untrack, strut_parallelize
from solver.threads import solver_thread_count
from strut_fibers import FiberDevice


@fieldwise_init
struct Beam(ImplicitlyCopyable, Movable):
    var dofs: Int
    var rotation: Beam3dMat3
    var inv: Float64
    var group: Int
    var instance: Int
    var first: Int
    var count: Int


struct FiberBatch(Movable):
    """Sections with the same ordered material group widths share a projection."""

    var devices: List[FiberDevice]
    var beams: List[Beam]
    var groups: List[Int]
    var xi: List[Float64]
    var inputs: List[Float64]

    def __init__(out self):
        self.devices = []
        self.beams = []
        self.groups = []
        self.xi = []
        self.inputs = []

    def trial(mut self, pool: List[Int], u: List[Float64]) raises:
        var count = len(self.beams)
        var workers = min(count, solver_thread_count())
        var beams = unsafe_untrack(self.beams.unsafe_ptr())
        var inputs = unsafe_untrack(self.inputs.unsafe_ptr())
        var xi = unsafe_untrack(self.xi.unsafe_ptr())

        def project(w: Int) {imm}:
            var global_u = List[Float64](length=12, fill=0.0)
            var local_u = Beam3dVec12(fill=0.0)
            for j in range(count * w // workers, count * (w + 1) // workers):
                ref b = beams[unsafe_offset=j]
                for q in range(12):
                    global_u[q] = u[pool[b.dofs + q]]
                _beam3d_transform_u_global_to_local_static(b.rotation, global_u, local_u)
                for k in range(b.first, b.first + b.count):
                    var kin = _section_kinematics_at_xi_static(
                        local_u, b.inv, b.inv * b.inv, xi[unsafe_offset=k]
                    )
                    inputs[unsafe_offset=3 * k] = kin[0]
                    inputs[unsafe_offset=3 * k + 1] = -kin[1]
                    inputs[unsafe_offset=3 * k + 2] = kin[2]

        strut_parallelize(project, workers)
        for i in range(len(self.devices)):
            self.devices[i].trial(self.inputs)

    def finish(mut self, mut defs: List[FiberSection3dDef]) raises:
        var count = len(self.beams)
        var workers = min(count, solver_thread_count())
        var beams = unsafe_untrack(self.beams.unsafe_ptr())
        var inputs = unsafe_untrack(self.inputs.unsafe_ptr())
        var outputs = List[Pointer[Float64, MutUntrackedOrigin]]()
        for i in range(len(self.devices)):
            self.devices[i].finish()
            outputs.append(unsafe_untrack(self.devices[i].output.unsafe_ptr()))
        var dst = unsafe_untrack(defs.unsafe_ptr())
        var values = outputs[0]

        def publish(w: Int) {imm}:
            for j in range(count * w // workers, count * (w + 1) // workers):
                ref b = beams[unsafe_offset=j]
                ref sec = dst[unsafe_offset=b.group]
                for k in range(b.first, b.first + b.count):
                    var x = values.unsafe_offset(9 * k)
                    # Fold the nine group results in CPU evaluation order.
                    # The next trial overwrites every element of the first buffer.
                    for part in range(1, len(outputs)):
                        var y = outputs[part].unsafe_offset(9 * k)
                        comptime for term in range(9):
                            x[unsafe_offset=term] += y[unsafe_offset=term]
                    var resp = FiberSection3dResponse(
                        x[unsafe_offset=0],
                        x[unsafe_offset=1],
                        x[unsafe_offset=2],
                        x[unsafe_offset=3],
                        x[unsafe_offset=4],
                        x[unsafe_offset=5],
                        x[unsafe_offset=6],
                        x[unsafe_offset=7],
                        x[unsafe_offset=8],
                    )
                    var strain = SIMD[DType.float64, 4](
                        inputs[unsafe_offset=3 * k],
                        inputs[unsafe_offset=3 * k + 1],
                        inputs[unsafe_offset=3 * k + 2],
                        0.0,
                    )
                    sec.trial_response[b.instance + k - b.first] = FiberTrialResponse[
                        FiberSection3dResponse, 4
                    ](strain, resp)

        strut_parallelize(publish, workers)

    def commit(mut self, defs: List[FiberSection3dDef]):
        if defs[self.groups[0]].trial_response[0].valid:
            try:
                for i in range(len(self.devices)):
                    self.devices[i].commit()
            except e:
                abort(String(e))


struct FiberPlan(Movable):
    var pending: Bool
    var batches: List[FiberBatch]

    def __init__(out self):
        self.pending = False
        self.batches = []

    def trial(mut self, pool: List[Int], u: List[Float64]) raises:
        for i in range(len(self.batches)):
            self.batches[i].trial(pool, u)

    def finish(mut self, mut defs: List[FiberSection3dDef]) raises:
        for i in range(len(self.batches)):
            self.batches[i].finish(defs)

    def commit(mut self, defs: List[FiberSection3dDef]):
        # Never initialize a device with virgin state after a CPU commit.
        self.pending = False
        for i in range(len(self.batches)):
            self.batches[i].commit(defs)

    def revert(mut self):
        # Concrete02 zero increments must use the committed response after a retry.
        try:
            for i in range(len(self.batches)):
                ref devices = self.batches[i].devices
                for j in range(len(devices)):
                    devices[j].revert()
        except e:
            abort(String(e))
