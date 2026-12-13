"""Driver-owned scratch for parallel beam-column assembly.

`main` is the kernel scratch the serial paths use. The threaded path gives every
worker its own kernel scratch and element buffers, so no two threads share
mutable kernel state, and collects element results in `matrices` and `forces`
so they can be scattered afterwards in element order.

Workers keep their own geometry and load caches. `reset_frame3d_assembly_scratch`
and `invalidate_frame3d_assembly_load_cache` clear them together with `main`, so
drivers treat this as one object.
"""

from std.collections import List

from elements import (
    ForceBeamColumn3dScratch,
    invalidate_force_beam_column3d_load_cache,
    reset_force_beam_column3d_scratch,
)
from solver.assembly.parallel_elements import ElementWorkPlan
from solver.assembly.frame2d_scratch import Frame2dAssemblyScratch


comptime FRAME3D_DOFS: Int = 12
comptime FRAME3D_MATRIX_SIZE: Int = 144
# Elements computed per parallel batch; bounds the result buffers to about
# 2.5 MB per batch. A sweep of several batches keeps two, so it can scatter one
# while the next computes.
comptime FRAME3D_BATCH: Int = 2048
# A fiber trial is the unit of work. Elastic elements contribute a small fixed
# equivalent for their geometry and global response.
comptime FRAME3D_MINIMUM_WORK: Int = 512


struct Frame3dAssemblyScratch(Movable):
    var frame2d: Frame2dAssemblyScratch
    var main: ForceBeamColumn3dScratch
    var workers: List[ForceBeamColumn3dScratch]
    var worker_u: List[List[Float64]]
    var worker_k: List[List[List[Float64]]]
    var worker_f: List[List[Float64]]
    var matrices: List[Float64]
    var forces: List[Float64]
    var plan: ElementWorkPlan
    var has_corotational: Bool

    @inline(.never)
    def __deinit__(deinit self):
        # Share cleanup of the main and worker scratch across the drivers.
        pass

    def __init__(out self):
        self.frame2d = Frame2dAssemblyScratch()
        self.main = ForceBeamColumn3dScratch()
        self.workers = []
        self.worker_u = []
        self.worker_k = []
        self.worker_f = []
        self.matrices = []
        self.forces = []
        self.plan = ElementWorkPlan(FRAME3D_MINIMUM_WORK)
        self.has_corotational = False

    def ensure_workers(mut self, count: Int, slots: Int):
        """Scratch for `count` workers and result room for `slots` elements."""
        while len(self.workers) < count:
            var worker = ForceBeamColumn3dScratch()
            worker.reuse_trial_state = self.main.reuse_trial_state
            worker.recover_failure = self.main.recover_failure
            self.workers.append(worker^)
            var u: List[Float64] = []
            u.resize(FRAME3D_DOFS, 0.0)
            self.worker_u.append(u^)
            var k: List[List[Float64]] = []
            for _ in range(FRAME3D_DOFS):
                var row: List[Float64] = []
                row.resize(FRAME3D_DOFS, 0.0)
                k.append(row^)
            self.worker_k.append(k^)
            var f: List[Float64] = []
            f.resize(FRAME3D_DOFS, 0.0)
            self.worker_f.append(f^)
        if len(self.forces) < slots * FRAME3D_DOFS:
            self.matrices.resize(slots * FRAME3D_MATRIX_SIZE, 0.0)
            self.forces.resize(slots * FRAME3D_DOFS, 0.0)

    def begin_transient_attempt(mut self):
        self.main.recover_failure = True
        self.main.compatibility_failed = False
        for i in range(len(self.workers)):
            self.workers[i].recover_failure = True
            self.workers[i].compatibility_failed = False

    def compatibility_failed(self) -> Bool:
        if self.main.compatibility_failed:
            return True
        for worker in self.workers:
            if worker.compatibility_failed:
                return True
        return False

    def set_reuse_trial_state(mut self, reuse: Bool):
        self.main.reuse_trial_state = reuse
        for worker in range(len(self.workers)):
            self.workers[worker].reuse_trial_state = reuse

    def commit_corotational(mut self):
        for i in range(len(self.main.corotational_states)):
            self.main.corotational_states[i].commit()

    def revert_corotational(mut self):
        for i in range(len(self.main.corotational_states)):
            self.main.corotational_states[i].revert()


def reset_frame3d_assembly_scratch(mut scratch: Frame3dAssemblyScratch):
    scratch.frame2d.reset()
    reset_force_beam_column3d_scratch(scratch.main)
    scratch.plan.cumulative.resize(1, 0)
    scratch.has_corotational = False
    for worker in range(len(scratch.workers)):
        reset_force_beam_column3d_scratch(scratch.workers[worker])


def invalidate_frame3d_assembly_load_cache(mut scratch: Frame3dAssemblyScratch):
    scratch.frame2d.invalidate_load_cache()
    invalidate_force_beam_column3d_load_cache(scratch.main)
    for worker in range(len(scratch.workers)):
        invalidate_force_beam_column3d_load_cache(scratch.workers[worker])
