"""Resident ConcreteS and Steel02 states for complete fixed-frame ShellMITC4 sweeps."""

from calibration_defaults import GPU_FIBER_MAX_SLOTS
from tuning.gpu import GPU_SHELL_BUDGET_BYTES, gpu_material_budget_bytes
from std.collections import Array, List
from std.os import abort, getenv
from elements.shell4 import shell4_dot_row, SHELL4_POINT_SIZE
from materials import UniMaterialDef
from sections.shell_layered import LayeredShellSectionDef
from solver.parallel import strut_parallelize, unsafe_untrack
from solver.threads import solver_thread_count
from strut_shells import ShellLayerDevice, CONCRETE_INPUT_FIELDS, REBAR_INPUT_FIELDS
from tag_types import UniMaterialTypeTag


struct ShellPlan(Movable):
    var pending: Bool
    var device: Optional[ShellLayerDevice]
    var inputs: List[Float64]
    var awaiting: Bool
    var valid: Bool

    def __init__(out self):
        self.pending = False
        self.device = None
        self.inputs = []
        self.awaiting = False
        self.valid = False

    @staticmethod
    def enabled(count: Int) raises -> Bool:
        var mode = getenv("STRUT_GPU_SHELLS")
        if mode == "1":
            return count > 0
        if mode == "0":
            return False
        if mode != "" and mode != "auto":
            raise Error("STRUT_GPU_SHELLS must be auto, 1 or 0")
        var raw = getenv("STRUT_GPU_MIN_SHELL")
        if not raw:
            return False
        var floor = atol(StringSpan(raw))
        return floor > 0 and floor != GPU_FIBER_MAX_SLOTS + 1 and count >= floor

    @staticmethod
    def fits(count: Int, groups: Int, nc: Int, nr: Int, budget: Int) -> Bool:
        var table_bytes = groups * (8 + 8 * CONCRETE_INPUT_FIELDS * nc + 152 * nr)
        var point_bytes = 40 * nc + 76 * nr + 364
        return (
            count > 0
            and count <= 2_147_483_647 // max(1, max(nc, nr))
            and table_bytes <= budget
            and count <= (budget - table_bytes) // point_bytes
        )

    def active(self) -> Bool:
        return Bool(self.device)

    def output(mut self) -> Pointer[Float64, MutUntrackedOrigin]:
        if not self.valid:
            abort("Missing GPU shell trial")
        return unsafe_untrack(self.device.value().output.unsafe_ptr())

    def prepare(
        mut self,
        ids: List[Int],
        sections: List[LayeredShellSectionDef],
        definitions: List[UniMaterialDef],
        points: Int = 4,
        budget_override: Optional[Int] = None,
    ) raises:
        var indices = List[Int](length=len(sections), fill=-1)
        var used = List[Int]()
        var groups = List[Int32]()
        var counts = List[Int32]()
        var nc = 0
        var nr = 0
        for sid in ids:
            if sid < 0:
                return
            if indices[sid] < 0:
                ref sec = sections[sid]
                if (
                    not sec.batch
                    or sec.thermal_shell
                    or not sec.concretes
                    or not sec.rebars
                    or sec.j2_layers
                ):
                    return
                for bar in sec.rebars:
                    if (
                        bar.axis < 0
                        or bar.thermal
                        or definitions[bar.definition].mat_type != UniMaterialTypeTag.Steel02
                    ):
                        return
                indices[sid] = len(used)
                used.append(sid)
                counts.append(Int32(len(sec.concretes)))
                counts.append(Int32(len(sec.rebars)))
                nc = max(nc, len(sec.concretes))
                nr = max(nr, len(sec.rebars))
            for _ in range(points):
                groups.append(Int32(indices[sid]))
        # Include padding and the response and strain buffers in the device budget.
        var count = len(groups)
        var budget = budget_override.or_else(
            gpu_material_budget_bytes().or_else(GPU_SHELL_BUDGET_BYTES)
        )
        if not Self.fits(count, len(used), nc, nr, budget):
            return
        var concrete = List[Float64]()
        var rebar = List[Float64]()
        for sid in used:
            ref sec = sections[sid]
            for layer in sec.concretes:
                ref c = layer.definition
                concrete.extend(
                    [layer.z, layer.weight, c.E, c.fc, c.ft, c.Ep, c.inverse_modulus, c.beta]
                )
                for k in [0, 1, 3, 4, 8]:
                    concrete.append(c.initial_tangent[k])
            concrete.resize(len(concrete) + (nc - len(sec.concretes)) * CONCRETE_INPUT_FIELDS, 0.0)
            for bar in sec.rebars:
                ref p = definitions[bar.definition]
                rebar.extend(
                    [
                        bar.z,
                        bar.weight,
                        Float64(bar.axis) * 90.0,
                        p.p0,
                        p.p1,
                        p.p2,
                        p.p3,
                        p.p4,
                        p.p5,
                        p.p6,
                        p.p7,
                        p.p8,
                        p.p9,
                        p.p10,
                    ]
                )
            rebar.resize(len(rebar) + (nr - len(sec.rebars)) * REBAR_INPUT_FIELDS, 0.0)
        self.inputs.resize(count * 6, 0.0)
        self.device = ShellLayerDevice(count, groups, counts, concrete, rebar)
        if getenv("STRUT_VERBOSE") == "1":
            print("GPU ShellMITC4 points", count, "sections", len(used))

    def trial(
        mut self,
        elements: List[Int],
        offsets: List[Int],
        pool: List[Int],
        geometry: List[Float64],
        u: List[Float64],
    ) raises:
        self.finish()
        var count = len(elements)
        var workers = min(count, solver_thread_count())
        var inputs = unsafe_untrack(self.inputs.unsafe_ptr())
        var matrices = unsafe_untrack(geometry.unsafe_ptr())

        def project(w: Int) {imm}:
            var local = Array[Float64, 24](fill=0.0)
            for i in range(w * count // workers, (w + 1) * count // workers):
                var first = offsets[elements[i]]
                for a in range(24):
                    local[a] = u[pool[first + a]]
                for j in range(4):
                    var gp = i * 4 + j
                    for row in range(6):
                        inputs[unsafe_offset=6 * gp + row] = shell4_dot_row(
                            matrices.unsafe_offset(gp * SHELL4_POINT_SIZE + row * 24),
                            Pointer(to=local[0]),
                        )

        strut_parallelize(project, workers)
        self.device.value().trial(self.inputs)
        self.awaiting = True
        self.valid = False

    def finish(mut self):
        if self.awaiting:
            try:
                self.device.value().finish()
            except e:
                abort(String(e))
            self.awaiting = False
            self.valid = True

    def store[commit: Bool](mut self):
        self.pending = False
        if not self.active():
            return
        self.finish()
        if self.valid:
            try:
                comptime if commit:
                    self.device.value().commit()
                else:
                    self.device.value().revert()
            except e:
                abort(String(e))
        self.valid = False
