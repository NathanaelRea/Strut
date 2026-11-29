"""Matrix-free FP64 Q1 plane-strain elasticity with a geometric V-cycle."""

from solver.parallel import strut_parallelize
from std.collections import List
from max.gpu import barrier, block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext, DeviceGraph, DeviceGraphBuilder, HostBuffer
from max.gpu.primitives.block import sum as gpu_block_sum
from std.memory import AddressSpace
from std.math import cos, isfinite, sin, sqrt
from std.os import getenv
from std.memory import unsafe_stack_allocation
from std.sys import argv
from std.sys.defines import get_defined_bool, get_defined_int
from std.sys.info import has_accelerator
from std.time import perf_counter_ns

comptime Vec = SIMD[DType.float64, 2]
comptime VecPtr = Pointer[Vec, MutAnyOrigin]


@always_inline
def vec_ptr[origin: MutOrigin](ptr: Pointer[Vec, origin]) -> VecPtr:
    """Borrow list storage for loops whose caller keeps the list alive."""
    return ptr.unsafe_origin_cast[MutAnyOrigin]()


comptime TOLERANCE = 1e-9
comptime MAX_ITERATIONS = 100
comptime BLOCK = 256
# Compile-time switches for the GPU performance experiments.
comptime CHECK_INTERVAL = get_defined_int["STRUT_GPU_CHECK_INTERVAL", 4]()
comptime WAVE_REDUCE = get_defined_bool["STRUT_GPU_WAVE_REDUCE"]()
comptime SPECIALIZE_GRID = get_defined_bool["STRUT_GPU_SPECIALIZE_GRID"]()

comptime APPLY = 0
comptime RESIDUAL = 1
comptime SMOOTH_ZERO = 2
comptime SMOOTH = 3
comptime RESTRICT = 4
comptime PROLONG = 5

comptime RHO = 0
comptime BETA = 1
comptime ALPHA = 2
comptime TARGET = 3
comptime ITERATIONS = 4
comptime STATUS = 5
comptime CONTROL_SIZE = 6


@fieldwise_init
struct Stencil(ImplicitlyCopyable):
    var center: Float64
    var horizontal: Float64
    var vertical: Float64
    var corner: Float64
    var cross: Float64

    @staticmethod
    def from_poisson(nu: Float64) -> Self:
        var mu = 1.0 / (2.0 * (1.0 + nu))
        var lame = nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
        return Self(
            (4.0 / 3.0) * (lame + 3.0 * mu),
            -(2.0 * lame + 3.0 * mu) / 3.0,
            lame / 3.0,
            -(lame + 3.0 * mu) / 6.0,
            -(lame + mu) / 4.0,
        )

    @always_inline
    def apply(self, p: Int, i: Int, u: VecPtr) -> Vec:
        var h = u[unsafe_offset=i - 1] + u[unsafe_offset=i + 1]
        var v = u[unsafe_offset=i - p] + u[unsafe_offset=i + p]
        var same = u[unsafe_offset=i - p - 1] + u[unsafe_offset=i + p + 1]
        var opposite = u[unsafe_offset=i - p + 1] + u[unsafe_offset=i + p - 1]
        var mix = same - opposite
        return (
            self.center * u[unsafe_offset=i]
            + Vec(self.horizontal, self.vertical) * h
            + Vec(self.vertical, self.horizontal) * v
            + self.corner * (same + opposite)
            + self.cross * Vec(mix[1], mix[0])
        )


@fieldwise_init
struct GridStep(ImplicitlyCopyable, Movable):
    var kind: Int
    var cells: Int
    var other_cells: Int
    var a: Int
    var b: Int
    var dest: Int
    var weight: Float64

    @always_inline
    def cell[operation: Int = -1](self, x: Int, y: Int, stencil: Stencil, data: VecPtr):
        var p = self.cells + 1
        var i = y * p + x
        var a = data.unsafe_offset(self.a)
        var b = data.unsafe_offset(self.b)
        var out = data.unsafe_offset(self.dest)
        var kind = self.kind if operation < 0 else operation
        if kind == APPLY:
            out[unsafe_offset=i] = stencil.apply(p, i, a)
        elif kind == RESIDUAL:
            out[unsafe_offset=i] = a[unsafe_offset=i] - stencil.apply(p, i, b)
        elif kind == SMOOTH_ZERO:
            out[unsafe_offset=i] = a[unsafe_offset=i] * self.weight
        elif kind == SMOOTH:
            out[unsafe_offset=i] = (
                b[unsafe_offset=i] + (a[unsafe_offset=i] - stencil.apply(p, i, b)) * self.weight
            )
        elif kind == RESTRICT:
            # R = Pᵀ for the integrated stiffness. Boundaries hold zero.
            var fine = self.other_cells + 1
            var j = 2 * y * fine + 2 * x
            var edges = (a[unsafe_offset=j - 1] + a[unsafe_offset=j + 1]) + (
                a[unsafe_offset=j - fine] + a[unsafe_offset=j + fine]
            )
            var corners = (a[unsafe_offset=j - fine - 1] + a[unsafe_offset=j + fine + 1]) + (
                a[unsafe_offset=j - fine + 1] + a[unsafe_offset=j + fine - 1]
            )
            out[unsafe_offset=i] = a[unsafe_offset=j] + edges * 0.5 + corners * 0.25
        else:
            var coarse = self.other_cells + 1
            var j = (y // 2) * coarse + x // 2
            var right = x & 1
            var down = (y & 1) * coarse
            var top = (a[unsafe_offset=j] + a[unsafe_offset=j + right]) * 0.5
            var bottom = (a[unsafe_offset=j + down] + a[unsafe_offset=j + down + right]) * 0.5
            out[unsafe_offset=i] += (top + bottom) * 0.5


@fieldwise_init
struct Level(ImplicitlyCopyable, Movable):
    var cells: Int
    var rhs: Int
    var u: Int
    var work: Int


def append_cycle(levels: List[Level], index: Int, diagonal: Float64, mut steps: List[GridStep]):
    var level = levels[index]
    var n = level.cells
    if n == 2:
        # The single free node has a diagonal two-component stiffness.
        steps.append(GridStep(SMOOTH_ZERO, n, 0, level.rhs, 0, level.u, 1.0 / diagonal))
        return
    var scale = 0.65 / diagonal
    var coarse = levels[index + 1]
    steps.append(GridStep(SMOOTH_ZERO, n, 0, level.rhs, 0, level.work, scale))
    steps.append(GridStep(SMOOTH, n, 0, level.rhs, level.work, level.u, scale))
    steps.append(GridStep(RESIDUAL, n, 0, level.rhs, level.u, level.work, 0))
    steps.append(GridStep(RESTRICT, coarse.cells, n, level.work, 0, coarse.rhs, 0))
    append_cycle(levels, index + 1, diagonal, steps)
    steps.append(GridStep(PROLONG, n, coarse.cells, coarse.u, 0, level.u, 0))
    steps.append(GridStep(SMOOTH, n, 0, level.rhs, level.u, level.work, scale))
    steps.append(GridStep(SMOOTH, n, 0, level.rhs, level.work, level.u, scale))


struct Plan(Movable):
    var size: Int
    var entries: Int
    var z: Int
    var apply: GridStep
    var cycle: List[GridStep]

    def __init__(out self, cells: Int, stencil: Stencil):
        var size = (cells + 1) ** 2
        # The first four vectors are x, residual, direction and A*direction.
        var cursor = 4 * size
        var levels = List[Level]()
        var n = cells
        while n >= 2:
            var count = (n + 1) ** 2
            var rhs = size
            if n != cells:
                rhs = cursor
                cursor += count
            var u = cursor
            cursor += count
            var scratch = cursor
            if n != 2:
                cursor += count
            levels.append(Level(n, rhs, u, scratch))
            n //= 2
        self.size = size
        self.entries = cursor
        self.z = levels[0].u
        self.apply = GridStep(APPLY, cells, 0, 2 * size, 0, 3 * size, 0)
        self.cycle = []
        append_cycle(levels, 0, stencil.center, self.cycle)


@always_inline
def dot(a: Vec, b: Vec) -> Float64:
    return (a * b).reduce_add()


def _cpu_grid[operation: Int](step: GridStep, stencil: Stencil, data: VecPtr, threads: Int):
    var rows = step.cells - 1
    var workers = min(threads, rows) if step.cells >= 128 else 1

    def run(worker: Int) {imm}:
        for y in range(1 + rows * worker // workers, 1 + rows * (worker + 1) // workers):
            for x in range(1, step.cells):
                step.cell[operation](x, y, stencil, data)

    if workers == 1:
        run(0)
    else:
        strut_parallelize(run, workers)


def cpu_grid(step: GridStep, stencil: Stencil, data: VecPtr, threads: Int):
    # Specialize the inner loop for each stencil or transfer.
    if step.kind == APPLY:
        _cpu_grid[APPLY](step, stencil, data, threads)
    elif step.kind == RESIDUAL:
        _cpu_grid[RESIDUAL](step, stencil, data, threads)
    elif step.kind == SMOOTH_ZERO:
        _cpu_grid[SMOOTH_ZERO](step, stencil, data, threads)
    elif step.kind == SMOOTH:
        _cpu_grid[SMOOTH](step, stencil, data, threads)
    elif step.kind == RESTRICT:
        _cpu_grid[RESTRICT](step, stencil, data, threads)
    else:
        _cpu_grid[PROLONG](step, stencil, data, threads)


def cpu_reduce[
    update: Bool = False
](
    n: Int,
    a: VecPtr,
    b: VecPtr,
    threads: Int,
    x: Optional[VecPtr] = None,
    r: Optional[VecPtr] = None,
    alpha: Float64 = 0.0,
) -> Float64:
    var workers = min(n, threads) if n >= 16384 else 1
    var sums = List[Float64](length=workers, fill=0)
    var out = sums.unsafe_ptr()

    def run(worker: Int) {imm}:
        var sum = 0.0
        for i in range(n * worker // workers, n * (worker + 1) // workers):
            comptime if update:
                x.value()[unsafe_offset=i] += a[unsafe_offset=i] * alpha
                r.value()[unsafe_offset=i] -= b[unsafe_offset=i] * alpha
                sum += dot(r.value()[unsafe_offset=i], r.value()[unsafe_offset=i])
            else:
                sum += dot(a[unsafe_offset=i], b[unsafe_offset=i])
        out[unsafe_offset=worker] = sum

    if workers == 1:
        run(0)
    else:
        strut_parallelize(run, workers)
    var result = 0.0
    for sum in sums:
        result += sum
    return result


def cpu_solve(
    plan: Plan, stencil: Stencil, data: VecPtr, b: VecPtr, norm: Float64, threads: Int
) raises -> Int:
    var n = plan.size
    var x = data
    var r = data.unsafe_offset(n)
    var p = data.unsafe_offset(2 * n)
    var ap = data.unsafe_offset(3 * n)
    var z = data.unsafe_offset(plan.z)
    for i in range(n):
        x[unsafe_offset=i] = Vec(0.0)
        p[unsafe_offset=i] = Vec(0.0)
        r[unsafe_offset=i] = b[unsafe_offset=i]
    var old_rho = 1.0
    var target = TOLERANCE * TOLERANCE * norm
    var workers = min(n, threads) if n >= 16384 else 1
    for iteration in range(1, MAX_ITERATIONS + 1):
        for step in plan.cycle:
            cpu_grid(step, stencil, data, threads)
        var rho = cpu_reduce(n, r, z, threads)
        if rho <= 0.0 or not isfinite(rho):
            raise Error("CPU PCG preconditioner breakdown")
        var beta = rho / old_rho
        old_rho = rho

        def grow(worker: Int) {imm}:
            for i in range(n * worker // workers, n * (worker + 1) // workers):
                p[unsafe_offset=i] = z[unsafe_offset=i] + p[unsafe_offset=i] * beta

        if workers == 1:
            grow(0)
        else:
            strut_parallelize(grow, workers)
        cpu_grid(plan.apply, stencil, data, threads)
        var denom = cpu_reduce(n, p, ap, threads)
        if denom <= 0.0 or not isfinite(denom):
            raise Error("CPU PCG operator breakdown")
        if cpu_reduce[True](n, p, ap, threads, x, r, rho / denom) <= target:
            return iteration
    raise Error("CPU PCG reached the iteration limit")


def grid_kernel[
    operation: Int = -1
](
    data: Pointer[Float64, MutAnyOrigin],
    control: Pointer[Float64, MutAnyOrigin],
    kind_arg: Int32,
    cells_arg: Int32,
    other_arg: Int32,
    a_arg: Int32,
    b_arg: Int32,
    dest_arg: Int32,
    weight: Float64,
    center: Float64,
    horizontal: Float64,
    vertical: Float64,
    corner: Float64,
    cross: Float64,
):
    var kind = Int(kind_arg)
    var cells = Int(cells_arg)
    var other = Int(other_arg)
    var a = Int(a_arg)
    var b = Int(b_arg)
    var dest = Int(dest_arg)
    var x = block_idx.x * block_dim.x + thread_idx.x + 1
    var y = block_idx.y * block_dim.y + thread_idx.y + 1
    if x < cells and y < cells and control[unsafe_offset=STATUS] == 0.0:
        GridStep(kind, cells, other, a, b, dest, weight).cell[operation](
            x, y, Stencil(center, horizontal, vertical, corner, cross), data.unsafe_bitcast[Vec]()
        )


@always_inline
def block_sum(value: Float64) -> Float64:
    comptime if WAVE_REDUCE:
        return gpu_block_sum[block_size=BLOCK, broadcast=False](value)
    var shared = unsafe_stack_allocation[BLOCK, Float64, address_space=AddressSpace.SHARED]()
    var lane = thread_idx.x
    shared[unsafe_offset=lane] = value
    barrier()
    var stride = BLOCK // 2
    while stride > 0:
        if lane < stride:
            shared[unsafe_offset=lane] += shared[unsafe_offset=lane + stride]
        barrier()
        stride //= 2
    return shared[unsafe_offset=0]


def reduce_kernel(
    data: Pointer[Float64, MutAnyOrigin],
    control: Pointer[Float64, MutAnyOrigin],
    partial: Pointer[Float64, MutAnyOrigin],
    stage_arg: Int32,
    n_arg: Int32,
    z_arg: Int32,
):
    var stage = Int(stage_arg)
    var n = Int(n_arg)
    var z = Int(z_arg)
    if control[unsafe_offset=STATUS] != 0:
        return
    var x = data.unsafe_bitcast[Vec]()
    var r = x.unsafe_offset(n)
    var p = x.unsafe_offset(2 * n)
    var ap = x.unsafe_offset(3 * n)
    var sum = 0.0
    var first = block_idx.x * BLOCK + thread_idx.x
    var stride = grid_dim.x * BLOCK
    if stage == RHO:
        for i in range(first, n, stride):
            sum += dot(r[unsafe_offset=i], x[unsafe_offset=z + i])
    elif stage == ALPHA:
        for i in range(first, n, stride):
            sum += dot(p[unsafe_offset=i], ap[unsafe_offset=i])
    else:
        var alpha = control[unsafe_offset=ALPHA]
        for i in range(first, n, stride):
            x[unsafe_offset=i] += p[unsafe_offset=i] * alpha
            r[unsafe_offset=i] -= ap[unsafe_offset=i] * alpha
            sum += dot(r[unsafe_offset=i], r[unsafe_offset=i])
    var total = block_sum(sum)
    if thread_idx.x == 0:
        partial[unsafe_offset=block_idx.x] = total


def finish_kernel(
    control: Pointer[Float64, MutAnyOrigin],
    partial: Pointer[Float64, MutAnyOrigin],
    stage_arg: Int32,
    blocks_arg: Int32,
):
    var stage = Int(stage_arg)
    var blocks = Int(blocks_arg)
    if control[unsafe_offset=STATUS] != 0:
        return
    var lane = thread_idx.x
    var total = block_sum(partial[unsafe_offset=lane] if lane < blocks else 0.0)
    if lane != 0:
        return
    if not isfinite(total) or (stage != ITERATIONS and total <= 0.0):
        control[unsafe_offset=STATUS] = -1.0
    elif stage == RHO:
        control[unsafe_offset=BETA] = total / control[unsafe_offset=RHO]
        control[unsafe_offset=RHO] = total
    elif stage == ALPHA:
        control[unsafe_offset=ALPHA] = control[unsafe_offset=RHO] / total
    else:
        control[unsafe_offset=ITERATIONS] += 1.0
        if total <= control[unsafe_offset=TARGET]:
            control[unsafe_offset=STATUS] = 1.0


def grow_kernel(
    data: Pointer[Float64, MutAnyOrigin],
    control: Pointer[Float64, MutAnyOrigin],
    n_arg: Int32,
    z_arg: Int32,
):
    var n = Int(n_arg)
    var z = Int(z_arg)
    var i = block_idx.x * BLOCK + thread_idx.x
    if i < n and control[unsafe_offset=STATUS] == 0.0:
        var x = data.unsafe_bitcast[Vec]()
        var direction = 2 * n + i
        x[unsafe_offset=direction] = (
            x[unsafe_offset=z + i] + x[unsafe_offset=direction] * control[unsafe_offset=BETA]
        )


struct DeviceSolver(Copyable, Movable):
    var ctx: DeviceContext
    var data: DeviceBuffer[DType.float64]
    var x: DeviceBuffer[DType.float64]
    var r: DeviceBuffer[DType.float64]
    var p: DeviceBuffer[DType.float64]
    var control: DeviceBuffer[DType.float64]
    var partial: DeviceBuffer[DType.float64]
    var state: HostBuffer[DType.float64]
    var graph: Optional[DeviceGraph]

    def __init__(out self, plan: Plan, stencil: Stencil) raises:
        self.ctx = DeviceContext()
        self.data = self.ctx.enqueue_create_buffer[DType.float64](2 * plan.entries)
        self.data.enqueue_fill(0.0)
        self.x = self.data.create_sub_buffer[DType.float64](0, 2 * plan.size)
        self.r = self.data.create_sub_buffer[DType.float64](2 * plan.size, 2 * plan.size)
        self.p = self.data.create_sub_buffer[DType.float64](4 * plan.size, 2 * plan.size)
        self.control = self.ctx.enqueue_create_buffer[DType.float64](CONTROL_SIZE)
        self.partial = self.ctx.enqueue_create_buffer[DType.float64](BLOCK)
        self.state = self.ctx.enqueue_create_host_buffer[DType.float64](CONTROL_SIZE)
        self.graph = None
        self.ctx.synchronize()
        if getenv("STRUT_GPU_GRAPH") != "0":
            # Record the iterations between host checks once; each check replays them.
            def build(mut builder: DeviceGraphBuilder) raises {imm}:
                with builder.recording_context() as recording:
                    self.enqueue_iterations(recording, plan, stencil)

            self.graph = DeviceGraph.create(self.ctx, build)

    def enqueue_iterations(self, ctx: DeviceContext, plan: Plan, stencil: Stencil) raises:
        comptime assert CHECK_INTERVAL > 0 and MAX_ITERATIONS % CHECK_INTERVAL == 0
        var n = plan.size
        var vector_blocks = (n + BLOCK - 1) // BLOCK
        var blocks = min(BLOCK, vector_blocks)

        def launch[operation: Int](step: GridStep) raises {imm}:
            ctx.enqueue_function[grid_kernel[operation]](
                self.data,
                self.control,
                Int32(step.kind),
                Int32(step.cells),
                Int32(step.other_cells),
                Int32(step.a),
                Int32(step.b),
                Int32(step.dest),
                step.weight,
                stencil.center,
                stencil.horizontal,
                stencil.vertical,
                stencil.corner,
                stencil.cross,
                grid_dim=((step.cells + 30) // 32, (step.cells + 6) // 8),
                block_dim=(32, 8),
            )

        def reduction(stage: Int) raises {imm}:
            ctx.enqueue_function[reduce_kernel](
                self.data,
                self.control,
                self.partial,
                Int32(stage),
                Int32(n),
                Int32(plan.z),
                grid_dim=blocks,
                block_dim=BLOCK,
            )
            ctx.enqueue_function[finish_kernel](
                self.control,
                self.partial,
                Int32(stage),
                Int32(blocks),
                grid_dim=1,
                block_dim=BLOCK,
            )

        for _ in range(CHECK_INTERVAL):
            for step in plan.cycle:
                comptime if SPECIALIZE_GRID:
                    if step.kind == RESIDUAL:
                        launch[RESIDUAL](step)
                    elif step.kind == SMOOTH_ZERO:
                        launch[SMOOTH_ZERO](step)
                    elif step.kind == SMOOTH:
                        launch[SMOOTH](step)
                    elif step.kind == RESTRICT:
                        launch[RESTRICT](step)
                    else:
                        launch[PROLONG](step)
                else:
                    launch[-1](step)
            reduction(RHO)
            ctx.enqueue_function[grow_kernel](
                self.data,
                self.control,
                Int32(n),
                Int32(plan.z),
                grid_dim=vector_blocks,
                block_dim=BLOCK,
            )
            comptime if SPECIALIZE_GRID:
                launch[APPLY](plan.apply)
            else:
                launch[-1](plan.apply)
            reduction(ALPHA)
            reduction(ITERATIONS)

    def solve(
        self, plan: Plan, stencil: Stencil, rhs: VecPtr, solution: VecPtr, norm: Float64
    ) raises -> Int:
        var ctx = self.ctx
        self.x.enqueue_fill(0.0)
        self.p.enqueue_fill(0.0)
        self.r.enqueue_copy_from(rhs.unsafe_bitcast[Float64]())
        var state = self.state
        state[RHO] = 1.0
        state[BETA] = 0.0
        state[ALPHA] = 0.0
        state[TARGET] = TOLERANCE * TOLERANCE * norm
        state[ITERATIONS] = 0.0
        state[STATUS] = 0.0
        self.control.enqueue_copy_from(self.state)
        for _ in range(0, MAX_ITERATIONS, CHECK_INTERVAL):
            if self.graph:
                self.graph.value().replay()
            else:
                self.enqueue_iterations(ctx, plan, stencil)
            self.control.enqueue_copy_to(self.state)
            ctx.synchronize()
            if state[STATUS] == 1.0:
                self.x.enqueue_copy_to(solution.unsafe_bitcast[Float64]())
                ctx.synchronize()
                return Int(state[ITERATIONS])
            if state[STATUS] < 0.0:
                raise Error("GPU PCG breakdown")
        raise Error("GPU PCG reached the iteration limit")


def verify_stencil(nu: Float64, stencil: Stencil) raises:
    # Independently integrate Q1 cell forces with 2×2 Gauss quadrature.
    comptime CELLS = 4
    comptime PITCH = CELLS + 1
    var dx: Array[Int, 4] = [0, 1, 1, 0]
    var dy: Array[Int, 4] = [0, 0, 1, 1]
    var mu = 1.0 / (2.0 * (1.0 + nu))
    var lame = nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    var q = 0.5 / sqrt(3.0)
    var gauss: Array[Float64, 2] = [0.5 - q, 0.5 + q]
    var u = List[Vec](length=PITCH * PITCH, fill=Vec(0.0))
    var expected = u.copy()
    for y in range(1, CELLS):
        for x in range(1, CELLS):
            u[y * PITCH + x] = Vec(sin(Float64(x + 2 * y)), cos(Float64(2 * x + y)))
    for y in range(CELLS):
        for x in range(CELLS):
            for iy in range(2):
                for ix in range(2):
                    var py = gauss[iy]
                    var px = gauss[ix]
                    var gx: Array[Float64, 4] = [py - 1, 1 - py, py, -py]
                    var gy: Array[Float64, 4] = [px - 1, -px, px, 1 - px]
                    var ex = 0.0
                    var ey = 0.0
                    var shear = 0.0
                    for a in range(4):
                        var value = u[(y + dy[a]) * PITCH + x + dx[a]]
                        ex += gx[a] * value[0]
                        ey += gy[a] * value[1]
                        shear += gy[a] * value[0] + gx[a] * value[1]
                    var sx = (lame + 2 * mu) * ex + lame * ey
                    var sy = (lame + 2 * mu) * ey + lame * ex
                    var tau = mu * shear
                    for a in range(4):
                        expected[(y + dy[a]) * PITCH + x + dx[a]] += 0.25 * Vec(
                            gx[a] * sx + gy[a] * tau, gy[a] * sy + gx[a] * tau
                        )
    var input = vec_ptr(u.unsafe_ptr())
    for y in range(1, CELLS):
        for x in range(1, CELLS):
            var i = y * PITCH + x
            var error = expected[i] - stencil.apply(PITCH, i, input)
            if sqrt(dot(error, error)) > 1e-12 * stencil.center:
                raise Error("matrix-free stencil failed independent Gauss assembly")


def manufacture(
    cells: Int,
    load: Int,
    stencil: Stencil,
    exact: VecPtr,
    rhs: VecPtr,
):
    var pitch = cells + 1
    var kx = Float64(1 + load % 5)
    var ky = Float64(1 + (load // 5 + load) % 7)
    var xshape = List[Vec](length=pitch, fill=Vec(0.0))
    var yshape = xshape.copy()
    for i in range(1, cells):
        var t = Float64(i) * 3.141592653589793 / Float64(cells)
        xshape[i] = Vec(sin(kx * t), sin((ky + 1.0) * t))
        yshape[i] = Vec(sin(ky * t), sin((kx + 1.0) * t))
    for y in range(1, cells):
        for x in range(1, cells):
            exact[unsafe_offset=y * pitch + x] = xshape[x] * yshape[y] * Vec(1.0, -0.7)
    for y in range(1, cells):
        for x in range(1, cells):
            var i = y * pitch + x
            rhs[unsafe_offset=i] = stencil.apply(pitch, i, exact)


def run[gpu: Bool](cells: Int, stencil: Stencil, loads: Int, threads: Int) raises:
    var label = "gpu" if gpu else "cpu"
    var start = perf_counter_ns()
    var plan = Plan(cells, stencil)
    var n = plan.size
    var solver: Optional[DeviceSolver] = None
    var data = List[Vec](length=n if gpu else plan.entries, fill=Vec(0.0))
    var output = vec_ptr(data.unsafe_ptr())

    comptime if gpu:
        solver = DeviceSolver(plan, stencil)
    var setup = Float64(perf_counter_ns() - start) * 1e-6
    var exact = List[Vec](length=n, fill=Vec(0.0))
    var rhs = exact.copy()
    var exact_ptr = vec_ptr(exact.unsafe_ptr())
    var rhs_ptr = vec_ptr(rhs.unsafe_ptr())
    var first = 0.0
    var all = setup
    var pitch = cells + 1
    print(label, "setup", cells, -1, 0, setup, 0, 0, sep=",")
    for load in range(loads):
        manufacture(cells, load, stencil, exact_ptr, rhs_ptr)
        var norm = cpu_reduce(n, rhs_ptr, rhs_ptr, threads)
        var started = perf_counter_ns()
        var iterations: Int

        comptime if gpu:
            iterations = solver.value().solve(plan, stencil, rhs_ptr, output, norm)
        else:
            iterations = cpu_solve(plan, stencil, output, rhs_ptr, norm, threads)
        var time = Float64(perf_counter_ns() - started) * 1e-6
        if load == 0:
            first = time
        all += time
        var error = 0.0
        var residual = 0.0
        for y in range(1, cells):
            for x in range(1, cells):
                var i = y * pitch + x
                var e = exact_ptr[unsafe_offset=i] - output[unsafe_offset=i]
                var r = rhs_ptr[unsafe_offset=i] - stencil.apply(pitch, i, output)
                error += dot(e, e)
                residual += dot(r, r)
        var relative_error = sqrt(error / cpu_reduce(n, exact_ptr, exact_ptr, threads))
        var relative_residual = sqrt(residual / norm)
        if not (relative_residual <= 5e-8 and relative_error <= 5e-8):
            raise Error(label + " failed manufactured solution validation")
        print(
            label, "load", cells, load, iterations, time, relative_residual, relative_error, sep=","
        )
    print(label, "setup_plus_first", cells, 0, 0, setup + first, 0, 0, sep=",")
    print(label, "setup_plus_all", cells, -1, 0, all, 0, 0, sep=",")


def main() raises:
    var args = argv()
    var cells = Int(String(args[1])) if len(args) > 1 else 512
    var loads = Int(String(args[2])) if len(args) > 2 else 8
    var threads = Int(String(args[3])) if len(args) > 3 else 8
    var nu = atof(String(args[4])) if len(args) > 4 else 0.30
    var engine = String(args[5]) if len(args) > 5 else "both"
    if (
        len(args) > 6
        or cells < 8
        or cells > 4096
        or (cells & (cells - 1)) != 0
        or loads < 1
        or threads < 1
        or not (0.0 <= nu < 0.5)
        or (engine != "both" and engine != "cpu" and engine != "gpu")
    ):
        raise Error(
            "usage: plane_strain [power-of-two cells 8..4096] [loads] [CPU threads] [nu in [0,"
            " 0.5)] [both|cpu|gpu]"
        )
    var stencil = Stencil.from_poisson(nu)
    verify_stencil(nu, stencil)
    print("engine,kind,cells,load,iterations,ms,relative_residual,relative_solution_error")
    if engine != "gpu":
        run[False](cells, stencil, loads, threads)
    if engine != "cpu":
        comptime if has_accelerator():
            run[True](cells, stencil, loads, threads)
        else:
            raise Error("This plane-strain build has no supported GPU target")
