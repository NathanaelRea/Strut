"""Standalone CPU/GPU replay of Strut's Steel02 and Concrete01 fiber updates."""

from std.algorithm import vectorize
from std.collections import List
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceContext, DeviceGraph, DeviceGraphBuilder
from materials import UniMaterialDef, UniMaterialState, uniaxial_commit, uniaxial_set_trial_strain
from sections.fiber_kernels import _concrete01_eval_simd_step, _steel02_eval_simd_step
from solver.parallel import strut_parallelize
from solver.simd_contiguous import FLOAT64_SIMD_WIDTH
from std.ffi import external_call
from std.memory.alloc import unsafe_alloc
from std.os import getenv
from std.sys import argv, size_of
from solver.threads import solver_thread_count
from std.sys._libc import fclose, FILE_ptr
from tag_types import UniMaterialTypeTag
from std.time import perf_counter_ns


comptime STATE_FIELDS = 11
comptime PARAM_FIELDS = 9
comptime THREADS = 256
comptime STEPS = 40
comptime AUDIT_MAX_FIBERS = 16384


@always_inline
def _update[
    steel: Bool, width: Int
](
    state: MutPointer[Float64, _],
    strain_params: Pointer[Float64, _],
    defs: Pointer[Float64, _],
    n: Int,
    i: Int,
    group: Int,
    movement: Float64,
    gravity: Float64,
):
    var mat = defs.unsafe_offset(group * PARAM_FIELDS)
    var strain = (
        strain_params.unsafe_load[width=width, alignment=1](i) * movement
        + strain_params.unsafe_load[width=width, alignment=1](n + i) * gravity
    )

    comptime if steel:
        var response = _steel02_eval_simd_step[width](
            strain,
            state.unsafe_load[width=width, alignment=1](i),
            state.unsafe_load[width=width, alignment=1](n + i),
            state.unsafe_load[width=width, alignment=1](2 * n + i),
            state.unsafe_load[width=width, alignment=1](3 * n + i),
            state.unsafe_load[width=width, alignment=1](4 * n + i),
            state.unsafe_load[width=width, alignment=1](5 * n + i),
            state.unsafe_load[width=width, alignment=1](6 * n + i),
            state.unsafe_load[width=width, alignment=1](7 * n + i),
            state.unsafe_load[width=width, alignment=1](8 * n + i),
            state.unsafe_load[width=width, alignment=1](9 * n + i),
            state.unsafe_load[width=width, alignment=1](10 * n + i).cast[DType.int32](),
            mat[unsafe_offset=0],
            mat[unsafe_offset=1],
            mat[unsafe_offset=2],
            mat[unsafe_offset=3],
            mat[unsafe_offset=4],
            mat[unsafe_offset=5],
            0.0,
            0.0,
            0.0,
            mat[unsafe_offset=6],
            mat[unsafe_offset=7],
            0.0,
            mat[unsafe_offset=8],
            mat[unsafe_offset=8],
        )
        state.unsafe_store[alignment=1](i, response[0])
        state.unsafe_store[alignment=1](n + i, response[1])
        state.unsafe_store[alignment=1](2 * n + i, response[2])
        state.unsafe_store[alignment=1](3 * n + i, response[3])
        state.unsafe_store[alignment=1](4 * n + i, response[4])
        state.unsafe_store[alignment=1](5 * n + i, response[5])
        state.unsafe_store[alignment=1](6 * n + i, response[6])
        state.unsafe_store[alignment=1](7 * n + i, response[7])
        state.unsafe_store[alignment=1](8 * n + i, response[8])
        state.unsafe_store[alignment=1](9 * n + i, response[9])
        state.unsafe_store[alignment=1](10 * n + i, response[10].cast[DType.float64]())
    else:
        var concrete = _concrete01_eval_simd_step[width](
            strain,
            state.unsafe_load[width=width, alignment=1](i),
            state.unsafe_load[width=width, alignment=1](n + i),
            state.unsafe_load[width=width, alignment=1](2 * n + i),
            state.unsafe_load[width=width, alignment=1](3 * n + i),
            state.unsafe_load[width=width, alignment=1](4 * n + i),
            state.unsafe_load[width=width, alignment=1](5 * n + i),
            mat[unsafe_offset=0],
            mat[unsafe_offset=1],
            mat[unsafe_offset=2],
            mat[unsafe_offset=3],
            mat[unsafe_offset=4],
            mat[unsafe_offset=5],
        )
        state.unsafe_store[alignment=1](i, strain)
        state.unsafe_store[alignment=1](n + i, concrete[0])
        state.unsafe_store[alignment=1](2 * n + i, concrete[1])
        state.unsafe_store[alignment=1](3 * n + i, concrete[2])
        state.unsafe_store[alignment=1](4 * n + i, concrete[3])
        state.unsafe_store[alignment=1](5 * n + i, concrete[4])


def _gpu_tagged(
    state: Pointer[Float64, MutAnyOrigin],
    strains: Pointer[Float64, MutAnyOrigin],
    defs: Pointer[Float64, MutAnyOrigin],
    ids: Pointer[Int32, MutAnyOrigin],
    n_arg: Int64,
    steel_groups_arg: Int32,
    movement: Float64,
    gravity: Float64,
):
    var n = Int(n_arg)
    var steel_groups = Int(steel_groups_arg)
    var i = Int(block_idx.x * block_dim.x + thread_idx.x)
    if i < n:
        var group = Int(ids[unsafe_offset=i])
        if group < steel_groups:
            _update[True, 1](state, strains, defs, n, i, group, movement, gravity)
        else:
            _update[False, 1](state, strains, defs, n, i, group, movement, gravity)


def _gpu_grouped[
    steel: Bool
](
    state: Pointer[Float64, MutAnyOrigin],
    strains: Pointer[Float64, MutAnyOrigin],
    defs: Pointer[Float64, MutAnyOrigin],
    n_arg: Int64,
    first_arg: Int64,
    end_arg: Int64,
    group_arg: Int32,
    movement: Float64,
    gravity: Float64,
):
    var n = Int(n_arg)
    var first = Int(first_arg)
    var end = Int(end_arg)
    var group = Int(group_arg)
    var i = first + Int(block_idx.x * block_dim.x + thread_idx.x)
    if i < end:
        _update[steel, 1](state, strains, defs, n, i, group, movement, gravity)


def _cpu_grouped[
    steel: Bool
](
    state: Pointer[Float64, MutUntrackedOrigin],
    strains: Pointer[Float64, MutUntrackedOrigin],
    defs: Pointer[Float64, MutUntrackedOrigin],
    n: Int,
    first: Int,
    end: Int,
    group: Int,
    movement: Float64,
    gravity: Float64,
    workers: Int,
):
    def work(worker: Int) {imm}:
        var start = first + worker * (end - first) // workers
        var count = first + (worker + 1) * (end - first) // workers - start

        def chunk[width: Int](i: Int) {imm}:
            _update[steel, width](state, strains, defs, n, start + i, group, movement, gravity)

        vectorize[FLOAT64_SIMD_WIDTH](count, chunk)

    strut_parallelize(work, workers)


def _reset(
    state: Pointer[Float64, MutUntrackedOrigin],
    defs: Pointer[Float64, MutUntrackedOrigin],
    ids: Pointer[Int32, MutUntrackedOrigin],
    n: Int,
    steel_groups: Int,
):
    for i in range(n):
        var group = Int(ids[unsafe_offset=i])
        var mat = defs.unsafe_offset(group * PARAM_FIELDS)
        for field in range(STATE_FIELDS):
            state[unsafe_offset=field * n + i] = 0
        if group < steel_groups:
            state[unsafe_offset=2 * n + i] = mat[unsafe_offset=1]
            state[unsafe_offset=3 * n + i] = -mat[unsafe_offset=7]
            state[unsafe_offset=4 * n + i] = mat[unsafe_offset=7]
        else:
            state[unsafe_offset=2 * n + i] = mat[unsafe_offset=4]
            state[unsafe_offset=5 * n + i] = mat[unsafe_offset=4]


def _open(var path: String, writing: Bool) raises -> FILE_ptr:
    var mode = "wb" if writing else "rb"
    var file = external_call["fopen", FILE_ptr](path.as_c_string_span(), mode.as_c_string_span())
    if not file:
        raise Error("could not open " + path)
    return file


def _read[T: AnyType](file: FILE_ptr, destination: MutPointer[T, _], count: Int) raises:
    if external_call["fread", UInt](destination, UInt(size_of[T]()), UInt(count), file) != UInt(
        count
    ):
        raise Error("truncated fiber benchmark input")


def _write_results(path: String, data: Pointer[Float64, _], count: Int) raises:
    var file = _open(path, True)
    var written = external_call["fwrite", UInt](data, UInt(8), UInt(count), file)
    if fclose(file) != 0 or written != UInt(count):
        raise Error("could not write fiber benchmark results")


def _load_step(step: Int) -> Tuple[Float64, Float64]:
    if step < 10:
        return (0.0, Float64(step + 1) / 10.0)
    # Six-step pulses with tension, compression and reversals. Strain history is
    # synthetic for this benchmark. The model supplies material definitions and counts.
    var phase = (step - 10) % 6
    var pulse: Array[Float64, 6] = [0.25, 1.0, 0.35, -0.4, -1.0, -0.1]
    var swing = pulse[phase] * (0.5 + 0.1 * Float64((step - 10) // 6))
    return (swing, 1.0)


def _cpu_oracle(
    defs: Pointer[Float64, MutUntrackedOrigin],
    strains: Pointer[Float64, MutUntrackedOrigin],
    ids: Pointer[Int32, MutUntrackedOrigin],
    steel_groups: Int,
    n: Int,
    result: Pointer[Float64, MutUntrackedOrigin],
):
    for i in range(n):
        var group = Int(ids[unsafe_offset=i])
        var mat = defs.unsafe_offset(group * PARAM_FIELDS)
        var material: UniMaterialDef
        if group < steel_groups:
            material = UniMaterialDef(
                UniMaterialTypeTag.Steel02,
                mat[unsafe_offset=0],
                mat[unsafe_offset=1],
                mat[unsafe_offset=2],
                mat[unsafe_offset=3],
                mat[unsafe_offset=4],
                mat[unsafe_offset=5],
                0.0,
                1.0,
                0.0,
                1.0,
                0.0,
            )
        else:
            material = UniMaterialDef(
                UniMaterialTypeTag.Concrete01,
                mat[unsafe_offset=0],
                mat[unsafe_offset=1],
                mat[unsafe_offset=2],
                mat[unsafe_offset=3],
            )
        var state = UniMaterialState(material)
        for step in range(STEPS):
            var movement, gravity = _load_step(step)
            var strain = (
                strains[unsafe_offset=i] * movement + strains[unsafe_offset=n + i] * gravity
            )
            uniaxial_set_trial_strain(material, state, strain)
            result[unsafe_offset=2 * step * n + i] = state.sig_t
            result[unsafe_offset=(2 * step + 1) * n + i] = state.tangent_t
            uniaxial_commit(state)


def _cpu_run(
    state_ptr: Pointer[Float64, MutUntrackedOrigin],
    def_ptr: Pointer[Float64, MutUntrackedOrigin],
    strain_ptr: Pointer[Float64, MutUntrackedOrigin],
    ids: Pointer[Int32, MutUntrackedOrigin],
    offsets: List[Int],
    steel_groups: Int,
    n: Int,
    workers: Int,
    samples: Int,
    output: String,
) raises:
    var audit: Optional[Pointer[Float64, MutUntrackedOrigin]] = None
    if n <= AUDIT_MAX_FIBERS:
        audit = unsafe_alloc[Float64](2 * n * STEPS)
    for sample in range(samples + 1):
        _reset(state_ptr, def_ptr, ids, n, steel_groups)
        var start_ns = perf_counter_ns()
        for step in range(STEPS):
            var movement, gravity = _load_step(step)
            for group in range(len(offsets) - 1):
                var start = offsets[group]
                var end = offsets[group + 1]
                if start == end:
                    continue
                if group < steel_groups:
                    _cpu_grouped[True](
                        state_ptr,
                        strain_ptr,
                        def_ptr,
                        n,
                        start,
                        end,
                        group,
                        movement,
                        gravity,
                        workers,
                    )
                else:
                    _cpu_grouped[False](
                        state_ptr,
                        strain_ptr,
                        def_ptr,
                        n,
                        start,
                        end,
                        group,
                        movement,
                        gravity,
                        workers,
                    )
            if audit and sample == 0:
                for i in range(2 * n):
                    audit.value()[unsafe_offset=step * 2 * n + i] = state_ptr[unsafe_offset=n + i]
        var elapsed_ns = perf_counter_ns() - start_ns
        if sample > 0:
            print("cpu_grouped", Float64(elapsed_ns) * 1e-9)
    _write_results(output, state_ptr.unsafe_offset(n), 2 * n)
    if audit:
        _write_results(output + ".history", audit.value(), 2 * n * STEPS)
        audit.value().unsafe_free()


def _gpu_run[
    grouped: Bool
](
    ctx: DeviceContext,
    host_ptr: Pointer[Float64, MutUntrackedOrigin],
    defs: Pointer[Float64, MutUntrackedOrigin],
    strains: Pointer[Float64, MutUntrackedOrigin],
    ids: Pointer[Int32, MutUntrackedOrigin],
    offsets: List[Int],
    steel_groups: Int,
    n: Int,
    samples: Int,
    output: String,
) raises:
    var state = ctx.enqueue_create_buffer[DType.float64](STATE_FIELDS * n)
    var parameters = ctx.enqueue_create_buffer[DType.float64](PARAM_FIELDS * (len(offsets) - 1))
    var strains_gpu = ctx.enqueue_create_buffer[DType.float64](2 * n)
    var groups_gpu = ctx.enqueue_create_buffer[DType.int32](n)
    with parameters.map_to_host() as host:
        for i in range(PARAM_FIELDS * (len(offsets) - 1)):
            host[i] = defs[unsafe_offset=i]
    with strains_gpu.map_to_host() as host:
        for i in range(2 * n):
            host[i] = strains[unsafe_offset=i]
    with groups_gpu.map_to_host() as host:
        for i in range(n):
            host[i] = ids[unsafe_offset=i]
    _reset(host_ptr, defs, ids, n, steel_groups)
    var audit: Optional[Pointer[Float64, MutUntrackedOrigin]] = None
    if n <= AUDIT_MAX_FIBERS:
        audit = unsafe_alloc[Float64](2 * n * STEPS)

    def enqueue_step(context: DeviceContext, step: Int) raises {imm}:
        var movement, gravity = _load_step(step)
        comptime if grouped:
            for group in range(len(offsets) - 1):
                var start = offsets[group]
                var end = offsets[group + 1]
                if start == end:
                    continue
                var blocks = (end - start + THREADS - 1) // THREADS
                if group < steel_groups:
                    context.enqueue_function[_gpu_grouped[True]](
                        state,
                        strains_gpu,
                        parameters,
                        Int64(n),
                        Int64(start),
                        Int64(end),
                        Int32(group),
                        movement,
                        gravity,
                        grid_dim=blocks,
                        block_dim=THREADS,
                    )
                else:
                    context.enqueue_function[_gpu_grouped[False]](
                        state,
                        strains_gpu,
                        parameters,
                        Int64(n),
                        Int64(start),
                        Int64(end),
                        Int32(group),
                        movement,
                        gravity,
                        grid_dim=blocks,
                        block_dim=THREADS,
                    )
        else:
            context.enqueue_function[_gpu_tagged](
                state,
                strains_gpu,
                parameters,
                groups_gpu,
                Int64(n),
                Int32(steel_groups),
                movement,
                gravity,
                grid_dim=(n + THREADS - 1) // THREADS,
                block_dim=THREADS,
            )

    def record(mut builder: DeviceGraphBuilder) raises {imm}:
        with builder.recording_context() as recording:
            for step in range(STEPS):
                enqueue_step(recording, step)

    var graph: Optional[DeviceGraph] = None
    for sample in range(samples + 1):
        with state.map_to_host() as host:
            for i in range(STATE_FIELDS * n):
                host[i] = host_ptr[unsafe_offset=i]
        ctx.synchronize()
        var start_ns = perf_counter_ns()
        if graph:
            graph.value().replay()
        else:
            for step in range(STEPS):
                enqueue_step(ctx, step)
                if audit and sample == 0:
                    with state.map_to_host() as host:
                        for i in range(2 * n):
                            audit.value()[unsafe_offset=step * 2 * n + i] = host[n + i]
        ctx.synchronize()
        var elapsed_ns = perf_counter_ns() - start_ns
        var label = "gpu_grouped" if grouped else "gpu_tagged"
        if sample > 0:
            print(label, Float64(elapsed_ns) * 1e-9)
        elif getenv("STRUT_GPU_GRAPH") != "0":
            # Warmup retains step-by-step audit readback. Timed samples replay the full history.
            graph = DeviceGraph.create(ctx, record)
    with state.map_to_host() as host:
        for i in range(2 * n):
            host_ptr[unsafe_offset=i] = host[n + i]
    _write_results(output, host_ptr, 2 * n)
    if audit:
        _write_results(output + ".history", audit.value(), 2 * n * STEPS)
        audit.value().unsafe_free()


def main() raises:
    var args = argv()
    if len(args) != 6:
        raise Error("usage: sweep input cpu|gpu_grouped|gpu_tagged|oracle samples workers output")
    var mode = String(args[2])
    var workers = solver_thread_count() if args[4] == "auto" else Int(args[4])
    var samples = Int(args[3])
    var output = String(args[5])
    var file = _open(String(args[1]), False)
    var header: Array[Int, 3] = [0, 0, 0]
    _read(file, Pointer(to=header).unsafe_bitcast[Int](), 3)
    var n = header[0]
    var groups = header[1]
    var steel_groups = header[2]
    if (
        n <= 0
        or groups <= 0
        or steel_groups < 0
        or steel_groups > groups
        or workers <= 0
        or samples <= 0
    ):
        raise Error("invalid fiber benchmark dimensions")
    var offsets = List[Int](length=groups + 1, fill=0)
    _read(file, offsets.unsafe_ptr(), len(offsets))
    var defs = unsafe_alloc[Float64](PARAM_FIELDS * groups)
    _read(file, defs, PARAM_FIELDS * groups)
    var ids = unsafe_alloc[Int32](n)
    _read(file, ids, n)
    var strains = unsafe_alloc[Float64](2 * n)
    _read(file, strains, 2 * n)
    _ = fclose(file)

    var state = unsafe_alloc[Float64](STATE_FIELDS * n)
    if mode == "oracle":
        if n > AUDIT_MAX_FIBERS:
            raise Error("scalar correctness oracle is limited to 16384 fibers")
        var result = unsafe_alloc[Float64](2 * n * STEPS)
        _cpu_oracle(defs, strains, ids, steel_groups, n, result)
        _write_results(output, result, 2 * n * STEPS)
        result.unsafe_free()
    elif mode == "cpu":
        _cpu_run(state, defs, strains, ids, offsets, steel_groups, n, workers, samples, output)
    else:
        with DeviceContext() as ctx:
            if mode == "gpu_grouped":
                _gpu_run[True](
                    ctx, state, defs, strains, ids, offsets, steel_groups, n, samples, output
                )
            elif mode == "gpu_tagged":
                _gpu_run[False](
                    ctx, state, defs, strains, ids, offsets, steel_groups, n, samples, output
                )
            else:
                raise Error("unknown sweep mode " + mode)
    state.unsafe_free()
    strains.unsafe_free()
    ids.unsafe_free()
    defs.unsafe_free()
