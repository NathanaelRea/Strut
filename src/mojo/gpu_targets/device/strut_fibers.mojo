"""Device-resident material histories and section sums for 3D fiber sections.

Each device serves one material family. Every instance owns `stride` fiber
slots (a multiple of 8, padding included). A group shares one material
definition and one `stride`-long geometry table across its instances.

A trial evaluates each fiber against the committed history and writes nine
section sums. Concrete02 also retains its most recent trial stress and
tangent for the near-zero increment branch. `commit` re-evaluates the last
deformations still on the device and updates the committed history in place.

Eight threads serve one section instance. Thread `lane` walks fibers `lane`,
`lane + 8`, ... in order, which is the accumulation order of one lane of the
host's 8-wide SIMD sums. Lane 0 then adds the eight partial sums in the order
of `SIMD.reduce_add`: ((0 + 4) + (2 + 6)) + ((1 + 5) + (3 + 7)).

Each state field occupies `n = count * stride` slots, addressed by
`instance * stride + fiber` within that field.

- Steel02: eps, sig, epsmin, epsmax, epspl, epss0, sigs0, epsr, sigr,
  and a separate Int32 kon array (76 bytes per slot). The step computes
  its tangent from these values and the material parameters.
- Concrete01: eps, sig, tangent, min_strain, end_strain, unload_slope
  (48 bytes per slot).
- Concrete02: sig, tangent, ecmin, dept, trial sig, trial tangent
  (48 bytes per slot). The committed deformation and the two validity bits
  occupy 32 bytes per instance after the fiber fields.
"""

from tuning.gpu import (
    GPU_FIBER_THREADS as _THREADS,
    GPU_FIBER_LANES as _LANES,
)
from max.gpu import block_dim, block_idx, thread_idx
from std.os import abort
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.sync import barrier
from sections.concrete_simd import _concrete01_eval_simd_step, _concrete02_eval_simd_step
from sections.steel02_simd import _simd_abs_float64, _steel02_eval_simd_step
from std.collections import List
from std.memory import AddressSpace, unsafe_stack_allocation

comptime _STEEL02 = 0
comptime _CONCRETE01 = 1
comptime _CONCRETE02 = 2
comptime _STEEL02_STATE_FIELDS = 9
comptime _CONCRETE01_STATE_FIELDS = 6
comptime _CONCRETE02_STATE_FIELDS = 6
comptime _CONCRETE02_DEFORMATION_FIELDS = 4
comptime _CONCRETE02_HAS_COMMIT = 1
comptime _CONCRETE02_HAS_TRIAL = 2
comptime _INPUT_PARAMS = 11
comptime _SUMS = 9

# Steel02 parameter row: 0 fy, 1 e0, 2 b, 3 r0, 4 cr1, 5 cr2, 6 a1, 7 a3,
# 8 sigini, 9 esh, 10 epsy, 11 sigini / e0, 12 1 / (2 (a4 epsy)),
# 13 1 / (2 (a2 epsy)), 14 virgin strain, 15 virgin stress.
comptime _STEEL02_PARAM_FIELDS = 16
# Concrete01 parameter row: fpc, epsc0, fpcu, epscu, ec0, softening tangent.
comptime _CONCRETE01_PARAM_FIELDS = 6
# Concrete02 parameter row: fc, epsc0, fcu, epscu, ft, ets, ec0,
# eps0_tension, epsu_tension, epsr, sigmr.
comptime _CONCRETE02_PARAM_FIELDS = 11


@always_inline
def _param_fields[family: Int]() -> Int:
    comptime if family == _STEEL02:
        return _STEEL02_PARAM_FIELDS
    elif family == _CONCRETE01:
        return _CONCRETE01_PARAM_FIELDS
    else:
        return _CONCRETE02_PARAM_FIELDS


def _steel_virgin(
    state: Pointer[Float64, MutAnyOrigin],
    kon: Pointer[Int32, MutAnyOrigin],
    groups: Pointer[Int32, MutAnyOrigin],
    params: Pointer[Float64, MutAnyOrigin],
    count: Int32,
    stride: Int32,
):
    """One thread per slot: the state `fiber_section3d_runtime_alloc_instances` creates."""
    var n = Int(count) * Int(stride)
    var i = Int(block_idx.x * block_dim.x + thread_idx.x)
    if i < n:
        var group = Int(groups[unsafe_offset=i // Int(stride)])
        var mat = params.unsafe_offset(_STEEL02_PARAM_FIELDS * group)
        var epsy = mat[unsafe_offset=10]
        state[unsafe_offset=i] = mat[unsafe_offset=14]
        state[unsafe_offset=n + i] = mat[unsafe_offset=15]
        state[unsafe_offset=2 * n + i] = -epsy
        state[unsafe_offset=3 * n + i] = epsy
        state[unsafe_offset=4 * n + i] = 0.0
        state[unsafe_offset=5 * n + i] = 0.0
        state[unsafe_offset=6 * n + i] = 0.0
        state[unsafe_offset=7 * n + i] = 0.0
        state[unsafe_offset=8 * n + i] = 0.0
        kon[unsafe_offset=i] = 0


def _concrete_virgin[
    family: Int
](
    state: Pointer[Float64, MutAnyOrigin],
    groups: Pointer[Int32, MutAnyOrigin],
    params: Pointer[Float64, MutAnyOrigin],
    count: Int32,
    stride: Int32,
):
    var n = Int(count) * Int(stride)
    var i = Int(block_idx.x * block_dim.x + thread_idx.x)
    if i < n:
        var group = Int(groups[unsafe_offset=i // Int(stride)])
        var mat = params.unsafe_offset(_param_fields[family]() * group)
        state[unsafe_offset=i] = 0.0
        comptime if family == _CONCRETE01:
            var ec0 = mat[unsafe_offset=4]
            state[unsafe_offset=n + i] = 0.0
            state[unsafe_offset=2 * n + i] = ec0
            state[unsafe_offset=3 * n + i] = 0.0
            state[unsafe_offset=4 * n + i] = 0.0
            state[unsafe_offset=5 * n + i] = ec0
        else:
            var ec0 = mat[unsafe_offset=6]
            state[unsafe_offset=n + i] = ec0
            state[unsafe_offset=2 * n + i] = 0.0
            state[unsafe_offset=3 * n + i] = 0.0
            state[unsafe_offset=4 * n + i] = 0.0
            state[unsafe_offset=5 * n + i] = ec0
            if i < Int(count):
                var base = _CONCRETE02_STATE_FIELDS * n + _CONCRETE02_DEFORMATION_FIELDS * i
                comptime for field in range(_CONCRETE02_DEFORMATION_FIELDS):
                    state[unsafe_offset=base + field] = 0.0


def _concrete02_revert(state: Pointer[Float64, MutAnyOrigin], count: Int32, stride: Int32):
    var instance = Int(block_idx.x * block_dim.x + thread_idx.x)
    if instance < Int(count):
        var n = Int(count) * Int(stride)
        var status_slot = (
            _CONCRETE02_STATE_FIELDS * n + _CONCRETE02_DEFORMATION_FIELDS * instance + 3
        )
        var status = Int(state[unsafe_offset=status_slot])
        state[unsafe_offset=status_slot] = Float64(status & _CONCRETE02_HAS_COMMIT)


def _fiber_sweep[
    family: Int, commit: Bool
](
    state: Pointer[Float64, MutAnyOrigin],
    kon: Pointer[Int32, MutAnyOrigin],
    groups: Pointer[Int32, MutAnyOrigin],
    params: Pointer[Float64, MutAnyOrigin],
    geometry: Pointer[Float64, MutAnyOrigin],
    deformations: Pointer[Float64, MutAnyOrigin],
    responses: Pointer[Float64, MutAnyOrigin],
    count: Int32,
    stride_arg: Int32,
):
    """Eight threads per instance. Trial writes `responses`; commit writes the history."""
    var thread = Int(thread_idx.x)
    var instance = (Int(block_idx.x) * _THREADS + thread) // _LANES
    var lane = thread % _LANES
    var active = instance < Int(count)
    var deformation_base = 0
    var status = 0
    comptime if family == _CONCRETE02:
        if active:
            var n = Int(count) * Int(stride_arg)
            deformation_base = (
                _CONCRETE02_STATE_FIELDS * n + _CONCRETE02_DEFORMATION_FIELDS * instance
            )
            status = Int(state[unsafe_offset=deformation_base + 3])
            comptime if commit:
                active = (status & _CONCRETE02_HAS_TRIAL) != 0

    var acc_n = 0.0
    var acc_my = 0.0
    var acc_mz_neg = 0.0
    var acc_k11 = 0.0
    var acc_k12 = 0.0
    var acc_k13_neg = 0.0
    var acc_k22 = 0.0
    var acc_k23_neg = 0.0
    var acc_k33 = 0.0

    if active:
        var stride = Int(stride_arg)
        var n = Int(count) * stride
        var group = Int(groups[unsafe_offset=instance])
        var mat = params.unsafe_offset(_param_fields[family]() * group)
        var shape = geometry.unsafe_offset(3 * stride * group)
        # Load the specialized parameter row outside the fiber loop.
        var p0 = mat[unsafe_offset=0]
        var p1 = mat[unsafe_offset=1]
        var p2 = mat[unsafe_offset=2]
        var p3 = mat[unsafe_offset=3]
        var p4 = mat[unsafe_offset=4]
        var p5 = mat[unsafe_offset=5]
        var p6 = mat[unsafe_offset=6] if family != _CONCRETE01 else 0.0
        var p7 = mat[unsafe_offset=7] if family != _CONCRETE01 else 0.0
        var p8 = mat[unsafe_offset=8] if family != _CONCRETE01 else 0.0
        var p9 = mat[unsafe_offset=9] if family != _CONCRETE01 else 0.0
        var p10 = mat[unsafe_offset=10] if family != _CONCRETE01 else 0.0
        var p11 = mat[unsafe_offset=11] if family == _STEEL02 else 0.0
        var p12 = mat[unsafe_offset=12] if family == _STEEL02 else 0.0
        var p13 = mat[unsafe_offset=13] if family == _STEEL02 else 0.0
        var eps0 = deformations[unsafe_offset=3 * instance]
        var kappa_y = deformations[unsafe_offset=3 * instance + 1]
        var kappa_z = deformations[unsafe_offset=3 * instance + 2]
        var first = instance * stride
        var eps0_c = 0.0
        var kappa_y_c = 0.0
        var kappa_z_c = 0.0
        comptime if family == _CONCRETE02:
            eps0_c = state[unsafe_offset=deformation_base]
            kappa_y_c = state[unsafe_offset=deformation_base + 1]
            kappa_z_c = state[unsafe_offset=deformation_base + 2]

        for fiber in range(lane, stride, _LANES):
            var i = first + fiber
            var y = shape[unsafe_offset=3 * fiber]
            var z = shape[unsafe_offset=3 * fiber + 1]
            # Use the same operation order as the CPU fiber kernels.
            var trial_eps = eps0 + z * kappa_y - y * kappa_z
            var stress = 0.0
            var tangent = 0.0
            comptime if family == _STEEL02:
                var step = _steel02_eval_simd_step[1](
                    trial_eps,
                    state[unsafe_offset=i],
                    state[unsafe_offset=n + i],
                    # The committed tangent never reaches an output.
                    p1,
                    state[unsafe_offset=2 * n + i],
                    state[unsafe_offset=3 * n + i],
                    state[unsafe_offset=4 * n + i],
                    state[unsafe_offset=5 * n + i],
                    state[unsafe_offset=6 * n + i],
                    state[unsafe_offset=7 * n + i],
                    state[unsafe_offset=8 * n + i],
                    kon[unsafe_offset=i],
                    p0,
                    p1,
                    p2,
                    p3,
                    p4,
                    p5,
                    p6,
                    p7,
                    p8,
                    p9,
                    p10,
                    p11,
                    p12,
                    p13,
                )
                comptime if commit:
                    state[unsafe_offset=i] = step[0]
                    state[unsafe_offset=n + i] = step[1]
                    state[unsafe_offset=2 * n + i] = step[3]
                    state[unsafe_offset=3 * n + i] = step[4]
                    state[unsafe_offset=4 * n + i] = step[5]
                    state[unsafe_offset=5 * n + i] = step[6]
                    state[unsafe_offset=6 * n + i] = step[7]
                    state[unsafe_offset=7 * n + i] = step[8]
                    state[unsafe_offset=8 * n + i] = step[9]
                    kon[unsafe_offset=i] = step[10]
                else:
                    stress = step[1]
                    tangent = step[2]
            elif family == _CONCRETE01:
                var strain_c = state[unsafe_offset=i]
                var step = _concrete01_eval_simd_step[1](
                    trial_eps,
                    strain_c,
                    state[unsafe_offset=n + i],
                    state[unsafe_offset=2 * n + i],
                    state[unsafe_offset=3 * n + i],
                    state[unsafe_offset=4 * n + i],
                    state[unsafe_offset=5 * n + i],
                    p0,
                    p1,
                    p2,
                    p3,
                    p4,
                    p5,
                )
                comptime if commit:
                    var unchanged = (
                        _simd_abs_float64[1](trial_eps - strain_c) < 2.220446049250313e-16
                    )
                    state[unsafe_offset=i] = strain_c if unchanged else trial_eps
                    state[unsafe_offset=n + i] = step[0]
                    state[unsafe_offset=2 * n + i] = step[1]
                    state[unsafe_offset=3 * n + i] = step[2]
                    state[unsafe_offset=4 * n + i] = step[3]
                    state[unsafe_offset=5 * n + i] = step[4]
                else:
                    stress = step[0]
                    tangent = step[1]
            else:
                var strain_c = (
                    eps0_c + z * kappa_y_c - y * kappa_z_c if (status & _CONCRETE02_HAS_COMMIT)
                    != 0 else 0.0
                )
                var sig_c = state[unsafe_offset=i]
                var previous_stress = 0.0
                var previous_tangent = 0.0
                comptime if not commit:
                    if (status & _CONCRETE02_HAS_TRIAL) != 0:
                        previous_stress = state[unsafe_offset=4 * n + i]
                        previous_tangent = state[unsafe_offset=5 * n + i]
                    else:
                        previous_stress = sig_c
                        previous_tangent = state[unsafe_offset=n + i]
                var step = _concrete02_eval_simd_step[1](
                    trial_eps,
                    strain_c,
                    sig_c,
                    previous_stress,
                    previous_tangent,
                    state[unsafe_offset=2 * n + i],
                    state[unsafe_offset=3 * n + i],
                    p0,
                    p1,
                    p2,
                    p3,
                    p4,
                    p5,
                    p6,
                    p7,
                    p8,
                    p9,
                    p10,
                )
                comptime if commit:
                    # The last trial supplies the response even for a near-zero
                    # increment, where recomputing only recovers the history.
                    state[unsafe_offset=i] = state[unsafe_offset=4 * n + i]
                    state[unsafe_offset=n + i] = state[unsafe_offset=5 * n + i]
                    state[unsafe_offset=2 * n + i] = step[2]
                    state[unsafe_offset=3 * n + i] = step[3]
                else:
                    stress = step[0]
                    tangent = step[1]
                    state[unsafe_offset=4 * n + i] = stress
                    state[unsafe_offset=5 * n + i] = tangent

            comptime if not commit:
                var area = shape[unsafe_offset=3 * fiber + 2]
                var fs = stress * area
                var ks = tangent * area
                var ks_z = ks * z
                var ks_y = ks * y
                acc_n += fs
                acc_my += fs * z
                acc_mz_neg += fs * y
                acc_k11 += ks
                acc_k12 += ks_z
                acc_k13_neg += ks_y
                acc_k22 += ks_z * z
                acc_k23_neg += ks_z * y
                acc_k33 += ks_y * y

    comptime if family == _CONCRETE02 and commit:
        # Finish reading the old deformation before lane 0 replaces it.
        barrier()
        if active and lane == 0:
            comptime for field in range(3):
                state[unsafe_offset=deformation_base + field] = deformations[
                    unsafe_offset=3 * instance + field
                ]
            state[unsafe_offset=deformation_base + 3] = Float64(_CONCRETE02_HAS_COMMIT)

    comptime if not commit:
        # Every thread reaches the barrier, including those past the last instance.
        var partial = unsafe_stack_allocation[
            _SUMS * _THREADS, Float64, address_space=AddressSpace.SHARED
        ]()
        partial[unsafe_offset=thread] = acc_n
        partial[unsafe_offset=_THREADS + thread] = acc_my
        partial[unsafe_offset=2 * _THREADS + thread] = acc_mz_neg
        partial[unsafe_offset=3 * _THREADS + thread] = acc_k11
        partial[unsafe_offset=4 * _THREADS + thread] = acc_k12
        partial[unsafe_offset=5 * _THREADS + thread] = acc_k13_neg
        partial[unsafe_offset=6 * _THREADS + thread] = acc_k22
        partial[unsafe_offset=7 * _THREADS + thread] = acc_k23_neg
        partial[unsafe_offset=8 * _THREADS + thread] = acc_k33
        barrier()
        if active and lane == 0:
            comptime if family == _CONCRETE02:
                state[unsafe_offset=deformation_base + 3] = Float64(status | _CONCRETE02_HAS_TRIAL)
            comptime for term in range(_SUMS):
                var p = term * _THREADS + thread
                # The pairing of SIMD[DType.float64, 8].reduce_add.
                var total = (
                    (partial[unsafe_offset=p] + partial[unsafe_offset=p + 4])
                    + (partial[unsafe_offset=p + 2] + partial[unsafe_offset=p + 6])
                ) + (
                    (partial[unsafe_offset=p + 1] + partial[unsafe_offset=p + 5])
                    + (partial[unsafe_offset=p + 3] + partial[unsafe_offset=p + 7])
                )
                # The host adds each sum to, or subtracts it from, a zero response.
                comptime if term == 2 or term == 5 or term == 7:
                    responses[unsafe_offset=_SUMS * instance + term] = 0.0 - total
                else:
                    responses[unsafe_offset=_SUMS * instance + term] = 0.0 + total


def _steel_param_table(params: List[Float64]) -> List[Float64]:
    var group_count = len(params) // _INPUT_PARAMS
    var table = List[Float64](length=group_count * _STEEL02_PARAM_FIELDS, fill=0.0)
    for g in range(group_count):
        var p = g * _INPUT_PARAMS
        var fy = params[p]
        var e0 = params[p + 1]
        var b = params[p + 2]
        var a2 = params[p + 7]
        var a4 = params[p + 9]
        var sigini = params[p + 10]
        var epsy = fy / e0
        var row = g * _STEEL02_PARAM_FIELDS
        table[row] = fy
        table[row + 1] = e0
        table[row + 2] = b
        table[row + 3] = params[p + 3]
        table[row + 4] = params[p + 4]
        table[row + 5] = params[p + 5]
        table[row + 6] = params[p + 6]
        table[row + 7] = params[p + 8]
        table[row + 8] = sigini
        table[row + 9] = b * e0
        table[row + 10] = epsy
        table[row + 11] = sigini / e0
        table[row + 12] = 1.0 / (2.0 * (a4 * epsy))
        table[row + 13] = 1.0 / (2.0 * (a2 * epsy))
        if sigini != 0.0:
            table[row + 14] = sigini / e0
            table[row + 15] = sigini
    return table^


def _concrete_param_table[family: Int](params: List[Float64]) -> List[Float64]:
    var group_count = len(params) // _INPUT_PARAMS
    var fields = _param_fields[family]()
    var table = List[Float64](length=group_count * fields, fill=0.0)
    for g in range(group_count):
        var p = g * _INPUT_PARAMS
        var fc = params[p]
        var epsc0 = params[p + 1]
        var fcu = params[p + 2]
        var epscu = params[p + 3]
        var ec0 = (2.0 * fc) / epsc0
        var row = g * fields
        table[row] = fc
        table[row + 1] = epsc0
        table[row + 2] = fcu
        table[row + 3] = epscu
        comptime if family == _CONCRETE01:
            table[row + 4] = ec0
            table[row + 5] = (fc - fcu) / (epsc0 - epscu) if epsc0 != epscu else 0.0
        else:
            var rat = params[p + 4]
            var ft = params[p + 5]
            var ets = params[p + 6]
            var epsr = (fcu - rat * ec0 * epscu) / (ec0 * (1.0 - rat))
            table[row + 4] = ft
            table[row + 5] = ets
            table[row + 6] = ec0
            table[row + 7] = ft / ec0
            table[row + 8] = ft * (1.0 / ets + 1.0 / ec0)
            table[row + 9] = epsr
            table[row + 10] = ec0 * epsr
    return table^


struct FiberDevice(Movable):
    """Device-resident histories of one material family across section instances."""

    var context: DeviceContext
    var count: Int
    var stride: Int
    var family: Int
    var state: DeviceBuffer[DType.float64]
    var kon: Optional[DeviceBuffer[DType.int32]]
    var groups: DeviceBuffer[DType.int32]
    var params: DeviceBuffer[DType.float64]
    var geometry: DeviceBuffer[DType.float64]
    var deformations: DeviceBuffer[DType.float64]
    var responses: DeviceBuffer[DType.float64]
    var output: List[Float64]
    var pinned: Optional[DeviceBuffer[DType.float64]]

    def __init__(
        out self,
        count: Int,
        stride: Int,
        groups: List[Int32],
        params: List[Float64],
        geometry: List[Float64],
        family: Int = 0,
    ) raises:
        """Upload the tables and create the virgin committed history on the device.

        Args:
            count: Number of section instances.
            stride: Fiber slots per instance, padding included.
            groups: Group of each instance.
            params: p0 to p10 from each group's material params, padded as needed.
            geometry: y_rel, z_rel, area of each fiber slot of each group.
            family: 0 for Steel02, 1 for Concrete01, or 2 for Concrete02.
        """
        if family != _STEEL02 and family != _CONCRETE01 and family != _CONCRETE02:
            raise Error("unsupported fiber device material family")
        var group_count = len(params) // _INPUT_PARAMS
        if count <= 0 or stride <= 0 or stride % _LANES != 0:
            raise Error("fiber device needs instances and a stride that is a multiple of 8")
        if count * stride > 2_147_483_647:
            raise Error("fiber device slots exceed signed 32-bit kernel arguments")
        if (
            len(groups) != count
            or group_count == 0
            or len(params) != group_count * _INPUT_PARAMS
            or len(geometry) != group_count * stride * 3
        ):
            raise Error("fiber device tables disagree on the instance or group count")
        for i in range(count):
            if groups[i] < 0 or Int(groups[i]) >= group_count:
                raise Error("fiber device instance refers to a missing group")

        var n = count * stride
        # Precompute the same group constants as the CPU fiber kernels.
        var table: List[Float64]
        var state_size: Int
        if family == _STEEL02:
            table = _steel_param_table(params)
            state_size = _STEEL02_STATE_FIELDS * n
        elif family == _CONCRETE01:
            table = _concrete_param_table[_CONCRETE01](params)
            state_size = _CONCRETE01_STATE_FIELDS * n
        else:
            table = _concrete_param_table[_CONCRETE02](params)
            state_size = _CONCRETE02_STATE_FIELDS * n + _CONCRETE02_DEFORMATION_FIELDS * count

        var context = DeviceContext()
        var state = context.enqueue_create_buffer[DType.float64](state_size)
        var kon: Optional[DeviceBuffer[DType.int32]] = None
        var device_groups = context.enqueue_create_buffer[DType.int32](count)
        var device_params = context.enqueue_create_buffer[DType.float64](len(table))
        var device_geometry = context.enqueue_create_buffer[DType.float64](len(geometry))
        device_groups.enqueue_copy_from(Span(groups))
        device_params.enqueue_copy_from(Span(table))
        device_geometry.enqueue_copy_from(Span(geometry))
        var grid = (n + _THREADS - 1) // _THREADS
        if family == _STEEL02:
            kon = context.enqueue_create_buffer[DType.int32](n)
            context.enqueue_function[_steel_virgin](
                state,
                kon.value(),
                device_groups,
                device_params,
                Int32(count),
                Int32(stride),
                grid_dim=grid,
                block_dim=_THREADS,
            )
        elif family == _CONCRETE01:
            context.enqueue_function[_concrete_virgin[_CONCRETE01]](
                state,
                device_groups,
                device_params,
                Int32(count),
                Int32(stride),
                grid_dim=grid,
                block_dim=_THREADS,
            )
        else:
            context.enqueue_function[_concrete_virgin[_CONCRETE02]](
                state,
                device_groups,
                device_params,
                Int32(count),
                Int32(stride),
                grid_dim=grid,
                block_dim=_THREADS,
            )
        # The uploads read host lists that end with this call.
        context.synchronize()

        self.context = context
        self.count = count
        self.stride = stride
        self.family = family
        self.state = state
        self.kon = kon^
        self.groups = device_groups
        self.params = device_params
        self.geometry = device_geometry
        self.deformations = context.enqueue_create_buffer[DType.float64](3 * count)
        self.responses = context.enqueue_create_buffer[DType.float64](_SUMS * count)
        self.output = List[Float64](length=_SUMS * count, fill=0.0)
        self.pinned = None
        self.pinned = context.wrap_host_memory[DType.float64](
            self.output.unsafe_ptr(), len(self.output)
        )

    def __deinit__(deinit self):
        # The stream may still be copying to the registered list.
        self.pinned = None
        try:
            self.context.synchronize()
        except e:
            abort(String(e))

    def _enqueue_sweep[family: Int, commit: Bool](self, kon: DeviceBuffer[DType.int32]) raises:
        self.context.enqueue_function[_fiber_sweep[family, commit]](
            self.state,
            kon,
            self.groups,
            self.params,
            self.geometry,
            self.deformations,
            self.responses,
            Int32(self.count),
            Int32(self.stride),
            grid_dim=(self.count * _LANES + _THREADS - 1) // _THREADS,
            block_dim=_THREADS,
        )

    def _enqueue[commit: Bool](self) raises:
        if self.family == _STEEL02:
            self._enqueue_sweep[_STEEL02, commit](self.kon.value())
        elif self.family == _CONCRETE01:
            # The concrete specializations never access the kon argument.
            self._enqueue_sweep[_CONCRETE01, commit](self.groups)
        else:
            self._enqueue_sweep[_CONCRETE02, commit](self.groups)

    def trial(self, deformations: List[Float64]) raises:
        """Queue a complete sweep and its nine response terms per section."""
        if len(deformations) != 3 * self.count:
            raise Error("fiber device trial array disagrees on the instance count")
        self.deformations.enqueue_copy_from(Span(deformations))
        self._enqueue[False]()
        self.responses.enqueue_copy_to(self.pinned.value())

    def finish(self) raises:
        self.context.synchronize()

    def commit(mut self) raises:
        """Commit the last trial. Returns once the kernel is queued.

        The next trial runs behind it on the same stream.
        """
        self._enqueue[True]()

    def revert(mut self) raises:
        """Discard the Concrete02 trial response before the next sweep."""
        if self.family == _CONCRETE02:
            self.context.enqueue_function[_concrete02_revert](
                self.state,
                Int32(self.count),
                Int32(self.stride),
                grid_dim=(self.count + _THREADS - 1) // _THREADS,
                block_dim=_THREADS,
            )
