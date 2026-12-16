"""Device-resident Steel02 histories and section sums for 3D fiber sections.

Every section instance owns `stride` fiber slots (a multiple of 8, padding
included) of one group. A group is one Steel02 definition plus one
`stride`-long geometry table. This is the `steel02_only_single_def` path of
`sections/fiber3d.mojo`.

Only the committed history lives on the device. A trial reads it, evaluates
every fiber and writes nothing but the nine section sums, so repeated trials
always start from the committed state. `commit` re-evaluates the fibers from
the deformations of the last trial, which are still on the device, and stores
the history in place. Same inputs, same kernel, so the committed state equals
what that trial computed.

Eight threads serve one section instance. Thread `lane` walks fibers `lane`,
`lane + 8`, ... in order, which is the accumulation order of one lane of the
host's 8-wide SIMD sums. Lane 0 then adds the eight partial sums in the order
of `SIMD.reduce_add`: ((0 + 4) + (2 + 6)) + ((1 + 5) + (3 + 7)).

State layout: `_STATE_FIELDS` fields of `n = count * stride` slots each, slot
`instance * stride + fiber`. Fields: 0 eps, 1 sig, 2 epsmin, 3 epsmax,
4 epspl, 5 epss0, 6 sigs0, 7 epsr, 8 sigr. `kon` is a separate Int32 array.
The committed tangent is not stored: `_steel02_eval_simd_step` replaces it in
every lane (E0 when the strain is unchanged, the computed tangent otherwise).

Device memory: 76 bytes per fiber slot plus 100 bytes per instance, which is
312 MB for 4,000,000 slots at stride 48.
"""

from max.gpu import block_dim, block_idx, thread_idx
from std.os import abort
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.sync import barrier
from sections.fiber_kernels import _steel02_eval_simd_step
from std.collections import List
from std.memory import AddressSpace, unsafe_stack_allocation

comptime _THREADS = 128
comptime _LANES = 8
comptime _STATE_FIELDS = 9
comptime _INPUT_PARAMS = 11
comptime _SUMS = 9

# Device parameter row: 0 fy, 1 e0, 2 b, 3 r0, 4 cr1, 5 cr2, 6 a1, 7 a3,
# 8 sigini, 9 esh, 10 epsy, 11 sigini / e0, 12 1 / (2 (a4 epsy)),
# 13 1 / (2 (a2 epsy)), 14 virgin strain, 15 virgin stress.
comptime _PARAM_FIELDS = 16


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
        var mat = params.unsafe_offset(_PARAM_FIELDS * Int(groups[unsafe_offset=i // Int(stride)]))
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


def _steel_sweep[
    commit: Bool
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
        var mat = params.unsafe_offset(_PARAM_FIELDS * group)
        var shape = geometry.unsafe_offset(3 * stride * group)
        var fy = mat[unsafe_offset=0]
        var e0 = mat[unsafe_offset=1]
        var b = mat[unsafe_offset=2]
        var r0 = mat[unsafe_offset=3]
        var cr1 = mat[unsafe_offset=4]
        var cr2 = mat[unsafe_offset=5]
        var a1 = mat[unsafe_offset=6]
        var a3 = mat[unsafe_offset=7]
        var sigini = mat[unsafe_offset=8]
        var esh = mat[unsafe_offset=9]
        var epsy = mat[unsafe_offset=10]
        var sigini_over_e0 = mat[unsafe_offset=11]
        var pos_inv_denom = mat[unsafe_offset=12]
        var neg_inv_denom = mat[unsafe_offset=13]
        var eps0 = deformations[unsafe_offset=3 * instance]
        var kappa_y = deformations[unsafe_offset=3 * instance + 1]
        var kappa_z = deformations[unsafe_offset=3 * instance + 2]
        var first = instance * stride

        for fiber in range(lane, stride, _LANES):
            var i = first + fiber
            var y = shape[unsafe_offset=3 * fiber]
            var z = shape[unsafe_offset=3 * fiber + 1]
            # Same expression as _fiber_section3d_runtime_apply_steel02_group_simd.
            var trial_eps = eps0 + z * kappa_y - y * kappa_z
            var step = _steel02_eval_simd_step[1](
                trial_eps,
                state[unsafe_offset=i],
                state[unsafe_offset=n + i],
                # The committed tangent never reaches an output.
                e0,
                state[unsafe_offset=2 * n + i],
                state[unsafe_offset=3 * n + i],
                state[unsafe_offset=4 * n + i],
                state[unsafe_offset=5 * n + i],
                state[unsafe_offset=6 * n + i],
                state[unsafe_offset=7 * n + i],
                state[unsafe_offset=8 * n + i],
                kon[unsafe_offset=i],
                fy,
                e0,
                b,
                r0,
                cr1,
                cr2,
                a1,
                a3,
                sigini,
                esh,
                epsy,
                sigini_over_e0,
                pos_inv_denom,
                neg_inv_denom,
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
                var area = shape[unsafe_offset=3 * fiber + 2]
                var fs = step[1] * area
                var ks = step[2] * area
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


struct SteelDevice(Movable):
    """Steel02 fiber histories of `count` section instances, kept on the device."""

    var context: DeviceContext
    var count: Int
    var stride: Int
    var state: DeviceBuffer[DType.float64]
    var kon: DeviceBuffer[DType.int32]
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
    ) raises:
        """Upload the tables and create the virgin committed history on the device.

        Args:
            count: Number of section instances.
            stride: Fiber slots per instance, padding included.
            groups: Group of each instance.
            params: Steel02 p0 to p10 of each group.
            geometry: y_rel, z_rel, area of each fiber slot of each group.
        """
        var group_count = len(params) // _INPUT_PARAMS
        if count <= 0 or stride <= 0 or stride % _LANES != 0:
            raise Error("steel device needs instances and a stride that is a multiple of 8")
        if count * stride > 2_147_483_647:
            raise Error("steel device slots exceed signed 32-bit kernel arguments")
        if (
            len(groups) != count
            or group_count == 0
            or len(params) != group_count * _INPUT_PARAMS
            or len(geometry) != group_count * stride * 3
        ):
            raise Error("steel device tables disagree on the instance or group count")
        for i in range(count):
            if groups[i] < 0 or Int(groups[i]) >= group_count:
                raise Error("steel device instance refers to a missing group")

        # Derive the constants on the host, with the operations fiber3d applies
        # to its broadcast parameters, so the device divides nothing itself.
        var table = List[Float64](length=group_count * _PARAM_FIELDS, fill=0.0)
        for g in range(group_count):
            var p = g * _INPUT_PARAMS
            var fy = params[p]
            var e0 = params[p + 1]
            var b = params[p + 2]
            var a2 = params[p + 7]
            var a4 = params[p + 9]
            var sigini = params[p + 10]
            var epsy = fy / e0
            var row = g * _PARAM_FIELDS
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

        var context = DeviceContext()
        var n = count * stride
        var state = context.enqueue_create_buffer[DType.float64](_STATE_FIELDS * n)
        var kon = context.enqueue_create_buffer[DType.int32](n)
        var device_groups = context.enqueue_create_buffer[DType.int32](count)
        var device_params = context.enqueue_create_buffer[DType.float64](len(table))
        var device_geometry = context.enqueue_create_buffer[DType.float64](len(geometry))
        device_groups.enqueue_copy_from(Span(groups))
        device_params.enqueue_copy_from(Span(table))
        device_geometry.enqueue_copy_from(Span(geometry))
        context.enqueue_function[_steel_virgin](
            state,
            kon,
            device_groups,
            device_params,
            Int32(count),
            Int32(stride),
            grid_dim=(n + _THREADS - 1) // _THREADS,
            block_dim=_THREADS,
        )
        # The uploads read host lists that end with this call.
        context.synchronize()

        self.context = context
        self.count = count
        self.stride = stride
        self.state = state
        self.kon = kon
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

    def _enqueue[commit: Bool](self) raises:
        self.context.enqueue_function[_steel_sweep[commit]](
            self.state,
            self.kon,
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

    def trial(self, deformations: List[Float64]) raises:
        """Queue a complete sweep and its nine response terms per section."""
        if len(deformations) != 3 * self.count:
            raise Error("steel device trial array disagrees on the instance count")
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
