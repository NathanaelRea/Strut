from std.memory import Pointer, unsafe_memcpy
from std.os import abort, getenv
from std.sys import size_of

from materials import UniMaterialDef
from materials.uniaxial.concrete04 import Concrete04Flat
from materials.uniaxial.hysteretic import HystereticHistory
from materials.uniaxial.steel4 import Steel4Parameters, Steel4Parents, Steel4Step
from materials.uniaxial.steel_mpf import SteelMPFHistory, SteelMPFPoint
from solver.huge_pages import reserve_huge, resize_huge
from solver.parallel import unsafe_untrack
from solver.simd_contiguous import FLOAT64_SIMD_WIDTH
from tag_types import UniMaterialTypeTag


comptime _Record = Pointer[Float64, MutUntrackedOrigin]
comptime FlatFiberResponse = SIMD[DType.float64, 2]
comptime _Responses = Pointer[FlatFiberResponse, MutUntrackedOrigin]
comptime _Deformation = SIMD[DType.float64, 4]
comptime FlatFiberStrain = 0
comptime FlatFiberStress = 1
comptime FlatFiberTangent = 2


def fiber_flat_history_enabled() -> Bool:
    var setting = getenv("STRUT_FIBER_FLAT_HISTORY")
    if setting == "" or setting == "1":
        return True
    if setting == "0":
        return False
    abort("STRUT_FIBER_FLAT_HISTORY must be 0 or 1")


struct _FlatFiberSites(ImplicitlyCopyable, Movable):
    var indices: List[Int]
    var y: List[Float64]
    var z: List[Float64]

    def __init__(out self):
        self.indices = []
        self.y = []
        self.z = []

    def __init__(out self, *, copy: Self):
        self.indices = copy.indices.copy()
        self.y = copy.y.copy()
        self.z = copy.z.copy()

    def append(mut self, index: Int, y: Float64, z: Float64):
        self.indices.append(index)
        self.y.append(y)
        self.z.append(z)


comptime _Trial[lanes: Int] = def(
    UniMaterialDef, _Record, SIMD[DType.float64, lanes], _Record, Int, Bool
) thin -> Tuple[SIMD[DType.float64, lanes], SIMD[DType.float64, lanes]]
comptime _Initialize = def(UniMaterialDef, _Record, Int) thin -> None
comptime _Finish = def(_Record, _Record, Int, Bool) thin -> None
comptime _Evaluate = def(
    UniMaterialDef, _FlatFiberSites, _Record, _Record, _Responses, _Deformation, Bool, Bool
) thin -> None


@fieldwise_init
struct _FlatFiberGroup(ImplicitlyCopyable, Movable):
    var definition_index: Int
    var definition: UniMaterialDef
    var sites: _FlatFiberSites
    var width: Int
    var rebuildable: Bool
    var planar: Bool
    var initialize: Optional[_Initialize]
    var finish: Optional[_Finish]
    var evaluate_2d: Optional[_Evaluate]
    var evaluate_3d: Optional[_Evaluate]
    var steel4: Optional[_Steel4FlatGroup]
    var committed_offset: Int
    var trial_offset: Int

    def __init__(out self, *, copy: Self):
        self.definition_index = copy.definition_index
        self.definition = copy.definition
        self.sites = copy.sites
        self.width = copy.width
        self.rebuildable = copy.rebuildable
        self.planar = copy.planar
        self.initialize = copy.initialize
        self.finish = copy.finish
        self.evaluate_2d = copy.evaluate_2d
        self.evaluate_3d = copy.evaluate_3d
        self.steel4 = copy.steel4
        self.committed_offset = copy.committed_offset
        self.trial_offset = copy.trial_offset


# A material supplies the record width, initializer, trial kernel, and whether
# its trial can be rebuilt. SIMD groups store each field in a contiguous plane.
# Scalar groups keep each fiber's fields together.
# A rebuildable kernel must also support writing the results over its input at
# commit. In banked mode the output points to the previous trial for that fiber.
@always_inline
def _evaluate_chunk[
    lanes: Int, kernel: _Trial[lanes], is_3d: Bool, deferred: Bool, commit: Bool
](
    definition: UniMaterialDef,
    sites: _FlatFiberSites,
    committed: _Record,
    trial: _Record,
    responses: _Responses,
    deformation: _Deformation,
    i: Int,
    offset: Int,
    stride: Int,
):
    var strain = _fiber_strain[lanes, is_3d](sites, deformation, i)
    var record = committed.unsafe_offset(offset)
    var target = record
    comptime if not (deferred or commit):
        target = trial.unsafe_offset(offset)
    var response = kernel(definition, record, strain, target, stride, not deferred or commit)
    comptime if not commit:
        comptime for lane in range(lanes):
            responses[unsafe_offset=sites.indices[i + lane]] = FlatFiberResponse(
                response[0][lane], response[1][lane]
            )


@always_inline
def _fiber_strain[
    lanes: Int, is_3d: Bool
](sites: _FlatFiberSites, deformation: _Deformation, i: Int) -> SIMD[DType.float64, lanes]:
    comptime Value = SIMD[DType.float64, lanes]
    var y = sites.y.unsafe_ptr().unsafe_load[width=lanes, alignment=1](i)
    comptime if is_3d:
        var z = sites.z.unsafe_ptr().unsafe_load[width=lanes, alignment=1](i)
        return Value(deformation[0]) + z * Value(deformation[1]) - y * Value(deformation[2])
    else:
        return Value(deformation[0]) - y * Value(deformation[2])


def _evaluate_group[
    width: Int,
    kernel: _Trial[1],
    batch: Optional[_Trial[FLOAT64_SIMD_WIDTH]],
    is_3d: Bool,
    deferred: Bool,
    commit: Bool,
](
    definition: UniMaterialDef,
    sites: _FlatFiberSites,
    committed: _Record,
    trial: _Record,
    responses: _Responses,
    deformation: _Deformation,
):
    var count = len(sites.indices)
    var i = 0
    comptime if batch and FLOAT64_SIMD_WIDTH > 1:
        while i + FLOAT64_SIMD_WIDTH <= count:
            _evaluate_chunk[FLOAT64_SIMD_WIDTH, batch.value(), is_3d, deferred, commit](
                definition, sites, committed, trial, responses, deformation, i, i, count
            )
            i += FLOAT64_SIMD_WIDTH
    for tail in range(i, count):
        comptime if batch:
            _evaluate_chunk[1, kernel, is_3d, deferred, commit](
                definition, sites, committed, trial, responses, deformation, tail, tail, count
            )
        else:
            _evaluate_chunk[1, kernel, is_3d, deferred, commit](
                definition, sites, committed, trial, responses, deformation, tail, tail * width, 1
            )


def _dispatch_group[
    width: Int,
    rebuildable: Bool,
    kernel: _Trial[1],
    batch: Optional[_Trial[FLOAT64_SIMD_WIDTH]],
    is_3d: Bool,
](
    definition: UniMaterialDef,
    sites: _FlatFiberSites,
    committed: _Record,
    trial: _Record,
    responses: _Responses,
    deformation: _Deformation,
    deferred: Bool,
    commit: Bool,
):
    comptime if is_3d and rebuildable:
        if commit:
            _evaluate_group[width, kernel, batch, is_3d, True, True](
                definition, sites, committed, trial, responses, deformation
            )
            return
        if deferred:
            _evaluate_group[width, kernel, batch, is_3d, True, False](
                definition, sites, committed, trial, responses, deformation
            )
            return
    _evaluate_group[width, kernel, batch, is_3d, False, False](
        definition, sites, committed, trial, responses, deformation
    )


def _make_group[
    width: Int,
    rebuildable: Bool,
    initialize: _Initialize,
    kernel: _Trial[1],
    batch: Optional[_Trial[FLOAT64_SIMD_WIDTH]] = None,
    finish: Optional[_Finish] = None,
](index: Int, definition: UniMaterialDef) -> _FlatFiberGroup:
    return _FlatFiberGroup(
        index,
        definition,
        _FlatFiberSites(),
        width,
        rebuildable,
        Bool(batch),
        Optional[_Initialize](initialize),
        finish,
        Optional[_Evaluate](_dispatch_group[width, rebuildable, kernel, batch, False]),
        Optional[_Evaluate](_dispatch_group[width, rebuildable, kernel, batch, True]),
        None,
        0,
        0,
    )


struct _SteelMPFFlat:
    comptime WIDTH = 3 + size_of[SteelMPFHistory]() // size_of[Float64]()

    @staticmethod
    def initialize(definition: UniMaterialDef, record: _Record, stride: Int):
        record[unsafe_offset=2] = definition.p2
        record.unsafe_offset(3).unsafe_bitcast[SteelMPFHistory]()[] = SteelMPFHistory()

    @staticmethod
    @always_inline
    def trial(
        definition: UniMaterialDef,
        committed: _Record,
        strain: Float64,
        target: _Record,
        stride: Int,
        store: Bool,
    ) -> Tuple[Float64, Float64]:
        var history = committed.unsafe_offset(3).unsafe_bitcast[SteelMPFHistory]()[]
        var response = history.evaluate(
            definition.steel_mpf_params(),
            SteelMPFPoint(committed[], committed[unsafe_offset=1]),
            strain,
        )
        if store:
            target[] = strain
            target[unsafe_offset=1] = response[0]
            target[unsafe_offset=2] = response[1]
            target.unsafe_offset(3).unsafe_bitcast[SteelMPFHistory]()[] = history
        return response


struct _HystereticFlat:
    comptime WIDTH = 3 + size_of[HystereticHistory]() // size_of[Float64]()

    @staticmethod
    def initialize(definition: UniMaterialDef, record: _Record, stride: Int):
        record[unsafe_offset=2] = definition.hysteretic.positive.slope1
        record.unsafe_offset(3).unsafe_bitcast[HystereticHistory]()[] = HystereticHistory()

    @staticmethod
    @always_inline
    def trial(
        definition: UniMaterialDef,
        committed: _Record,
        strain: Float64,
        target: _Record,
        stride: Int,
        store: Bool,
    ) -> Tuple[Float64, Float64]:
        target.unsafe_offset(3).unsafe_bitcast[HystereticHistory]()[].set_trial(
            definition.hysteretic,
            committed.unsafe_offset(3).unsafe_bitcast[HystereticHistory]()[],
            committed[],
            committed[unsafe_offset=1],
            target[],
            target[unsafe_offset=1],
            target[unsafe_offset=2],
            strain,
        )
        return (target[unsafe_offset=1], target[unsafe_offset=2])

    @staticmethod
    def finish(committed: _Record, trial: _Record, count: Int, commit: Bool):
        if commit:
            unsafe_memcpy(dest=committed, src=trial, count=count * Self.WIDTH)
            return
        for i in range(count):
            var c = committed.unsafe_offset(i * Self.WIDTH)
            var t = trial.unsafe_offset(i * Self.WIDTH)
            # OpenSees leaves the previous trial tangent intact on revert.
            unsafe_memcpy(dest=t, src=c, count=2)
            unsafe_memcpy(dest=t.unsafe_offset(3), src=c.unsafe_offset(3), count=Self.WIDTH - 3)


struct _Steel4FlatGroup(ImplicitlyCopyable, Movable):
    comptime WIDTH = size_of[Steel4Step]() // size_of[Float64]()

    var parameters: Steel4Parameters
    # The active reversal origins and cursor belong to the fiber, and survive
    # revert. The parent list only allocates storage when commit adds a curve.
    var parents: List[Steel4Parents]

    def __init__(out self, definition: UniMaterialDef):
        self.parameters = Steel4Parameters(definition.parameters.value()[])
        self.parents = []

    def __init__(out self, *, copy: Self):
        self.parameters = copy.parameters
        self.parents = copy.parents.copy()

    def reserve(mut self, count: Int):
        if self.parameters.memory_enabled:
            reserve_huge(self.parents, count)

    def allocate(mut self, count: Int):
        if self.parameters.memory_enabled:
            resize_huge(self.parents, count, Steel4Parents())

    def initialize(self, committed: _Record, count: Int):
        var initial = self.parameters.initial_step()
        var steps = committed.unsafe_bitcast[Steel4Step]()
        for i in range(count):
            steps[unsafe_offset=i] = initial

    def evaluate[
        is_3d: Bool
    ](
        mut self,
        first: Int,
        sites: _FlatFiberSites,
        committed: _Record,
        trial: _Record,
        responses: _Responses,
        deformation: _Deformation,
    ):
        var c = committed.unsafe_bitcast[Steel4Step]()
        var t = trial.unsafe_bitcast[Steel4Step]()
        var unused = Steel4Parents()
        var parents = unsafe_untrack(Pointer(to=unused))
        var stride = 0
        if self.parameters.memory_enabled:
            parents = unsafe_untrack(self.parents.unsafe_ptr()).unsafe_offset(first)
            stride = 1
        for i in range(len(sites.indices)):
            var strain = _fiber_strain[1, is_3d](sites, deformation, i)
            var result = self.parameters.evaluate(
                c[unsafe_offset=i], t[unsafe_offset=i], parents[unsafe_offset=i * stride], strain
            )
            responses[unsafe_offset=sites.indices[i]] = FlatFiberResponse(result[1], result[2])

    def commit(mut self, first: Int, trial: _Record, count: Int):
        if self.parameters.memory_enabled:
            var steps = trial.unsafe_bitcast[Steel4Step]()
            for i in range(count):
                self.parameters.commit_parent(steps[unsafe_offset=i], self.parents[first + i])


struct FlatFiberHistory(ImplicitlyCopyable, Movable, Sized):
    var _groups: List[_FlatFiberGroup]
    var _record_offsets: List[Int]
    var _record_strides: List[Int]
    var _committed: List[Float64]
    var _trial: List[Float64]
    var _committed_stride: Int
    var _trial_stride: Int
    var rebuildable: Bool
    var _custom_finish: Bool
    var deferred: Bool

    def __init__(out self):
        self._groups = []
        self._record_offsets = []
        self._record_strides = []
        self._committed = []
        self._trial = []
        self._committed_stride = 0
        self._trial_stride = 0
        self.rebuildable = True
        self._custom_finish = False
        self.deferred = False

    def __init__(out self, *, copy: Self):
        self._groups = copy._groups.copy()
        self._record_offsets = copy._record_offsets.copy()
        self._record_strides = copy._record_strides.copy()
        self._committed = copy._committed.copy()
        self._trial = copy._trial.copy()
        self._committed_stride = copy._committed_stride
        self._trial_stride = copy._trial_stride
        self.rebuildable = copy.rebuildable
        self._custom_finish = copy._custom_finish
        self.deferred = copy.deferred

    def add(
        mut self, definition_index: Int, definition: UniMaterialDef, y: Float64, z: Float64
    ) -> Int:
        if definition.strain_limits or definition.fatigue.enabled or definition.components:
            return -1
        var group = 0
        while (
            group < len(self._groups) and self._groups[group].definition_index != definition_index
        ):
            group += 1
        if group == len(self._groups):
            if definition.mat_type == UniMaterialTypeTag.Concrete04:
                self._groups.append(
                    _make_group[
                        Concrete04Flat.WIDTH,
                        Concrete04Flat.REBUILDABLE,
                        Concrete04Flat.initialize,
                        Concrete04Flat.trial[1],
                        Optional[_Trial[FLOAT64_SIMD_WIDTH]](
                            Concrete04Flat.trial[FLOAT64_SIMD_WIDTH]
                        ),
                    ](definition_index, definition)
                )
            elif definition.mat_type == UniMaterialTypeTag.SteelMPF:
                self._groups.append(
                    _make_group[
                        _SteelMPFFlat.WIDTH, True, _SteelMPFFlat.initialize, _SteelMPFFlat.trial
                    ](definition_index, definition)
                )
            elif definition.mat_type == UniMaterialTypeTag.Hysteretic:
                self._groups.append(
                    _make_group[
                        _HystereticFlat.WIDTH,
                        False,
                        _HystereticFlat.initialize,
                        _HystereticFlat.trial,
                        finish=Optional[_Finish](_HystereticFlat.finish),
                    ](definition_index, definition)
                )
            elif definition.mat_type == UniMaterialTypeTag.Steel4:
                self._groups.append(
                    _FlatFiberGroup(
                        definition_index,
                        definition,
                        _FlatFiberSites(),
                        _Steel4FlatGroup.WIDTH,
                        False,
                        False,
                        None,
                        None,
                        None,
                        None,
                        Optional[_Steel4FlatGroup](_Steel4FlatGroup(definition)),
                        0,
                        0,
                    )
                )
            else:
                return -1
        var index = len(self._record_offsets)
        self._record_offsets.append(0)
        self._record_strides.append(0)
        self._groups[group].sites.append(index, y, z)
        return index

    def __len__(self) -> Int:
        return len(self._record_offsets)

    def finish_definition(mut self):
        for j in range(len(self._groups)):
            ref group = self._groups[j]
            group.committed_offset = self._committed_stride
            var count = len(group.sites.indices)
            for i in range(count):
                var index = group.sites.indices[i]
                self._record_offsets[index] = group.committed_offset + (
                    i if group.planar else i * group.width
                )
                self._record_strides[index] = count if group.planar else 1
            self._committed_stride += count * group.width
            self.rebuildable &= group.rebuildable
            self._custom_finish |= Bool(group.finish) or Bool(group.steel4)
        self._select_layout(False)

    def banked_bytes(self) -> Int:
        var bytes = 2 * 8 * self._committed_stride
        for group in self._groups:
            if group.steel4 and group.steel4.value().parameters.memory_enabled:
                bytes += size_of[Steel4Parents]() * len(group.sites.indices)
        return bytes

    def _select_layout(mut self, defer_history: Bool):
        self.deferred = False
        self._trial_stride = 0
        for j in range(len(self._groups)):
            ref group = self._groups[j]
            if defer_history and group.rebuildable:
                group.trial_offset = -1
                self.deferred = True
            else:
                group.trial_offset = self._trial_stride
                self._trial_stride += len(group.sites.indices) * group.width

    def reserve(mut self, instances: Int, defer_history: Bool):
        if len(self._committed) == 0:
            self._select_layout(defer_history)
        reserve_huge(self._committed, instances * self._committed_stride)
        reserve_huge(self._trial, instances * self._trial_stride)
        for j in range(len(self._groups)):
            ref group = self._groups[j]
            if group.steel4:
                group.steel4.value().reserve(instances * len(group.sites.indices))

    def allocate(mut self, first: Int, count: Int):
        if self._committed_stride == 0:
            return
        resize_huge(self._committed, (first + count) * self._committed_stride, 0.0)
        resize_huge(self._trial, (first + count) * self._trial_stride, 0.0)
        for j in range(len(self._groups)):
            ref group = self._groups[j]
            if group.steel4:
                group.steel4.value().allocate((first + count) * len(group.sites.indices))
        for inst in range(first, first + count):
            var committed = unsafe_untrack(self._committed.unsafe_ptr()).unsafe_offset(
                inst * self._committed_stride
            )
            for group in self._groups:
                var start = committed.unsafe_offset(group.committed_offset)
                var stride = len(group.sites.indices)
                if group.steel4:
                    group.steel4.value().initialize(start, stride)
                elif group.planar:
                    for i in range(stride):
                        group.initialize.value()(group.definition, start.unsafe_offset(i), stride)
                else:
                    for i in range(stride):
                        group.initialize.value()(
                            group.definition, start.unsafe_offset(i * group.width), 1
                        )
            self._copy_banks[False](inst, initialize=True)

    def evaluate[
        is_3d: Bool
    ](mut self, inst: Int, deformation: _Deformation) -> List[FlatFiberResponse]:
        var output = List[FlatFiberResponse](length=len(self), fill=FlatFiberResponse(0.0))
        var responses = unsafe_untrack(output.unsafe_ptr())
        var committed = unsafe_untrack(self._committed.unsafe_ptr()).unsafe_offset(
            inst * self._committed_stride
        )
        var trial = unsafe_untrack(self._trial.unsafe_ptr())
        for j in range(len(self._groups)):
            ref group = self._groups[j]
            var deferred = group.trial_offset < 0
            var bank = trial if deferred else trial.unsafe_offset(
                inst * self._trial_stride + group.trial_offset
            )
            var start = committed.unsafe_offset(group.committed_offset)
            if group.steel4:
                group.steel4.value().evaluate[is_3d](
                    inst * len(group.sites.indices),
                    group.sites,
                    start,
                    bank,
                    responses,
                    deformation,
                )
                continue
            comptime if is_3d:
                group.evaluate_3d.value()(
                    group.definition,
                    group.sites,
                    start,
                    bank,
                    responses,
                    deformation,
                    deferred,
                    False,
                )
            else:
                group.evaluate_2d.value()(
                    group.definition,
                    group.sites,
                    start,
                    bank,
                    responses,
                    deformation,
                    deferred,
                    False,
                )
        return output^

    def rebuild_at_commit(mut self, inst: Int, deformation: _Deformation):
        var unused = FlatFiberResponse(0.0)
        var responses = unsafe_untrack(Pointer(to=unused))
        var committed = unsafe_untrack(self._committed.unsafe_ptr()).unsafe_offset(
            inst * self._committed_stride
        )
        for group in self._groups:
            if group.trial_offset < 0:
                var start = committed.unsafe_offset(group.committed_offset)
                group.evaluate_3d.value()(
                    group.definition, group.sites, start, start, responses, deformation, True, True
                )

    def _copy_banks[commit: Bool](mut self, inst: Int, initialize: Bool = False):
        if self._trial_stride == 0:
            return
        var committed = self._committed.unsafe_ptr().unsafe_offset(inst * self._committed_stride)
        var trial = self._trial.unsafe_ptr().unsafe_offset(inst * self._trial_stride)
        if not (self.deferred or self._custom_finish):
            comptime if commit:
                unsafe_memcpy(dest=committed, src=trial, count=self._trial_stride)
            else:
                unsafe_memcpy(dest=trial, src=committed, count=self._trial_stride)
            return
        for j in range(len(self._groups)):
            ref group = self._groups[j]
            if group.trial_offset >= 0:
                var c = committed.unsafe_offset(group.committed_offset)
                var t = trial.unsafe_offset(group.trial_offset)
                var sites = len(group.sites.indices)
                if group.finish and not initialize:
                    group.finish.value()(unsafe_untrack(c), unsafe_untrack(t), sites, commit)
                    continue
                var count = group.width * sites
                comptime if commit:
                    if group.steel4:
                        group.steel4.value().commit(inst * sites, unsafe_untrack(t), sites)
                    unsafe_memcpy(dest=c, src=t, count=count)
                else:
                    unsafe_memcpy(dest=t, src=c, count=count)

    def finish_trial[commit: Bool](mut self, start: Int, end: Int):
        if self._trial_stride > 0:
            for inst in range(start, end):
                self._copy_banks[commit](inst)

    def committed_value(self, inst: Int, index: Int, field: Int) -> Float64:
        return self._committed[
            inst * self._committed_stride
            + self._record_offsets[index]
            + field * self._record_strides[index]
        ]

    def committed_energy(self, inst: Int, index: Int, material: Int) -> Float64:
        # Hysteretic already commits the energy used for damage. Concrete04,
        # SteelMPF and Steel4 inherit OpenSees' zero energy response.
        if material != UniMaterialTypeTag.Hysteretic:
            return 0.0
        var offset = inst * self._committed_stride + self._record_offsets[index] + 3
        return (
            self._committed.unsafe_ptr()
            .unsafe_offset(offset)
            .unsafe_bitcast[HystereticHistory]()[]
            .energy
        )

    # 2D uses matching banks and exposes trial responses to its recorders.
    def banked_trial_value(self, inst: Int, index: Int, field: Int) -> Float64:
        return self._trial[
            inst * self._trial_stride
            + self._record_offsets[index]
            + field * self._record_strides[index]
        ]
