"""Layered-shell rebar states in one compact bank.

Every PlateRebar layer at every Gauss point used to hold a 3,216-byte generic
`UniMaterialState` in the global uniaxial list. Plain Steel02 and Elastic
rebar, which is nearly all rebar in practice, now keep only their response and
history in a `ShellRebarPoint`. Other materials keep a generic state in the
global list, which the point indexes, so they commit, revert and record as
before.
"""

from tuning.assembly import SHELL_REBAR_SLOTS_PER_WORKER
from std.collections import List
from std.memory import bitcast
from std.os import abort

from materials import (
    UniMaterialDef,
    UniMaterialState,
    uniaxial_revert_restores_step,
    uniaxial_set_trial_strain,
)
from materials.uniaxial.steel02 import Steel02History, steel02_trial_response
from solver.parallel import strut_parallelize, unsafe_untrack
from solver.threads import element_worker_count
from tag_types import UniMaterialTypeTag


struct ShellRebarKind:
    comptime Generic = 0
    comptime Steel02 = 1
    comptime Elastic = 2


def shell_rebar_kind(definition: UniMaterialDef, thermal: Bool) -> Int:
    """The bank kind for a rebar layer of this material."""
    if thermal:
        return ShellRebarKind.Generic
    var kind = ShellRebarKind.Generic
    if definition.mat_type == UniMaterialTypeTag.Steel02:
        kind = ShellRebarKind.Steel02
    elif definition.mat_type == UniMaterialTypeTag.Elastic:
        kind = ShellRebarKind.Elastic
    if kind == ShellRebarKind.Generic or definition.fatigue.enabled:
        return ShellRebarKind.Generic
    # Same test as the step base: no wrapper or element-owned history.
    if not uniaxial_revert_restores_step(UniMaterialState(definition)):
        return ShellRebarKind.Generic
    return kind


struct ShellRebarPoint(ImplicitlyCopyable, Movable):
    var kind: Int
    # Keep the Steel02 trial branch with the response so the sweep only visits
    # the trial history when it needs to change it. Generic points use this
    # slot to index the global uniaxial list.
    var index_or_trial_kon: Int
    var strain: Float64
    var stress: Float64
    var tangent: Float64
    var committed_strain: Float64
    var committed_stress: Float64
    var committed_tangent: Float64
    var history: Steel02History
    var committed_history: Steel02History

    def __init__(out self, generic: Int):
        self.kind = ShellRebarKind.Generic
        self.index_or_trial_kon = generic
        self.strain = 0.0
        self.stress = 0.0
        self.tangent = 0.0
        self.committed_strain = 0.0
        self.committed_stress = 0.0
        self.committed_tangent = 0.0
        self.history = Steel02History(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0)
        self.committed_history = self.history

    def __init__(out self, kind: Int, initial: UniMaterialState):
        """A compact point that starts where the generic state starts."""
        self.kind = kind
        self.index_or_trial_kon = initial.s2_kon_t
        self.strain = initial.eps_t
        self.stress = initial.sig_t
        self.tangent = initial.tangent_t
        self.committed_strain = initial.eps_c
        self.committed_stress = initial.sig_c
        self.committed_tangent = initial.tangent_c
        self.history = Steel02History(
            initial.s2_epsmin_t,
            initial.s2_epsmax_t,
            initial.s2_epspl_t,
            initial.s2_epss0_t,
            initial.s2_sigs0_t,
            initial.s2_epsr_t,
            initial.s2_sigr_t,
            initial.s2_kon_t,
        )
        self.committed_history = Steel02History(
            initial.s2_epsmin_c,
            initial.s2_epsmax_c,
            initial.s2_epspl_c,
            initial.s2_epss0_c,
            initial.s2_sigs0_c,
            initial.s2_epsr_c,
            initial.s2_sigr_c,
            initial.s2_kon_c,
        )

    @always_inline
    def commit(mut self):
        # The generic commit of a plain Steel02 also sums its response energy,
        # which nothing reads for rebar.
        self.committed_strain = self.strain
        self.committed_stress = self.stress
        self.committed_tangent = self.tangent
        if (
            self.kind == ShellRebarKind.Steel02
            and self.index_or_trial_kon != self.committed_history.kon
        ):
            self.committed_history = self.history

    @always_inline
    def revert(mut self):
        self.strain = self.committed_strain
        self.stress = self.committed_stress
        self.tangent = self.committed_tangent
        if (
            self.kind == ShellRebarKind.Steel02
            and self.index_or_trial_kon != self.committed_history.kon
        ):
            self.history = self.committed_history
            self.index_or_trial_kon = self.committed_history.kon

    @always_inline
    def revert_is_identity(self) -> Bool:
        var same = (
            _same_bits(self.strain, self.committed_strain)
            and _same_bits(self.stress, self.committed_stress)
            and _same_bits(self.tangent, self.committed_tangent)
        )
        return same and (
            self.kind != ShellRebarKind.Steel02
            or self.index_or_trial_kon == self.committed_history.kon
        )


@always_inline
def _same_bits(a: Float64, b: Float64) -> Bool:
    return bitcast[DType.uint64](a) == bitcast[DType.uint64](b)


@always_inline
def _steel02_trial(definition: UniMaterialDef, mut point: ShellRebarPoint, strain: Float64):
    # uniaxial_set_trial_strain on a plain Steel02 without fatigue.
    if strain == point.strain and definition.p10 == 0.0:
        return
    var trial = steel02_trial_response(
        definition,
        strain,
        definition.p0,
        None,
        True,
        point.committed_strain,
        point.committed_stress,
        point.stress,
        point.committed_history,
    )
    point.strain = trial.strain
    point.stress = trial.stress
    point.tangent = trial.tangent
    # Steel02 starts from committed history and changes it only when kon
    # changes. A previous reversal still needs to be replaced on this trial.
    if (
        trial.history.kon != point.committed_history.kon
        or point.index_or_trial_kon != point.committed_history.kon
    ):
        point.history = trial.history
        point.index_or_trial_kon = trial.history.kon


@always_inline
def _elastic_trial(definition: UniMaterialDef, mut point: ShellRebarPoint, strain: Float64):
    # uniaxial_set_trial_strain on a plain Elastic: no strain rate and no
    # actuator control strain.
    if strain == point.strain and definition.p1 == 0.0:
        return
    point.strain = strain
    var modulus = definition.p2 if strain < 0.0 and definition.p3 != 0.0 else definition.p0
    var control = 0.0
    var rate = 0.0
    point.stress = modulus * (strain - control) + definition.p1 * rate
    point.tangent = modulus


@fieldwise_init
struct ShellRebarStates(ImplicitlyCopyable):
    """One Gauss point's or element's rebar states, by section rebar slot."""

    var points: Pointer[ShellRebarPoint, MutUntrackedOrigin]
    var generic: Pointer[UniMaterialState, MutUntrackedOrigin]

    @staticmethod
    def dangling() -> Self:
        return Self(
            Pointer[ShellRebarPoint, MutUntrackedOrigin].unsafe_dangling(),
            Pointer[UniMaterialState, MutUntrackedOrigin].unsafe_dangling(),
        )

    @always_inline
    def unsafe_offset(self, offset: Int) -> Self:
        return Self(self.points.unsafe_offset(offset), self.generic)

    @always_inline
    def generic_index(self, slot: Int) -> Int:
        return self.points[unsafe_offset=slot].index_or_trial_kon

    @always_inline
    def set_trial(
        self, definition: UniMaterialDef, slot: Int, strain: Float64
    ) -> SIMD[DType.float64, 2]:
        """Set the slot's trial strain and return its stress and tangent."""
        ref point = self.points[unsafe_offset=slot]
        if point.kind == ShellRebarKind.Steel02:
            _steel02_trial(definition, point, strain)
            return SIMD[DType.float64, 2](point.stress, point.tangent)
        if point.kind == ShellRebarKind.Elastic:
            _elastic_trial(definition, point, strain)
            return SIMD[DType.float64, 2](point.stress, point.tangent)
        ref state = self.generic[unsafe_offset=point.index_or_trial_kon]
        uniaxial_set_trial_strain(definition, state, strain)
        return SIMD[DType.float64, 2](state.sig_t, state.tangent_t)


def shell_rebar_states(
    mut points: List[ShellRebarPoint], mut generic: List[UniMaterialState]
) -> ShellRebarStates:
    return ShellRebarStates(
        unsafe_untrack(points.unsafe_ptr()), unsafe_untrack(generic.unsafe_ptr())
    )


def generic_rebar_points(count: Int) -> List[ShellRebarPoint]:
    """Points that address `count` caller-owned generic states in order."""
    var points = List[ShellRebarPoint](capacity=count)
    for i in range(count):
        points.append(ShellRebarPoint(i))
    return points^


struct ShellRebarStepBase(Movable):
    """The compact rebar points as they were at the start of a step.

    Like `UniaxialStepBase`, a point whose trial equals its commit is restored
    by reverting it, and only the others are copied.
    """

    var ids: List[Int]
    var points: List[ShellRebarPoint]
    var count: Int
    var saved: Bool

    def __init__(out self):
        self.ids = []
        self.points = []
        self.count = 0
        self.saved = False


struct ShellRebarBank(Movable):
    """Every layered-shell rebar point; entries' `state_offset` index `points`.

    Compact points are material state outside the uniaxial list. Commit, revert
    and the step base handle them next to that list, and any check of whether a
    model has uniaxial material state must also count `compact_count`, as the
    transient driver's accepted-state refresh does.
    """

    var points: List[ShellRebarPoint]
    # Compact points; generic points live in the uniaxial list.
    var device_owned: Bool
    var compact_count: Int

    def __init__(out self):
        self.points = []
        self.device_owned = False
        self.compact_count = 0

    def stress(self, generic: List[UniMaterialState], index: Int) -> Float64:
        ref point = self.points[index]
        if point.kind == ShellRebarKind.Generic:
            return generic[point.index_or_trial_kon].sig_t
        return point.stress

    def states(mut self, mut generic: List[UniMaterialState]) -> ShellRebarStates:
        return shell_rebar_states(self.points, generic)

    def _finish[commit: Bool](mut self):
        if self.device_owned or self.compact_count == 0:
            return
        var count = len(self.points)
        var threads = 0
        var workers = element_worker_count(
            count, self.compact_count, SHELL_REBAR_SLOTS_PER_WORKER, threads
        )
        var points = unsafe_untrack(self.points.unsafe_ptr())

        def run(worker: Int) {imm}:
            var start = worker * count // workers
            var end = (worker + 1) * count // workers
            for i in range(start, end):
                ref point = points[unsafe_offset=i]
                if point.kind == ShellRebarKind.Generic:
                    continue
                comptime if commit:
                    point.commit()
                else:
                    point.revert()

        if workers == 1:
            run(0)
        else:
            strut_parallelize(run, workers)

    def commit(mut self):
        self._finish[True]()

    def revert(mut self):
        self._finish[False]()

    def save_step(self, mut base: ShellRebarStepBase):
        if self.device_owned:
            return
        var count = 0
        for i in range(len(self.points)):
            ref point = self.points[i]
            if point.kind == ShellRebarKind.Generic or point.revert_is_identity():
                continue
            if count < len(base.ids):
                base.ids[count] = i
                base.points[count] = point
            else:
                base.ids.append(i)
                base.points.append(point)
            count += 1
        base.count = count
        base.saved = True

    def restore_step(mut self, base: ShellRebarStepBase):
        if self.device_owned:
            return
        if not base.saved:
            abort("shell rebar step base restored without a save")
        var next = 0
        for i in range(len(self.points)):
            ref point = self.points[i]
            if next < base.count and base.ids[next] == i:
                point = base.points[next]
                next += 1
            elif point.kind != ShellRebarKind.Generic:
                point.revert()
