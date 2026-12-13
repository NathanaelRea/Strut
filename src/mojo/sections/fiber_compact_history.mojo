from solver.huge_pages import reserve_huge
from std.collections import Array
from std.os import getenv

from materials import (
    UniMaterialDef,
    UniMaterialState,
    uni_mat_initial_tangent,
    uniaxial_commit,
    uniaxial_revert_trial,
)
from materials.uniaxial.concrete02 import concrete02_response
from materials.uniaxial.concrete04 import Concrete04History, _concrete04_trial
from materials.uniaxial.elastic_pp import elastic_pp_response
from materials.uniaxial.elastic_pp_gap import ElasticPPGapEdges, ElasticPPGapParameters
from materials.uniaxial.hardening import HardeningTrial
from materials.uniaxial.hysteretic import HystereticHistory
from materials.uniaxial.multilinear import elastic_multilinear_response
from sections.fiber2d import (
    fiber_uniaxial_thermal_trial,
    fiber_fallback_energy,
    fiber_material_failure,
)
from sections.thermal_profile2d import ThermalProfile2d
from tag_types import UniMaterialTypeTag


def fiber_compact_history_enabled() -> Bool:
    return getenv("STRUT_FIBER_COMPACT_HISTORY") != "0"


struct CompactKind:
    comptime Empty = -1
    comptime Mixed = -2
    comptime Generic = 0
    comptime ElasticPP = 1
    comptime ElasticMultiLinear = 2
    comptime ElasticPPGap = 3
    comptime Hardening = 4
    comptime LimitedConcrete02 = 5
    comptime Concrete04 = 6
    comptime Hysteretic = 7
    comptime Count = 8


def _point_kind(definition: UniMaterialDef, enabled: Bool) -> Int:
    if not enabled or definition.fatigue.enabled or definition.components:
        return CompactKind.Generic
    var material = definition.mat_type
    if definition.strain_limits:
        return (
            CompactKind.LimitedConcrete02 if material
            == UniMaterialTypeTag.Concrete02 else CompactKind.Generic
        )
    if material == UniMaterialTypeTag.ElasticPP:
        return CompactKind.ElasticPP
    if material == UniMaterialTypeTag.ElasticMultiLinear:
        return CompactKind.ElasticMultiLinear
    if material == UniMaterialTypeTag.ElasticPPGap:
        return CompactKind.ElasticPPGap
    if material == UniMaterialTypeTag.Hardening:
        return CompactKind.Hardening
    if material == UniMaterialTypeTag.Concrete04:
        return CompactKind.Concrete04
    if material == UniMaterialTypeTag.Hysteretic:
        return CompactKind.Hysteretic
    return CompactKind.Generic


@fieldwise_init
struct FiberPointResponse(ImplicitlyCopyable, Movable):
    var strain: Float64
    var stress: Float64
    var tangent: Float64


@fieldwise_init
struct _Banks[T: ImplicitlyCopyable & Deinitable](ImplicitlyCopyable, Movable):
    var committed: Self.T
    var trial: Self.T

    def __init__(out self, initial: Self.T):
        self = Self(initial, initial)


@fieldwise_init
struct _Hardening(ImplicitlyCopyable, Movable):
    var plastic: Float64
    var accumulated: Float64


@fieldwise_init
struct _Concrete02(ImplicitlyCopyable, Movable):
    var minimum: Float64
    var tension: Float64


@fieldwise_init
struct _ElasticPPPoint(ImplicitlyCopyable, Movable):
    var response: _Banks[FiberPointResponse]
    var plastic: _Banks[Float64]


@fieldwise_init
struct _ElasticMultiLinearPoint(ImplicitlyCopyable, Movable):
    var response: _Banks[FiberPointResponse]
    var segment: Int


@fieldwise_init
struct _ElasticPPGapPoint(ImplicitlyCopyable, Movable):
    var response: _Banks[FiberPointResponse]
    var edges: ElasticPPGapEdges


@fieldwise_init
struct _HardeningPoint(ImplicitlyCopyable, Movable):
    var response: _Banks[FiberPointResponse]
    var history: _Banks[_Hardening]


@fieldwise_init
struct _LimitedConcrete02Point(ImplicitlyCopyable, Movable):
    # The response banks hold the underlying concrete response even on failure.
    # Mask it only when returning a response to the section or recorder.
    var response: _Banks[FiberPointResponse]
    var concrete: _Banks[_Concrete02]
    var failed: _Banks[Bool]


@fieldwise_init
struct _Concrete04Point(ImplicitlyCopyable, Movable):
    var response: _Banks[FiberPointResponse]
    var history: _Banks[Concrete04History]


@fieldwise_init
struct _HystereticPoint(ImplicitlyCopyable, Movable):
    var response: _Banks[FiberPointResponse]
    var history: _Banks[HystereticHistory]


@fieldwise_init
struct _CompactDef(ImplicitlyCopyable, Movable):
    var definition_index: Int
    var definition: UniMaterialDef
    var initial_tangent: Float64
    var gap_params: ElasticPPGapParameters


@fieldwise_init
struct _Site(ImplicitlyCopyable, Movable):
    var kind: Int
    var history: Int
    var def_slot: Int


def _append_repeated[
    T: ImplicitlyCopyable & Deinitable
](mut dst: List[T], template: List[T], instances: Int):
    var n = len(template)
    if n == 0 or instances <= 0:
        return
    for _ in range(instances):
        for i in range(n):
            dst.append(template[i])


struct FiberFallbackPoints(ImplicitlyCopyable, Movable):
    """Instance-major co-located response and typed history storage for scalar fibers."""

    var generic: List[UniMaterialState]
    var _sites: List[_Site]
    var _site_defs: List[Int]
    var _defs: List[_CompactDef]
    var _counts: Array[Int, CompactKind.Count]
    var _uniform_kind: Int
    var _elastic_pp: List[_ElasticPPPoint]
    var _multilinear: List[_ElasticMultiLinearPoint]
    var _gap: List[_ElasticPPGapPoint]
    var _hardening: List[_HardeningPoint]
    var _limited: List[_LimitedConcrete02Point]
    var _concrete04: List[_Concrete04Point]
    var _hysteretic: List[_HystereticPoint]

    def __init__(out self):
        self.generic = []
        self._sites = []
        self._site_defs = []
        self._defs = []
        self._counts = Array[Int, CompactKind.Count](fill=0)
        self._uniform_kind = CompactKind.Empty
        self._elastic_pp = []
        self._multilinear = []
        self._gap = []
        self._hardening = []
        self._limited = []
        self._concrete04 = []
        self._hysteretic = []

    def __init__(out self, *, copy: Self):
        self.generic = copy.generic.copy()
        self._sites = copy._sites.copy()
        self._site_defs = copy._site_defs.copy()
        self._defs = copy._defs.copy()
        self._counts = copy._counts.copy()
        self._uniform_kind = copy._uniform_kind
        self._elastic_pp = copy._elastic_pp.copy()
        self._multilinear = copy._multilinear.copy()
        self._gap = copy._gap.copy()
        self._hardening = copy._hardening.copy()
        self._limited = copy._limited.copy()
        self._concrete04 = copy._concrete04.copy()
        self._hysteretic = copy._hysteretic.copy()

    @always_inline
    def has_compact(self) -> Bool:
        return self._uniform_kind != CompactKind.Empty and self._uniform_kind != CompactKind.Generic

    @always_inline
    def uniform_kind(self) -> Int:
        return self._uniform_kind

    @always_inline
    def cacheable_trial(self) -> Bool:
        # Generic materials can be thermal, time-dependent, or non-idempotent.
        # ElasticMultiLinear can switch segments when re-evaluated at a descending knot.
        return (
            self._counts[CompactKind.Generic] == 0
            and self._counts[CompactKind.ElasticMultiLinear] == 0
        )

    def _intern_def(mut self, definition: UniMaterialDef, definition_index: Int, kind: Int) -> Int:
        if definition_index >= 0:
            for i in range(len(self._defs)):
                if self._defs[i].definition_index == definition_index:
                    return i
        var slot = len(self._defs)
        var initial = uni_mat_initial_tangent(definition) if kind != CompactKind.Generic else 0.0
        self._defs.append(
            _CompactDef(definition_index, definition, initial, definition.elastic_pp_gap_params())
        )
        return slot

    def add_site(mut self, definition: UniMaterialDef, enabled: Bool, definition_index: Int = -1):
        var kind = _point_kind(definition, enabled)
        if self._uniform_kind == CompactKind.Empty:
            self._uniform_kind = kind
        elif self._uniform_kind != kind:
            self._uniform_kind = CompactKind.Mixed
        var def_slot = self._intern_def(definition, definition_index, kind)
        var history = self._counts[kind]
        self._sites.append(_Site(kind, history, def_slot))
        self._site_defs.append(def_slot)
        self._counts[kind] += 1

    def reserve(mut self, instances: Int):
        reserve_huge(self.generic, instances * self._counts[CompactKind.Generic])
        reserve_huge(self._elastic_pp, instances * self._counts[CompactKind.ElasticPP])
        reserve_huge(self._multilinear, instances * self._counts[CompactKind.ElasticMultiLinear])
        reserve_huge(self._gap, instances * self._counts[CompactKind.ElasticPPGap])
        reserve_huge(self._hardening, instances * self._counts[CompactKind.Hardening])
        reserve_huge(self._limited, instances * self._counts[CompactKind.LimitedConcrete02])
        reserve_huge(self._concrete04, instances * self._counts[CompactKind.Concrete04])
        reserve_huge(self._hysteretic, instances * self._counts[CompactKind.Hysteretic])

    def allocate(mut self, instance_count: Int):
        if instance_count <= 0 or len(self._sites) == 0:
            return
        if self._counts[CompactKind.Generic] > 0:
            for _ in range(instance_count):
                for site in self._sites:
                    if site.kind == CompactKind.Generic:
                        self.generic.append(UniMaterialState(self._defs[site.def_slot].definition))
        if not self.has_compact():
            return
        if self._counts[CompactKind.ElasticPP] > 0:
            var template = List[_ElasticPPPoint](capacity=self._counts[CompactKind.ElasticPP])
            for site in self._sites:
                if site.kind == CompactKind.ElasticPP:
                    var initial = FiberPointResponse(
                        0.0, 0.0, self._defs[site.def_slot].initial_tangent
                    )
                    template.append(
                        _ElasticPPPoint(_Banks[FiberPointResponse](initial), _Banks[Float64](0.0))
                    )
            _append_repeated(self._elastic_pp, template, instance_count)
        if self._counts[CompactKind.ElasticMultiLinear] > 0:
            var template = List[_ElasticMultiLinearPoint](
                capacity=self._counts[CompactKind.ElasticMultiLinear]
            )
            for site in self._sites:
                if site.kind == CompactKind.ElasticMultiLinear:
                    ref entry = self._defs[site.def_slot]
                    var initial = FiberPointResponse(0.0, 0.0, entry.initial_tangent)
                    template.append(
                        _ElasticMultiLinearPoint(
                            _Banks[FiberPointResponse](initial), Int(entry.definition.p2)
                        )
                    )
            _append_repeated(self._multilinear, template, instance_count)
        if self._counts[CompactKind.ElasticPPGap] > 0:
            var template = List[_ElasticPPGapPoint](capacity=self._counts[CompactKind.ElasticPPGap])
            for site in self._sites:
                if site.kind == CompactKind.ElasticPPGap:
                    ref params = self._defs[site.def_slot].gap_params
                    var edges = ElasticPPGapEdges(params)
                    var stress, tangent = edges.evaluate(params, 0.0)
                    var initial = FiberPointResponse(0.0, stress, tangent)
                    template.append(_ElasticPPGapPoint(_Banks[FiberPointResponse](initial), edges))
            _append_repeated(self._gap, template, instance_count)
        if self._counts[CompactKind.Hardening] > 0:
            var template = List[_HardeningPoint](capacity=self._counts[CompactKind.Hardening])
            for site in self._sites:
                if site.kind == CompactKind.Hardening:
                    var initial = FiberPointResponse(
                        0.0, 0.0, self._defs[site.def_slot].initial_tangent
                    )
                    template.append(
                        _HardeningPoint(
                            _Banks[FiberPointResponse](initial),
                            _Banks[_Hardening](_Hardening(0.0, 0.0)),
                        )
                    )
            _append_repeated(self._hardening, template, instance_count)
        if self._counts[CompactKind.LimitedConcrete02] > 0:
            var template = List[_LimitedConcrete02Point](
                capacity=self._counts[CompactKind.LimitedConcrete02]
            )
            for site in self._sites:
                if site.kind == CompactKind.LimitedConcrete02:
                    var initial = FiberPointResponse(
                        0.0, 0.0, self._defs[site.def_slot].initial_tangent
                    )
                    template.append(
                        _LimitedConcrete02Point(
                            _Banks[FiberPointResponse](initial),
                            _Banks[_Concrete02](_Concrete02(0.0, 0.0)),
                            _Banks[Bool](False),
                        )
                    )
            _append_repeated(self._limited, template, instance_count)
        if self._counts[CompactKind.Concrete04] > 0:
            var template = List[_Concrete04Point](capacity=self._counts[CompactKind.Concrete04])
            for site in self._sites:
                if site.kind == CompactKind.Concrete04:
                    ref entry = self._defs[site.def_slot]
                    var initial = FiberPointResponse(0.0, 0.0, entry.initial_tangent)
                    template.append(
                        _Concrete04Point(
                            _Banks[FiberPointResponse](initial),
                            _Banks[Concrete04History](
                                Concrete04History(entry.definition.p3, entry.definition.p4 > 0.0)
                            ),
                        )
                    )
            _append_repeated(self._concrete04, template, instance_count)
        if self._counts[CompactKind.Hysteretic] > 0:
            var template = List[_HystereticPoint](capacity=self._counts[CompactKind.Hysteretic])
            for site in self._sites:
                if site.kind == CompactKind.Hysteretic:
                    var initial = FiberPointResponse(
                        0.0, 0.0, self._defs[site.def_slot].initial_tangent
                    )
                    template.append(
                        _HystereticPoint(
                            _Banks[FiberPointResponse](initial),
                            _Banks[HystereticHistory](HystereticHistory()),
                        )
                    )
            _append_repeated(self._hysteretic, template, instance_count)

    @always_inline
    def _history_index(self, inst: Int, site: _Site) -> Int:
        return inst * self._counts[site.kind] + site.history

    @always_inline
    def _set_compact_point[
        kind: Int
    ](mut self, slot: Int, def_slot: Int, strain: Float64) -> Tuple[Float64, Float64]:
        comptime if kind == CompactKind.ElasticPP:
            ref point = self._elastic_pp[slot]
            ref definition = self._defs[def_slot].definition
            elastic_pp_response(
                definition,
                strain,
                point.plastic.committed,
                point.response.trial.stress,
                point.response.trial.tangent,
                point.plastic.trial,
            )
            point.response.trial.strain = strain
            return (point.response.trial.stress, point.response.trial.tangent)
        elif kind == CompactKind.ElasticMultiLinear:
            ref point = self._multilinear[slot]
            ref definition = self._defs[def_slot].definition
            point.response.trial.stress, point.response.trial.tangent = (
                elastic_multilinear_response(
                    definition.points.value()[], point.segment, strain, definition.p1 * 0.0
                )
            )
            point.response.trial.strain = strain
            return (point.response.trial.stress, point.response.trial.tangent)
        elif kind == CompactKind.ElasticPPGap:
            ref point = self._gap[slot]
            ref params = self._defs[def_slot].gap_params
            point.response.trial.stress, point.response.trial.tangent = point.edges.evaluate(
                params, strain
            )
            point.response.trial.strain = strain
            return (point.response.trial.stress, point.response.trial.tangent)
        elif kind == CompactKind.Hardening:
            ref point = self._hardening[slot]
            ref definition = self._defs[def_slot].definition
            ref trial = point.response.trial
            var result = HardeningTrial[1](
                trial.strain,
                trial.stress,
                trial.tangent,
                point.history.trial.plastic,
                point.history.trial.accumulated,
            ).evaluate(
                strain,
                point.history.committed.plastic,
                point.history.committed.accumulated,
                definition.p0,
                definition.p1,
                definition.p2,
                definition.p3,
            )
            trial = FiberPointResponse(result.strain, result.stress, result.tangent)
            point.history.trial = _Hardening(
                result.plastic_strain, result.accumulated_plastic_strain
            )
            return (trial.stress, trial.tangent)
        elif kind == CompactKind.LimitedConcrete02:
            ref point = self._limited[slot]
            ref entry = self._defs[def_slot]
            ref definition = entry.definition
            ref trial = point.response.trial
            if not point.failed.committed:
                ref limits = definition.strain_limits.value()
                point.failed.trial = strain <= limits.minimum or strain >= limits.maximum
                if not point.failed.trial and strain != trial.strain:
                    concrete02_response(
                        definition,
                        strain,
                        point.response.committed.strain,
                        point.response.committed.stress,
                        point.concrete.committed.minimum,
                        point.concrete.committed.tension,
                        trial.stress,
                        trial.tangent,
                        point.concrete.trial.minimum,
                        point.concrete.trial.tension,
                    )
                    trial.strain = strain
            if point.failed.trial:
                return (0.0, 1.0e-8 * entry.initial_tangent)
            return (trial.stress, trial.tangent)
        elif kind == CompactKind.Concrete04:
            ref point = self._concrete04[slot]
            ref definition = self._defs[def_slot].definition
            point.history.trial = point.history.committed
            point.response.trial = point.response.committed
            _concrete04_trial[1](
                definition,
                strain,
                point.history.trial,
                point.response.trial.strain,
                point.response.trial.stress,
                point.response.trial.tangent,
            )
            return (point.response.trial.stress, point.response.trial.tangent)
        else:
            ref point = self._hysteretic[slot]
            ref definition = self._defs[def_slot].definition
            point.history.trial.set_trial(
                definition.hysteretic,
                point.history.committed,
                point.response.committed.strain,
                point.response.committed.stress,
                point.response.trial.strain,
                point.response.trial.stress,
                point.response.trial.tangent,
                strain,
                True,
            )
            return (point.response.trial.stress, point.response.trial.tangent)

    @always_inline
    def set_compact_trial[
        kind: Int
    ](mut self, slot: Int, lane: Int, strain: Float64) -> Tuple[Float64, Float64]:
        return self._set_compact_point[kind](slot, self._site_defs[lane], strain)

    def set_trial_mixed(
        mut self,
        inst: Int,
        lane: Int,
        strain: Float64,
        y: Float64,
        thermal: ThermalProfile2d,
        cooling_predictor: Bool = False,
    ) -> Tuple[Float64, Float64]:
        var site = self._sites[lane]
        var slot = self._history_index(inst, site)
        if site.kind == CompactKind.Generic:
            ref state = self.generic[slot]
            fiber_uniaxial_thermal_trial(
                self._defs[site.def_slot].definition, state, strain, y, thermal, cooling_predictor
            )
            return (state.sig_t, state.tangent_t)
        if site.kind == CompactKind.ElasticPP:
            return self._set_compact_point[CompactKind.ElasticPP](slot, site.def_slot, strain)
        if site.kind == CompactKind.ElasticMultiLinear:
            return self._set_compact_point[CompactKind.ElasticMultiLinear](
                slot, site.def_slot, strain
            )
        if site.kind == CompactKind.ElasticPPGap:
            return self._set_compact_point[CompactKind.ElasticPPGap](slot, site.def_slot, strain)
        if site.kind == CompactKind.Hardening:
            return self._set_compact_point[CompactKind.Hardening](slot, site.def_slot, strain)
        if site.kind == CompactKind.LimitedConcrete02:
            return self._set_compact_point[CompactKind.LimitedConcrete02](
                slot, site.def_slot, strain
            )
        if site.kind == CompactKind.Concrete04:
            return self._set_compact_point[CompactKind.Concrete04](slot, site.def_slot, strain)
        return self._set_compact_point[CompactKind.Hysteretic](slot, site.def_slot, strain)

    @always_inline
    def finish_range[
        commit: Bool, keep_fatigue_stress: Bool = False
    ](mut self, start_inst: Int, end_inst: Int):
        var generic_count = self._counts[CompactKind.Generic]
        if generic_count > 0:
            for i in range(start_inst * generic_count, end_inst * generic_count):
                comptime if commit:
                    uniaxial_commit[keep_fatigue_stress](self.generic[i])
                else:
                    uniaxial_revert_trial(self.generic[i])
        if self.has_compact():
            self._finish_compact_range[commit](start_inst, end_inst)

    def _finish_compact_range[commit: Bool](mut self, start_inst: Int, end_inst: Int):
        var n_epp = self._counts[CompactKind.ElasticPP]
        if n_epp > 0:
            for i in range(start_inst * n_epp, end_inst * n_epp):
                ref p = self._elastic_pp[i]
                comptime if commit:
                    p.plastic.committed = p.plastic.trial
                    p.response.committed = p.response.trial
                else:
                    p.plastic.trial = p.plastic.committed
                    p.response.trial.stress = p.response.committed.stress
                    p.response.trial.strain = p.response.committed.strain

        comptime if commit:
            var n_eml = self._counts[CompactKind.ElasticMultiLinear]
            if n_eml > 0:
                for i in range(start_inst * n_eml, end_inst * n_eml):
                    ref p = self._multilinear[i]
                    p.response.committed = p.response.trial

        var n_gap = self._counts[CompactKind.ElasticPPGap]
        if n_gap > 0:
            comptime if commit:
                if len(self._defs) == 1:
                    ref params = self._defs[0].gap_params
                    for i in range(start_inst * n_gap, end_inst * n_gap):
                        ref p = self._gap[i]
                        p.edges.commit(
                            params,
                            p.response.trial.strain,
                            p.response.trial.stress,
                        )
                        p.response.committed = p.response.trial
                elif self._uniform_kind == CompactKind.ElasticPPGap:
                    for inst in range(start_inst, end_inst):
                        var base = inst * n_gap
                        for g in range(n_gap):
                            ref p = self._gap[base + g]
                            p.edges.commit(
                                self._defs[self._site_defs[g]].gap_params,
                                p.response.trial.strain,
                                p.response.trial.stress,
                            )
                            p.response.committed = p.response.trial
                else:
                    for inst in range(start_inst, end_inst):
                        var base = inst * n_gap
                        for site in self._sites:
                            if site.kind == CompactKind.ElasticPPGap:
                                ref p = self._gap[base + site.history]
                                p.edges.commit(
                                    self._defs[site.def_slot].gap_params,
                                    p.response.trial.strain,
                                    p.response.trial.stress,
                                )
                                p.response.committed = p.response.trial
            else:
                for i in range(start_inst * n_gap, end_inst * n_gap):
                    ref p = self._gap[i]
                    p.response.trial = p.response.committed

        comptime if commit:
            var n_hard = self._counts[CompactKind.Hardening]
            if n_hard > 0:
                for i in range(start_inst * n_hard, end_inst * n_hard):
                    ref p = self._hardening[i]
                    p.history.committed = p.history.trial
                    p.response.committed = p.response.trial

        var n_lim = self._counts[CompactKind.LimitedConcrete02]
        if n_lim > 0:
            for i in range(start_inst * n_lim, end_inst * n_lim):
                ref p = self._limited[i]
                comptime if commit:
                    p.failed.committed = p.failed.trial
                    if not p.failed.committed:
                        p.concrete.committed = p.concrete.trial
                        p.response.committed = p.response.trial
                else:
                    if not p.failed.committed:
                        p.concrete.trial = p.concrete.committed
                        p.response.trial = p.response.committed

        var n_c4 = self._counts[CompactKind.Concrete04]
        if n_c4 > 0:
            for i in range(start_inst * n_c4, end_inst * n_c4):
                ref p = self._concrete04[i]
                comptime if commit:
                    p.history.committed = p.history.trial
                    p.response.committed = p.response.trial
                else:
                    p.history.trial = p.history.committed
                    p.response.trial = p.response.committed

        var n_hys = self._counts[CompactKind.Hysteretic]
        if n_hys > 0:
            for i in range(start_inst * n_hys, end_inst * n_hys):
                ref p = self._hysteretic[i]
                comptime if commit:
                    p.history.committed = p.history.trial
                    p.response.committed = p.response.trial
                else:
                    p.history.trial = p.history.committed
                    p.response.trial.stress = p.response.committed.stress
                    p.response.trial.strain = p.response.committed.strain

    def committed_hardening_state(self, inst: Int, lane: Int) -> SIMD[DType.float64, 2]:
        var site = self._sites[lane]
        var index = self._history_index(inst, site)
        if site.kind == CompactKind.Generic:
            ref state = self.generic[index]
            return [state.eps_p_c, state.alpha_c]
        ref point = self._hardening[index]
        return [point.history.committed.plastic, point.history.committed.accumulated]

    def response(
        self,
        inst: Int,
        lane: Int,
        committed: Bool,
        initial: Float64 = 0.0,
        mask_failure: Bool = False,
    ) -> FiberPointResponse:
        var site = self._sites[lane]
        var index = self._history_index(inst, site)
        if site.kind == CompactKind.Generic:
            ref state = self.generic[index]
            if not committed:
                return FiberPointResponse(state.eps_t, state.sig_t, state.tangent_t)
            if mask_failure and state.min_max and state.min_max.value().committed_failed:
                return FiberPointResponse(state.eps_c, 0.0, state.min_max.value().failed_tangent)
            return FiberPointResponse(state.eps_c, state.sig_c, state.tangent_c)
        if site.kind == CompactKind.ElasticPP:
            ref banks = self._elastic_pp[index].response
            return banks.committed if committed else banks.trial
        if site.kind == CompactKind.ElasticMultiLinear:
            ref banks = self._multilinear[index].response
            return banks.committed if committed else banks.trial
        if site.kind == CompactKind.ElasticPPGap:
            ref banks = self._gap[index].response
            return banks.committed if committed else banks.trial
        if site.kind == CompactKind.Hardening:
            ref banks = self._hardening[index].response
            return banks.committed if committed else banks.trial
        if site.kind == CompactKind.LimitedConcrete02:
            ref point = self._limited[index]
            var result = point.response.committed if committed else point.response.trial
            if (mask_failure and point.failed.committed) if committed else point.failed.trial:
                result.stress = 0.0
                result.tangent = 1.0e-8 * initial
            return result
        if site.kind == CompactKind.Concrete04:
            ref banks = self._concrete04[index].response
            return banks.committed if committed else banks.trial
        ref banks = self._hysteretic[index].response
        return banks.committed if committed else banks.trial

    def energy(self, inst: Int, lane: Int) -> Float64:
        var site = self._sites[lane]
        if site.kind == CompactKind.Generic:
            return fiber_fallback_energy(self.generic[self._history_index(inst, site)])
        if site.kind == CompactKind.Hysteretic:
            return self._hysteretic[self._history_index(inst, site)].history.committed.energy
        return 0.0

    def failure(self, inst: Int, lane: Int) -> Float64:
        var site = self._sites[lane]
        if site.kind == CompactKind.Generic:
            return fiber_material_failure(self.generic[self._history_index(inst, site)])
        if site.kind == CompactKind.LimitedConcrete02:
            return 1.0 if self._limited[self._history_index(inst, site)].failed.committed else 0.0
        return 0.0
