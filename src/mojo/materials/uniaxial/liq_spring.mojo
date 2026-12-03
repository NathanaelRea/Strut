from std.math import abs
from std.os import abort

from tag_types import UniMaterialTypeTag
from materials.uniaxial.qz_simple1 import qz_simple1_set_trial
from materials.uniaxial.py_simple1 import py_dashpot_ratio, py_simple1_set_trial
from materials.uniaxial.py_tz_qz_state import PyTzQzState
from materials.uniaxial.tz_simple1 import tz_simple1_set_trial


@fieldwise_init
struct LiquefiedSpringResponse(ImplicitlyCopyable, Movable):
    var stress: Float64
    var tangent: Float64
    var damping: Float64


struct LiquefiedSpringHistory(ImplicitlyCopyable, Movable):
    var base_strain: Float64
    var base_strain_c: Float64
    var base_tangent: Float64
    var base_tangent_c: Float64
    var stress: Float64
    var stress_c: Float64
    var ru: Float64
    var ru_c: Float64
    var consolidation_stress: Float64
    var last_stage: Int
    var stage: Int
    var mean_stress: Float64

    def __init__(out self, initial_tangent: Float64, capacity: Float64):
        self.base_strain = 0.0
        self.base_strain_c = 0.0
        self.base_tangent = initial_tangent
        self.base_tangent_c = initial_tangent
        self.stress = 0.0
        self.stress_c = 0.0
        self.ru = 0.0
        self.ru_c = 0.0
        self.consolidation_stress = -capacity
        self.last_stage = 0
        self.stage = 0
        self.mean_stress = 0.0

    def commit(mut self):
        self.base_strain_c = self.base_strain
        self.base_tangent_c = self.base_tangent
        self.stress_c = self.stress
        self.ru_c = self.ru

    def revert(mut self):
        self.base_strain = self.base_strain_c
        self.base_tangent = self.base_tangent_c
        self.stress = self.stress_c
        self.ru = self.ru_c

    def update(
        mut self,
        kind: Int,
        soil_type: Float64,
        capacity: Float64,
        disp50: Float64,
        drag: Float64,
        dashpot: Float64,
        ru_parameter: Float64,
        mut base: PyTzQzState,
        strain: Float64,
        committed_strain: Float64,
        rate: Float64,
        stage: Int,
        mean_stress: Float64,
    ) -> LiquefiedSpringResponse:
        var is_py = kind == UniMaterialTypeTag.PyLiq1
        var is_qz = kind == UniMaterialTypeTag.QzLiq1
        var exponent = ru_parameter if is_qz else 1.0
        var base_force = 0.0
        if is_py:
            py_simple1_set_trial(
                soil_type,
                capacity,
                disp50,
                drag,
                dashpot,
                self.base_strain,
                base_force,
                self.base_tangent,
                base,
                strain,
            )
        elif is_qz:
            qz_simple1_set_trial(
                soil_type,
                capacity,
                disp50,
                drag,
                dashpot,
                self.base_strain,
                base_force,
                self.base_tangent,
                base,
                strain,
            )
        else:
            tz_simple1_set_trial(
                soil_type,
                capacity,
                disp50,
                dashpot,
                self.base_strain,
                base_force,
                self.base_tangent,
                base,
                strain,
            )

        var max_force = (1.0 - 1.0e-12) * capacity
        var ratio = self._far_field_ratio(is_py or is_qz, base)
        var total_base_force = base.t_p_raw + max(0.0, dashpot) * rate * ratio
        base_force = _limit_liq_force(total_base_force, max_force)

        if self.last_stage == 0 and stage == 1:
            self.consolidation_stress = mean_stress
            if mean_stress == 0.0:
                abort("liquefied spring consolidation stress is zero")
        self.last_stage = stage

        var trial_ru = 0.0
        if stage == 1:
            var residual = ru_parameter if ru_parameter > 0.0 else 0.01 * capacity
            var cap = 1.0 - min(residual, capacity) / capacity if is_py else 0.999
            trial_ru = max(
                0.0,
                min(
                    cap,
                    1.0 - min(mean_stress, self.consolidation_stress) / self.consolidation_stress,
                ),
            )

        var unchanged = strain == committed_strain and self.stress == self.stress_c
        if is_py:
            self.ru = self.ru_c if unchanged else trial_ru
        elif not unchanged:
            self.ru = trial_ru
        var max_tangent = (capacity / disp50) * (1.0 - self.ru_c) ** exponent
        if (self.ru if is_py else trial_ru) < self.ru_c:
            if (committed_strain > 0.0 and strain < committed_strain and base_force > 0.0) or (
                committed_strain < 0.0 and strain > committed_strain and base_force < 0.0
            ):
                self.ru = self.ru_c
            var blend_ru = self.ru if is_py or is_qz else trial_ru
            var reference = committed_strain + base_force * (self.ru_c - blend_ru) / max_tangent
            if is_qz:
                reference = (
                    committed_strain
                    + base_force
                    * ((1.0 - self.ru) ** exponent - (1.0 - self.ru_c) ** exponent)
                    / max_tangent
                )
            if (committed_strain > 0.0 and committed_strain < strain < reference) or (
                committed_strain < 0.0 and reference < strain < committed_strain
            ):
                self.ru = 1.0 - (
                    (self.stress_c + (strain - committed_strain) * max_tangent) / base_force
                ) ** (1.0 / exponent)
            if is_py or is_qz:
                self.ru = max(trial_ru, min(self.ru_c, self.ru))

        var scale = (1.0 - self.ru) ** exponent
        self.stress = base_force * scale
        var damping = self._scaled_damping(
            is_py, base, dashpot, ratio, total_base_force, max_force, scale
        )
        base.t_damp_tangent = damping
        var tangent = (
            self.base_tangent * scale if self.ru == self.ru_c
            or self.ru == trial_ru else max_tangent
        )
        return LiquefiedSpringResponse(
            _limit_liq_force(self.stress + rate * damping, max_force * scale), tangent, damping
        )

    def _far_field_ratio(self, has_gap: Bool, base: PyTzQzState) -> Float64:
        if has_gap:
            return py_dashpot_ratio(base, self.base_strain, self.base_strain_c)
        if self.base_strain != self.base_strain_c:
            return min(
                1.0,
                max(0.0, (base.t_far_y - base.c_far_y) / (self.base_strain - self.base_strain_c)),
            )
        var far_flexibility = 1.0 / base.t_far_tang
        return far_flexibility / (far_flexibility + 1.0 / base.t_nf_tang)

    def _scaled_damping(
        self,
        is_py: Bool,
        base: PyTzQzState,
        dashpot: Float64,
        ratio: Float64,
        total_base_force: Float64,
        max_force: Float64,
        scale: Float64,
    ) -> Float64:
        if is_py and abs(total_base_force) >= max_force:
            return 0.0
        return max(base.t_far_tang * 1.0e-12, max(0.0, dashpot) * ratio) * scale

    def reported_stress(
        self,
        kind: Int,
        base: PyTzQzState,
        capacity: Float64,
        dashpot: Float64,
        rate: Float64,
        ru_parameter: Float64,
    ) -> Float64:
        var is_py = kind == UniMaterialTypeTag.PyLiq1
        var is_qz = kind == UniMaterialTypeTag.QzLiq1
        var scale = (1.0 - self.ru) ** ru_parameter if is_qz else 1.0 - self.ru
        var max_force = (1.0 - 1.0e-12) * capacity
        var ratio = self._far_field_ratio(is_py or is_qz, base)
        var base_force = base.t_p_raw + max(0.0, dashpot) * rate * ratio
        var damping = self._scaled_damping(
            is_py, base, dashpot, ratio, base_force, max_force, scale
        )
        return _limit_liq_force(self.stress + rate * damping, max_force * scale)


def _limit_liq_force(force: Float64, capacity: Float64) -> Float64:
    if abs(force) >= capacity:
        return capacity * force / abs(force)
    return force
