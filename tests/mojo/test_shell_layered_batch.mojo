"""The batched layered-shell update must match the per-point update bit for bit.

`layered_shell_set_trial_batch` evaluates the ConcreteS and rebar layers of all
of an element's Gauss points in SIMD lanes. These tests drive it and the
per-point `layered_shell_set_trial_from_offset` through the same random strain
histories, with commits, reverts and repeated trials, and compare every stress,
tangent and material state bit for bit after every update. They also count how
often the material branches ran, so a history that stops reaching a branch
fails instead of passing vacuously.

The lanes rely on `atan2`, `exp`, `sqrt`, `simd_pow_nonneg` and glibc `sincos`
giving the same bits in a lane as in the scalar path: rerun after a Mojo
upgrade, and on every target architecture CI builds.
"""

from std.collections import Array, List
from std.math import sqrt
from std.memory import bitcast
from std.random import random_float64, seed
from std.testing import TestSuite, assert_equal, assert_false, assert_true

from field_compare import field_differences
from materials import (
    UniMaterialDef,
    UniMaterialState,
    uniaxial_commit,
    uniaxial_revert_trial,
)
from materials.concrete_s import ConcreteSDef, ConcreteSState
from materials.uniaxial.catalogue import (
    lower_concrete,
    lower_elastic,
    lower_elastic_pp,
    lower_steel01,
    lower_steel02,
)
from materials.uniaxial.fatigue import FatigueParameters
from sections.shell_layered import (
    LayeredShellSectionDef,
    ShellConcreteLayer,
    ShellConcreteStates,
    ShellNDLayer,
    ShellNDLayerState,
    ShellRebarLayer,
    layered_shell_runtime_alloc_instances,
    layered_shell_set_trial_from_offset,
)
from sections.shell_layered_batch import layered_shell_set_trial_batch
from sections.shell_rebar_bank import ShellRebarBank, ShellRebarKind
from solver.parallel import unsafe_untrack


comptime _STEEL02 = 0
comptime _STEEL02_HARDENING = 1
comptime _STEEL02_SIGINI = 2
comptime _ELASTIC = 3
comptime _ELASTIC_ASYMMETRIC = 4
comptime _ELASTIC_DAMPED = 5
comptime _STEEL01 = 6
comptime _ELASTIC_PP = 7
comptime _STEEL02_FATIGUE = 8
comptime _CONCRETE01 = 9


def _definitions() -> List[UniMaterialDef]:
    """Rebar materials in SI units, indexed by the constants above."""
    var definitions = List[UniMaterialDef]()
    definitions.append(
        lower_steel02[False](345000000.0, 199999995900.0, 0.0, (18.5, 0.925, 0.15), None, None)
    )
    definitions.append(
        lower_steel02[False](
            400000000.0, 199999995900.0, 0.01, (20.0, 0.925, 0.15), (0.02, 1.0, 0.03, 1.2), None
        )
    )
    definitions.append(
        lower_steel02[False](
            300000000.0, 200000000000.0, 0.005, (18.0, 0.9, 0.12), None, Float64(20000000.0)
        )
    )
    definitions.append(lower_elastic(200000000000.0, 0.0, 0.0, False))
    definitions.append(lower_elastic(200000000000.0, 0.0, 50000000000.0, True))
    # A damping coefficient turns off the repeated-strain shortcut.
    definitions.append(lower_elastic(200000000000.0, 0.02, 0.0, False))
    definitions.append(
        lower_steel01[False](False, 345000000.0, 200000000000.0, 0.01, 0.0, None, 0.0, None)
    )
    definitions.append(lower_elastic_pp(200000000000.0, 345000000.0, 345000000.0, 0.0))
    var fatigued = lower_steel02[False](345000000.0, 200000000000.0, 0.01, None, None, None)
    fatigued.fatigue = FatigueParameters(1.0, 0.191, -0.458, -1.0e16, 1.0e16)
    definitions.append(fatigued^)
    definitions.append(lower_concrete[False, False](-30000000.0, -0.002, -6000000.0, -0.006))
    return definitions^


def _section(concretes: Int, uniform: Bool, rebar_materials: List[Int]) -> LayeredShellSectionDef:
    """A wall section: ConcreteS layers through the thickness and rebar near both faces."""
    var section = LayeredShellSectionDef()
    var thickness = 0.6
    var grade_a = ConcreteSDef(37999999200.0, 0.2, 50200000.0, 3110000.0, 3799999813.0)
    var grade_b = ConcreteSDef(36000000000.0, 0.2, 38500000.0, 2850000.0, 3600000152.0)
    for i in range(concretes):
        var z = -0.5 * thickness + (Float64(i) + 0.5) * thickness / Float64(concretes)
        var definition = grade_a if uniform or i % 3 != 1 else grade_b
        section.concretes.append(ShellConcreteLayer(definition, z, thickness / Float64(concretes)))
    # Cycle through axis (0 and 90 degrees) and inclined layers.
    var angles: List[Float64] = [0.0, 90.0, 30.0, 45.0, 90.0, 0.0, 120.0]
    for i in range(len(rebar_materials)):
        var z = -0.27 + 0.54 * Float64(i) / Float64(max(1, len(rebar_materials) - 1))
        var weight = 0.012 if i % 2 == 0 else 0.006
        section.rebars.append(
            ShellRebarLayer(rebar_materials[i], angles[i % len(angles)], weight, z)
        )
    for i in range(64):
        section.elastic_tangent[i] = Float64((i * 7) % 11) * 1.0e6
    return section^


def _same(a: Float64, b: Float64) -> Bool:
    return bitcast[DType.uint64](a) == bitcast[DType.uint64](b)


@fieldwise_init
struct _Coverage(ImplicitlyCopyable, Movable):
    var steps: Int
    var steel_kon_changes: Int
    var steel_reversals: Int
    var elastic_negative: Int
    var new_cracks: Int
    var cracked_points: Int
    var compression_returns: Int

    @staticmethod
    def zero() -> Self:
        return Self(0, 0, 0, 0, 0, 0, 0)


struct _Model(Movable):
    """One copy of an element's section states, allocated as model build does."""

    var sections: List[LayeredShellSectionDef]
    var generic: List[UniMaterialState]
    var generic_defs: List[Int]
    var offsets: List[Int]
    var bank: ShellRebarBank
    var concrete: List[ConcreteSState]

    def __init__(
        out self, section: LayeredShellSectionDef, points: Int, definitions: List[UniMaterialDef]
    ):
        self.sections = [section.copy()]
        self.generic = []
        self.generic_defs = []
        self.offsets = []
        self.bank = ShellRebarBank()
        self.concrete = []
        self.concrete.resize(points * len(section.concretes), ConcreteSState())
        var counts: List[Int] = [points]
        _ = layered_shell_runtime_alloc_instances(
            self.sections,
            counts,
            definitions,
            self.generic,
            self.generic_defs,
            self.offsets,
            self.bank,
        )

    def commit(mut self):
        self.bank.commit()
        for i in range(len(self.generic)):
            uniaxial_commit(self.generic[i])
        for i in range(len(self.concrete)):
            self.concrete[i].commit()

    def revert(mut self):
        # ConcreteS has no revert: OpenSees' revertToLastCommit() is a no-op.
        self.bank.revert()
        for i in range(len(self.generic)):
            uniaxial_revert_trial(self.generic[i])


def _dangling_nd() -> MutPointer[ShellNDLayerState, MutUntrackedOrigin]:
    # Batch sections have no ND layers, so the pointer is never read.
    return Pointer[ShellNDLayerState, MutUntrackedOrigin].unsafe_dangling()


def _update[
    tangent: Bool, points: Int, banked: Bool = False
](
    mut scalar: _Model,
    mut batch: _Model,
    definitions: List[UniMaterialDef],
    strain: Array[Float64, 8 * points],
    mut scalar_stress: Array[Float64, 8 * points],
    mut scalar_d: Array[Float64, 64 * points],
    mut batch_stress: Array[Float64, 8 * points],
    mut batch_d: Array[Float64, 64 * points],
    bank: ShellConcreteStates = ShellConcreteStates.dangling(),
):
    ref section = scalar.sections[0]
    var rebars = len(section.rebars)
    var concretes = len(section.concretes)
    for gp in range(points):
        layered_shell_set_trial_from_offset[tangent](
            section,
            definitions.unsafe_ptr(),
            scalar.bank.states(scalar.generic).unsafe_offset(gp * rebars),
            scalar.concrete.unsafe_ptr().unsafe_offset(gp * concretes),
            _dangling_nd(),
            Pointer(to=strain[8 * gp]),
            Pointer(to=scalar_stress[8 * gp]),
            Pointer(to=scalar_d[64 * gp]),
        )
    layered_shell_set_trial_batch[tangent, points, banked](
        batch.sections[0],
        definitions.unsafe_ptr(),
        batch.bank.states(batch.generic),
        batch.concrete.unsafe_ptr(),
        Pointer(to=strain[0]),
        Pointer(to=batch_stress[0]),
        Pointer(to=batch_d[0]),
        bank,
    )


def _compare[
    points: Int
](
    scalar: _Model,
    batch: _Model,
    scalar_stress: Array[Float64, 8 * points],
    scalar_d: Array[Float64, 64 * points],
    batch_stress: Array[Float64, 8 * points],
    batch_d: Array[Float64, 64 * points],
    label: String,
) raises:
    for i in range(8 * points):
        assert_true(_same(scalar_stress[i], batch_stress[i]), label + ": stress " + String(i))
    # Residual-only updates leave the tangent untouched on both paths.
    for i in range(64 * points):
        assert_true(_same(scalar_d[i], batch_d[i]), label + ": tangent " + String(i))
    for i in range(len(scalar.bank.points)):
        var differences = field_differences(scalar.bank.points[i], batch.bank.points[i])
        assert_equal(len(differences), 0, label + ": rebar point " + String(i))
    for i in range(len(scalar.generic)):
        var differences = field_differences(scalar.generic[i], batch.generic[i])
        assert_equal(len(differences), 0, label + ": generic rebar state " + String(i))
    for i in range(len(scalar.concrete)):
        ref a = scalar.concrete[i]
        ref b = batch.concrete[i]
        var same = _same(a.crack_strain_t, b.crack_strain_t) and _same(
            a.crack_strain_c, b.crack_strain_c
        )
        for k in range(3):
            same = (
                same
                and _same(a.strain_t[k], b.strain_t[k])
                and _same(a.effective_stress_t[k], b.effective_stress_t[k])
                and _same(a.strain_c[k], b.strain_c[k])
                and _same(a.effective_stress_c[k], b.effective_stress_c[k])
            )
        assert_true(same, label + ": ConcreteS state " + String(i))


def _count(model: _Model, definitions: List[UniMaterialDef], mut seen: _Coverage):
    """Count the branches the last update took, read from the per-point states."""
    ref section = model.sections[0]
    seen.steps += 1
    for i in range(len(model.bank.points)):
        ref point = model.bank.points[i]
        if point.kind == ShellRebarKind.Steel02:
            if point.history.kon != point.committed_history.kon:
                seen.steel_kon_changes += 1
            if point.history.epsr != point.committed_history.epsr:
                seen.steel_reversals += 1
        elif point.kind == ShellRebarKind.Elastic:
            ref definition = definitions[section.rebars[i % len(section.rebars)].definition]
            if point.strain < 0.0 and definition.p3 != 0.0:
                seen.elastic_negative += 1
    var concretes = len(section.concretes)
    for i in range(len(model.concrete)):
        ref state = model.concrete[i]
        if state.crack_strain_t > state.crack_strain_c:
            seen.new_cracks += 1
        if state.crack_strain_t > 0.0:
            seen.cracked_points += 1
        # The elastic predictor: count points inside the tension surface that
        # exceed the compression surface, which take the return mapping.
        ref material = section.concretes[i % concretes].definition
        var t = material.initial_tangent
        var dx = state.strain_t[0] - state.strain_c[0]
        var dy = state.strain_t[1] - state.strain_c[1]
        var dxy = state.strain_t[2] - state.strain_c[2]
        var sx = t[0] * dx + t[1] * dy + state.effective_stress_c[0]
        var sy = t[3] * dx + t[4] * dy + state.effective_stress_c[1]
        var tau = t[8] * dxy + state.effective_stress_c[2]
        var mean = 0.5 * (sx + sy)
        var radius = sqrt(0.25 * (sx - sy) * (sx - sy) + tau * tau)
        var equivalent = sqrt(sx * sx - sx * sy + sy * sy + 3.0 * tau * tau)
        if (
            mean + radius <= material.ft
            and mean - radius <= material.ft
            and equivalent > material.fc
        ):
            seen.compression_returns += 1


def _drive[
    points: Int
](section: LayeredShellSectionDef, steps: Int, label: String) raises -> _Coverage:
    """Run both paths through `steps` random updates and compare after each one."""
    var definitions = _definitions()
    var scalar = _Model(section, points, definitions)
    var batch = _Model(section, points, definitions)
    assert_true(batch.sections[0].batch, label + ": the section should take the batch path")

    var strain = Array[Float64, 8 * points](fill=0.0)
    var scalar_stress = Array[Float64, 8 * points](fill=0.0)
    var scalar_d = Array[Float64, 64 * points](fill=0.0)
    var batch_stress = Array[Float64, 8 * points](fill=0.0)
    var batch_d = Array[Float64, 64 * points](fill=0.0)
    # Membrane strains, curvatures and transverse shear strains.
    var scale: List[Float64] = [4.0e-4, 4.0e-4, 3.0e-4, 2.0e-3, 2.0e-3, 1.0e-3, 1.0e-4, 1.0e-4]
    var seen = _Coverage.zero()
    for step in range(steps):
        var action = random_float64()
        if action < 0.08:
            pass  # Repeat the previous trial strain exactly.
        elif action < 0.12:
            for i in range(8 * points):
                strain[i] = 0.0
        else:
            var big = random_float64() < 0.1
            for i in range(8 * points):
                var amplitude = scale[i % 8] * (8.0 if big else 1.0)
                var limit = 32.0 * scale[i % 8]
                strain[i] = max(
                    -limit, min(limit, strain[i] + random_float64(-amplitude, amplitude))
                )
        var name = label + " step " + String(step)
        if random_float64() < 0.7:
            _update[True, points](
                scalar,
                batch,
                definitions,
                strain,
                scalar_stress,
                scalar_d,
                batch_stress,
                batch_d,
            )
        else:
            _update[False, points](
                scalar,
                batch,
                definitions,
                strain,
                scalar_stress,
                scalar_d,
                batch_stress,
                batch_d,
            )
        _compare[points](scalar, batch, scalar_stress, scalar_d, batch_stress, batch_d, name)
        _count(scalar, definitions, seen)
        var event = random_float64()
        if event < 0.35:
            scalar.commit()
            batch.commit()
        elif event < 0.45:
            scalar.revert()
            batch.revert()
        _compare[points](scalar, batch, scalar_stress, scalar_d, batch_stress, batch_d, name)
    return seen


def _assert_covered(seen: _Coverage, label: String) raises:
    assert_true(seen.steel_reversals > 0, label + ": no Steel02 reversal")
    assert_true(seen.steel_kon_changes > 0, label + ": no Steel02 loading change")
    assert_true(seen.new_cracks > 0, label + ": no new ConcreteS crack")
    assert_true(seen.cracked_points > 0, label + ": no cracked ConcreteS point")
    assert_true(seen.compression_returns > 0, label + ": no ConcreteS return mapping")


def test_mitc4_concrete_and_steel02() raises:
    """The mega-tall layout: 12 ConcreteS layers and Steel02 rebar at four points."""
    seed(20261208)
    var steel: List[Int] = [
        _STEEL02,
        _STEEL02_HARDENING,
        _STEEL02,
        _STEEL02_SIGINI,
        _STEEL02_HARDENING,
        _STEEL02,
    ]
    for uniform in range(2):
        var label = "MITC4 uniform" if uniform == 1 else "MITC4 mixed grades"
        var seen = _drive[4](_section(12, uniform == 1, steel), 3000, label)
        _assert_covered(seen, label)


def test_mixed_rebar_kinds_at_every_point_count() raises:
    """Steel02 and Elastic lanes beside generic rebar for each shell kernel's point count."""
    seed(20261209)
    var kinds: List[Int] = [
        _STEEL02,
        _ELASTIC,
        _STEEL01,
        _ELASTIC_ASYMMETRIC,
        _STEEL02_HARDENING,
        _ELASTIC_PP,
        _ELASTIC_DAMPED,
        _STEEL02_FATIGUE,
        _STEEL02_SIGINI,
        _CONCRETE01,
    ]
    var section = _section(5, False, kinds)
    var mitc4 = _drive[4](section, 1500, "MITC4 mixed rebar")
    _assert_covered(mitc4, "MITC4 mixed rebar")
    assert_true(mitc4.elastic_negative > 0, "MITC4 mixed rebar: no negative Elastic modulus")
    _assert_covered(_drive[9](section, 600, "MITC9 mixed rebar"), "MITC9 mixed rebar")
    _assert_covered(_drive[3](section, 1500, "ASDShellT3 mixed rebar"), "ASDShellT3 mixed rebar")
    _assert_covered(
        _drive[1](section, 1500, "ASDShellT3 reduced mixed rebar"),
        "ASDShellT3 reduced mixed rebar",
    )


def test_layers_beyond_one_chunk() raises:
    """More layers than one evaluation chunk holds keep each point's sums in layer order."""
    seed(20261210)
    var kinds = List[Int]()
    for i in range(11):
        kinds.append(_STEEL02 if i % 3 != 2 else _ELASTIC)
    var section = _section(23, False, kinds)
    _assert_covered(_drive[4](section, 800, "MITC4 23 layers"), "MITC4 23 layers")
    _assert_covered(_drive[9](section, 300, "MITC9 23 layers"), "MITC9 23 layers")


def test_banked_concrete_and_recorder() raises:
    """Exercise partial SIMD lanes, multiple chunks and a recorder updating just one point."""
    seed(20261212)
    comptime layers = 23
    var definitions = _definitions()
    var section = _section(layers, False, [])
    var scalar = _Model(section, 4, definitions)
    var batch = _Model(section, 4, definitions)
    # Leave a four-point, three-layer section ahead of this one in the cache.
    var selectors = List[UInt8]()
    var deformation = List[Float64]()
    var history = List[Float64]()
    selectors.resize(8, ShellConcreteStates.INITIAL_BIT)
    deformation.resize(8 * ShellConcreteStates.DEFORMATION_WIDTH, 0.0)
    history.resize((12 + 4 * layers) * ShellConcreteStates.HISTORY_WIDTH, 0.0)
    var bank = ShellConcreteStates(
        unsafe_untrack(selectors.unsafe_ptr()),
        unsafe_untrack(deformation.unsafe_ptr()),
        unsafe_untrack(history.unsafe_ptr()),
    ).unsafe_offset(4, 12)

    var strain = Array[Float64, 32](fill=0.0)
    var stress = Array[Float64, 32](fill=0.0)
    var d = Array[Float64, 256](fill=0.0)
    var batch_stress = Array[Float64, 32](fill=0.0)
    var batch_d = Array[Float64, 256](fill=0.0)
    for step in range(200):
        var label = "banked ConcreteS step " + String(step)
        for i in range(32):
            strain[i] = 0.0 if step % 5 == 1 else random_float64(-0.002, 0.002)
        if step % 2 == 0:
            _update[True, 4, True](
                scalar, batch, definitions, strain, stress, d, batch_stress, batch_d, bank
            )
        else:
            _update[False, 4, True](
                scalar, batch, definitions, strain, stress, d, batch_stress, batch_d, bank
            )
        for i in range(32):
            assert_true(_same(stress[i], batch_stress[i]), label + " stress " + String(i))
        for i in range(256):
            assert_true(_same(d[i], batch_d[i]), label + " tangent " + String(i))

        # A section recorder may overwrite one trial before the next commit.
        var gp = step % 4
        var point = bank.unpack_point(section, gp)
        strain[8 * gp] += 0.0003
        for i in range(2):
            var states = (
                scalar.concrete.unsafe_ptr().unsafe_offset(gp * layers) if i
                == 0 else point.unsafe_ptr()
            )
            layered_shell_set_trial_from_offset[False](
                section,
                definitions.unsafe_ptr(),
                scalar.bank.states(scalar.generic),
                states,
                _dangling_nd(),
                Pointer(to=strain[8 * gp]),
                Pointer(to=stress[0]) if i == 0 else Pointer(to=batch_stress[0]),
                Pointer(to=d[0]),
                use_trial_stress=True,
            )
        for i in range(8):
            assert_true(_same(stress[i], batch_stress[i]), label + " recorder " + String(i))
        bank.pack_point(gp, point, Pointer(to=strain[8 * gp]))
        if step % 3 == 0:
            scalar.commit()
            ShellConcreteStates.commit(selectors)
            ShellConcreteStates.commit(selectors)
        else:
            scalar.revert()  # ConcreteS retains its previous trial on revert.

    assert_equal(selectors[3], ShellConcreteStates.INITIAL_BIT)
    assert_equal(deformation[4 * ShellConcreteStates.DEFORMATION_WIDTH - 1], 0.0)
    assert_equal(history[12 * ShellConcreteStates.HISTORY_WIDTH - 1], 0.0)


def test_single_material_family_sections() raises:
    """Sections with only rebar or only ConcreteS layers."""
    seed(20261211)
    var steel: List[Int] = [_STEEL02, _STEEL02_HARDENING, _ELASTIC]
    var rebar_only = _drive[4](_section(0, True, steel), 1500, "rebar only")
    assert_true(rebar_only.steel_reversals > 0, "rebar only: no Steel02 reversal")
    var concrete_only = _drive[3](_section(8, True, []), 1500, "ConcreteS only")
    assert_true(concrete_only.new_cracks > 0, "ConcreteS only: no new crack")
    assert_true(concrete_only.compression_returns > 0, "ConcreteS only: no return mapping")


def _batch_after_allocation(section: LayeredShellSectionDef) -> Bool:
    var sections: List[LayeredShellSectionDef] = [section.copy()]
    var definitions = _definitions()
    var generic = List[UniMaterialState]()
    var generic_defs = List[Int]()
    var offsets = List[Int]()
    var bank = ShellRebarBank()
    var counts: List[Int] = [0]
    _ = layered_shell_runtime_alloc_instances(
        sections, counts, definitions, generic, generic_defs, offsets, bank
    )
    return sections[0].batch


def test_batch_eligibility() raises:
    """Model build picks the batch only for elastic, ConcreteS and plain rebar layers."""
    var steel: List[Int] = [_STEEL02, _STEEL01]
    assert_true(_batch_after_allocation(_section(4, False, steel)), "ConcreteS and rebar")
    assert_false(_batch_after_allocation(_section(0, True, [])), "elastic layers only")
    var thermal = _section(4, True, steel)
    thermal.thermal_shell = True
    assert_false(_batch_after_allocation(thermal), "thermal section")
    var nd = _section(4, True, steel)
    nd.j2_layers.append(ShellNDLayer(None, 0.0, 0.1, False, False))
    assert_false(_batch_after_allocation(nd), "section with an ND layer")
    var thermal_rebar = _section(4, True, steel)
    thermal_rebar.rebars.append(ShellRebarLayer(_STEEL02, 30.0, 0.01, 0.1, True))
    assert_false(_batch_after_allocation(thermal_rebar), "thermal rebar layer")

    var definitions = _definitions()
    var uniform = _Model(_section(6, True, steel), 4, definitions)
    assert_true(uniform.sections[0].uniform_concrete, "one ConcreteS grade")
    var mixed = _Model(_section(6, False, steel), 4, definitions)
    assert_false(mixed.sections[0].uniform_concrete, "two ConcreteS grades")


def main() raises:
    # Registered by name: imported into the CI test binary, this module's
    # `__functions_in_module()` lists no tests.
    var suite = TestSuite()
    suite.test[test_mitc4_concrete_and_steel02]()
    suite.test[test_mixed_rebar_kinds_at_every_point_count]()
    suite.test[test_layers_beyond_one_chunk]()
    suite.test[test_banked_concrete_and_recorder]()
    suite.test[test_single_material_family_sections]()
    suite.test[test_batch_eligibility]()
    suite^.run()
