"""Bitwise checks of the 8-lane PIMY helpers against the scalar helpers they replace.

pressure_independ_multi_yield.mojo keeps stress and yield surfaces in SIMD lanes. Its results
must match the scalar formulas in multi_yield.mojo bit for bit, because the OpenSees parity
suite compares outputs byte for byte. The scalar side here is the original code, called directly.
Lanes 6 and 7 of a surface row hold size and modulus, so the lane helpers get random values there
too, to show they never leak into the components.
"""

from std.memory import bitcast
from std.testing import TestSuite, assert_true

from materials.multi_yield import (
    SoilVector,
    SoilTensor,
    _Surface,
    _deviator,
    _dot,
    _equivalent,
)
from materials.pressure_independ_multi_yield import (
    _load,
    _row,
    _store,
    _tensor,
    _vdeviator,
    _vdot,
    _vequivalent,
    _vyield,
)


comptime _TRIALS = 4000


struct _Xorshift:
    var state: UInt64

    def __init__(out self, seed: UInt64):
        self.state = seed

    def next(mut self) -> Float64:
        """A value in [-1, 1), with some exact zeros of both signs."""
        self.state ^= self.state << 13
        self.state ^= self.state >> 7
        self.state ^= self.state << 17
        var pick = self.state & 31
        if pick == 0:
            return -0.0
        if pick == 1:
            return 0.0
        var unit = Float64(self.state >> 11) * (1.0 / 9007199254740992.0)
        return 2.0 * unit - 1.0


def _same(a: Float64, b: Float64) -> Bool:
    return bitcast[DType.uint64](a) == bitcast[DType.uint64](b)


def _random_vector(mut rng: _Xorshift) -> SoilVector:
    var v = SoilVector(fill=0.0)
    for i in range(6):
        v[i] = rng.next()
    return v


def _assert_vector_bits(got: SoilVector, expected: SoilVector, label: String) raises:
    for i in range(6):
        assert_true(_same(got[i], expected[i]), label + " lane " + String(i))


def test_dot_matches_scalar_bits() raises:
    var rng = _Xorshift(0x9E3779B97F4A7C15)
    for _ in range(_TRIALS):
        var a = _random_vector(rng)
        var b = _random_vector(rng)
        var va = _load(a)
        var vb = _load(b)
        # Lanes 6 and 7 carry size and modulus in a row, so they must not change the dot.
        va[6] = rng.next() * 1.0e6
        va[7] = rng.next() * 1.0e6
        vb[6] = rng.next() * 1.0e6
        vb[7] = rng.next() * 1.0e6
        assert_true(_same(_vdot(va, vb), _dot(a, b)), "dot")
        assert_true(_same(_vdot(va, va), _dot(a, a)), "self dot")


def test_deviator_and_equivalent_match_scalar_bits() raises:
    var rng = _Xorshift(0xD1B54A32D192ED03)
    for _ in range(_TRIALS):
        var a = _random_vector(rng)
        var va = _load(a)
        va[6] = rng.next() * 1.0e6
        va[7] = rng.next() * 1.0e6
        _assert_vector_bits(_store(_vdeviator(va)), _deviator(a), "deviator")
        assert_true(_same(_vequivalent(va), _equivalent(a)), "equivalent")


def test_store_load_round_trip_keeps_bits() raises:
    var rng = _Xorshift(0x2545F4914F6CDD1D)
    for _ in range(_TRIALS):
        var a = _random_vector(rng)
        _assert_vector_bits(_store(_load(a)), a, "round trip")


def test_yield_value_matches_surface_bits() raises:
    var rng = _Xorshift(0xA0761D6478BD642F)
    for _ in range(_TRIALS):
        var surface = _Surface(0.5 + 0.5 * rng.next() * rng.next(), 1.0 + rng.next())
        surface.center = _random_vector(rng)
        var deviator = _random_vector(rng)
        var row = _row(surface)
        assert_true(
            _same(_vyield(row, _load(deviator)), surface.yield_value(deviator)),
            "yield value",
        )


def test_tensor_matches_soil_tensor_bits() raises:
    var rng = _Xorshift(0xE7037ED1A0B428DB)
    for _ in range(_TRIALS):
        var deviator = _random_vector(rng)
        var mean = rng.next() * 1.0e3
        var expected = SoilTensor(deviator, mean)
        var got = _tensor(_load(deviator), mean)
        _assert_vector_bits(got.deviator, expected.deviator, "tensor deviator")
        _assert_vector_bits(got.vector(), expected.vector(), "tensor vector")
        assert_true(_same(got.mean, expected.mean), "tensor mean")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
