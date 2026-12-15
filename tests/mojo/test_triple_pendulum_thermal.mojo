from std.math import exp, sqrt
from std.memory import bitcast
from std.testing import assert_equal, TestSuite

from elements.triple_pendulum_thermal import (
    _finite_kernel,
    SlidingSurfaceHistory,
    SlidingSurfaceParameters,
    SurfaceValues,
)


def _assert_uncached_temperatures(
    history: SlidingSurfaceHistory, p: SlidingSurfaceParameters
) raises:
    var n = len(history.time) - 1
    var dt = history.time[n] - history.time[n - 1]
    for i in range(3):
        var surface = 0.0
        var depth = 0.0
        for j in range(n + 1):
            var tau = history.time[j]
            if tau <= 0.0:
                continue
            var flux = history.flux[n - j][i]
            if i == 0 or p.half_space:
                var increment = (
                    sqrt(p.diffusivity * 7.0 / 22.0) * flux * dt / (p.conductivity * sqrt(tau))
                )
                surface += increment
                depth += increment * exp(-p.thickness[i] ** 2 / (4.0 * p.diffusivity * tau))
            else:
                surface += flux * _finite_kernel(p, p.thickness[i], 0.0, tau) * dt
                depth += flux * _finite_kernel(p, p.thickness[i], p.thickness[i], tau) * dt
        assert_equal(
            bitcast[DType.uint64](history.temperature[i]),
            bitcast[DType.uint64](surface + p.ambient),
        )
        assert_equal(
            bitcast[DType.uint64](history.depth_temperature[i]),
            bitcast[DType.uint64](p.ambient + depth),
        )


def test_thermal_history_after_rewind_and_step_size_changes() raises:
    var reference: SurfaceValues = [0.025, 0.048, 0.086]
    for half_space in [False, True]:
        var p = SlidingSurfaceParameters(
            False,
            True,
            False,
            half_space,
            [0.16, 0.3, 0.3],
            [0.02, 0.01, 0.03],
            [300.0, 300.0, 300.0],
            4.44e-6,
            0.04,
            20.0,
            100.0,
            1.0,
            2,
        )
        for rewind in [-0.0125, 0.0125]:
            var history = SlidingSurfaceHistory()
            history.old_coefficient = reference.copy()
            history.velocity = [0.01, 0.03, 0.02]
            history.position[0] = [0.001, 0.002]
            history.position[1] = [0.002, 0.004]
            history.update(p, 500.0, 0.05, reference)
            history.update(p, 600.0, 0.09, reference)
            history.update(p, 525.0, 0.14, reference)
            # Surface 3 starts moving after the other two have populated
            # their caches and needs kernels for the earlier samples.
            history.position[2] = [0.004, 0.003]
            history.update(p, 800.0, 0.21, reference)
            _assert_uncached_temperatures(history, p)
            var retained_flux = history.flux[0].copy()
            history.update(p, 900.0, rewind, reference)
            history.update(p, 900.0, rewind, reference)
            assert_equal(len(history.time), 1)
            assert_equal(history.time[0], rewind)
            for i in range(3):
                assert_equal(history.flux[0][i], retained_flux[i])
            history.update(p, 550.0, 0.025, reference)
            history.update(p, 775.0, 0.107, reference)
            _assert_uncached_temperatures(history, p)
            history.update(p, 675.0, 0.11, reference)
            _assert_uncached_temperatures(history, p)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
