"""Measure warm CPU time for synthetic ground motions."""

import argparse
import math
from statistics import median
from time import process_time_ns

from synthetic_ground_motion import (
    MODELS,
    MotionParams,
    RDKParams,
    _gamma_ppf,
    format_motion,
    gamma_modulation,
    generate_acceleration,
    integrate,
)


def measure(model, seed, duration, dt, repeats):
    # Fixed physical RDK parameters, with the native Arias intensity scaling.
    rdk = RDKParams(0.05, 8.0, 6.0, 5.0, -0.4, 0.2) if model == "rdk2008" else None
    params = MotionParams(
        seed=seed,
        model=model,
        dt=dt,
        npts=round(duration / dt) + 1,
        rdk=rdk,
        pga=None if rdk else 0.3,
    )
    values = generate_acceleration(params)

    def timed(operation, *, cold=False):
        timings = []
        for _ in range(repeats):
            if cold:
                gamma_modulation.cache_clear()
                _gamma_ppf.cache_clear()
            start = process_time_ns()
            result = operation()
            timings.append(process_time_ns() - start)
            del result
        return median(timings) / 1e6

    def generate():
        return generate_acceleration(params)

    cold = f"{timed(generate, cold=True):9.3f}" if rdk else "        -"
    elapsed = timed(generate)
    integration = timed(lambda: integrate(values, dt))
    at2 = timed(lambda: format_motion(params, "at2", values))
    dt2 = timed(lambda: format_motion(params, "dt2", values))
    print(
        f"{model:16} {len(values):8d} {elapsed:10.3f} {len(values) * 1000 / elapsed:14,.0f}"
        f" {cold} {integration:10.3f} {at2:8.3f} {dt2:8.3f}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--duration", type=float, default=20)
    parser.add_argument("--dt", type=float, default=0.005)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if (
        args.dt <= 0
        or args.duration <= 0
        or not math.isclose(
            round(args.duration / args.dt) * args.dt, args.duration, rel_tol=1e-12
        )
    ):
        parser.error("duration must be a positive multiple of dt")
    if args.repeats < 1:
        parser.error("repeats must be positive")
    print("Median CPU milliseconds, excluding import, warmup and file I/O")
    print(
        "Model             Samples   Generate      Samples/s  Cold RDK  Integrate      AT2      DT2"
    )
    for model in [args.model] if args.model else MODELS:
        measure(model, args.seed, args.duration, args.dt, args.repeats)


if __name__ == "__main__":
    main()
