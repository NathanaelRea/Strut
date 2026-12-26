"""Measure warm CPU time for synthetic ground motions."""

import argparse
import math
from statistics import median
from time import process_time_ns

from synthetic_ground_motion import (
    MODELS,
    MotionParams,
    RDKParams,
    generate_acceleration,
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
    total = []
    for i in range(repeats + 1):
        start = process_time_ns()
        values = generate_acceleration(params)
        end = process_time_ns()
        if i:
            total.append(end - start)
        if i < repeats:
            del values
    elapsed = median(total) / 1e6
    print(
        f"{model:16} {len(values):8d} {elapsed:10.3f} {len(values) * 1000 / elapsed:14,.0f}"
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
    print("Model             Samples   Total ms      Samples/s")
    for model in [args.model] if args.model else MODELS:
        measure(model, args.seed, args.duration, args.dt, args.repeats)


if __name__ == "__main__":
    main()
