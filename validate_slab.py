"""Fit a pulsed unit slab, withholding the final temperature sensor from the fit."""

import argparse
import json
import numpy as np
from heat_solver.inverse import fit_calibrated_slab
from heat_solver.sharp import slab


def validate(path, model, sigma_T, sigma_q, n=64, substeps=5, pulse=0.1):
    """Read evenly spaced dimensionless measurements. See docs/research/roadmap_results.md."""
    import csv

    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        if header[:2] != ["time", "flux"] or len(header) < 4:
            raise ValueError("Expected time,flux and at least two sensor locations")
        x = np.array(header[2:], float)
        data = np.array(list(reader), float)
    if (
        data.ndim != 2
        or data.shape[1] != len(header)
        or len(data) < 2
        or not np.isfinite(data).all()
    ):
        raise ValueError("Invalid observations")
    if len(set(x)) != len(x) or not np.all((x >= 0.5 / n) & (x <= 1 - 0.5 / n)):
        raise ValueError("Distinct sensor locations within cell centres are required")
    times = data[:, 0]
    duration = times[-1]
    steps = len(times) * substeps
    if (
        duration <= 0
        or substeps < 1
        or not np.allclose(times, duration * np.arange(1, len(times) + 1) / len(times))
    ):
        raise ValueError("Samples must start at dt and be uniformly spaced")
    if not 0 < pulse < duration or not np.isclose(
        pulse * steps / duration, round(pulse * steps / duration)
    ):
        raise ValueError("Align the pulse end with an interior solver time step")
    settings = dict(n=n, steps=steps, duration=duration, pulse=pulse)
    fit = fit_calibrated_slab(
        x[:-1], data[:, 2:-1], data[:, 1], model, sigma_T, sigma_q, **settings
    )
    sol = slab(
        **settings, **{k: fit[k] for k in ("k", "C", "L", "tau", "beta")}, method="full"
    )
    pred = np.array(
        [
            np.interp(x[-1], sol["x"], field)
            for field in sol["T"][substeps - 1 :: substeps]
        ]
    )
    error = pred - data[:, -1]
    return dict(
        **fit,
        held_out_x=x[-1],
        held_out_rmse=np.sqrt(np.mean(error**2)),
        held_out_bias=error.mean()
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path")
    parser.add_argument("model", choices=["fourier", "wave", "memory"])
    parser.add_argument("--sigma-T", type=float, required=True)
    parser.add_argument("--sigma-q", type=float, required=True)
    parser.add_argument("--n", type=int, default=64)
    parser.add_argument("--substeps", type=int, default=5)
    parser.add_argument("--pulse", type=float, default=0.1)
    print(json.dumps(validate(**vars(parser.parse_args())), indent=2))
