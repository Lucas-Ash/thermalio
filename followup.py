"""Reproduce targeted convergence and identifiability audits."""

import csv
from functools import lru_cache
import numpy as np
from heat_solver.sharp import slab
from roadmap import OUT, save


@lru_cache(None)
def peak(pulse, ste, tau, beta, n, steps):
    sol = slab(
        n=n,
        steps=steps,
        duration=3 * pulse,
        pulse=pulse,
        L=1 / ste,
        tau=tau,
        beta=beta,
        method="full",
    )
    return sol["trace"][:, 1].max()


def refine():
    rows = []
    with (OUT / "refinement.csv").open() as f:
        cases = list(csv.DictReader(f))
    for case in cases:
        p, s, t, b = [float(case[k]) for k in ("pulse", "Ste", "tau", "beta")]
        prev = float(case["delta96"])
        for n, m in [(384, 384), (768, 384), (1536, 384), (1536, 768), (3072, 768)]:
            base = peak(p, s, 0, 1, n, m)
            depth = peak(p, s, t, b, n, m)
            delta = 100 * (depth / base - 1)
            rows.append(
                dict(
                    pulse=p,
                    Ste=s,
                    tau=t,
                    beta=b,
                    n=n,
                    steps=m,
                    reference=base,
                    depth=depth,
                    delta=delta,
                    change=abs(delta - prev),
                )
            )
            prev = delta
        print(rows[-1], flush=True)
    save("resolved", rows)
    update_map()


def update_map():
    """Use separate space and time differences in the sensitive cells."""
    from roadmap import plot_regimes
    from collections import defaultdict

    groups = defaultdict(dict)

    def key(row):
        return tuple(float(row[k]) for k in ("pulse", "Ste", "tau", "beta"))

    with (OUT / "resolved.csv").open() as f:
        for row in csv.DictReader(f):
            groups[key(row)][int(row["n"]), int(row["steps"])] = row
    with (OUT / "regimes.csv").open() as f:
        rows = list(csv.DictReader(f))
    summary = []
    for row in rows:
        p, s, t, b = key(row)
        row["tau"], row["beta"] = t, b
        row["threshold"] = int(row["threshold"])
        if row["n"] != "48" or (t == 0 and b == 1):
            continue
        delta = float(row["difference_pct"])
        uncertainty = float(row["change_pp"])
        n = 48
        steps = 192
        if key(row) in groups:
            runs = groups[key(row)]
            n, steps = 3072, 768
            delta = float(runs[n, steps]["delta"])
            uncertainty = sum(float(runs[j, steps]["change"]) for j in (1536, 3072))
            row["threshold"] = max(
                (a for a in (1, 5, 10) if abs(delta) - uncertainty > a), default=0
            )
        summary.append(
            dict(
                pulse=p,
                Ste=s,
                tau=t,
                beta=b,
                n=n,
                steps=steps,
                delta=delta,
                change_pp=uncertainty,
                threshold=row["threshold"],
            )
        )
    save("audited_regimes", summary)
    plot_regimes(rows, "audited_regimes.png")


def calibrated(refined=False):
    from heat_solver.inverse import fit_calibrated_slab

    rng = np.random.default_rng(671)
    rows = []
    x = [0.05, 0.15, 0.3, 0.55]
    for model, t, b in [
        ("fourier", 0.0, 1.0),
        ("wave", 0.012, 1.0),
        ("memory", 0.0, 0.88),
    ]:
        truth = slab(
            n=121,
            steps=240,
            k=1.12,
            C=1.05,
            L=0.93,
            pulse=0.1,
            tau=t,
            beta=b,
            method="full",
        )
        temp = np.array(
            [np.interp(x, truth["x"], field) for field in truth["T"][9::10]]
        )
        q = truth["trace"][9::10, 4]
        for noise in (0.001, 0.01, 0.05):
            sigma = noise * np.sqrt(np.mean(q * q))
            for rep in range(3):
                obs = temp + rng.normal(0, noise, temp.shape)
                measured = q + rng.normal(0, sigma, q.shape)
                if refined and noise != 0.001:
                    continue
                fit = fit_calibrated_slab(
                    x,
                    obs,
                    measured,
                    model,
                    noise,
                    sigma,
                    n=128 if refined else 64,
                    steps=240 if refined else 120,
                )
                rows.append(dict(model=model, noise=noise, rep=rep, **fit))
                print(rows[-1], flush=True)
    save("calibrated_fine" if refined else "calibrated", rows)


if __name__ == "__main__":
    refine()
    calibrated()
    calibrated(True)
