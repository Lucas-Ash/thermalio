"""Reproduce the research tables with OPENBLAS_NUM_THREADS=1 python roadmap.py."""

from pathlib import Path
import csv
import argparse
from time import perf_counter
import numpy as np
from scipy.special import erf
from scipy.optimize import brentq
from heat_solver.sharp import slab

OUT = Path(__file__).parent / "docs/research/results"


def save(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / (name + ".csv")).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(name, len(rows), flush=True)


def regimes():
    rows = []
    for pulse in (0.001, 0.01, 0.1, 1.0, 10.0):
        for ste in (0.01, 0.1, 1.0, 10.0):
            for tau, beta in [
                (0, 1),
                *((t, 1) for t in np.logspace(-4, 1, 6)),
                *((0, b) for b in (0.5, 0.65, 0.8, 0.95)),
            ]:
                for level in (1, 2):
                    result = slab(
                        n=24 * level,
                        steps=96 * level,
                        duration=3 * pulse,
                        pulse=pulse,
                        L=1 / ste,
                        tau=tau,
                        beta=beta,
                        method="full",
                    )
                    t, f, v, T, q, e, H = result["trace"].T
                    melted = np.flatnonzero(f > 1e-8)
                    freeze = (
                        t[melted[-1] + 1] - pulse
                        if len(melted) and melted[-1] + 1 < len(t)
                        else None
                    )
                    if tau == 0 and beta == 1:
                        if level == 1:
                            ref = {}
                        ref[level] = max(f)
                    delta = (
                        100 * (max(f) / ref[level] - 1) if ref[level] > 1e-8 else None
                    )
                    if level == 1:
                        coarse = delta
                    uncertainty = (
                        abs(delta - coarse)
                        if level == 2 and delta is not None and coarse is not None
                        else None
                    )
                    rows.append(
                        dict(
                            pulse=pulse,
                            Ste=ste,
                            tau=tau,
                            beta=beta,
                            n=24 * level,
                            depth=max(f),
                            peak_speed=max(v),
                            peak_T=max(T),
                            freeze_delay=freeze,
                            balance=max(abs(e)),
                            difference_pct=delta,
                            change_pp=uncertainty,
                            threshold=max(
                                [
                                    a
                                    for a in (1, 5, 10)
                                    if uncertainty is not None
                                    and abs(delta) - uncertainty > a
                                ],
                                default=0,
                            ),
                        )
                    )
    save("regimes", rows)
    # Challenge sensitive classifications on a third mesh before plotting.
    checks = []
    for row in rows:
        if row["change_pp"] is None or row["change_pp"] <= 10:
            continue
        pulse = row["pulse"]
        setup = dict(
            n=96,
            steps=384,
            duration=3 * pulse,
            pulse=pulse,
            L=1 / row["Ste"],
            method="full",
        )
        base = slab(**setup)["trace"][:, 1].max()
        depth = slab(**setup, tau=row["tau"], beta=row["beta"])["trace"][:, 1].max()
        diff = 100 * (depth / base - 1)
        checks.append(
            dict(
                pulse=pulse,
                Ste=row["Ste"],
                tau=row["tau"],
                beta=row["beta"],
                delta48=row["difference_pct"],
                delta96=diff,
                change_pp=abs(diff - row["difference_pct"]),
            )
        )
    save("refinement", checks)
    plot_regimes(rows, "regimes.png")


def plot_regimes(rows, filename):
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(
        2, 5, figsize=(13, 5), layout="constrained", sharex=True, sharey=True
    )
    for ax, j in zip(axs.flat, range(1, 11)):
        data = rows[2 * j + 1 :: 22]
        im = ax.imshow(
            np.array(
                [d["threshold"] if d["change_pp"] is not None else np.nan for d in data]
            ).reshape(5, 4),
            origin="lower",
            vmin=0,
            vmax=10,
            cmap="viridis",
            aspect="auto",
        )
        ax.set_title(
            ("τ = %.4g" % data[0]["tau"]) if j <= 6 else ("β = %.2g" % data[0]["beta"])
        )
        ax.set_xticks(range(4), [".01", ".1", "1", "10"])
        ax.set_yticks(range(5), [".001", ".01", ".1", "1", "10"])
    fig.supxlabel("Stefan number")
    fig.supylabel("Pulse duration")
    fig.colorbar(
        im, ax=axs, ticks=[0, 1, 5, 10], label="Depth difference threshold (%)"
    )
    fig.savefig(OUT / filename, dpi=150)
    plt.close(fig)


def memory(horizons=(256, 2048, 16384, 32768, 65536)):
    rows = []
    for steps in horizons:
        for method in ("full", "short", "soe"):
            start = perf_counter()
            r = slab(
                n=128, pulse=0.15625, steps=steps, beta=0.7, method=method, record=False
            )
            elapsed = perf_counter() - start
            m = r["memory"]
            if method == "full":
                ref = r
            rows.append(
                dict(
                    steps=steps,
                    method=method,
                    seconds=elapsed,
                    bytes=m.state.nbytes
                    + m.w.nbytes
                    + (m.decay.nbytes if m.soe else 0),
                    temperature_error=np.linalg.norm(r["T"] - ref["T"])
                    / np.linalg.norm(ref["T"]),
                    depth_ref=ref["trace"][0, 1],
                    depth_error=abs(r["trace"][0, 1] - ref["trace"][0, 1]),
                    kernel_error=getattr(m, "kernel_error", None),
                )
            )
    save("memory", rows)


def stefan():
    rows = []
    lam = brentq(lambda z: np.sqrt(np.pi) * z * np.exp(z * z) * erf(z) - 1, 0, 2)
    for n in (20, 40, 80, 160):
        r = slab(n=n, steps=n * 2, initial=0.0, duration=0.08, pulse=1, adaptive=True)
        t, f, v, T, q, e, H = r["trace"].T
        rows.append(
            dict(
                n=n,
                steps=len(t),
                front=f[-1],
                exact=2 * lam * np.sqrt(t[-1]),
                error=abs(f[-1] - 2 * lam * np.sqrt(t[-1])),
                energy_error=abs(H[-1] - q @ np.diff(np.r_[0, t])),
            )
        )
    save("stefan", rows)


def inverse():
    """Discrete Bayesian inversion with equal model odds and uniform conditional grids."""
    from itertools import product
    from scipy.special import softmax
    from heat_solver.inverse import finite_difference_jacobian

    sensors = [0.05, 0.15, 0.3, 0.55]

    def observe(theta, n=48):
        k, C, L, tau, beta = theta
        sol = slab(
            k=k, C=C, L=L, tau=tau, beta=beta, n=n, steps=120, pulse=0.1, method="full"
        )
        return np.array(
            [np.interp(sensors, sol["x"], field) for field in sol["T"][4::5]]
        )

    models = [
        (0.0, 1.0),
        (0.005, 1.0),
        (0.02, 1.0),
        (0.05, 1.0),
        (0.0, 0.65),
        (0.0, 0.8),
        (0.0, 0.95),
    ]
    grid = np.array(
        [
            (a * c, c, l * c, t, b)
            for (t, b), a, c, l in product(
                models, (0.8, 1.0, 1.2), (0.8, 1.0, 1.2), (0.75, 1.0, 1.25)
            )
        ]
    )
    predictions = np.array([observe(x) for x in grid])
    labels = np.where(grid[:, 3] > 0, 1, np.where(grid[:, 4] < 1, 2, 0))
    prior = 1 / np.bincount(labels)[labels]
    rng = np.random.default_rng(423)
    rows = []
    cases = [(j, "grid", [1.0, 1.0, 1.0, *models[i]]) for j, i in enumerate((0, 2, 5))]
    cases.extend(
        (j, "held_out", [1.12, 1.05, 0.93, t, b])
        for j, (t, b) in enumerate(((0.0, 1.0), (0.012, 1.0), (0.0, 0.88)))
    )
    for truth, design, theta in cases:
        clean = observe(theta, 91)
        ids = [0, 1, 2] + ([truth + 2] if truth else [])

        def forward(z):
            pars = np.array(theta)
            pars[ids] = z
            return observe(pars).ravel()

        J = finite_difference_jacobian(forward, np.array(theta)[ids], step=1e-5)
        singular = np.linalg.svd(J, compute_uv=False)
        for noise in (0.001, 0.01, 0.05):
            for rep in range(5):
                data = clean + noise * rng.normal(size=clean.shape)
                for layout, cols in [
                    ("near", [0]),
                    ("far", [3]),
                    ("spread", [0, 1, 2, 3]),
                ]:
                    for stride in (1, 4):
                        error = (predictions - data)[:, ::stride, cols] / noise
                        prob = softmax(
                            np.log(prior) - 0.5 * np.sum(error**2, axis=(1, 2))
                        )
                        odds = np.bincount(labels, weights=prob)
                        row = dict(
                            truth=truth,
                            design=design,
                            noise=noise,
                            rep=rep,
                            layout=layout,
                            stride=stride,
                            choice=odds.argmax(),
                            p_fourier=odds[0],
                            p_wave=odds[1],
                            p_memory=odds[2],
                            singular_ratio=singular[-1] / singular[0],
                        )
                        for key, values in zip(
                            ["k", "C", "L", "tau", "beta", "k_C", "L_C"],
                            [*grid.T, grid[:, 0] / grid[:, 1], grid[:, 2] / grid[:, 1]],
                        ):
                            order = values.argsort()
                            lo, hi = values[order][
                                np.searchsorted(prob[order].cumsum(), [0.025, 0.975])
                            ]
                            row.update(
                                {
                                    key: prob @ values,
                                    key + "_low": lo,
                                    key + "_high": hi,
                                }
                            )
                        rows.append(row)
    save("inverse", rows)


def stability():
    np.random.seed(42)
    from heat_solver.meshes import (
        generate_nonorthogonal_polygonal_mesh as quad,
        generate_nonorthogonal_tiled_polygonal_mesh as tiled,
    )
    from heat_solver.polygonal import PolygonalHeatSolver
    from heat_solver.mpfa import fan_quality, guarded_scheme

    rows = []
    for generator in (quad, tiled):
        for skew in (0.0, 0.35, 0.65):
            for aspect in (1, 2):
                for ratio in (1, 10):
                    previous = {}
                    for n in (3, 6, 12):
                        scale = 3 if generator == quad else 1
                        v, p, c = generator(n * scale, n * scale * aspect, skew=skew)
                        K = np.diag([ratio, 1.0])
                        a = np.pi / (2 * (1 - skew))
                        b = np.pi / 2

                        def mode(x, y):
                            return np.cos(a * (x - skew * y)) * np.cos(b * y)

                        def source(x, y, t):
                            return ((ratio + skew**2) * a * a + b * b) * mode(
                                x, y
                            ) + 2 * skew * a * b * np.sin(a * (x - skew * y)) * np.sin(
                                b * y
                            )

                        exact = mode(*c.T)
                        for name, kw in [
                            ("tpfa", {}),
                            ("gradient", dict(flux_discretization="reconstructed")),
                            ("mpfa", dict(flux_scheme="mpfa")),
                        ]:
                            s = PolygonalHeatSolver(
                                v,
                                p,
                                K,
                                0.001,
                                source_func=source,
                                bc_func=lambda x, y, t: mode(x, y),
                                **kw
                            )
                            bad, cond = fan_quality(v, p, c, s.edge_to_cells)
                            row = dict(
                                mesh="quad" if generator == quad else "tiled",
                                skew=skew,
                                aspect=aspect,
                                ratio=ratio,
                                n=n,
                                scheme=name,
                                bad_fans=bad,
                                fan_condition=cond,
                                guard=guarded_scheme(s),
                                error=None,
                                order=None,
                                conservation=None,
                                condition=None,
                                status="ok",
                            )
                            try:
                                _, u = s.solve(exact, 0, 0.01)
                                A = s.A
                                interior = ~s.is_boundary
                                B = A[interior][:, interior].tocsc()
                                from scipy.sparse.linalg import (
                                    onenormest,
                                    splu,
                                    LinearOperator,
                                    norm,
                                )

                                lu = splu(B)
                                inv = LinearOperator(
                                    B.shape,
                                    matvec=lu.solve,
                                    rmatvec=lambda x: lu.solve(x, "T"),
                                )
                                row["condition"] = norm(B, 1) * onenormest(inv)
                                row["conservation"] = np.max(
                                    abs(np.asarray(A.sum(axis=0)).ravel()[interior])
                                ) / norm(A, 1)
                                err = np.sqrt(
                                    np.average((u - exact) ** 2, weights=s.cell_areas)
                                )
                                row["error"] = err
                                if name in previous:
                                    row["order"] = np.log2(previous[name] / err)
                                previous[name] = err
                            except RuntimeError as exc:
                                row["status"] = str(exc)
                                previous.pop(name, None)
                            rows.append(row)
    save("stability", rows)


def curved():
    from heat_solver.polygonal import PolygonalHeatSolver
    from heat_solver.meshes import generate_nonorthogonal_polygonal_mesh
    from heat_solver.sharp import polygon_front

    rows = []
    for skew in (0.0, 0.25):
        for n in (20, 40, 80):
            v, p, c = generate_nonorthogonal_polygonal_mesh(n, n, skew=skew)
            mesh = PolygonalHeatSolver(v, p, 1.0, 0.001)
            r2 = (c * c).sum(axis=1)
            radius = lambda t: 0.3 * np.exp(2 * t)

            def source(x, y, t):
                return (4 + 4 * radius(t) ** 2) * (x * x + y * y < radius(t) ** 2)

            H = (r2 < 0.09) + np.maximum(0.09 - r2, 0)
            sol = polygon_front(mesh, H, 0.05, source)
            err = np.linalg.norm(sol["points"], axis=1) - radius(0.05)
            rows.append(
                dict(
                    skew=skew,
                    n=n,
                    points=len(err),
                    rms=np.sqrt(np.mean(err**2)),
                    max_error=max(abs(err)),
                    balance=sol["residual"],
                )
            )
    save("curved", rows)


def manufactured():
    from math import gamma

    rows = []
    for b in (0.5, 0.7, 0.95):
        for n in (16, 32, 64):
            for method in ("full", "soe", "short"):

                def source(x, t):
                    return np.sin(np.pi * x / 2) * (
                        2 * t ** (2 - b) / gamma(3 - b) + (np.pi * t / 2) ** 2
                    )

                sol = slab(
                    n=n,
                    steps=4 * n,
                    initial=-1.0,
                    wall=-1.0,
                    pulse=1.0,
                    duration=0.5,
                    beta=b,
                    method=method,
                    source=source,
                )
                exact = -1 + 0.25 * np.sin(np.pi * sol["x"] / 2)
                rows.append(
                    dict(
                        beta=b, n=n, method=method, error=max(abs(sol["T"][-1] - exact))
                    )
                )
    save("manufactured", rows)


if __name__ == "__main__":
    studies = {
        f.__name__: f
        for f in (stefan, curved, regimes, inverse, manufactured, memory, stability)
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("studies", nargs="*", help=", ".join(studies))
    args = parser.parse_args()
    for name in args.studies or studies:
        if name not in studies:
            parser.error("unknown study: " + name)
        studies[name]()
