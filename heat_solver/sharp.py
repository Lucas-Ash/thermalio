"""Dimensionless sharp Stefan slab. H=C*T+L*f, isothermal transition at zero."""

from math import gamma
import numpy as np
from scipy.linalg import solve_banded


from .l1 import Memory


def temperature(H, C, L):
    return (H - np.clip(H, 0, L)) / C


def implicit_step(rhs, H, r, C, L):
    """Solve H-r*laplacian(T)=rhs by active sets with adjacent phase transitions."""
    phase = np.sign(H.clip(max=0) + (H - L).clip(min=0))
    for _ in range(2 * len(H) + 8):
        active = phase != 0
        offset = L * (phase > 0)
        band = np.zeros((3, len(H)))
        band[1] = np.where(active, C + 2 * r, 1.0)
        band[1, 0] += r * active[0]
        band[1, -1] -= r * active[-1]
        band[0, 1:] = -r * active[:-1]
        band[2, :-1] = -r * active[1:]
        T = solve_banded((1, 1), band, (rhs - offset) * active, check_finite=False)
        value = rhs - 2 * r * T
        value[0] -= r * T[0]
        value[-1] += r * T[-1]
        value[1:] += r * T[:-1]
        value[:-1] += r * T[1:]
        if np.max(abs(T - temperature(value, C, L))) < 1e-10:
            return value, T
        target = np.sign(value.clip(max=0) + (value - L).clip(min=0))
        j = np.argmax(abs(T - temperature(value, C, L)))
        phase[j] += np.sign(target[j] - phase[j])
    raise ArithmeticError("Unresolved phase transition")


def slab(
    n=32,
    steps=128,
    duration=0.2,
    pulse=0.05,
    k=1.0,
    C=1.0,
    L=1.0,
    tau=0.0,
    beta=1.0,
    method="soe",
    tol=1e-6,
    wall=1.0,
    initial=-0.1,
    adaptive=False,
    record=True,
    source=None,
):
    """Left hot wall until pulse then cold (-1), insulated right. Initial flux zero.
    Returns volume-equivalent front and signed left flux (positive inward).
    source(x,t) is a volumetric forcing in the selected balance law.
    """
    if (
        n < 2
        or steps < 1
        or min(duration, k, C, L, beta) <= 0
        or beta > 1
        or tau < 0
        or (beta < 1 and (tau or adaptive))
    ):
        raise ValueError("Invalid slab or incompatible memory and relaxation")
    dt0 = duration / steps
    x = (np.arange(n) + 0.5) / n
    H = np.full(n, C * initial + L * (initial > 0), dtype=float)
    memory = Memory(beta, steps, n, method, tol) if beta < 1 else None
    past = np.zeros(n)
    rate = np.zeros(n)
    flux = filtered_source = 0.0
    t = 0.0
    dt = dt0
    trace = []
    fields = []
    front = np.clip(H / L, 0, 1).mean()
    for i in range(100 * steps if adaptive else steps):
        dt = min(dt, duration - t)
        if adaptive and t < pulse:
            dt = min(dt, pulse - t)
        hot = wall if t + dt / 2 < pulse else -1.0
        a = dt**beta * gamma(2 - beta)
        weight = dt / (tau + dt)
        r = a * weight * k * n * n
        forcing = 0 if source is None else source(x, t + dt)
        rhs = H - past + a * ((1 - weight) * rate + weight * forcing)
        rhs[0] += 2 * r * hot
        new, T = implicit_step(rhs, H, r, C, L)
        depth = np.clip(new / L, 0, 1).mean()
        if adaptive and abs(depth - front) * n > 0.25 and dt > dt0 / 64:
            dt /= 2
            continue
        flux = (1 - weight) * flux + weight * 2 * k * n * (hot - T[0])
        rate = (new - H) / a
        filtered_source = (1 - weight) * filtered_source + weight * np.mean(forcing)
        residual = (rate + past / a).mean() - flux - filtered_source
        if memory:
            past = memory.push(new - H)
        H = new
        t = t + dt if adaptive else (i + 1) * dt0
        if record or t >= duration - 1e-13:
            trace.append(
                (t, depth, (depth - front) / dt, T.max(), flux, residual, H.mean())
            )
            fields.append(T)
        front = depth
        if t >= duration - 1e-13:
            break
        if adaptive:
            dt = min(dt0, dt * 1.25)
    else:
        raise ArithmeticError("Time horizon not reached")
    return dict(x=x, T=np.array(fields), H=H, trace=np.array(trace), memory=memory)


def polygon_front(mesh, H, duration, source, L=1.0, C=1.0, wall=0.0, safety=0.4):
    """Explicit conservative sharp update for a constant unit conductivity mesh.
    Return reconstructed half-liquid crossing points on centre links, plus
    independently integrated wall input and source energy.
    """
    if (
        mesh.flux_scheme != "tpfa"
        or not np.isscalar(mesh.alpha)
        or mesh.alpha != 1
        or min(C, L, duration) <= 0
        or not 0 < safety < 1
    ):
        raise ValueError("Requires positive data and unit scalar TPFA conductivity")
    mesh._assemble_system()
    f = mesh.boundary_faces
    ids = f["cells"]
    weight = f["lengths"] / f["distances"]
    area = mesh.cell_areas
    scale = abs(mesh.A).sum(axis=1).A1 + np.bincount(ids, weight, minlength=mesh.M)
    dt = safety * C * np.min(area / scale)
    H = np.asarray(H, float).copy()
    start = area @ H
    q = energy = t = 0.0
    while t < duration:
        T = temperature(H, C, L)
        faces = weight * (wall - T[ids])
        load = area * source(*mesh.cell_centers.T, t)
        change = (load - mesh.A @ T + np.bincount(ids, faces, minlength=mesh.M)) / area
        h = min(dt, duration - t, 0.1 * L / max(np.max(abs(change)), 1e-15))
        H += h * change
        energy += h * load.sum()
        q += h * faces.sum()
        t += h
    frac = np.clip(H / L, 0, 1)
    points = []
    for cells in mesh.edge_to_cells.values():
        if len(cells) == 2:
            i, j = cells
            if (frac[i] > 0.5) != (frac[j] > 0.5):
                a = (0.5 - frac[i]) / (frac[j] - frac[i])
                points.append((1 - a) * mesh.cell_centers[i] + a * mesh.cell_centers[j])
    return dict(
        H=H,
        points=np.array(points).reshape(-1, 2),
        wall_input=q,
        source_input=energy,
        residual=area @ H - start - q - energy,
    )
