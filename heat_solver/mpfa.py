"""Conservative multipoint diamond flux on cell-centred polygonal meshes."""

from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix


from .materials import process_alpha


def _boundary_vertex_mask(edge_to_cells: dict, n_vertices: int) -> np.ndarray:
    on_b = np.zeros(n_vertices, dtype=bool)
    for edge, cells in edge_to_cells.items():
        if len(cells) == 1:
            on_b[edge[0]] = True
            on_b[edge[1]] = True
    return on_b


def _vertex_cell_fans(
    vertices: np.ndarray, polygons: list, cell_centers: np.ndarray
) -> dict[int, list[int]]:
    from collections import defaultdict

    v_to_cells: dict[int, set] = defaultdict(set)
    for ci, poly in enumerate(polygons):
        for vid in poly:
            v_to_cells[vid].add(ci)
    fans: dict[int, list[int]] = {}
    for vid, cells in v_to_cells.items():
        v = vertices[vid]
        clist = list(cells)
        angles = [
            np.arctan2(cell_centers[c][1] - v[1], cell_centers[c][0] - v[0])
            for c in clist
        ]
        order = np.argsort(angles)
        fans[vid] = [clist[i] for i in order]
    return fans


def assemble_mpfa_diffusion(
    vertices, polygons, cell_centers, alpha, edge_to_cells
) -> csr_matrix:
    """Reconstruct the gradient from two differences across each face diamond.

    Boundary cell temperatures are imposed by the caller. For a linear field
    each endpoint fit is exact, even if only two cells share the vertex.
    """
    from functools import lru_cache

    stars = [set() for _ in vertices]
    adjacent = [set() for _ in polygons]
    for i, poly in enumerate(polygons):
        for v in poly:
            stars[v].add(i)
    for pair in edge_to_cells.values():
        if len(pair) == 2:
            i, j = pair
            adjacent[i].add(j)
            adjacent[j].add(i)

    @lru_cache(None)
    def fit(v):
        cells = stars[v].union(*(adjacent[i] for i in stars[v]))
        while True:
            ids = sorted(cells)
            offsets = cell_centers[ids] - vertices[v]
            scale = np.linalg.norm(offsets, axis=1).max()
            design = np.column_stack((np.ones(len(ids)), offsets / scale))
            x, y = (offsets / scale).T
            quadratic = np.column_stack((design, x * x, x * y, y * y))
            w, _, rank, _ = np.linalg.lstsq(quadratic.T, [1, 0, 0, 0, 0, 0], rcond=1e-9)
            if rank == 6 and np.linalg.norm(w) < 1.5:
                return dict(zip(ids, w))
            weights, _, rank, _ = np.linalg.lstsq(
                design.T, [1.0, 0.0, 0.0], rcond=1e-10
            )
            if rank == 3:
                return dict(zip(ids, weights))
            expanded = cells.union(*(adjacent[i] for i in cells))
            if expanded == cells:
                raise ValueError("No two-dimensional vertex reconstruction exists")
            cells = expanded

    rows, cols, data = [], [], []
    for (a, b), pair in edge_to_cells.items():
        if len(pair) != 2:
            continue
        i, j = pair
        d = cell_centers[j] - cell_centers[i]
        edge = vertices[b] - vertices[a]
        normal = np.array([edge[1], -edge[0]])
        if normal @ d < 0:
            normal = -normal
        x, y = (vertices[a] + vertices[b]) / 2
        tensor = process_alpha(alpha, np.array(x), np.array(y))
        # Resolve K n in the basis of the two diamond diagonals.
        across, along = np.linalg.solve(np.column_stack((d, edge)), tensor.T @ normal)
        flux = {i: across, j: -across}
        if abs(along) > 1e-14 * abs(across):
            for vertex, sign in [(a, 1), (b, -1)]:
                for k, w in fit(vertex).items():
                    flux[k] = flux.get(k, 0.0) + sign * along * w
        for k, w in flux.items():
            rows.extend((i, j))
            cols.extend((k, k))
            data.extend((w, -w))
    return coo_matrix((data, (rows, cols)), shape=(len(polygons),) * 2).tocsr()


def fan_quality(vertices, polygons, centers, edges):
    """Interior fan quality. A two-cell fan cannot triangulate a neighbourhood."""
    mask = _boundary_vertex_mask(edges, len(vertices))
    fans = _vertex_cell_fans(vertices, polygons, centers)
    bad = 0
    worst = 1.0
    for i in np.flatnonzero(~mask):
        cells = fans.get(i, [])
        if len(cells) < 3:
            bad += 1
            continue
        vectors = centers[cells] - vertices[i]
        pairs = np.stack((vectors, np.roll(vectors, 1, axis=0)), axis=1)
        worst = max(worst, float(np.linalg.cond(pairs).max()))
    return bad, worst


def guarded_scheme(mesh, limit=1e8):
    """Choose a complete stencil before assembly, preserving a single face flux."""
    bad, cond = fan_quality(
        mesh.vertices, mesh.polygons, mesh.cell_centers, mesh.edge_to_cells
    )
    if bad or cond > limit:
        return "tpfa"
    return "mpfa"
