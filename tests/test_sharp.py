import numpy as np
import pytest

from heat_solver.meshes import (
    generate_nonorthogonal_tiled_polygonal_mesh,
    generate_square_polygonal_mesh,
)
from heat_solver.polygonal import PolygonalHeatSolver
from heat_solver.sharp import Memory, polygon_front, slab, temperature


@pytest.mark.parametrize("method", ["full", "short", "soe"])
def test_memory_against_direct_convolution(method):
    m = Memory(0.7, 70, 4, method, window=8)
    increments = np.random.default_rng(42).normal(size=(70, 4))
    for j, d in enumerate(increments, 1):
        size = min(j, 8) if method == "short" else j
        weights = np.diff(np.arange(1, size + 2) ** 0.3)
        expected = weights @ increments[j - size : j][::-1]
        np.testing.assert_allclose(m.push(d), expected, atol=2e-6)


@pytest.mark.parametrize(
    "options", [{}, dict(tau=0.02), dict(beta=0.7), dict(beta=0.75, method="full")]
)
def test_phase_balance(options):
    r = slab(n=24, steps=64, **options)
    assert max(abs(r["trace"][:, 5])) < 1e-9
    assert r["trace"][:, 1].max() > 0.05
    np.testing.assert_allclose(temperature(r["H"], 1, 1), r["T"][-1], atol=1e-9)


def test_similarity_and_energy():
    errors = []
    for n in (20, 80):
        r = slab(n=n, steps=n * 2, initial=0.0, duration=0.08, pulse=1, adaptive=True)
        t, f, _, _, q, _, H = r["trace"].T
        assert H[-1] == pytest.approx(q @ np.diff(np.r_[0, t]), abs=1e-10)
        errors.append(abs(f[-1] - 0.3507603942211448))
    assert errors[1] < errors[0] / 4


def test_dirichlet_scale_invariance():
    kw = dict(n=20, steps=48, beta=0.8)
    r = slab(**kw)
    scaled = slab(k=2, C=2, L=2, **kw)
    np.testing.assert_allclose(r["T"], scaled["T"], atol=1e-9)


def test_polygon_cooling():
    v, p, c = generate_square_polygonal_mesh(8, 8)
    mesh = PolygonalHeatSolver(v, p, 1.0, 0.01)
    result = polygon_front(
        mesh, np.ones(len(c)) * 1.1, 0.025, lambda x, y, t: 0, wall=-1.0
    )
    assert result["wall_input"] < 0
    assert abs(result["residual"]) < 1e-10
    assert len(result["points"]) > 0


@pytest.mark.parametrize(
    "generate,selected",
    [
        (generate_nonorthogonal_tiled_polygonal_mesh, "tpfa"),
        (generate_square_polygonal_mesh, "mpfa"),
    ],
)
def test_guarded_stencil(generate, selected):
    v, p, c = generate(4, 4)
    mesh = PolygonalHeatSolver(v, p, 1.0, 0.01, flux_scheme="guarded_mpfa")
    assert mesh.flux_scheme == selected
    _, T = mesh.solve(np.sin(c[:, 0]), 0, 0.02)
    assert np.isfinite(T).all()


@pytest.mark.parametrize("latent", [False, True])
def test_polygonal_soe(latent):
    from heat_solver.transport import FractionalHeatSolver
    from heat_solver.phase_change import ApparentHeatCapacityModel

    v, p, c = generate_square_polygonal_mesh(6, 6)
    phase = ApparentHeatCapacityModel(-0.5, 0.5, 0.3) if latent else None

    def solve(**kwargs):
        solver = FractionalHeatSolver(
            v, p, 0.1, 0.001, 0.65, phase_change_model=phase, **kwargs
        )
        return solver.solve(0.25 * np.cos(c[:, 0]), 0, 0.025)[1]

    np.testing.assert_allclose(solve(), solve(soe_tol=1e-6), atol=1e-7)
    np.testing.assert_allclose(solve(), solve(memory_window=25))


def test_calibrated_flux_breaks_scale_symmetry():
    from heat_solver.inverse import fit_calibrated_slab

    x = [0.08, 0.22, 0.42]
    r = slab(n=32, steps=48, pulse=0.1, k=1.3, L=1.3, C=1.3)
    data = np.array([np.interp(x, r["x"], field) for field in r["T"][3::4]])
    flux = r["trace"][3::4, 4]
    for scale in [1, 2]:
        fit = fit_calibrated_slab(
            x, data, scale * flux, "fourier", 0.01, 0.1, n=32, steps=48
        )
        np.testing.assert_allclose(
            [fit["k"], fit["L"], fit["C"]], 1.3 * scale, rtol=1e-6
        )
        assert fit["rank"] == 3


def test_tiled_multipoint_affine_patch():
    v, p, c = generate_nonorthogonal_tiled_polygonal_mesh(4, 4, skew=0.35)
    mesh = PolygonalHeatSolver(
        v, p, np.array([[2.0, 0.3], [0.3, 1.0]]), 0.01, flux_scheme="mpfa"
    )
    mesh._assemble_system()
    np.testing.assert_allclose(mesh.A.sum(axis=0), 0, atol=1e-12)
    np.testing.assert_allclose(
        (mesh.A @ (1 + 2 * c[:, 0] - c[:, 1]))[~mesh.is_boundary], 0, atol=1e-11
    )


def test_held_out_sensor_is_excluded(tmp_path):
    from validate_slab import validate

    r = slab(n=24, steps=40, pulse=0.1)
    path = tmp_path / "observations.csv"
    obs = np.array(
        [np.interp([0.08, 0.3, 0.5], r["x"], field) for field in r["T"][4::5]]
    )
    obs[:, -1] += 0.15
    np.savetxt(
        path,
        np.column_stack((r["trace"][4::5, 0], r["trace"][4::5, 4], obs)),
        delimiter=",",
        header="time,flux,.08,.3,.5",
        comments="",
    )
    fit = validate(path, "fourier", 0.01, 0.1, n=24)
    assert fit["held_out_rmse"] == pytest.approx(0.15)
    assert fit["held_out_bias"] == pytest.approx(-0.15)
    assert fit["C"] == pytest.approx(1.0)
