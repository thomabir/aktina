import numpy as np
import pytest

from aktina import (
    Ray,
    fresnel_coeffs,
    mirror,
    normalize,
    reflect,
    refract,
    sp_frame,
    trace,
)

N_GOLD = 0.18 + 3.43j  # near 633 nm


# ---------- fresnel ----------

def test_fresnel_vectorized_over_angles():
    rs, rp, ts, tp = fresnel_coeffs(1.0, N_GOLD, np.radians([0.0, 30.0, 60.0]))
    assert rs.shape == (3,)


def test_fresnel_normal_incidence():
    rs, rp, *_ = fresnel_coeffs(1.0, 1.5, 0.0)
    assert rs == pytest.approx((1.0 - 1.5) / (1.0 + 1.5))
    assert rp == pytest.approx(-rs)        # s and p coincide at normal incidence


# ---------- interface geometry ----------

def test_reflect_flips_normal_component():
    assert np.allclose(reflect(normalize([1.0, -1.0, 0.0]), np.array([0.0, 1.0, 0.0])),
                       normalize([1.0, 1.0, 0.0]))


def test_sp_frame_is_orthonormal_and_transverse():
    v = normalize([1.0, 0.2, -0.3])
    s, p_in = sp_frame(v, normalize([0.0, 1.0, 0.0]))
    assert s @ s == pytest.approx(1.0)
    assert abs(s @ v) < 1e-12
    assert abs(s @ p_in) < 1e-12


def test_refract_obeys_snell():
    normal = np.array([0.0, 1.0, 0.0])
    kt = refract(normalize([1.0, -1.0, 0.0]), normal, 1.0, 1.5)
    sin_t = np.linalg.norm(np.cross(kt, -normal))
    assert 1.0 * np.sin(np.pi / 4) == pytest.approx(1.5 * sin_t)


def test_refract_total_internal_reflection_returns_none():
    normal = np.array([0.0, 1.0, 0.0])
    kin = normalize([np.sin(np.radians(60)), -np.cos(np.radians(60)), 0.0])
    assert refract(kin, normal, 1.5, 1.0) is None


# ---------- tracing ----------

def test_mirror_reflects_direction():
    res = trace(Ray(direction=[1, 0, 0]), [mirror([-1, 1, 0], N_GOLD)])
    assert np.allclose(res.kout, (0, 1, 0))


def test_positioned_mirrors_give_vertices_and_keep_index():
    elems = [mirror([-1, 1, 0], N_GOLD, point=(1, 0, 0)),
             mirror([1, -1, 0], N_GOLD, point=(1, 2, 0))]
    res = trace(Ray(direction=[1, 0, 0]), elems)
    assert np.allclose(res.vertices, [(1, 0, 0), (1, 2, 0)])
    assert [r.refractive_index for r in res.rays] == [1.0, 1.0, 1.0]


def test_two_gold_mirrors_jones_regression():
    elems = [mirror([-1, 1, 0], N_GOLD), mirror([1, -1, 0], N_GOLD)]
    J = trace(Ray(direction=[1, 0, 0]), elems).jones()
    assert np.allclose(J, np.diag([-0.017898 + 0.92483j, 0.673463 + 0.686623j]),
                       atol=1e-5)


def test_dispersive_index_changes_jones():
    def n(w):
        return N_GOLD + 1e-4 * (w - 633)

    elems = [mirror([-1, 1, 0], n), mirror([1, -1, 0], n)]
    j633 = trace(Ray(direction=[1, 0, 0], wavelength=633.0), elems).jones()
    j700 = trace(Ray(direction=[1, 0, 0], wavelength=700.0), elems).jones()
    assert not np.allclose(j633, j700)
