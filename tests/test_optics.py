import numpy as np
import pytest

from aktina import (
    Ray,
    fresnel_coeffs,
    index_of,
    jones_singular_values,
    mirror,
    normalize,
    reflect,
    refract,
    register_material,
    sp_frame,
    trace,
)

N_GOLD = 0.18 + 3.43j  # near 633 nm
register_material("test_gold", N_GOLD)  # constant material for tracing tests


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
    res = trace(Ray(direction=[1, 0, 0]), [mirror([-1, 1, 0], "test_gold")])
    assert np.allclose(res.kout, (0, 1, 0))


def test_positioned_mirrors_give_vertices_and_keep_index():
    elems = [mirror([-1, 1, 0], "test_gold", point=(1, 0, 0)),
             mirror([1, -1, 0], "test_gold", point=(1, 2, 0))]
    res = trace(Ray(direction=[1, 0, 0]), elems)
    assert np.allclose(res.vertices, [(1, 0, 0), (1, 2, 0)])
    assert [r.refractive_index for r in res.rays] == [1.0, 1.0, 1.0]


def test_two_gold_mirrors_jones_regression():
    elems = [mirror([-1, 1, 0], "test_gold"), mirror([1, -1, 0], "test_gold")]
    J = trace(Ray(direction=[1, 0, 0]), elems).jones()
    assert np.allclose(J, np.diag([-0.017898 + 0.92483j, 0.673463 + 0.686623j]),
                       atol=1e-5)


def test_dispersive_index_changes_jones():
    register_material("dispersive", lambda w: N_GOLD + 1e8 * (w - 633e-9))
    elems = [mirror([-1, 1, 0], "dispersive"), mirror([1, -1, 0], "dispersive")]
    j633 = trace(Ray(direction=[1, 0, 0], wavelength=633e-9), elems).jones()
    j700 = trace(Ray(direction=[1, 0, 0], wavelength=700e-9), elems).jones()
    assert not np.allclose(j633, j700)


# ---------- materials ----------

def test_raw_gold_visible_index():
    n = index_of("raw_gold")(633e-9)
    assert n.real == pytest.approx(0.17, abs=0.05)
    assert n.imag == pytest.approx(3.4, abs=0.2)


def test_raw_gold_array_wavelength():
    n = index_of("raw_gold")(np.array([1e-6, 1e-5, 2e-5]))
    assert n.shape == (3,)
    assert np.all(n.imag > 0)
    assert n.imag[2] > n.imag[0]  # k grows toward deep IR


def test_raw_gold_out_of_range_raises():
    with pytest.raises(ValueError):
        index_of("raw_gold")(30e-6)


def test_unknown_material_raises():
    with pytest.raises(KeyError):
        mirror([-1, 1, 0], "unobtainium")


# ---------- end-to-end raytrace through real materials ----------
# A single reflection's Jones singular values are sorted(|rs|, |rp|), so the full
# trace can be checked against the Fresnel coefficients at the 45 deg incidence
# that mirror([-1, 1, 0]) imposes on a ray along +x.

def test_raytrace_custom_material_matches_fresnel():
    n2 = 0.95 + 2.5j
    register_material("test_metal", n2)
    res = trace(Ray(direction=[1, 0, 0]), [mirror([-1, 1, 0], "test_metal")])
    rs, rp, *_ = fresnel_coeffs(1.0, n2, np.radians(45))
    assert jones_singular_values(res.jones()) == pytest.approx(sorted((abs(rs), abs(rp))))


def test_raytrace_raw_gold_matches_fresnel():
    wl = 633e-9
    res = trace(Ray(direction=[1, 0, 0], wavelength=wl), [mirror([-1, 1, 0], "raw_gold")])
    n2 = index_of("raw_gold")(wl)
    rs, rp, *_ = fresnel_coeffs(1.0, n2, np.radians(45))
    assert jones_singular_values(res.jones()) == pytest.approx(sorted((abs(rs), abs(rp))))


def test_raytrace_raw_gold_more_reflective_in_ir():
    elems = [mirror([-1, 1, 0], "raw_gold")]
    green = trace(Ray(direction=[1, 0, 0], wavelength=532e-9), elems).jones()
    ir = trace(Ray(direction=[1, 0, 0], wavelength=10e-6), elems).jones()
    assert max(jones_singular_values(ir)) > max(jones_singular_values(green))
