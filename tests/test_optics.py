import numpy as np
import pytest

from aktina import (
    Ray,
    detector,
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

# A +z-facing mirror rotated 135 deg about its v-axis: its normal (1,0,-1)/sqrt2
# faces the incoming +z beam (front side) and folds it to +x at 45 deg incidence.
FOLD = 3 * np.pi / 4


def fold(material, center=(0.0, 0.0, 0.0)):
    """The canonical +z -> +x fold mirror at `center`, tilted 135 deg about its v-axis."""
    return mirror(material, center=center).rotate_v(FOLD)


def z_mirrors(material):
    """Two fold mirrors: +z -> +x at (0,0,1), then +x -> +z at (2,0,1), each facing
    the beam it receives.

    The +z beam from the origin travels 1 to the first and 2 to the second."""
    return [fold(material, center=(0, 0, 1)),
            mirror(material, center=(2, 0, 1)).rotate_v(-np.pi / 4)]


# ---------- fresnel ----------

def test_fresnel_vectorized_over_angles():
    rs, rp, ts, tp = fresnel_coeffs(1.0, N_GOLD, np.radians([0.0, 30.0, 60.0]))
    assert rs.shape == (3,)


def test_fresnel_normal_incidence():
    rs, rp, *_ = fresnel_coeffs(1.0, 1.5, 0.0)
    assert rs == pytest.approx((1.0 - 1.5) / (1.0 + 1.5))
    assert rp == pytest.approx(-rs)        # s and p coincide at normal incidence


def test_fresnel_total_internal_reflection_is_complex_unit_magnitude():
    rs, rp, *_ = fresnel_coeffs(1.5, 1.0, np.radians(60.0))
    assert np.isfinite(rs) and np.isfinite(rp)
    assert abs(rs) == pytest.approx(1.0)
    assert abs(rp) == pytest.approx(1.0)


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
    res = trace(Ray(direction=[0, 0, 1]), [fold("test_gold")])
    assert np.allclose(res.kout, (1, 0, 0))


def test_positioned_mirrors_give_vertices_and_keep_index():
    res = trace(Ray(direction=[0, 0, 1]), z_mirrors("test_gold"))
    assert np.allclose(res.vertices, [(0, 0, 1), (2, 0, 1)])
    assert [r.refractive_index for r in res.rays] == [1.0, 1.0, 1.0]


def test_two_gold_mirrors_jones_regression():
    J = trace(Ray(direction=[0, 0, 1]), z_mirrors("test_gold")).jones()
    assert np.allclose(J, np.diag([-0.017898 + 0.92483j, 0.673463 + 0.686623j]),
                       atol=1e-5)


def test_opd_sums_segment_lengths():
    res = trace(Ray(direction=[0, 0, 1]), z_mirrors("test_gold"))
    assert res.opd == pytest.approx(3.0)  # segments of length 1 and 2 in n=1


def test_phase_follows_opd_and_wavelength():
    wl = 633e-9
    res = trace(Ray(direction=[0, 0, 1], wavelength=wl), z_mirrors("test_gold"))
    assert res.phase == pytest.approx(2 * np.pi * 3.0 / wl)


def test_propagation_phase_is_global_factor_on_jones():
    wl = 633e-9
    res = trace(Ray(direction=[0, 0, 1], wavelength=wl), z_mirrors("test_gold"))
    bare = res.jones(propagation_phase=False)
    phased = res.jones(propagation_phase=True)
    assert np.allclose(phased, bare * np.exp(1j * 2 * np.pi * 3.0 / wl))
    assert jones_singular_values(phased) == pytest.approx(jones_singular_values(bare))


def test_dispersive_index_changes_jones():
    register_material("dispersive", lambda w: N_GOLD + 1e8 * (w - 633e-9))
    j633 = trace(Ray(direction=[0, 0, 1], wavelength=633e-9), z_mirrors("dispersive")).jones()
    j700 = trace(Ray(direction=[0, 0, 1], wavelength=700e-9), z_mirrors("dispersive")).jones()
    assert not np.allclose(j633, j700)


# ---------- detector ----------

def test_detector_terminates_path_at_hit():
    det = detector(center=(0, 0, 2))
    res = trace(Ray(direction=[0, 0, 1]), [det])
    assert len(res.rays) == 1                          # no outgoing ray spawned
    assert np.allclose(res.rays[-1].endpoint, (0, 0, 2))  # hit lands on detector
    assert res.detector is det


def test_detector_head_on_has_zero_shear_and_pointing():
    det = detector(center=(0, 0, 2))
    res = trace(Ray(direction=[0, 0, 1]), [det])
    assert np.allclose(res.shear, (0, 0))
    assert np.allclose(res.pointing, (0, 0))


def test_detector_shear_is_offset_in_local_axes():
    # detector in the z=2 plane facing +z, local u=+x, v=+y; ray along z, offset in x,y
    det = detector(center=(0, 0, 2))
    res = trace(Ray(direction=[0, 0, 1], origin=(0.3, -0.4, 0)), [det])
    assert np.allclose(res.shear, (0.3, -0.4))
    assert np.allclose(res.pointing, (0, 0))


def test_detector_pointing_reads_tilt_toward_up():
    det = detector(center=(0, 0, 2))
    d = normalize([0, np.sin(0.1), np.cos(0.1)])  # tilted up (toward +v) by 0.1 rad
    res = trace(Ray(direction=d), [det])
    assert np.allclose(res.pointing, (0, 0.1))


def test_detector_frame_follows_transform():
    det = detector(center=(0, 0, 0)).move_z(2)
    res = trace(Ray(direction=[0, 0, 1], origin=(0.3, -0.4, 0)), [det])
    assert np.allclose(res.shear, (0.3, -0.4))


def test_trace_without_detector_reports_none():
    res = trace(Ray(direction=[0, 0, 1]), [fold("test_gold")])
    assert res.shear is None
    assert res.pointing is None


# ---------- front/back faces ----------

def test_reflector_back_face_blocks_beam():
    # mirror facing +z (normal +z); a +z beam reaches its back -> opaque substrate.
    back = mirror("test_gold", center=(0, 0, 1))
    res = trace(Ray(direction=[0, 0, 1]), [back])
    assert len(res.rays) == 1                 # blocked: no reflected ray spawned
    assert np.allclose(res.kout, (0, 0, 1))   # direction unchanged, not reflected


def test_reflector_front_face_reflects():
    # same mirror flipped to face the beam (normal -z) reflects it straight back.
    front = mirror("test_gold", center=(0, 0, 1)).rotate_v(np.pi)
    res = trace(Ray(direction=[0, 0, 1]), [front])
    assert len(res.rays) == 2
    assert np.allclose(res.kout, (0, 0, -1))
    assert np.all(np.isfinite(res.M))


def test_refract_is_independent_of_stored_normal_side():
    # the normal only orients the interface; refract faces it into the ray, so a
    # flipped normal (back side) gives the same bent ray for the same n1 -> n2.
    v = normalize([1.0, -1.0, 0.0])
    front = refract(v, np.array([0.0, 1.0, 0.0]), 1.0, 1.5)
    back = refract(v, np.array([0.0, -1.0, 0.0]), 1.0, 1.5)
    assert np.allclose(front, back)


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
        fold("unobtainium")


# ---------- end-to-end raytrace through real materials ----------
# A single reflection's Jones singular values are sorted(|rs|, |rp|), so the full
# trace can be checked against the Fresnel coefficients at the 45 deg incidence
# that FOLD imposes on a ray along +z.

def test_raytrace_custom_material_matches_fresnel():
    n2 = 0.95 + 2.5j
    register_material("test_metal", n2)
    res = trace(Ray(direction=[0, 0, 1]), [fold("test_metal")])
    rs, rp, *_ = fresnel_coeffs(1.0, n2, np.radians(45))
    assert jones_singular_values(res.jones()) == pytest.approx(sorted((abs(rs), abs(rp))))


def test_raytrace_raw_gold_matches_fresnel():
    wl = 633e-9
    res = trace(Ray(direction=[0, 0, 1], wavelength=wl), [fold("raw_gold")])
    n2 = index_of("raw_gold")(wl)
    rs, rp, *_ = fresnel_coeffs(1.0, n2, np.radians(45))
    assert jones_singular_values(res.jones()) == pytest.approx(sorted((abs(rs), abs(rp))))


def test_raytrace_raw_gold_more_reflective_in_ir():
    elems = [fold("raw_gold")]
    green = trace(Ray(direction=[0, 0, 1], wavelength=532e-9), elems).jones()
    ir = trace(Ray(direction=[0, 0, 1], wavelength=10e-6), elems).jones()
    assert max(jones_singular_values(ir)) > max(jones_singular_values(green))
