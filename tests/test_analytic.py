"""
Analytical test cases: pin the trace to closed-form physics.

Every assertion compares a traced Jones matrix against Fresnel coefficients
computed independently in-test, so passing means the polarization physics
reproduces the analytical solution, not a stored regression.

Geometry: incident [0, 0, 1] reflects off a flat gold mirror, the canonical
+z-facing mirror tilted by `pi - a` about y, so its normal [sin a, 0, -cos a]
faces the beam (front side) at angle of incidence `a`. The plane of incidence is
x-z and s lies along y. With in_up = out_up = normal, the projected Jones is
exactly diag(rs, rp) in the s/p frame (see core.frame_from_up).
"""

import numpy as np
import pytest

from aktina import (
    Ray,
    apply_jones,
    ellipse,
    fresnel_coeffs,
    jones_singular_values,
    mirror,
    register_material,
    retardance,
    trace,
)

N_GOLD = 0.18 + 3.43j  # near 633 nm, matches tests/test_optics.py
register_material("test_gold", N_GOLD)  # constant index, independent of test order


def gold_reflection(alpha):
    """Trace one gold reflection at angle of incidence `alpha`.

    Returns (J_sp, rs, rp): the s/p-frame Jones matrix and the analytic Fresnel
    reflection coefficients at this angle."""
    res = trace(Ray(direction=[0.0, 0.0, 1.0]), [mirror((0.0, np.pi - alpha, 0.0), "test_gold")])
    normal = np.array([np.sin(alpha), 0.0, -np.cos(alpha)])
    J = res.jones(in_up=normal, out_up=normal)
    rs, rp, *_ = fresnel_coeffs(1.0, N_GOLD, alpha)
    return J, rs, rp


# ---------- ellipsometry ----------

@pytest.mark.parametrize("deg", [30.0, 45.0, 70.0])
def test_singular_values_are_fresnel_magnitudes(deg):
    J, rs, rp = gold_reflection(np.radians(deg))
    assert jones_singular_values(J) == pytest.approx(sorted([abs(rs), abs(rp)]), abs=1e-9)


@pytest.mark.parametrize("deg", [30.0, 45.0, 70.0])
def test_determinant_is_rs_times_rp(deg):
    J, rs, rp = gold_reflection(np.radians(deg))
    assert np.linalg.det(J) == pytest.approx(rs * rp, abs=1e-9)


@pytest.mark.parametrize("deg", [30.0, 45.0, 70.0])
def test_sp_frame_jones_is_diag_rs_rp(deg):
    J, rs, rp = gold_reflection(np.radians(deg))
    assert np.allclose(J, np.diag([rs, rp]), atol=1e-9)


def _principal_angle():
    """Angle of the quarter-wave retardance, where the s-p phase difference
    Delta = arg(rp) - arg(rs) reaches an odd multiple of 90 deg.

    Delta is 180 deg at normal incidence (the p basis flips relative to s) and
    rises with angle, so for gold it hits the quarter-wave condition at 270 deg,
    not 90 deg. np.angle wraps 270 deg to -90 deg, so search on |Delta| = 90 deg;
    the handedness test below checks the sign separately."""
    a = np.radians(np.linspace(1.0, 89.0, 20000))
    rs, rp, *_ = fresnel_coeffs(1.0, N_GOLD, a)
    delta = np.angle(rp / rs)  # wrapped to (-pi, pi]
    i = np.argmin(np.abs(np.abs(delta) - np.pi / 2))
    return a[i]


def test_principal_angle_retardance_is_quarter_wave():
    a = _principal_angle()
    assert 0.0 < a < np.pi / 2
    J, _, _ = gold_reflection(a)
    assert abs(retardance(J)) == pytest.approx(np.pi / 2, abs=1e-3)


def test_linear_input_becomes_known_ellipse_at_principal_angle():
    a = _principal_angle()
    J, rs, rp = gold_reflection(a)
    e_in = np.array([1.0, 1.0]) / np.sqrt(2)  # 45 deg linear, equal s and p
    axial_ratio, _, handedness = ellipse(apply_jones(J, e_in))
    # |Delta| = 90 deg puts the ellipse axes along s and p, with semi-axes |rs|, |rp|.
    # Gold gives an ellipse, not a circle: |rs| != |rp| so |axial_ratio| < 1.
    assert abs(axial_ratio) == pytest.approx(abs(rp) / abs(rs), abs=1e-3)
    assert abs(axial_ratio) < 1.0
    # Handedness is a real observable, fixed by the Fresnel phases: S3 = Im(rs rp*).
    # Asserting its sign (not just |Delta|) catches a flipped s/p convention.
    assert handedness == np.sign(np.imag(rs * np.conj(rp)))


# ---------- reflectance vs angle ----------

def test_normal_incidence_reflectance():
    lo, hi = jones_singular_values(gold_reflection(np.radians(0.05))[0])
    n = N_GOLD
    R = (abs(n - 1) ** 2) / (abs(n + 1) ** 2)  # ((n-1)^2 + k^2) / ((n+1)^2 + k^2)
    assert lo**2 == pytest.approx(R, abs=1e-4)
    assert hi**2 == pytest.approx(R, abs=1e-4)


@pytest.mark.parametrize("deg", [10.0, 30.0, 50.0, 75.0])
def test_reflectance_curves_match_fresnel(deg):
    J, rs, rp = gold_reflection(np.radians(deg))
    assert abs(J[0, 0]) ** 2 == pytest.approx(abs(rs) ** 2, abs=1e-9)  # R_s
    assert abs(J[1, 1]) ** 2 == pytest.approx(abs(rp) ** 2, abs=1e-9)  # R_p


def test_pseudo_brewster_minimum_exists_and_matches():
    a = np.radians(np.linspace(1.0, 89.0, 20000))
    rs, rp, *_ = fresnel_coeffs(1.0, N_GOLD, a)
    Rp = np.abs(rp) ** 2
    i = np.argmin(Rp)
    assert 0 < i < len(a) - 1  # interior minimum
    J, _, rp_at = gold_reflection(a[i])
    assert abs(J[1, 1]) ** 2 == pytest.approx(abs(rp_at) ** 2, abs=1e-9)
    # pseudo-Brewster (min R_p) is distinct from the retardance-90 deg principal angle
    assert abs(a[i] - _principal_angle()) > np.radians(1.0)
