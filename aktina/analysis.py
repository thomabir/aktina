"""
Analysis layer: read physical quantities off a 2x2 Jones matrix or a Jones field.

A trace yields a Jones matrix (TraceResult.jones) and a Jones field is a
two-component complex vector in a transverse frame. These helpers turn those into
the standard observables: singular values, diattenuation, retardance,
ellipsometric (psi, delta), Stokes parameters, and the polarization ellipse.
All are pure functions of numpy arrays.
"""

import numpy as np


def jones_singular_values(J):
    """Amplitude singular values (s_lo, s_hi) of a 2x2 Jones matrix.

    Invariant under the transverse frame choice; for a single reflection they are
    sorted(|rs|, |rp|)."""
    s = np.linalg.svd(np.asarray(J, dtype=complex), compute_uv=False)
    return float(s.min()), float(s.max())


def diattenuation(J):
    """Intensity diattenuation (T_hi - T_lo) / (T_hi + T_lo), T = s**2."""
    lo, hi = jones_singular_values(J)
    return (hi**2 - lo**2) / (hi**2 + lo**2)


def retardance(J):
    """Ellipsometric Delta: the s-p phase difference arg(J11) - arg(J00).

    Meaningful when J is expressed in the s/p frame (diagonal for one reflection).
    Wrapped to (-pi, pi]."""
    J = np.asarray(J, dtype=complex)
    return _wrap(np.angle(J[1, 1]) - np.angle(J[0, 0]))


def ellipsometric_params(J):
    """(psi, delta): tan(psi) = |J11 / J00|, delta = retardance(J)."""
    J = np.asarray(J, dtype=complex)
    return float(np.arctan2(abs(J[1, 1]), abs(J[0, 0]))), retardance(J)


def apply_jones(J, e_in):
    """Outgoing two-component field J @ e_in."""
    return np.asarray(J, dtype=complex) @ np.asarray(e_in, dtype=complex)


def stokes(e):
    """Stokes vector (S0, S1, S2, S3) of a two-component complex field.

    S2, S3 use Ex conj(Ey); S3 > 0 is left-handed in this convention."""
    ex, ey = np.asarray(e, dtype=complex)
    cross = ex * np.conj(ey)
    return (abs(ex)**2 + abs(ey)**2, abs(ex)**2 - abs(ey)**2,
            2 * cross.real, 2 * cross.imag)


def ellipse(e):
    """(axial_ratio, orientation, handedness) of the polarization ellipse.

    axial_ratio = tan(chi) in [-1, 1] (0 linear, +/-1 circular); orientation is the
    major-axis angle in (-pi/2, pi/2]; handedness is sign(S3)."""
    s0, s1, s2, s3 = stokes(e)
    axial_ratio = np.tan(0.5 * np.arcsin(np.clip(s3 / s0, -1.0, 1.0)))
    orientation = 0.5 * np.arctan2(s2, s1)
    return float(axial_ratio), float(orientation), float(np.sign(s3))


def _wrap(angle):
    """Wrap an angle to (-pi, pi]."""
    return float((angle + np.pi) % (2 * np.pi) - np.pi)
