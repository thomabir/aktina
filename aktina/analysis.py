"""Polarization observables computed from 2x2 Jones matrices and fields."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


def jones_singular_values(J: ArrayLike) -> tuple[float, float]:
    """Return sorted amplitude singular values ``(s_min, s_max)`` of a 2x2 Jones matrix."""
    s = np.linalg.svd(np.asarray(J, dtype=complex), compute_uv=False)
    return float(s.min()), float(s.max())


def diattenuation(J: ArrayLike) -> float:
    """Return intensity diattenuation ``(T_max - T_min) / (T_max + T_min)``."""
    lo, hi = jones_singular_values(J)
    return (hi**2 - lo**2) / (hi**2 + lo**2)


def retardance(J: ArrayLike) -> float:
    """Return the phase difference ``arg(J[1, 1]) - arg(J[0, 0])`` wrapped to ``[-pi, pi)``."""
    j_mat = np.asarray(J, dtype=complex)
    return _wrap(np.angle(j_mat[1, 1]) - np.angle(j_mat[0, 0]))


def ellipsometric_params(J: ArrayLike) -> tuple[float, float]:
    """Return ellipsometric ``(psi, delta)`` where ``tan(psi) = |J11 / J00|``."""
    j_mat = np.asarray(J, dtype=complex)
    psi = float(np.arctan2(abs(j_mat[1, 1]), abs(j_mat[0, 0])))
    return psi, retardance(j_mat)


def apply_jones(J: ArrayLike, e_in: ArrayLike) -> NDArray[np.complex128]:
    """Apply a 2x2 Jones matrix to a 2-component complex field vector."""
    return np.asarray(J, dtype=complex) @ np.asarray(e_in, dtype=complex)


def stokes(e: ArrayLike) -> tuple[float, float, float, float]:
    """Return Stokes parameters ``(S0, S1, S2, S3)`` for a 2-component complex field.

    Uses ``Ex * conj(Ey)`` for ``S2`` and ``S3`` (``S3 > 0`` is left-handed).
    """
    ex, ey = np.asarray(e, dtype=complex)
    cross = ex * np.conj(ey)
    return (
        float(abs(ex) ** 2 + abs(ey) ** 2),
        float(abs(ex) ** 2 - abs(ey) ** 2),
        float(2.0 * cross.real),
        float(2.0 * cross.imag),
    )


def ellipse(e: ArrayLike) -> tuple[float, float, float]:
    """Return ``(axial_ratio, orientation, handedness)`` of the polarization ellipse.

    ``axial_ratio`` is ``tan(chi)`` in ``[-1, 1]`` (0 for linear, +/-1 for circular).
    ``orientation`` is the major-axis angle in ``[-pi/2, pi/2]``.
    ``handedness`` is ``sign(S3)``.
    """
    s0, s1, s2, s3 = stokes(e)
    axial_ratio = np.tan(0.5 * np.arcsin(np.clip(s3 / s0, -1.0, 1.0)))
    orientation = 0.5 * np.arctan2(s2, s1)
    return float(axial_ratio), float(orientation), float(np.sign(s3))


def _wrap(angle: float) -> float:
    """Wrap an angle in radians to ``[-pi, pi)``."""
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)
