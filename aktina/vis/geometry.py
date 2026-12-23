"""NumPy vertex builders returning float32 arrays of interleaved ``(x, y, z, r, g, b, a)``."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from aktina.geometry import normalize, perp

FLOATS_PER_VERTEX = 7  # xyz + rgba


def _vert(pos: ArrayLike, color: ArrayLike) -> NDArray[np.float32]:
    return np.array([*pos, *color], dtype=np.float32)


def _triangle_fan(
    apex: NDArray[np.float64],
    base_center: NDArray[np.float64],
    axis: NDArray[np.float64],
    radius: float,
    color: ArrayLike,
    segments: int,
) -> NDArray[np.float32]:
    """Build a triangle fan from ``apex`` to a circle around ``base_center``."""
    u = perp(axis)
    v = np.cross(axis, u)
    tris = []
    for i in range(segments):
        a0 = 2.0 * np.pi * i / segments
        a1 = 2.0 * np.pi * (i + 1) / segments
        p0 = base_center + radius * (np.cos(a0) * u + np.sin(a0) * v)
        p1 = base_center + radius * (np.cos(a1) * u + np.sin(a1) * v)
        tris.append(_vert(apex, color))
        tris.append(_vert(p0, color))
        tris.append(_vert(p1, color))
    return np.stack(tris).astype(np.float32)


def line_vertices(start: ArrayLike, end: ArrayLike, color: ArrayLike) -> NDArray[np.float32]:
    """Return two endpoint vertices for a line segment."""
    return np.stack([_vert(start, color), _vert(end, color)])


def cone_vertices(
    tip: ArrayLike,
    direction: ArrayLike,
    length: float,
    radius: float,
    color: ArrayLike,
    segments: int = 12,
) -> NDArray[np.float32]:
    """Return triangle vertices for a filled cone with apex ``tip`` pointing along ``direction``."""
    tip_arr = np.asarray(tip, dtype=float)
    dir_arr = normalize(direction)
    base_center = tip_arr - length * dir_arr
    return _triangle_fan(tip_arr, base_center, dir_arr, radius, color, segments)


def arrow_vertices(
    start: ArrayLike,
    end: ArrayLike,
    color: ArrayLike,
    head_frac: float = 0.2,
    head_radius: float = 0.04,
    segments: int = 8,
) -> NDArray[np.float32]:
    """Return triangle vertices for the cone arrowhead of an arrow from ``start`` to ``end``."""
    start_arr = np.asarray(start, dtype=float)
    end_arr = np.asarray(end, dtype=float)
    shaft = end_arr - start_arr
    length = float(np.linalg.norm(shaft))
    if length < 1e-12:
        return np.empty((0, FLOATS_PER_VERTEX), dtype=np.float32)
    return cone_vertices(end_arr, shaft / length, head_frac * length, head_radius, color, segments)


def disc_vertices(
    center: ArrayLike,
    normal: ArrayLike,
    radius: float,
    color: ArrayLike,
    segments: int = 32,
) -> NDArray[np.float32]:
    """Return triangle-fan vertices for a filled disc."""
    center_arr = np.asarray(center, dtype=float)
    normal_arr = normalize(normal)
    return _triangle_fan(center_arr, center_arr, normal_arr, radius, color, segments)


def quad_vertices(
    center: ArrayLike,
    u: ArrayLike,
    v: ArrayLike,
    color: ArrayLike,
) -> NDArray[np.float32]:
    """Return two-triangle vertices for a rectangle spanning ``center +/- u +/- v``."""
    center_arr = np.asarray(center, dtype=float)
    u_arr = np.asarray(u, dtype=float)
    v_arr = np.asarray(v, dtype=float)
    c00 = center_arr - u_arr - v_arr
    c10 = center_arr + u_arr - v_arr
    c11 = center_arr + u_arr + v_arr
    c01 = center_arr - u_arr + v_arr
    corners = [c00, c10, c11, c00, c11, c01]
    return np.stack([_vert(p, color) for p in corners]).astype(np.float32)


def loop_lines(points: NDArray[np.float64], color: ArrayLike) -> NDArray[np.float32]:
    """Return line-pair vertices forming a closed loop through ``points`` (N x 3)."""
    n = len(points)
    verts = []
    for i in range(n):
        verts.append(_vert(points[i], color))
        verts.append(_vert(points[(i + 1) % n], color))
    return np.stack(verts).astype(np.float32)


def ellipse_locus(
    field: ArrayLike,
    center: ArrayLike,
    scale: float,
    segments: int = 48,
) -> NDArray[np.float64] | None:
    """Sample the polarization ellipse ``Re(field * exp(i * theta))`` around ``center``.

    Returns an ``(N, 3)`` array scaled so its maximum radius from ``center`` is
    ``scale``, or ``None`` if the field amplitude is negligible.
    """
    center_arr = np.asarray(center, dtype=float)
    field_arr = np.asarray(field, dtype=complex)
    theta = np.linspace(0.0, 2.0 * np.pi, segments, endpoint=False)
    locus = (np.cos(theta)[:, None] * field_arr.real) - (np.sin(theta)[:, None] * field_arr.imag)
    extent = float(np.linalg.norm(locus, axis=1).max())
    if extent < 1e-12:
        return None
    return center_arr + (scale / extent) * locus
