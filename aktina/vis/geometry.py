"""CPU-side numpy vertex builders. All return float32 arrays with interleaved
(x, y, z, r, g, b, a) per vertex. No GPU state is touched here."""
from __future__ import annotations
import numpy as np
from numpy.typing import NDArray
from aktina.geometry import normalize, perp

FLOATS_PER_VERTEX = 7  # xyz + rgba


def _vert(pos, color) -> NDArray[np.float32]:
    return np.array([*pos, *color], dtype=np.float32)


def line_vertices(start, end, color) -> NDArray[np.float32]:
    """Two line-endpoint vertices."""
    return np.stack([_vert(start, color), _vert(end, color)])


def arrow_vertices(
    start,
    end,
    color,
    head_frac: float = 0.2,
    head_radius: float = 0.04,
    segments: int = 8,
) -> NDArray[np.float32]:
    """Arrow = shaft line + filled cone tip. Returns triangle vertices."""
    start = np.asarray(start, dtype=float)
    end = np.asarray(end, dtype=float)
    shaft = end - start
    length = np.linalg.norm(shaft)
    if length < 1e-12:
        return np.empty((0, FLOATS_PER_VERTEX), dtype=np.float32)

    ax = shaft / length
    base = perp(ax)
    base2 = np.cross(ax, base)

    head_start = start + (1.0 - head_frac) * shaft
    tris = []
    for i in range(segments):
        a0 = 2 * np.pi * i / segments
        a1 = 2 * np.pi * (i + 1) / segments
        p0 = head_start + head_radius * (np.cos(a0) * base + np.sin(a0) * base2)
        p1 = head_start + head_radius * (np.cos(a1) * base + np.sin(a1) * base2)
        tris.append(_vert(end, color))
        tris.append(_vert(p0, color))
        tris.append(_vert(p1, color))

    return np.stack(tris).astype(np.float32)


def disc_vertices(
    center,
    normal,
    radius: float,
    color,
    segments: int = 32,
) -> NDArray[np.float32]:
    """Filled disc (fan of triangles)."""
    center = np.asarray(center, dtype=float)
    normal = normalize(np.asarray(normal, dtype=float))
    base = perp(normal)
    base2 = np.cross(normal, base)

    tris = []
    for i in range(segments):
        a0 = 2 * np.pi * i / segments
        a1 = 2 * np.pi * (i + 1) / segments
        p0 = center + radius * (np.cos(a0) * base + np.sin(a0) * base2)
        p1 = center + radius * (np.cos(a1) * base + np.sin(a1) * base2)
        tris.append(_vert(center, color))
        tris.append(_vert(p0, color))
        tris.append(_vert(p1, color))

    return np.stack(tris).astype(np.float32)


def quad_vertices(center, u, v, color) -> NDArray[np.float32]:
    """Filled rectangle spanning center +/- u and center +/- v. Two triangles."""
    center = np.asarray(center, dtype=float)
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)
    c00 = center - u - v
    c10 = center + u - v
    c11 = center + u + v
    c01 = center - u + v
    tris = [c00, c10, c11, c00, c11, c01]
    return np.stack([_vert(p, color) for p in tris]).astype(np.float32)


def cone_vertices(tip, direction, length, radius, color, segments: int = 12) -> NDArray[np.float32]:
    """Filled cone with apex at `tip`, opening back along `-direction`."""
    tip = np.asarray(tip, dtype=float)
    direction = normalize(np.asarray(direction, dtype=float))
    base_center = tip - length * direction
    base = perp(direction)
    base2 = np.cross(direction, base)

    tris = []
    for i in range(segments):
        a0 = 2 * np.pi * i / segments
        a1 = 2 * np.pi * (i + 1) / segments
        p0 = base_center + radius * (np.cos(a0) * base + np.sin(a0) * base2)
        p1 = base_center + radius * (np.cos(a1) * base + np.sin(a1) * base2)
        tris.append(_vert(tip, color))
        tris.append(_vert(p0, color))
        tris.append(_vert(p1, color))
    return np.stack(tris).astype(np.float32)


def loop_lines(points, color) -> NDArray[np.float32]:
    """Closed line loop through `points` (N x 3). Returns line-pair vertices."""
    n = len(points)
    verts = []
    for i in range(n):
        verts.append(_vert(points[i], color))
        verts.append(_vert(points[(i + 1) % n], color))
    return np.stack(verts).astype(np.float32)


def ellipse_locus(field, center, scale: float, segments: int = 48):
    """Polarization ellipse traced by Re(field * exp(i*theta)).

    `field` is a complex 3-vector. Returns (N, 3) points in increasing theta
    (encoding handedness), scaled so the largest extent from `center` is `scale`,
    or None if the field is negligible."""
    center = np.asarray(center, dtype=float)
    field = np.asarray(field, dtype=complex)
    a = field.real
    b = field.imag
    theta = np.linspace(0.0, 2.0 * np.pi, segments, endpoint=False)
    locus = (np.cos(theta)[:, None] * a) - (np.sin(theta)[:, None] * b)
    extent = np.linalg.norm(locus, axis=1).max()
    if extent < 1e-12:
        return None
    return center + (scale / extent) * locus
