"""Convert trace results and optical elements into renderable vertex buffers."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from aktina.analysis import ellipse
from aktina.core import Compound, Element, TraceResult, flatten_elements, frame_from_up
from aktina.geometry import Disk, Plane, Rectangle
from aktina.vis.geometry import (
    FLOATS_PER_VERTEX,
    arrow_vertices,
    cone_vertices,
    disc_vertices,
    ellipse_locus,
    line_vertices,
    loop_lines,
    quad_vertices,
)

# RGBA colors
C_RAY = (1.0, 0.5, 0.1, 1.0)
C_DIR = (1.0, 0.9, 0.1, 1.0)
C_POL = (0.1, 0.9, 1.0, 1.0)
C_NORM = (1.0, 1.0, 1.0, 0.9)
C_MIRROR = (0.3, 0.4, 0.8, 0.5)
C_AXIS_X = (1.0, 0.2, 0.2, 0.8)
C_AXIS_Y = (0.2, 1.0, 0.2, 0.8)
C_AXIS_Z = (0.2, 0.4, 1.0, 0.8)

ARROW_SCALE = 0.35
NORMAL_SCALE = 0.4
AXIS_LENGTH = 0.5
ELLIPSE_SCALE = 0.25
ELLIPSE_HEAD_LENGTH = 0.09
ELLIPSE_HEAD_RADIUS = 0.045
STUB_LENGTH = 1.0
PLANE_DISPLAY_RADIUS = 0.6


@dataclass
class RenderScene:
    """Interleaved float32 vertex buffers for line and triangle primitives."""

    line_data: NDArray[np.float32]
    triangle_data: NDArray[np.float32]


def _vstack(arrays: list[NDArray[np.float32]]) -> NDArray[np.float32]:
    non_empty = [a for a in arrays if len(a) > 0]
    if not non_empty:
        return np.empty((0, FLOATS_PER_VERTEX), dtype=np.float32)
    return np.vstack(non_empty).astype(np.float32)


def _add_arrow(
    lines: list[NDArray[np.float32]],
    tris: list[NDArray[np.float32]],
    start: ArrayLike,
    end: ArrayLike,
    color: tuple[float, float, float, float],
) -> None:
    lines.append(line_vertices(start, end, color))
    tris.append(arrow_vertices(start, end, color))


def _add_surface(
    lines: list[NDArray[np.float32]],
    tris: list[NDArray[np.float32]],
    element: Element,
) -> None:
    shape = element.shape
    center, normal = element.center, element.normal
    if isinstance(shape, Disk):
        tris.append(disc_vertices(center, normal, shape.diameter / 2.0, C_MIRROR))
    elif isinstance(shape, Rectangle):
        tris.append(
            quad_vertices(
                center,
                (shape.width / 2.0) * element.u,
                (shape.height / 2.0) * element.v,
                C_MIRROR,
            )
        )
    elif isinstance(shape, Plane):
        tris.append(disc_vertices(center, normal, PLANE_DISPLAY_RADIUS, C_MIRROR))
    else:
        return
    _add_arrow(lines, tris, center, center + NORMAL_SCALE * normal, C_NORM)


def _add_ellipse(
    lines: list[NDArray[np.float32]],
    tris: list[NDArray[np.float32]],
    field: NDArray[np.complex128],
    midpoint: NDArray[np.float64],
    direction: ArrayLike,
) -> None:
    locus = ellipse_locus(field, midpoint, ELLIPSE_SCALE)
    if locus is None:
        return
    lines.append(loop_lines(locus, C_POL))
    # Draw an arrowhead showing handedness unless polarization is linear.
    e2 = frame_from_up(direction) @ field
    if ellipse(e2)[0] == 0.0:
        return
    idx = len(locus) // 4
    tangent = locus[(idx + 1) % len(locus)] - locus[idx]
    if np.linalg.norm(tangent) > 1e-9:
        tris.append(
            cone_vertices(
                locus[idx],
                tangent,
                ELLIPSE_HEAD_LENGTH,
                ELLIPSE_HEAD_RADIUS,
                C_POL,
            )
        )


def build_render_scene(
    traces: TraceResult | Iterable[TraceResult],
    elements: Compound | Iterable[Element | Compound],
    e_in: ArrayLike | None = None,
) -> RenderScene:
    """Build line and triangle buffers for one or more traces and their elements.

    If ``e_in`` (a transverse complex 3-vector) is provided, a polarization
    ellipse is drawn at the midpoint of each ray segment.
    """
    trace_list = [traces] if isinstance(traces, TraceResult) else list(traces)
    flat_elements = flatten_elements(elements)
    field_in = None if e_in is None else np.asarray(e_in, dtype=complex)

    lines: list[NDArray[np.float32]] = []
    tris: list[NDArray[np.float32]] = []

    origin = np.zeros(3)
    for axis, color in zip(np.eye(3), [C_AXIS_X, C_AXIS_Y, C_AXIS_Z], strict=True):
        _add_arrow(lines, tris, origin, origin + AXIS_LENGTH * axis, color)

    for element in flat_elements:
        _add_surface(lines, tris, element)

    for result in trace_list:
        for ray in result.rays:
            start = ray.origin
            end = (
                ray.endpoint
                if ray.endpoint is not None
                else ray.origin + STUB_LENGTH * ray.direction
            )
            lines.append(line_vertices(start, end, C_RAY))

            mid = 0.5 * (start + end)
            _add_arrow(lines, tris, mid, mid + ARROW_SCALE * ray.direction, C_DIR)

            if field_in is not None:
                _add_ellipse(lines, tris, ray.operator @ field_in, mid, ray.direction)

    return RenderScene(line_data=_vstack(lines), triangle_data=_vstack(tris))
