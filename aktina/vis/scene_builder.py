"""Turn `TraceResult`s plus their `elements` into renderable vertex arrays.

A `TraceResult` does not retain its elements, so both are passed in. Imports stay
numpy-only so scenes build and test without a GL context."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from numpy.typing import NDArray
from aktina.geometry import Disk, Plane, Rectangle
from aktina.core import TraceResult, flatten_elements, frame_from_up
from aktina.analysis import ellipse
from aktina.vis.geometry import (
    line_vertices, arrow_vertices, disc_vertices, quad_vertices,
    ellipse_locus, loop_lines, cone_vertices, FLOATS_PER_VERTEX,
)

# colors: (r, g, b, a)
C_RAY    = (1.0, 0.5, 0.1, 1.0)   # orange-red beam path
C_DIR    = (1.0, 0.9, 0.1, 1.0)   # yellow direction arrows
C_POL    = (0.1, 0.9, 1.0, 1.0)   # cyan polarization ellipses
C_NORM   = (1.0, 1.0, 1.0, 0.9)   # white surface normals
C_MIRROR = (0.3, 0.4, 0.8, 0.5)   # blue-grey surfaces
C_AXIS_X = (1.0, 0.2, 0.2, 0.8)
C_AXIS_Y = (0.2, 1.0, 0.2, 0.8)
C_AXIS_Z = (0.2, 0.4, 1.0, 0.8)

ARROW_SCALE          = 0.35   # length of direction arrows
NORMAL_SCALE         = 0.4
AXIS_LENGTH          = 0.5
ELLIPSE_SCALE        = 0.25   # major-axis half-length of polarization ellipses
ELLIPSE_HEAD_LENGTH  = 0.09   # handedness arrowhead on the ellipse loop
ELLIPSE_HEAD_RADIUS  = 0.045
STUB_LENGTH          = 1.0    # length of the open final segment (no endpoint)
PLANE_DISPLAY_RADIUS = 0.6    # display size for infinite planes


@dataclass
class RenderScene:
    line_data:     NDArray[np.float32]
    triangle_data: NDArray[np.float32]


def _vstack(*arrays) -> NDArray[np.float32]:
    arrays = [a for a in arrays if a is not None and len(a) > 0]
    if not arrays:
        return np.empty((0, FLOATS_PER_VERTEX), dtype=np.float32)
    return np.vstack(arrays).astype(np.float32)


def _arrow(lines, tris, start, end, color):
    """Add a complete arrow: shaft line + cone head."""
    lines.append(line_vertices(start, end, color))
    tris.append(arrow_vertices(start, end, color))


def _surface(lines, tris, surface):
    """Add a surface (disc/quad/plane patch) plus its normal arrow."""
    if isinstance(surface, Disk):
        tris.append(disc_vertices(surface.center, surface.normal, surface.diameter / 2, C_MIRROR))
        center, normal = surface.center, surface.normal
    elif isinstance(surface, Rectangle):
        tris.append(quad_vertices(surface.center, (surface.width / 2) * surface.u,
                                  (surface.height / 2) * surface.v, C_MIRROR))
        center, normal = surface.center, surface.normal
    elif isinstance(surface, Plane):
        tris.append(disc_vertices(surface.point, surface.normal,
                                  PLANE_DISPLAY_RADIUS, C_MIRROR))
        center, normal = surface.point, surface.normal
    else:
        return
    _arrow(lines, tris, center, center + NORMAL_SCALE * normal, C_NORM)


def _ellipse(lines, tris, field, midpoint, direction):
    """Add a polarization ellipse for the lab-frame `field` at a segment midpoint."""
    locus = ellipse_locus(field, midpoint, ELLIPSE_SCALE)
    if locus is None:
        return
    lines.append(loop_lines(locus, C_POL))
    # an arrowhead on the loop marks the traversal sense (handedness); the locus
    # runs in order of increasing theta. Skip it for a linear (degenerate) ellipse.
    e2 = frame_from_up(direction) @ field
    if ellipse(e2)[0] == 0.0:
        return
    n = len(locus)
    i = n // 4
    tangent = locus[(i + 1) % n] - locus[i]
    if np.linalg.norm(tangent) > 1e-9:
        tris.append(cone_vertices(locus[i], tangent, ELLIPSE_HEAD_LENGTH,
                                  ELLIPSE_HEAD_RADIUS, C_POL))


def build_render_scene(traces, elements, e_in=None) -> RenderScene:
    """Build renderable geometry from trace results and the elements they hit.

    `traces` is a `TraceResult` or a list of them (e.g. one per wavelength).
    `elements` is the list passed to `trace` and may mix `Element`s and
    `Compound`s. If `e_in` (a complex 3-vector transverse to the initial ray) is
    given, a polarization ellipse is drawn per segment by propagating it through
    each ray's Jones operator."""
    if isinstance(traces, TraceResult):
        traces = [traces]
    elements = flatten_elements(elements)
    e_in = None if e_in is None else np.asarray(e_in, dtype=complex)

    lines = []
    tris = []

    # global coordinate axes at origin
    o = np.zeros(3)
    for ax, col in zip(np.eye(3), [C_AXIS_X, C_AXIS_Y, C_AXIS_Z]):
        _arrow(lines, tris, o, o + AXIS_LENGTH * ax, col)

    for element in elements:
        _surface(lines, tris, element.surface)

    for trace in traces:
        for ray in trace.rays:
            start = ray.origin
            end = ray.endpoint if ray.endpoint is not None else ray.origin + STUB_LENGTH * ray.direction
            lines.append(line_vertices(start, end, C_RAY))

            mid = 0.5 * (start + end)
            _arrow(lines, tris, mid, mid + ARROW_SCALE * ray.direction, C_DIR)

            if e_in is not None:
                _ellipse(lines, tris, ray.operator @ e_in, mid, ray.direction)

    return RenderScene(
        line_data=_vstack(*lines),
        triangle_data=_vstack(*tris),
    )
