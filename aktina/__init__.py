"""
General-purpose 3D field-operator raytracer.

Each surface acts on the full 3D E-field via a rank-2 dyadic operator; a path is
the left-multiplication of these operators, projected to a 2x2 Jones matrix only
at the ends, in frames you choose.

Conventions:
  - vectors in lab coordinates; directions are normalized internally
  - geometric p = v_in x s, with v_in the incident direction

Layers:
  - geometry: shapes and affine transforms (Surface, Plane, Disk, Rectangle, Transform)
  - materials: field physics at a surface (Interaction, Reflector, fresnel_coeffs)
  - core: rays, elements, and the sequential tracer (Ray, Element, trace)

Implemented: flat surfaces, specular reflection, sequential tracing. The
abstractions are the seams for transmissive Fresnel interfaces, arbitrary
shapes, intersection-based tracing, compound objects, and visualization.
"""

from .geometry import (
    Disk,
    Plane,
    Rectangle,
    Surface,
    Transform,
    normalize,
    perp,
    plane_hit,
)
from .materials import (
    Branch,
    Incidence,
    Interaction,
    Reflector,
    jones3_mat,
    fresnel_coeffs,
    reflect,
    refract,
    sp_frame,
)
from .core import (
    Element,
    Ray,
    TraceResult,
    frame_from_up,
    to_2x2,
    trace,
)


def mirror(normal, n, point=(0.0, 0.0, 0.0)):
    """Flat mirror element: a Plane bound to a Reflector of index `n`."""
    return Element(Plane(point, normal), Reflector(n))


__all__ = [
    "Plane", "Disk", "Rectangle", "Surface", "Transform", "normalize", "perp", "plane_hit",
    "Branch", "Incidence", "Interaction", "Reflector", "fresnel_coeffs",
    "reflect", "refract", "sp_frame", "jones3_mat",
    "Element", "Ray", "TraceResult", "frame_from_up", "to_2x2", "trace",
    "mirror",
]
