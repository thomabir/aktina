"""
General-purpose 3D field-operator raytracer.

Each surface acts on the full 3D E-field via a rank-2 dyadic operator; a path is
the left-multiplication of these operators, projected to a 2x2 Jones matrix only
at the ends, in frames you choose.

Conventions:
  - vectors in lab coordinates; directions are normalized internally
  - geometric p = v_in x s, with v_in the incident direction

Layers:
  - geometry: homogeneous typed vectors (Point, Direction), rigid frames that own
    all coordinate handling (Frame), and canonical origin-centered shapes
    (Shape, Plane, Disk, Rectangle) with fluent global/local move_ and rotate_
    methods (Transformable)
  - materials: named refractive-index materials (register_material, index_of) and
    field physics at a surface (Interaction, Reflector, fresnel_coeffs)
  - core: rays, elements (shape + frame + interaction), compound objects, and the
    sequential tracer (Ray, Element, Compound, trace)
  - analysis: physical observables off a Jones matrix or field (retardance,
    ellipsometric_params, stokes, ellipse)

Wavelengths are in meters (SI). Trace one wavelength at a time; loop externally
over a spectrum (robust under dispersion and vignetting).

Implemented: flat surfaces, specular reflection, sequential tracing, compound
objects, and visualization. The abstractions are the seams for transmissive
Fresnel interfaces, arbitrary shapes, and intersection-based tracing.
"""

from .geometry import (
    Direction,
    Disk,
    Frame,
    Hit,
    Planar,
    Plane,
    Point,
    Rectangle,
    Shape,
    Transformable,
    Vec4,
    normalize,
    perp,
    rotation,
    rotation_matrix,
    translation,
)
from .materials import (
    Absorber,
    Branch,
    ConstantIndex,
    Incidence,
    Interaction,
    Reflector,
    TabulatedIndex,
    index_of,
    jones3_mat,
    fresnel_coeffs,
    reflect,
    refract,
    register_material,
    sp_frame,
)
from .core import (
    Compound,
    Detector,
    Element,
    Ray,
    TraceResult,
    detector,
    flatten_elements,
    frame_from_up,
    mirror,
    to_2x2,
    trace,
)
from .analysis import (
    apply_jones,
    diattenuation,
    ellipse,
    ellipsometric_params,
    jones_singular_values,
    retardance,
    stokes,
)

__all__ = [
    "Shape", "Planar", "Plane", "Disk", "Rectangle", "Hit", "Transformable",
    "Frame", "Vec4", "Point", "Direction",
    "translation", "rotation", "rotation_matrix",
    "normalize", "perp",
    "Absorber", "Branch", "Incidence", "Interaction", "Reflector", "fresnel_coeffs",
    "ConstantIndex", "TabulatedIndex", "register_material", "index_of",
    "reflect", "refract", "sp_frame", "jones3_mat",
    "Element", "Compound", "Detector", "Ray", "TraceResult", "flatten_elements",
    "detector", "mirror", "frame_from_up", "to_2x2", "trace",
    "jones_singular_values", "diattenuation", "retardance", "ellipsometric_params",
    "apply_jones", "stokes", "ellipse",
]
