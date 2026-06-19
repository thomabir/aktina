"""
Operating principle: Each ray is a branch in a tree (currently: no branching) of possible beam paths, and carries a 3x3 Jones matrix with it, in global coordinates.
The 3x3 Jones matrix of a beam path is the left product of the Jones matrices in the ray path.
A regular 2x2 Jones matrix can be extracted using the method in core.py.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .geometry import (
    Direction,
    Frame,
    Point,
    Rectangle,
    Surface,
    Transform,
    Transformable,
    normalize,
    perp,
)
from .materials import Absorber, Incidence, Interaction


@dataclass
class Ray:
    direction: Direction
    origin: Point = field(default_factory=lambda: Point(0.0, 0.0, 0.0))
    endpoint: Point | None = None
    refractive_index: complex = 1.0
    wavelength: float | None = None  # in meters (SI)
    operator: np.ndarray = field(default_factory=lambda: np.eye(3, dtype=complex))

    def __post_init__(self):
        self.direction = Direction(self.direction)
        self.origin = Point(self.origin)
        if self.endpoint is not None:
            self.endpoint = Point(self.endpoint)
        self.operator = np.asarray(self.operator, dtype=complex)


@dataclass
class Element(Transformable):
    """A surface bound to an interaction. The unit a ray hits.

    Carries a `frame`: the body's local coordinate system in lab coordinates, so
    `tip`/`tilt`/`roll` rotate about its own axes (local x/y/z) pivoting at the
    frame origin. By default the frame is read straight off the surface, so for a
    `Rectangle` the axes are exactly its (u, v, normal):
        local x = surface.u  (the in-plane u you gave, projected perpendicular to
                              the normal and normalized; tip axis)
        local y = surface.v = normal x u                            (tilt axis)
        local z = surface.normal                                    (roll axis)
        origin  = surface.center
    Pass `frame=` to set this explicitly instead. The frame is carried rigidly
    through `transformed`, so it always tracks the body's current orientation."""

    surface: Surface
    interaction: Interaction
    frame: Frame | None = None

    def __post_init__(self):
        if self.frame is None:
            self.frame = Frame.from_surface(self.surface)

    def local_frame(self) -> Frame:
        return self.frame

    def interact(self, ray: Ray) -> list[Ray]:
        t = self.surface.intersect(ray.origin, ray.direction)
        if t is not None:
            ray.endpoint = Point(ray.origin + t * ray.direction)
            point = ray.endpoint
        else:
            point = ray.origin
        incidence = Incidence(
            v_in=ray.direction,
            normal=self.surface.normal_at(point),
            point=point,
            n1=ray.refractive_index,
            wavelength=ray.wavelength,
        )
        branches = self.interaction.interact(incidence)
        return [
            Ray(direction=b.direction,
                origin=point,
                refractive_index=ray.refractive_index
                if b.refractive_index is None else b.refractive_index,
                wavelength=ray.wavelength,
                operator=b.operator @ ray.operator)
            for b in branches
        ]

    def transformed(self, transform: Transform) -> Element:
        return Element(self.surface.transformed(transform), self.interaction,
                       self.frame.transformed(transform) if self.frame else None)


class Detector(Element):
    """A terminating element that records where and how a ray lands.

    Built on a `Rectangle`, whose `u`, `v`, `normal` are the detector's local x,
    y, z axes. The bound `Absorber` ends the path; `trace` attaches the detector
    to its `TraceResult` so `shear` and `pointing` can be read back. Subclassing
    `Element` reuses the intersect/incidence machinery; only the frame readout
    and the type-preserving `transformed` are added."""

    def __init__(self, surface: Rectangle):
        super().__init__(surface, Absorber())

    def transformed(self, transform: Transform) -> Detector:
        return Detector(self.surface.transformed(transform))

    def measure(self, ray: Ray):
        """`(shear, pointing)` for a ray landing on this detector.

        `shear` is the hit offset from the detector center in local `(u, v)`, in
        geometry units. `pointing` is the ray-direction tilt off the normal as
        `(about local v, about local u)` angles in radians: a ray arriving along
        the normal gives `(0, 0)`, one tilted toward +v by 0.1 rad gives
        `(0, 0.1)`."""
        s = self.surface
        u, v, n = np.asarray(s.u), np.asarray(s.v), np.asarray(s.normal)
        hit = ray.endpoint if ray.endpoint is not None else ray.origin
        offset = np.asarray(hit) - np.asarray(s.center)
        shear = np.array([offset @ u, offset @ v])
        d = np.asarray(ray.direction)
        axial = abs(d @ n)
        pointing = np.array([np.arctan2(d @ u, axial), np.arctan2(d @ v, axial)])
        return shear, pointing


def detector(center=(0.0, 0.0, 0.0), angles=(0.0, 0.0, 0.0),
             half_u=1.0, half_v=1.0) -> Detector:
    """A rectangular `Detector`, facing +z in its default frame.

    `angles=(rotx, roty, rotz)` [rad] orient it (intrinsic X->Y->Z). Its local
    axes are the rectangle's: u = +x (sideways), v = +y (up), normal = +z, so
    `shear` reads out in (u, v) and `pointing` as tilt off the normal in (u, v).
    `half_u`/`half_v` are the aperture half-extents along u/v."""
    return Detector(Rectangle(center, angles, half_u, half_v))


@dataclass
class Compound(Transformable):
    """A group of elements that moves as one rigid body.

    Children are `Element`s or nested `Compound`s, so the tree can describe a
    breadboard of optical components, each component a small assembly of mirrors.
    `transformed` pushes one affine transform to every child, rotating, scaling,
    and translating the whole assembly together. `elements` flattens the tree
    depth-first into the sequential list the tracer and renderer consume.

    Having no surface of its own, the assembly carries a `frame` (default: the lab
    frame at the origin) so `tip`/`tilt`/`roll` rotate it about its own axes. The
    idiom is to author at the origin lab-aligned, then orient and place."""

    children: list
    frame: Frame | None = None

    def __post_init__(self):
        if self.frame is None:
            self.frame = Frame()

    def local_frame(self) -> Frame:
        return self.frame

    def transformed(self, transform: Transform) -> Compound:
        return Compound([child.transformed(transform) for child in self.children],
                        self.frame.transformed(transform) if self.frame else None)

    @property
    def elements(self) -> list[Element]:
        out = []
        for child in self.children:
            out.extend(child.elements if isinstance(child, Compound) else [child])
        return out


def flatten_elements(items) -> list[Element]:
    """Expand any `Compound`s in `items` into their `Element`s, depth-first.

    Accepts a list mixing `Element`s and `Compound`s, or a bare `Compound`."""
    if isinstance(items, Compound):
        return items.elements
    out = []
    for item in items:
        out.extend(item.elements if isinstance(item, Compound) else [item])
    return out


@dataclass
class TraceResult:
    rays: list[Ray]
    detector: Detector | None = None

    @property
    def shear(self):
        """Hit offset from the detector center in local `(u, v)`, or None.

        None when the path did not terminate on a `Detector`."""
        if self.detector is None:
            return None
        return self.detector.measure(self.rays[-1])[0]

    @property
    def pointing(self):
        """Ray-direction tilt off the detector normal in local `(u, v)`, or None.

        Radians; None when the path did not terminate on a `Detector`."""
        if self.detector is None:
            return None
        return self.detector.measure(self.rays[-1])[1]

    @property
    def kin(self):
        return self.rays[0].direction

    @property
    def kout(self):
        return self.rays[-1].direction

    @property
    def M(self):
        """Cumulative 3x3 field operator from source to exit."""
        return self.rays[-1].operator

    @property
    def directions(self):
        return [r.direction for r in self.rays]

    @property
    def vertices(self):
        """Hit points along the path (origins of every ray after the first)."""
        return [r.origin for r in self.rays[1:]]

    @property
    def opd(self):
        """Total optical path length from source to the last surface, in meters.

        Sum of Re(n) * segment length over every ray that reached a surface. The
        final ray has no endpoint and so contributes nothing. Geometry coordinates
        are taken to be meters, sharing units with `wavelength`."""
        total = 0.0
        for r in self.rays:
            if r.endpoint is not None:
                total += r.refractive_index.real * np.linalg.norm(r.endpoint - r.origin)
        return total

    @property
    def phase(self):
        """Accumulated propagation phase 2*pi*opd/wavelength, in radians.

        None when the trace has no wavelength."""
        wavelength = self.rays[0].wavelength
        if wavelength is None:
            return None
        return 2.0 * np.pi * self.opd / wavelength

    def jones(self, in_up=(0.0, 1.0, 0.0), out_up=(0.0, 1.0, 0.0),
              propagation_phase=True):
        """2x2 Jones matrix in lab-referenced end frames.

        The end frames are built from the world up (+y) by default, matching the
        y-up scene convention. With `propagation_phase` and a known wavelength, the
        field operator carries the global propagation phase exp(i*2*pi*opd/wl)."""
        J = to_2x2(self.M, frame_from_up(self.kin, in_up),
                   frame_from_up(self.kout, out_up))
        if propagation_phase and self.rays[0].wavelength is not None:
            J = J * np.exp(1j * self.phase)
        return J


def trace(ray_or_dir, elements, wavelength=None) -> TraceResult:
    """Trace a ray sequentially through `elements`, following primary branches.

    `elements` may mix `Element`s and `Compound`s; compounds are flattened
    depth-first. Accepts a Ray or a bare direction vector (wrapped at the
    origin)."""
    if isinstance(ray_or_dir, Ray):
        ray = ray_or_dir
    else:
        ray = Ray(direction=ray_or_dir, wavelength=wavelength)
    rays = [ray]
    detector = None
    for element in flatten_elements(elements):
        branches = element.interact(ray)
        if not branches:  # terminating element: detector or beam block
            detector = element if isinstance(element, Detector) else None
            break
        ray = branches[0]
        rays.append(ray)
    return TraceResult(rays, detector)


def frame_from_up(k, up=(0.0, 1.0, 0.0)):
    """Orthonormal transverse frame (a, b) for direction k, as a 2x3 array.

    `up` defaults to the world up (+y)."""
    k = normalize(k)
    up = normalize(np.asarray(up, dtype=float))
    a = perp(k) if abs(k @ up) > 0.99 else normalize(np.cross(k, up))
    b = np.cross(k, a)
    return np.array([a, b])


def to_2x2(M, in_frame, out_frame):
    """Project a 3x3 operator onto 2x2 Jones in the given end frames.

    J[i, j] = out_frame[i] . M . in_frame[j]."""
    return out_frame @ M @ in_frame.T
