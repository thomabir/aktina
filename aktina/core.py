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
    Hit,
    Plane,
    Point,
    Rectangle,
    Shape,
    Transformable,
    normalize,
    perp,
)
from .materials import Absorber, Incidence, Interaction, Reflector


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
    """A canonical shape placed by a frame and bound to an interaction. The unit a
    ray hits, composed as shape + frame + interaction.

    The frame is the pose: the local methods act about its own axes and pivot at
    its origin, and `transformed` carries it, so the element always tracks its
    current orientation. `intersect` takes a ray to the shape's local frame,
    intersects the canonical shape there, and maps the hit back to world."""

    shape: Shape
    _frame: Frame
    interaction: Interaction

    @classmethod
    def facing(cls, shape: Shape, interaction: Interaction,
               center=(0.0, 0.0, 0.0), n=None, v=None) -> Element:
        """An element with `shape` posed at `center`, facing `n`, up reference `v`."""
        return cls(shape, Frame.facing(center, n, v), interaction)

    @property
    def frame(self) -> Frame:
        return self._frame

    @property
    def center(self) -> Point:
        return self.frame.origin

    @property
    def u(self) -> Direction:
        return self.frame.x

    @property
    def v(self) -> Direction:
        return self.frame.y

    @property
    def normal(self) -> Direction:
        return self.frame.z

    def intersect(self, ray: Ray) -> Hit | None:
        """World-space Hit where `ray` meets this element, or None."""
        o = self.frame.to_local(ray.origin)
        d = self.frame.to_local(ray.direction)
        hit = self.shape.intersect(o, d)
        if hit is None:
            return None
        return Hit(hit.t, self.frame.to_world(hit.point),
                   self.frame.to_world(hit.normal), hit.uv, self)

    def interact(self, ray: Ray) -> list[Ray]:
        hit = self.intersect(ray)
        if hit is not None:
            ray.endpoint = hit.point
            point, normal = hit.point, hit.normal
        else:  # the sequential tracer hits elements in order; a missed aperture still interacts
            point, normal = ray.origin, self.normal
        incidence = Incidence(
            v_in=ray.direction,
            normal=normal,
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

    def transformed(self, M: np.ndarray) -> Element:
        return Element(self.shape, self.frame.transformed(M), self.interaction)


class Detector(Element):
    """A terminating element that records where and how a ray lands.

    Built on a `Rectangle`. The bound `Absorber` ends the path; `trace` attaches
    the detector to its `TraceResult` so `shear` and `pointing` can be read back.
    Subclassing `Element` reuses the intersect/incidence machinery; only the
    measurement readout and the type-preserving `transformed` are added."""

    def __init__(self, shape: Rectangle, frame: Frame | None = None):
        super().__init__(shape, frame if frame is not None else Frame(), Absorber())

    def transformed(self, M: np.ndarray) -> Detector:
        return Detector(self.shape, self.frame.transformed(M))

    def measure(self, ray: Ray):
        """`(shear, pointing)` for a ray landing on this detector.

        `shear` is the hit offset from the detector center in local `(u, v)`, in
        geometry units. `pointing` is the ray-direction tilt off the normal as
        `(about local v, about local u)` angles in radians: a ray arriving along
        the normal gives `(0, 0)`, one tilted toward +v by 0.1 rad gives
        `(0, 0.1)`."""
        u, v, n = np.asarray(self.u), np.asarray(self.v), np.asarray(self.normal)
        hit = ray.endpoint if ray.endpoint is not None else ray.origin
        offset = np.asarray(hit) - np.asarray(self.center)
        shear = np.array([offset @ u, offset @ v])
        d = np.asarray(ray.direction)
        axial = abs(d @ n)
        pointing = np.array([np.arctan2(d @ u, axial), np.arctan2(d @ v, axial)])
        return shear, pointing


def detector(center=(0.0, 0.0, 0.0), width=1.0, height=1.0, n=None, v=None) -> Detector:
    """A rectangular `Detector` at `center`; `width`/`height` are the aperture
    extents along u/v.

    `shear` reads out in (u, v) and `pointing` as tilt off the normal, also in
    (u, v). Orient at spawn with `n`/`v` or after with the rotate methods."""
    return Detector(Rectangle(width, height), Frame.facing(center, n, v))


def mirror(material="raw_gold", center=(0.0, 0.0, 0.0), n=None, v=None) -> Element:
    """A reflecting `Element`: an infinite `Plane` at `center` backed by a
    `Reflector` of the named `material`.

    Spawns facing +z; orient at spawn with `n`/`v` or after with the rotate
    methods. One-sided like every `Reflector`: only the front (normal-facing) side
    reflects."""
    return Element(Plane(), Frame.facing(center, n, v), Reflector(material))


@dataclass
class Compound(Transformable):
    """A group of elements that moves as one rigid body.

    Children are `Element`s or nested `Compound`s, so the tree can describe a
    breadboard of optical components, each component a small assembly of mirrors.
    `transformed` pushes one rigid transform to every child, rotating and
    translating the whole assembly together. `elements` flattens the tree
    depth-first into the sequential list the tracer and renderer consume.

    Having no surface of its own, the assembly carries a `frame` (default: the lab
    frame at the origin) so the local methods act about its own axes. The idiom is
    to author at the origin lab-aligned, then orient and place."""

    children: list
    _frame: Frame | None = None

    def __post_init__(self):
        if self._frame is None:
            self._frame = Frame()

    @property
    def frame(self) -> Frame:
        return self._frame

    def transformed(self, M: np.ndarray) -> Compound:
        return Compound([child.transformed(M) for child in self.children],
                        self._frame.transformed(M))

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
