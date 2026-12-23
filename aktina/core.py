"""Rays, optical elements, compound assemblies, and sequential ray tracing."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray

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
    """Single ray segment carrying a cumulative 3x3 complex field operator."""

    direction: Direction
    origin: Point = field(default_factory=lambda: Point(0.0, 0.0, 0.0))
    endpoint: Point | None = None
    refractive_index: complex = 1.0
    wavelength: float | None = None
    operator: NDArray[np.complex128] = field(default_factory=lambda: np.eye(3, dtype=complex))

    def __post_init__(self):
        self.direction = Direction(self.direction)
        self.origin = Point(self.origin)
        if self.endpoint is not None:
            self.endpoint = Point(self.endpoint)
        self.operator = np.asarray(self.operator, dtype=complex)


@dataclass
class Element(Transformable):
    """Optical surface pairing a canonical ``Shape``, a pose ``Frame``, and an ``Interaction``."""

    shape: Shape
    _frame: Frame
    interaction: Interaction

    @classmethod
    def facing(
        cls,
        shape: Shape,
        interaction: Interaction,
        center: ArrayLike = (0.0, 0.0, 0.0),
        n: ArrayLike | None = None,
        v: ArrayLike | None = None,
    ) -> Element:
        """Create an element at ``center`` facing ``n`` with up reference ``v``."""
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
        """Return the world-space ``Hit`` where ``ray`` meets this element, or ``None``."""
        local_origin = self.frame.to_local(ray.origin)
        local_dir = self.frame.to_local(ray.direction)
        hit = self.shape.intersect(local_origin, local_dir)
        if hit is None:
            return None
        return Hit(
            hit.t,
            self.frame.to_world(hit.point),
            self.frame.to_world(hit.normal),
            hit.uv,
            self,
        )

    def interact(self, ray: Ray) -> list[Ray]:
        """Intersect ``ray`` with this element and return outgoing rays.

        In sequential tracing, a ray that misses the aperture still evaluates
        the surface interaction at ``ray.origin`` with ``self.normal``.
        """
        hit = self.intersect(ray)
        if hit is not None:
            ray.endpoint = hit.point
            point, normal = hit.point, hit.normal
        else:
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
            Ray(
                direction=branch.direction,
                origin=point,
                refractive_index=(
                    ray.refractive_index
                    if branch.refractive_index is None
                    else branch.refractive_index
                ),
                wavelength=ray.wavelength,
                operator=branch.operator @ ray.operator,
            )
            for branch in branches
        ]

    def transformed(self, M: NDArray[np.float64]) -> Element:
        return Element(self.shape, self.frame.transformed(M), self.interaction)


class Detector(Element):
    """Rectangular absorbing element that measures ray shear and pointing."""

    def __init__(self, shape: Rectangle, frame: Frame | None = None):
        super().__init__(shape, frame if frame is not None else Frame(), Absorber())

    def transformed(self, M: NDArray[np.float64]) -> Detector:
        return Detector(self.shape, self.frame.transformed(M))

    def measure(self, ray: Ray) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return ``(shear, pointing)`` for a ray landing on this detector.

        ``shear`` is the hit offset from center in local ``(u, v)`` coordinates.
        ``pointing`` is the tilt angle off the detector normal in radians along
        local ``(u, v)``.
        """
        u = np.asarray(self.u)
        v = np.asarray(self.v)
        n = np.asarray(self.normal)
        hit = ray.endpoint if ray.endpoint is not None else ray.origin
        offset = np.asarray(hit) - np.asarray(self.center)
        shear = np.array([offset @ u, offset @ v])
        d = np.asarray(ray.direction)
        axial = abs(d @ n)
        pointing = np.array([np.arctan2(d @ u, axial), np.arctan2(d @ v, axial)])
        return shear, pointing


def detector(
    center: ArrayLike = (0.0, 0.0, 0.0),
    width: float = 1.0,
    height: float = 1.0,
    n: ArrayLike | None = None,
    v: ArrayLike | None = None,
) -> Detector:
    """Create a rectangular ``Detector`` at ``center`` with extents ``width`` x ``height``."""
    return Detector(Rectangle(width, height), Frame.facing(center, n, v))


def mirror(
    material: str = "raw_gold",
    center: ArrayLike = (0.0, 0.0, 0.0),
    n: ArrayLike | None = None,
    v: ArrayLike | None = None,
) -> Element:
    """Create a one-sided infinite planar mirror backed by ``material``."""
    return Element(Plane(), Frame.facing(center, n, v), Reflector(material))


@dataclass
class Compound(Transformable):
    """Rigid assembly of ``Element``s and/or nested ``Compound``s."""

    children: list[Element | Compound]
    _frame: Frame | None = None

    def __post_init__(self):
        if self._frame is None:
            self._frame = Frame()

    @property
    def frame(self) -> Frame:
        assert self._frame is not None
        return self._frame

    def transformed(self, M: NDArray[np.float64]) -> Compound:
        return Compound(
            [child.transformed(M) for child in self.children],
            self.frame.transformed(M),
        )

    @property
    def elements(self) -> list[Element]:
        """Flatten all descendant elements in depth-first order."""
        out: list[Element] = []
        for child in self.children:
            out.extend(child.elements if isinstance(child, Compound) else [child])
        return out


def flatten_elements(items: Compound | Iterable[Element | Compound]) -> list[Element]:
    """Expand ``Compound``s into a flat depth-first list of ``Element``s."""
    if isinstance(items, Compound):
        return items.elements
    out: list[Element] = []
    for item in items:
        out.extend(item.elements if isinstance(item, Compound) else [item])
    return out


@dataclass
class TraceResult:
    """Result of tracing a ray sequentially through an optical chain."""

    rays: list[Ray]
    detector: Detector | None = None

    @property
    def shear(self) -> NDArray[np.float64] | None:
        """Detector hit offset in local ``(u, v)``, or ``None`` if not terminated on a detector."""
        if self.detector is None:
            return None
        return self.detector.measure(self.rays[-1])[0]

    @property
    def pointing(self) -> NDArray[np.float64] | None:
        """Detector tilt angles in local ``(u, v)`` (radians), or ``None``."""
        if self.detector is None:
            return None
        return self.detector.measure(self.rays[-1])[1]

    @property
    def kin(self) -> Direction:
        return self.rays[0].direction

    @property
    def kout(self) -> Direction:
        return self.rays[-1].direction

    @property
    def M(self) -> NDArray[np.complex128]:
        """Cumulative 3x3 field operator from source to exit."""
        return self.rays[-1].operator

    @property
    def directions(self) -> list[Direction]:
        return [r.direction for r in self.rays]

    @property
    def vertices(self) -> list[Point]:
        """Intersection points along the path."""
        return [r.origin for r in self.rays[1:]]

    @property
    def opd(self) -> float:
        """Total optical path length (in geometry units) across all bounded segments."""
        total = 0.0
        for ray in self.rays:
            if ray.endpoint is not None:
                total += ray.refractive_index.real * float(
                    np.linalg.norm(ray.endpoint - ray.origin)
                )
        return total

    @property
    def phase(self) -> float | None:
        """Accumulated propagation phase ``2 * pi * opd / wavelength`` in radians, or ``None``."""
        wavelength = self.rays[0].wavelength
        if wavelength is None:
            return None
        return 2.0 * np.pi * self.opd / wavelength

    def jones(
        self,
        in_up: ArrayLike = (0.0, 1.0, 0.0),
        out_up: ArrayLike = (0.0, 1.0, 0.0),
        propagation_phase: bool = True,
    ) -> NDArray[np.complex128]:
        """Project the 3x3 field operator to a 2x2 Jones matrix in end frames.

        End frames are constructed from ``in_up`` and ``out_up`` (default ``+y``).
        When ``propagation_phase`` is True and a wavelength is set, includes the
        global factor ``exp(i * phase)``.
        """
        j_mat = to_2x2(
            self.M,
            frame_from_up(self.kin, in_up),
            frame_from_up(self.kout, out_up),
        )
        if propagation_phase and self.rays[0].wavelength is not None:
            j_mat = j_mat * np.exp(1j * self.phase)
        return j_mat


def trace(
    ray_or_dir: Ray | ArrayLike,
    elements: Compound | Iterable[Element | Compound],
    wavelength: float | None = None,
) -> TraceResult:
    """Trace a ray sequentially through ``elements``, following the primary branch.

    ``ray_or_dir`` may be a ``Ray`` or a direction vector (placed at the origin
    with ``wavelength``).
    """
    ray = (
        ray_or_dir
        if isinstance(ray_or_dir, Ray)
        else Ray(direction=ray_or_dir, wavelength=wavelength)
    )
    rays = [ray]
    hit_detector: Detector | None = None
    for element in flatten_elements(elements):
        branches = element.interact(ray)
        if not branches:
            hit_detector = element if isinstance(element, Detector) else None
            break
        ray = branches[0]
        rays.append(ray)
    return TraceResult(rays, hit_detector)


def frame_from_up(
    k: ArrayLike,
    up: ArrayLike = (0.0, 1.0, 0.0),
) -> NDArray[np.float64]:
    """Build a 2x3 orthonormal transverse basis ``[a, b]`` for direction ``k``."""
    k_vec = normalize(k)
    up_vec = normalize(up)
    a = perp(k_vec) if abs(k_vec @ up_vec) > 0.99 else normalize(np.cross(k_vec, up_vec))
    b = np.cross(k_vec, a)
    return np.array([a, b])


def to_2x2(
    M: ArrayLike,
    in_frame: ArrayLike,
    out_frame: ArrayLike,
) -> NDArray[np.complex128]:
    """Project a 3x3 operator onto a 2x2 Jones matrix: ``out_frame @ M @ in_frame.T``."""
    return np.asarray(out_frame) @ np.asarray(M) @ np.asarray(in_frame).T
