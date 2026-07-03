"""
Geometry layer: vectors, poses, affine transforms, and surfaces.

A Surface defines the shape a ray interacts with. It is responsible only for
geometry (where it is, which way it faces), never for the physics of the
interaction. The physics lives in the materials layer.

Orientation and position are one object: every body carries a pose, a 4x4
homogeneous matrix M whose columns are the source of truth. The top-left 3x3 is
the rotation R = [u | v | n], the body's own right-handed triad in lab
coordinates; the last column is the center. A point (w = 1) picks up the center,
a direction (w = 0) does not, so the homogeneous coordinate is exactly what
distinguishes the two. A freshly spawned body has M = I, so its triad coincides
with the lab axes (x, y, z) at the origin. There is no angle input at spawn: pass
the facing `n` (and optionally an up-reference `v`) instead. After spawn a body
moves only through the fluent verbs on `Transformable`: global move_/rotate_ in
lab axes (pre-multiply M) and local move_/rotate_ in its own u/v/n axes
(post-multiply M).

Vectors are typed: Point, Direction, and Normal each carry the affine law they
transform under, so they transform themselves correctly and chain the fluent
verbs. They are array-compatible and decay to ndarray under arithmetic, keeping
the numerics core in numpy.

Flat surfaces are implemented: the infinite Plane and the bounded Disk and
Rectangle. The Surface interface is the extension point for arbitrary shapes.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Self

import numpy as np


def normalize(v):
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)


def perp(k):
    """Some unit vector perpendicular to k (normal-incidence guard)."""
    ref = np.array([1.0, 0.0, 0.0]) if abs(k[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    return normalize(np.cross(k, ref))


def frame_matrix(n=None, v=None):
    """Orientation R = [u | v | n] (columns) from a facing normal and up-reference.

    `n` defaults to +z and `v` to +y, so `frame_matrix()` is the identity. `n` is
    the facing direction; `v` is projected perpendicular to `n` and normalized, and
    u = v x n completes the right-handed triad. A `v` parallel to `n` falls back to
    an arbitrary transverse axis."""
    n = np.array([0.0, 0.0, 1.0]) if n is None else normalize(n)
    v = np.array([0.0, 1.0, 0.0]) if v is None else np.asarray(v, dtype=float)
    v = v - (v @ n) * n
    v = perp(n) if np.linalg.norm(v) < 1e-9 else normalize(v)
    u = np.cross(v, n)
    return np.column_stack([u, v, n])


class Transform:
    """Rigid affine transform stored as a 4x4 homogeneous matrix.

    Maps points, directions, and normals between a local frame and the lab
    frame. Composition lets compound objects move their parts as one body.
    """

    def __init__(self, matrix=None):
        self.matrix = np.eye(4) if matrix is None else np.asarray(matrix, dtype=float)

    @classmethod
    def identity(cls):
        return cls()

    @classmethod
    def translation(cls, t):
        m = np.eye(4)
        m[:3, 3] = np.asarray(t, dtype=float)
        return cls(m)

    @classmethod
    def rotation(cls, axis, angle, about=None):
        """Right-handed rotation by `angle` [rad] about `axis` (Rodrigues).

        Rotates about a line through the lab origin by default. Pass `about=<point>`
        to pivot about that point instead (translate-rotate-untranslate)."""
        a = normalize(axis)
        c, s = np.cos(angle), np.sin(angle)
        K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
        R = np.eye(3) + s * K + (1 - c) * (K @ K)
        m = np.eye(4)
        m[:3, :3] = R
        rot = cls(m)
        if about is None:
            return rot
        p = np.asarray(about, dtype=float)
        return cls.translation(-p).then(rot).then(cls.translation(p))

    @classmethod
    def rotate_x(cls, angle, about=None):
        """Rotation by `angle` [rad] about the x-axis (through `about` or the origin)."""
        return cls.rotation((1.0, 0.0, 0.0), angle, about=about)

    @classmethod
    def rotate_y(cls, angle, about=None):
        """Rotation by `angle` [rad] about the y-axis (through `about` or the origin)."""
        return cls.rotation((0.0, 1.0, 0.0), angle, about=about)

    @classmethod
    def rotate_z(cls, angle, about=None):
        """Rotation by `angle` [rad] about the z-axis (through `about` or the origin)."""
        return cls.rotation((0.0, 0.0, 1.0), angle, about=about)

    def then(self, other: Transform) -> Transform:
        """This transform followed by `other`."""
        return Transform(other.matrix @ self.matrix)

    def inverse(self) -> Transform:
        return Transform(np.linalg.inv(self.matrix))

    def point(self, p):
        p = np.asarray(p, dtype=float)
        return (self.matrix @ np.append(p, 1.0))[:3]

    def direction(self, d):
        """Linear part applied to a direction (translation ignored)."""
        return self.matrix[:3, :3] @ np.asarray(d, dtype=float)

    def normal(self, n):
        """Normals transform by the inverse-transpose of the linear part."""
        L = self.matrix[:3, :3]
        return normalize(np.linalg.inv(L).T @ np.asarray(n, dtype=float))


class Transformable(ABC):
    """Fluent transform verbs over one primitive: `transformed(Transform)`.

    Mixed into `Vec3`, `Frame`, `Surface`, `core.Element`, and `core.Compound`.
    Subclasses supply `transformed`; the verbs build the matching `Transform` and
    return a new moved copy, so calls read as actions and chain:
    `mirror.rotate_v(a).move_z(2)`.

    Two families, so a rotation never hides a non-commuting composition in a triple:
      - global `move_x/y/z/xyz` and `rotate_x/y/z` act in the lab axes; the
        rotations are rigid about the lab origin (pre-multiply the pose).
      - local `move_u/v/n/uvn` and `rotate_u/v/n` act in the body's own u/v/n
        axes; the rotations pivot at its center (post-multiply the pose).
    Each rotate verb is a single axis, so their order is explicit in the call
    chain. Angles are radians. Author a body at the origin lab-aligned, orient it
    there with local rotates, then move it into place."""

    @abstractmethod
    def transformed(self, transform: Transform) -> Self:
        """Return a copy of this object moved by `transform`."""
        ...

    def local_frame(self) -> "Frame":
        """The body's own u/v/n pose, used by the local verbs; lab frame by default."""
        return Frame()

    def move_x(self, d) -> Self:
        return self.transformed(Transform.translation((d, 0.0, 0.0)))

    def move_y(self, d) -> Self:
        return self.transformed(Transform.translation((0.0, d, 0.0)))

    def move_z(self, d) -> Self:
        return self.transformed(Transform.translation((0.0, 0.0, d)))

    def move_xyz(self, dx, dy, dz) -> Self:
        return self.transformed(Transform.translation((dx, dy, dz)))

    def rotate_x(self, angle) -> Self:
        return self.transformed(Transform.rotate_x(angle))

    def rotate_y(self, angle) -> Self:
        return self.transformed(Transform.rotate_y(angle))

    def rotate_z(self, angle) -> Self:
        return self.transformed(Transform.rotate_z(angle))

    def move_u(self, d) -> Self:
        return self._move_local((d, 0.0, 0.0))

    def move_v(self, d) -> Self:
        return self._move_local((0.0, d, 0.0))

    def move_n(self, d) -> Self:
        return self._move_local((0.0, 0.0, d))

    def move_uvn(self, du, dv, dn) -> Self:
        return self._move_local((du, dv, dn))

    def rotate_u(self, angle) -> Self:
        return self.transformed(self.local_frame().rotation((1.0, 0.0, 0.0), angle))

    def rotate_v(self, angle) -> Self:
        return self.transformed(self.local_frame().rotation((0.0, 1.0, 0.0), angle))

    def rotate_n(self, angle) -> Self:
        return self.transformed(self.local_frame().rotation((0.0, 0.0, 1.0), angle))

    def _move_local(self, local) -> Self:
        return self.transformed(Transform.translation(self.local_frame().axis(local)))


class Vec3(Transformable):
    """A typed 3-vector that knows its own affine transform law.

    `Point` translates, `Direction` ignores translation, and `Normal` uses the
    inverse-transpose: the three are exactly `Transform`'s three apply rules given
    names that travel with the value, so `p.rotate_x(a)` is unambiguous where a
    bare triple is not. Array-compatible (`np.asarray` is free) and arithmetic
    decays to plain ndarray, so the numerics core keeps speaking numpy while Ray
    and Surface fields stay typed and gain the fluent transform verbs."""

    def __init__(self, x, y=None, z=None):
        a = np.asarray(x, dtype=float) if y is None else np.array([x, y, z], dtype=float)
        self._a = self._condition(np.reshape(a, (3,)))

    @staticmethod
    def _condition(a):
        return a

    @abstractmethod
    def _apply(self, transform: Transform) -> np.ndarray:
        """The raw transformed array under this vector's affine law."""
        ...

    def transformed(self, transform: Transform) -> Vec3:
        return type(self)(self._apply(transform))

    def __array__(self, dtype=None, copy=None):
        a = self._a
        if dtype is not None:
            return a.astype(dtype)
        return a.copy() if copy else a

    def __iter__(self):
        return iter(self._a)

    def __len__(self):
        return 3

    def __getitem__(self, i):
        return self._a[i]

    def __add__(self, other):
        return self._a + np.asarray(other)
    __radd__ = __add__

    def __sub__(self, other):
        return self._a - np.asarray(other)

    def __rsub__(self, other):
        return np.asarray(other) - self._a

    def __mul__(self, other):
        return self._a * np.asarray(other)
    __rmul__ = __mul__

    def __truediv__(self, other):
        return self._a / np.asarray(other)

    def __matmul__(self, other):
        return self._a @ np.asarray(other)

    def __rmatmul__(self, other):
        return np.asarray(other) @ self._a

    def __neg__(self):
        return -self._a

    def __repr__(self):
        x, y, z = self._a
        return f"{type(self).__name__}({x:g}, {y:g}, {z:g})"


class Point(Vec3):
    """A position; transforms by the full affine map, translation included."""

    def _apply(self, transform: Transform) -> np.ndarray:
        return transform.point(self._a)


class Direction(Vec3):
    """A direction; kept unit-length and invariant to translation."""

    _condition = staticmethod(normalize)

    def _apply(self, transform: Transform) -> np.ndarray:
        return transform.direction(self._a)


class Normal(Vec3):
    """A surface normal; kept unit-length, transformed by the inverse-transpose."""

    _condition = staticmethod(normalize)

    def _apply(self, transform: Transform) -> np.ndarray:
        return transform.normal(self._a)


class Frame(Transformable):
    """A body's pose: a 4x4 homogeneous matrix M mapping its local frame to lab
    coordinates. Its columns are the source of truth: the top-left 3x3 is the
    rotation R = [x | y | z] (the orthonormal triad), and the last column is the
    origin. x/y/z and origin are views onto M. The local verbs rotate about
    x/y/z pivoting at origin, so a mount adjusts a body about its own axes, not
    the lab's. `transformed` carries the whole pose rigidly.

    Defaults to the lab frame at the origin (M = I), facing +z."""

    def __init__(self, origin=(0.0, 0.0, 0.0), R=None, matrix=None):
        if matrix is not None:
            self.M = np.asarray(matrix, dtype=float)
            return
        self.M = np.eye(4)
        if R is not None:
            self.M[:3, :3] = np.asarray(R, dtype=float)
        self.M[:3, 3] = np.asarray(origin, dtype=float)

    @classmethod
    def facing(cls, origin=(0.0, 0.0, 0.0), n=None, v=None) -> Frame:
        """A pose at `origin` whose normal (z) faces `n`, up-reference `v` (`frame_matrix`)."""
        return cls(origin, frame_matrix(n, v))

    @property
    def R(self) -> np.ndarray:
        return self.M[:3, :3]

    @property
    def origin(self) -> Point:
        return Point(self.M[:3, 3])

    @property
    def x(self) -> Direction:
        return Direction(self.M[:3, 0])

    @property
    def y(self) -> Direction:
        return Direction(self.M[:3, 1])

    @property
    def z(self) -> Direction:
        return Direction(self.M[:3, 2])

    def axis(self, local) -> np.ndarray:
        """The lab-frame direction of a vector given in this frame's coordinates."""
        return self.R @ np.asarray(local, dtype=float)

    def rotation(self, axis, angle) -> Transform:
        """Rotation by `angle` [rad] about a local `axis`, pivoting at the origin."""
        return Transform.rotation(self.axis(axis), angle, about=self.origin)

    def transformed(self, transform: Transform) -> Frame:
        return Frame(matrix=transform.matrix @ self.M)


class Surface(Transformable):
    """A shape a ray can interact with.

    Subclasses own geometry only, carrying a `frame` (their pose) plus any shape
    extents. `center`, `u`, `v`, and `normal` are views onto the frame. `normal_at`
    gives the outward normal at a point; `intersect` gives the ray parameter of the
    hit (the foundation for intersection-based tracing and visualization);
    `transformed` returns a copy moved by an affine transform (the foundation for
    compounds).
    """

    frame: Frame

    def local_frame(self) -> Frame:
        return self.frame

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
    def normal(self) -> Normal:
        return Normal(self.frame.z)

    @abstractmethod
    def normal_at(self, point) -> Normal:
        ...

    @abstractmethod
    def intersect(self, origin, direction):
        """Ray parameter t > 0 of the hit, or None. origin + t*direction."""
        ...

    @abstractmethod
    def transformed(self, transform: Transform) -> Surface:
        ...


def plane_hit(origin, direction, point, normal):
    """Ray parameter t > 0 where origin + t*direction meets the plane, or None."""
    origin = np.asarray(origin, dtype=float)
    direction = np.asarray(direction, dtype=float)
    denom = direction @ normal
    if abs(denom) < 1e-12:
        return None
    t = (point - origin) @ normal / denom
    return t if t > 1e-9 else None


class Plane(Surface):
    """Infinite flat surface through `point`, facing +z (normal) with u = +x and
    v = +y by default. Pass `n` (facing) and optionally `v` (up-reference) to spawn
    it facing another way; both are projected and normalized (`frame_matrix`).
    Otherwise orient it after spawn with the rotate verbs."""

    def __init__(self, point=(0.0, 0.0, 0.0), n=None, v=None):
        self.frame = Frame.facing(point, n, v)

    @property
    def point(self) -> Point:
        return self.frame.origin

    def normal_at(self, point):
        return self.normal

    def intersect(self, origin, direction):
        return plane_hit(origin, direction, self.point, self.normal)

    def transformed(self, transform: Transform) -> Plane:
        new = Plane.__new__(Plane)
        new.frame = self.frame.transformed(transform)
        return new


class Disk(Surface):
    """Flat disk of `diameter` centered at `center`, facing +z by default. Pass `n`
    (facing) and optionally `v` (up-reference) to spawn it facing another way, or
    orient it after spawn with the rotate verbs."""

    def __init__(self, center=(0.0, 0.0, 0.0), diameter=1.0, n=None, v=None):
        self.frame = Frame.facing(center, n, v)
        self.diameter = float(diameter)

    def normal_at(self, point):
        return self.normal

    def intersect(self, origin, direction):
        t = plane_hit(origin, direction, self.center, self.normal)
        if t is None:
            return None
        hit = np.asarray(origin, dtype=float) + t * np.asarray(direction, dtype=float)
        return t if np.linalg.norm(hit - self.center) <= self.diameter / 2 else None

    def transformed(self, transform: Transform) -> Disk:
        new = Disk.__new__(Disk)
        new.frame = self.frame.transformed(transform)
        new.diameter = self.diameter
        return new


class Rectangle(Surface):
    """Flat rectangle centered at `center`, facing +z by default. In its default
    frame the in-plane axes are u = +x (sideways) and v = +y (up), and it spans
    `width` along u and `height` along v. Pass `n` (facing) and optionally
    `v` (up-reference) to spawn it facing another way, or orient it after spawn
    with the rotate verbs."""

    def __init__(self, center=(0.0, 0.0, 0.0), width=1.0, height=1.0, n=None, v=None):
        self.frame = Frame.facing(center, n, v)
        self.width = float(width)
        self.height = float(height)

    def normal_at(self, point):
        return self.normal

    def intersect(self, origin, direction):
        t = plane_hit(origin, direction, self.center, self.normal)
        if t is None:
            return None
        d = np.asarray(origin, dtype=float) + t * np.asarray(direction, dtype=float) - self.center
        if abs(d @ self.u) <= self.width / 2 and abs(d @ self.v) <= self.height / 2:
            return t
        return None

    def transformed(self, transform: Transform) -> Rectangle:
        new = Rectangle.__new__(Rectangle)
        new.frame = self.frame.transformed(transform)
        new.width = self.width
        new.height = self.height
        return new
