"""
Geometry: vectors, poses, transforms, and surfaces.

A Surface is pure geometry (where it is, which way it faces); the physics of
the ray interaction lives in the materials layer.

Every body stores its pose as a 4x4 homogeneous matrix M: the top-left 3x3
holds the body's right-handed triad [u | v | n] in lab coordinates, the last
column its center. A new body has M = I, so (u, v, n) = (x, y, z) at the
origin. Orient it at spawn with a facing normal `n` (and optionally an
up-reference `v`), or afterwards with the move/rotate verbs on `Transformable`.

Point, Direction, and Normal are typed vectors; each transforms under its own
affine law.

Implemented surfaces are flat: Plane, Disk, and Rectangle. New shapes subclass
Surface.
"""

from __future__ import annotations

import copy
from abc import ABC, abstractmethod
from typing import Self

import numpy as np


def normalize(v):
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)


def perp(k):
    """Some unit vector perpendicular to `k`."""
    ref = np.array([1.0, 0.0, 0.0]) if abs(k[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    return normalize(np.cross(k, ref))


def frame_matrix(n=None, v=None):
    """Orientation matrix R = [u | v | n] from a facing normal and up-reference.

    `n` defaults to +z, `v` to +y. `v` is projected perpendicular to `n` and
    normalized; u = v x n completes the right-handed triad. If `v` is parallel
    to `n`, an arbitrary transverse axis is used instead."""
    n = np.array([0.0, 0.0, 1.0]) if n is None else normalize(n)
    v = np.array([0.0, 1.0, 0.0]) if v is None else np.asarray(v, dtype=float)
    v = v - (v @ n) * n
    v = perp(n) if np.linalg.norm(v) < 1e-9 else normalize(v)
    u = np.cross(v, n)
    return np.column_stack([u, v, n])


class Transform:
    """Rigid transform as a 4x4 homogeneous matrix."""

    def __init__(self, matrix=None):
        self.matrix = np.eye(4) if matrix is None else np.asarray(matrix, dtype=float)

    @classmethod
    def translation(cls, t):
        m = np.eye(4)
        m[:3, 3] = np.asarray(t, dtype=float)
        return cls(m)

    @classmethod
    def rotation(cls, axis, angle):
        """Right-handed rotation by `angle` [rad] about `axis` through the origin."""
        a = normalize(axis)
        c, s = np.cos(angle), np.sin(angle)
        K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
        R = np.eye(3) + s * K + (1 - c) * (K @ K)
        m = np.eye(4)
        m[:3, :3] = R
        return cls(m)

    def about(self, point) -> Transform:
        """The same transform pivoting at `point` instead of the origin."""
        shift = Transform.translation(point)
        return shift.inverse().then(self).then(shift)

    def then(self, other: Transform) -> Transform:
        """This transform followed by `other`."""
        return Transform(other.matrix @ self.matrix)

    def inverse(self) -> Transform:
        return Transform(np.linalg.inv(self.matrix))

    def point(self, p):
        p = np.asarray(p, dtype=float)
        return (self.matrix @ np.append(p, 1.0))[:3]

    def direction(self, d):
        """Transform a direction; translation does not apply."""
        return self.matrix[:3, :3] @ np.asarray(d, dtype=float)

    def normal(self, n):
        """Normals transform by the inverse-transpose of the linear part."""
        L = self.matrix[:3, :3]
        return normalize(np.linalg.inv(L).T @ np.asarray(n, dtype=float))


class Transformable(ABC):
    """Move and rotate verbs. Each returns a moved copy, so calls chain:
    `mirror.rotate_v(a).move_z(2)`. Angles are in radians.

    Global verbs (`move_x/y/z/xyz`, `rotate_x/y/z`) act in lab axes; local
    verbs (`move_u/v/n/uvn`, `rotate_u/v/n`) act in the body's own axes. Both
    families rotate in place, pivoting at the body's center; they differ only in
    which axes they rotate about. A local verb is its global twin expressed in
    the body's frame (`Frame.to_lab`).

    Typical use: orient a body at the origin with local rotates, then move it
    into place. Subclasses implement `transformed` and, if they carry a pose,
    `local_frame`."""

    @abstractmethod
    def transformed(self, transform: Transform) -> Self:
        """A copy of this object moved by `transform`."""
        ...

    def local_frame(self) -> "Frame":
        """The pose used by the local verbs; lab frame unless overridden."""
        return Frame()

    def _local(self, t: Transform) -> Self:
        """Apply `t` in the body's own axes."""
        return self.transformed(self.local_frame().to_lab(t))

    def _global_rotate(self, axis, angle) -> Self:
        """Rotate about a lab axis, pivoting at the body's own center."""
        pivot = self.local_frame().origin
        return self.transformed(Transform.rotation(axis, angle).about(pivot))

    def move_x(self, d) -> Self:
        return self.transformed(Transform.translation((d, 0.0, 0.0)))

    def move_y(self, d) -> Self:
        return self.transformed(Transform.translation((0.0, d, 0.0)))

    def move_z(self, d) -> Self:
        return self.transformed(Transform.translation((0.0, 0.0, d)))

    def move_xyz(self, dx, dy, dz) -> Self:
        return self.transformed(Transform.translation((dx, dy, dz)))

    def rotate_x(self, angle) -> Self:
        return self._global_rotate((1.0, 0.0, 0.0), angle)

    def rotate_y(self, angle) -> Self:
        return self._global_rotate((0.0, 1.0, 0.0), angle)

    def rotate_z(self, angle) -> Self:
        return self._global_rotate((0.0, 0.0, 1.0), angle)

    def move_u(self, d) -> Self:
        return self._local(Transform.translation((d, 0.0, 0.0)))

    def move_v(self, d) -> Self:
        return self._local(Transform.translation((0.0, d, 0.0)))

    def move_n(self, d) -> Self:
        return self._local(Transform.translation((0.0, 0.0, d)))

    def move_uvn(self, du, dv, dn) -> Self:
        return self._local(Transform.translation((du, dv, dn)))

    def rotate_u(self, angle) -> Self:
        return self._local(Transform.rotation((1.0, 0.0, 0.0), angle))

    def rotate_v(self, angle) -> Self:
        return self._local(Transform.rotation((0.0, 1.0, 0.0), angle))

    def rotate_n(self, angle) -> Self:
        return self._local(Transform.rotation((0.0, 0.0, 1.0), angle))


class Vec3(Transformable):
    """A 3-vector that knows how it transforms.

    `Point` translates, `Direction` ignores translation, `Normal` uses the
    inverse-transpose. All are array-compatible, and arithmetic returns plain
    ndarrays."""

    def __init__(self, x, y=None, z=None):
        a = np.asarray(x, dtype=float) if y is None else np.array([x, y, z], dtype=float)
        self._a = self._condition(np.reshape(a, (3,)))

    @staticmethod
    def _condition(a):
        return a

    @abstractmethod
    def _apply(self, transform: Transform) -> np.ndarray:
        """The transformed array under this vector's law."""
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
    """A position; translation applies."""

    def _apply(self, transform: Transform) -> np.ndarray:
        return transform.point(self._a)


class Direction(Vec3):
    """A direction; unit length, unaffected by translation."""

    _condition = staticmethod(normalize)

    def _apply(self, transform: Transform) -> np.ndarray:
        return transform.direction(self._a)


class Normal(Vec3):
    """A surface normal; unit length, transforms by the inverse-transpose."""

    _condition = staticmethod(normalize)

    def _apply(self, transform: Transform) -> np.ndarray:
        return transform.normal(self._a)


class Frame(Transformable):
    """A pose: a 4x4 matrix M mapping local to lab coordinates. The top-left
    3x3 holds the axes [x | y | z], the last column the origin. Defaults to
    the lab frame (M = I)."""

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
        """A pose at `origin` facing `n`, with up-reference `v` (`frame_matrix`)."""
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

    def to_lab(self, t: Transform) -> Transform:
        """Express a transform given in this frame's axes in lab coordinates."""
        pose = Transform(self.M)
        return pose.inverse().then(t).then(pose)

    def transformed(self, transform: Transform) -> Frame:
        return Frame(matrix=transform.matrix @ self.M)


class Surface(Transformable):
    """A shape a ray can hit.

    Carries a `frame` (its pose) plus any shape extents. Spawns lab-aligned;
    orient with `n` (facing) and `v` (up-reference), or with the rotate verbs.
    `center`, `u`, `v`, and `normal` are views onto the frame."""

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

    def transformed(self, transform: Transform) -> Self:
        new = copy.copy(self)
        new.frame = self.frame.transformed(transform)
        return new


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
    """Infinite flat surface through `point`."""

    def __init__(self, point=(0.0, 0.0, 0.0), n=None, v=None):
        self.frame = Frame.facing(point, n, v)

    @property
    def point(self) -> Point:
        return self.frame.origin

    def normal_at(self, point):
        return self.normal

    def intersect(self, origin, direction):
        return plane_hit(origin, direction, self.point, self.normal)


class Disk(Surface):
    """Flat disk of `diameter` centered at `center`."""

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


class Rectangle(Surface):
    """Flat rectangle centered at `center`, spans `width` along u and `height`
    along v."""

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
