"""
Geometry: vectors, poses, transforms, and surfaces.

A Surface is pure geometry (where it is, which way it faces); the physics of
the ray interaction lives in the materials layer.

Every body stores its pose as a 4x4 homogeneous matrix M: the top-left 3x3
holds the body's right-handed triad [u | v | n] in lab coordinates, the last
column its center. A new body has M = I, so (u, v, n) = (x, y, z) at the
origin. Orient it at spawn with a facing normal `n` (and optionally an
up-reference `v`), or afterwards with the move/rotate methods on `Transformable`.

The move/rotate methods are the whole rigid-body engine, and reduce to two moves:
`slide` translates along an axis, `turn` rotates about an axis through the body's
own center. The global methods name a lab axis, the local ones name one of the
body's own axes (`pose.x/y/z`); both feed the single primitive `_moved`, which
applies a lab-frame 4x4 transform to the pose.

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


# --- rigid transforms as 4x4 homogeneous matrices ---


def translation(t):
    """Pure translation by `t`."""
    m = np.eye(4)
    m[:3, 3] = np.asarray(t, dtype=float)
    return m


def rotation(axis, angle, about=(0.0, 0.0, 0.0)):
    """Right-handed rotation by `angle` [rad] about `axis`, pivoting at `about`
    (the origin by default)."""
    a = normalize(axis)
    c, s = np.cos(angle), np.sin(angle)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    R = np.eye(3) + s * K + (1 - c) * (K @ K)
    m = np.eye(4)
    m[:3, :3] = R
    p = np.asarray(about, dtype=float)
    return translation(p) @ m @ translation(-p)


class Transformable(ABC):
    """Move and rotate methods. Each returns a moved copy, so calls chain:
    `mirror.rotate_v(a).move_z(2)`. Angles are in radians.

    A move slides the body along an axis; a rotate turns it about an axis through
    its own center. The global methods (`move_x/y/z/xyz`, `rotate_x/y/z`) use the
    lab axes; the local ones (`move_u/v/n/uvn`, `rotate_u/v/n`) use the body's own
    axes (`pose.x/y/z`). The two families are the same operation and differ only in
    the axis they name.

    Typical use: orient a body at the origin with local rotates, then move it into
    place. Subclasses implement `_moved` and, if they carry a pose, `pose`."""

    @abstractmethod
    def _moved(self, M: np.ndarray) -> Self:
        """A copy of this object moved by the lab-frame 4x4 transform `M`."""
        ...

    @property
    def pose(self) -> "Frame":
        """The body's own axes and center: the frame the local methods use and
        every rotate pivots at. The lab frame unless overridden."""
        return Frame()

    def slide(self, direction, d) -> Self:
        """Move a distance `d` along the lab-frame `direction`."""
        return self._moved(translation(d * normalize(direction)))

    def turn(self, axis, angle) -> Self:
        """Rotate by `angle` about `axis`, pivoting at the body's own center."""
        return self._moved(rotation(axis, angle, about=self.pose.origin))

    def move_x(self, d) -> Self:
        return self.slide((1.0, 0.0, 0.0), d)

    def move_y(self, d) -> Self:
        return self.slide((0.0, 1.0, 0.0), d)

    def move_z(self, d) -> Self:
        return self.slide((0.0, 0.0, 1.0), d)

    def move_xyz(self, dx, dy, dz) -> Self:
        return self._moved(translation((dx, dy, dz)))

    def rotate_x(self, angle) -> Self:
        return self.turn((1.0, 0.0, 0.0), angle)

    def rotate_y(self, angle) -> Self:
        return self.turn((0.0, 1.0, 0.0), angle)

    def rotate_z(self, angle) -> Self:
        return self.turn((0.0, 0.0, 1.0), angle)

    def move_u(self, d) -> Self:
        return self.slide(self.pose.x, d)

    def move_v(self, d) -> Self:
        return self.slide(self.pose.y, d)

    def move_n(self, d) -> Self:
        return self.slide(self.pose.z, d)

    def move_uvn(self, du, dv, dn) -> Self:
        p = self.pose
        return self._moved(translation(du * p.x + dv * p.y + dn * p.z))

    def rotate_u(self, angle) -> Self:
        return self.turn(self.pose.x, angle)

    def rotate_v(self, angle) -> Self:
        return self.turn(self.pose.y, angle)

    def rotate_n(self, angle) -> Self:
        return self.turn(self.pose.z, angle)


class Vec3(Transformable):
    """A 3-vector that knows how it transforms.

    `Point` translates, `Direction` ignores translation, `Normal` uses the
    inverse-transpose. All are array-compatible, and arithmetic returns plain
    ndarrays. Their pose is the lab frame, so their local and global methods
    coincide and pivot at the origin."""

    def __init__(self, x, y=None, z=None):
        a = np.asarray(x, dtype=float) if y is None else np.array([x, y, z], dtype=float)
        self._a = self._condition(np.reshape(a, (3,)))

    @staticmethod
    def _condition(a):
        return a

    @abstractmethod
    def _moved(self, M: np.ndarray) -> Vec3:
        """A copy of this vector under its own affine law."""
        ...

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

    def _moved(self, M: np.ndarray) -> Point:
        return Point((M @ np.append(self._a, 1.0))[:3])


class Direction(Vec3):
    """A direction; unit length, unaffected by translation."""

    _condition = staticmethod(normalize)

    def _moved(self, M: np.ndarray) -> Direction:
        return Direction(M[:3, :3] @ self._a)


class Normal(Vec3):
    """A surface normal; unit length, transforms by the inverse-transpose."""

    _condition = staticmethod(normalize)

    def _moved(self, M: np.ndarray) -> Normal:
        return Normal(np.linalg.inv(M[:3, :3]).T @ self._a)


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

    @property
    def pose(self) -> Frame:
        return self

    def _moved(self, M: np.ndarray) -> Frame:
        return Frame(matrix=M @ self.M)


class Surface(Transformable):
    """A shape a ray can hit.

    Carries a `frame` (its pose) plus any shape extents. Spawns lab-aligned;
    orient with `n` (facing) and `v` (up-reference), or with the rotate methods.
    `center`, `u`, `v`, and `normal` are views onto the frame."""

    frame: Frame

    @property
    def pose(self) -> Frame:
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

    def _moved(self, M: np.ndarray) -> Self:
        new = copy.copy(self)
        new.frame = self.frame._moved(M)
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
