"""
Geometry: vectors, frames, transforms, and surfaces.

A Surface is geometry only: where it is and which way it faces. The ray physics
is in the materials layer.

A frame is a position and an orientation. A frame is stored as a 4x4 matrix M. M
maps body coordinates to lab coordinates. Columns 0 to 2 of M are the body axes
x, y, z, written in lab coordinates. Column 3 is the origin. A new body has
M = I, so its axes are the lab axes and its origin is the lab origin. Set the
orientation at spawn with a facing normal n, and an optional up reference v. Set
it later with the move and rotate methods on Transformable.

The move and rotate methods each move a body by one 4x4 transform. A global
method uses the lab axes. A local method uses the body axes x, y, z. A move
slides the body along an axis. A rotate turns the body about an axis through its
origin.

Point, Direction, and Normal are typed vectors. Each transforms by its own rule.

The surfaces are flat: Plane, Disk, Rectangle. Add a shape by subclassing
Surface.
"""

from __future__ import annotations

import copy
from abc import ABC, abstractmethod
from typing import Self

import numpy as np


def normalize(v):
    """Scale v to unit length."""
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)


def perp(k):
    """A unit vector perpendicular to k."""
    ref = np.array([1.0, 0.0, 0.0]) if abs(k[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    return normalize(np.cross(k, ref))


def rotation_matrix(n=None, v=None):
    """The 3x3 rotation matrix R with columns u, v, n.

    n is the facing axis; it defaults to +z. v is the up reference; it defaults
    to +y. v is made perpendicular to n and normalized. u = v x n completes the
    right-handed set. If v is parallel to n, a perpendicular axis is used."""
    n = np.array([0.0, 0.0, 1.0]) if n is None else normalize(n)
    v = np.array([0.0, 1.0, 0.0]) if v is None else np.asarray(v, dtype=float)
    v = v - (v @ n) * n
    v = perp(n) if np.linalg.norm(v) < 1e-9 else normalize(v)
    u = np.cross(v, n)
    return np.column_stack([u, v, n])


def translation(t):
    """The 4x4 matrix that translates by t."""
    m = np.eye(4)
    m[:3, 3] = np.asarray(t, dtype=float)
    return m


def rotation(axis, angle, about=(0.0, 0.0, 0.0)):
    """The 4x4 matrix that rotates by angle radians about axis. It pivots at
    about, which defaults to the origin."""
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
    mirror.rotate_v(a).move_z(2). Angles are in radians.

    A move slides the body along an axis. A rotate turns the body about an axis
    through its origin. The global methods (move_x/y/z/xyz, rotate_x/y/z) use the
    lab axes. The local methods (move_u/v/n/uvn, rotate_u/v/n) use the body axes
    x, y, z.

    Author a body at the origin, set its orientation there with the local
    rotates, then move it into place. A subclass overrides `frame` with its own
    coordinate frame and implements `transformed`."""

    @property
    def frame(self) -> "Frame":
        """The body's coordinate frame. The lab frame unless a subclass overrides it."""
        return Frame()

    @abstractmethod
    def transformed(self, M: np.ndarray) -> Self:
        """A copy of this object transformed by the 4x4 matrix M, in lab
        coordinates. The move and rotate methods build on this; call it directly
        to apply a custom M."""
        ...

    def move_x(self, d) -> Self:
        return self.transformed(translation((d, 0.0, 0.0)))

    def move_y(self, d) -> Self:
        return self.transformed(translation((0.0, d, 0.0)))

    def move_z(self, d) -> Self:
        return self.transformed(translation((0.0, 0.0, d)))

    def move_xyz(self, dx, dy, dz) -> Self:
        return self.transformed(translation((dx, dy, dz)))

    def rotate_x(self, angle) -> Self:
        return self.transformed(rotation((1.0, 0.0, 0.0), angle, about=self.frame.origin))

    def rotate_y(self, angle) -> Self:
        return self.transformed(rotation((0.0, 1.0, 0.0), angle, about=self.frame.origin))

    def rotate_z(self, angle) -> Self:
        return self.transformed(rotation((0.0, 0.0, 1.0), angle, about=self.frame.origin))

    def move_u(self, d) -> Self:
        return self.transformed(translation(d * self.frame.x))

    def move_v(self, d) -> Self:
        return self.transformed(translation(d * self.frame.y))

    def move_n(self, d) -> Self:
        return self.transformed(translation(d * self.frame.z))

    def move_uvn(self, du, dv, dn) -> Self:
        f = self.frame
        return self.transformed(translation(du * f.x + dv * f.y + dn * f.z))

    def rotate_u(self, angle) -> Self:
        return self.transformed(rotation(self.frame.x, angle, about=self.frame.origin))

    def rotate_v(self, angle) -> Self:
        return self.transformed(rotation(self.frame.y, angle, about=self.frame.origin))

    def rotate_n(self, angle) -> Self:
        return self.transformed(rotation(self.frame.z, angle, about=self.frame.origin))


class Vec3(Transformable):
    """A 3-vector that transforms by its own rule.

    Point translates. Direction ignores translation. Normal uses the inverse
    transpose. All act like numpy arrays, and arithmetic returns plain ndarrays.
    Their frame is the lab frame, so their local and global methods are the same
    and pivot at the origin."""

    def __init__(self, x, y=None, z=None):
        a = np.asarray(x, dtype=float) if y is None else np.array([x, y, z], dtype=float)
        self._a = self._condition(np.reshape(a, (3,)))

    @staticmethod
    def _condition(v):
        return v

    @abstractmethod
    def transformed(self, M: np.ndarray) -> Vec3:
        """A copy of this vector under its own rule."""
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
    """A position. Translation applies."""

    def transformed(self, M: np.ndarray) -> Point:
        return Point((M @ np.append(self._a, 1.0))[:3])


class Direction(Vec3):
    """A direction. Unit length. Translation does not apply."""

    _condition = staticmethod(normalize)

    def transformed(self, M: np.ndarray) -> Direction:
        return Direction(M[:3, :3] @ self._a)


class Normal(Vec3):
    """A surface normal. Unit length. Transforms by the inverse transpose."""

    _condition = staticmethod(normalize)

    def transformed(self, M: np.ndarray) -> Normal:
        return Normal(np.linalg.inv(M[:3, :3]).T @ self._a)


class Frame(Transformable):
    """A frame: a position and an orientation, stored as a 4x4 matrix M.

    M maps body coordinates to lab coordinates. Columns 0 to 2 are the body axes
    x, y, z. Column 3 is the origin. The default is the lab frame, M = I.

    Build M from an origin and a 3x3 rotation matrix R, or pass a full 4x4 M."""

    def __init__(self, origin=(0.0, 0.0, 0.0), R=None, M=None):
        if M is not None:
            self.M = np.asarray(M, dtype=float)
            return
        self.M = np.eye(4)
        if R is not None:
            self.M[:3, :3] = np.asarray(R, dtype=float)
        self.M[:3, 3] = np.asarray(origin, dtype=float)

    @classmethod
    def facing(cls, origin=(0.0, 0.0, 0.0), n=None, v=None) -> Frame:
        """A frame at origin, facing n, with up reference v. See rotation_matrix."""
        return cls(origin, rotation_matrix(n, v))

    @property
    def R(self) -> np.ndarray:
        """The 3x3 rotation matrix (columns x, y, z)."""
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
    def frame(self) -> Frame:
        return self

    def transformed(self, M: np.ndarray) -> Frame:
        return Frame(M=M @ self.M)


class Surface(Transformable):
    """A shape a ray can hit.

    A surface has a `frame` and any shape sizes. It spawns aligned with the lab
    axes. Set its orientation with n and v, or with the rotate methods. center,
    u, v, and normal read from the frame: u, v, n are the frame axes x, y, z, and
    center is the frame origin."""

    _frame: Frame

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
    def normal(self) -> Normal:
        return Normal(self.frame.z)

    @abstractmethod
    def normal_at(self, point) -> Normal:
        ...

    @abstractmethod
    def intersect(self, origin, direction):
        """Ray parameter t > 0 of the hit, or None. The hit is origin + t*direction."""
        ...

    def transformed(self, M: np.ndarray) -> Self:
        new = copy.copy(self)
        new._frame = self._frame.transformed(M)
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
        self._frame = Frame.facing(point, n, v)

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
        self._frame = Frame.facing(center, n, v)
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
    """Flat rectangle centered at `center`, spanning `width` along u and `height`
    along v."""

    def __init__(self, center=(0.0, 0.0, 0.0), width=1.0, height=1.0, n=None, v=None):
        self._frame = Frame.facing(center, n, v)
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
