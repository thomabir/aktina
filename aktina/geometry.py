"""
Geometry: vectors, frames, and canonical shapes.

A Frame is a rigid transform: a position and orientation stored as a 4x4 matrix M
that maps body (local) coordinates to lab (world) coordinates. Columns 0 to 2 of M
are the body axes x, y, z in lab coordinates; column 3 is the origin. The lab frame
is M = I. A Frame owns all coordinate handling: to_world and to_local map points and
directions between the two. Set orientation with a facing normal n and an optional
up reference v; set pose later with the move and rotate methods on Transformable.

Point and Direction are typed homogeneous vectors. A Point carries w = 1 and
translates; a Direction carries w = 0 and only rotates. One rule, M @ v, transforms
both. Under rigid motion a surface normal transforms like a Direction, so there is
no separate Normal type.

Shapes are canonical: each is defined once at the origin facing +z and only ever
sees local coordinates. Plane, Disk, and Rectangle share one planar intersector and
differ only in their aperture test. Anything curved would subclass Shape and keep
its own local-frame intersection. Pose lives on an Element, which pairs a shape with
a Frame, so geometry code never sees orientation and orientation code never sees
geometry.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import NamedTuple, Self

import numpy as np


def normalize(v):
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
        """A copy of this object transformed by the 4x4 matrix M."""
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


class Vec4(Transformable):
    """A homogeneous 3D vector stored as (x, y, z, w).

    Subclasses fix w and an optional conditioning rule. The single transform rule
    is M @ v: the w component makes a Point translate and a Direction not. To
    numpy the vector presents its xyz part, so cross and dot products read as
    ordinary 3-vectors."""

    _w = 0.0

    def __init__(self, x, y=None, z=None):
        a = np.asarray(x, dtype=float) if y is None else np.array([x, y, z], dtype=float)
        a = self._condition(np.reshape(a, (-1,))[:3])
        self._a = np.array([a[0], a[1], a[2], self._w])

    @staticmethod
    def _condition(v):
        return v

    def transformed(self, M: np.ndarray) -> Self:
        return type(self)((M @ self._a)[:3])

    def __array__(self, dtype=None, copy=None):
        a = self._a[:3]
        if dtype is not None:
            return a.astype(dtype)
        return a.copy() if copy else a

    def __iter__(self):
        return iter(self._a[:3])

    def __len__(self):
        return 3

    def __getitem__(self, i):
        return self._a[:3][i]

    def __add__(self, other):
        return self._a[:3] + np.asarray(other)
    __radd__ = __add__

    def __sub__(self, other):
        return self._a[:3] - np.asarray(other)

    def __rsub__(self, other):
        return np.asarray(other) - self._a[:3]

    def __mul__(self, other):
        return self._a[:3] * np.asarray(other)
    __rmul__ = __mul__

    def __truediv__(self, other):
        return self._a[:3] / np.asarray(other)

    def __matmul__(self, other):
        return self._a[:3] @ np.asarray(other)

    def __rmatmul__(self, other):
        return np.asarray(other) @ self._a[:3]

    def __neg__(self):
        return -self._a[:3]

    def __repr__(self):
        x, y, z = self._a[:3]
        return f"{type(self).__name__}({x:g}, {y:g}, {z:g})"


class Point(Vec4):
    _w = 1.0


class Direction(Vec4):
    _w = 0.0
    _condition = staticmethod(normalize)


class Frame(Transformable):
    """Position and orientation, stored as a 4x4 rigid matrix M = [x, y, z, origin].

    The default is the lab frame, M = I. to_world and to_local map points and
    directions between body and lab coordinates; the inverse is the closed-form
    rigid inverse (no matrix solve, no inverse-transpose)."""

    def __init__(self, origin=(0.0, 0.0, 0.0), R=None, M=None):
        self._inv = None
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
    def inv(self) -> np.ndarray:
        """The inverse transform (world to body). Cached; closed form for rigid M."""
        if self._inv is None:
            R, c = self.M[:3, :3], self.M[:3, 3]
            m = np.eye(4)
            m[:3, :3] = R.T
            m[:3, 3] = -R.T @ c
            self._inv = m
        return self._inv

    def to_world(self, v: Vec4) -> Vec4:
        """Map a Point or Direction from body to lab coordinates."""
        return v.transformed(self.M)

    def to_local(self, v: Vec4) -> Vec4:
        """Map a Point or Direction from lab to body coordinates."""
        return v.transformed(self.inv)

    @property
    def frame(self) -> Frame:
        return self

    def transformed(self, M: np.ndarray) -> Frame:
        return Frame(M=M @ self.M)


class Hit(NamedTuple):
    """Where and how a ray meets a surface. A plain record, no behavior.

    t is the ray parameter (frame-invariant under rigid motion). point and normal
    are in whichever frame the shape was intersected: a Shape returns them local,
    an Element maps them to world and attaches itself. uv is the local (x, y) on
    the surface."""

    t: float
    point: Point
    normal: Direction
    uv: tuple
    element: object | None = None


class Shape(ABC):
    """Canonical geometry at the origin facing +z. It only ever sees local
    coordinates; an Element supplies the pose."""

    @abstractmethod
    def intersect(self, origin, direction) -> Hit | None:
        """Local ray-surface hit as a Hit (point, normal, uv in local coordinates),
        or None. origin and direction are in the shape's own frame."""
        ...


class Planar(Shape):
    """A flat shape in the local z = 0 plane. Subclasses supply the aperture test
    `contains(x, y)`; the plane intersection is shared."""

    def intersect(self, origin, direction) -> Hit | None:
        dz = direction[2]
        if abs(dz) < 1e-12:
            return None
        t = -origin[2] / dz
        if t <= 1e-9:
            return None
        p = np.asarray(origin, dtype=float) + t * np.asarray(direction, dtype=float)
        if not self.contains(p[0], p[1]):
            return None
        return Hit(t, Point(p), Direction(0.0, 0.0, 1.0), (float(p[0]), float(p[1])))

    @abstractmethod
    def contains(self, x, y) -> bool:
        ...


class Plane(Planar):
    """Infinite flat surface in the local z = 0 plane."""

    def contains(self, x, y) -> bool:
        return True


class Disk(Planar):
    """Disk of `diameter` in the local z = 0 plane."""

    def __init__(self, diameter=1.0):
        self.diameter = float(diameter)

    def contains(self, x, y) -> bool:
        return x * x + y * y <= (self.diameter / 2) ** 2


class Rectangle(Planar):
    """Rectangle spanning `width` along local x and `height` along local y."""

    def __init__(self, width=1.0, height=1.0):
        self.width = float(width)
        self.height = float(height)

    def contains(self, x, y) -> bool:
        return abs(x) <= self.width / 2 and abs(y) <= self.height / 2
