"""
Geometry layer: vectors, affine transforms, and surfaces.

A Surface defines the shape a ray interacts with. It is responsible only for
geometry (where it is, which way it faces), never for the physics of the
interaction. The physics lives in the materials layer.

Vectors are typed: Point, Direction, and Normal each carry the affine law they
transform under (the three rules `Transform` exposes), so they transform
themselves correctly and chain the fluent verbs. They are array-compatible and
decay to ndarray under arithmetic, keeping the numerics core in numpy.

Flat surfaces are implemented: the infinite Plane and the bounded Disk and
Rectangle. The Surface interface is the extension point for arbitrary shapes;
the Transform type and `transformed` are what let `core.Compound` translate,
rotate, and scale a whole assembly as one body.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


def normalize(v):
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)


def perp(k):
    """Some unit vector perpendicular to k (normal-incidence guard)."""
    ref = np.array([1.0, 0.0, 0.0]) if abs(k[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    return normalize(np.cross(k, ref))


class Transform:
    """Affine transform stored as a 4x4 homogeneous matrix.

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

    @classmethod
    def scaling(cls, s):
        """Uniform scalar or per-axis (3-vector) scaling."""
        diag = np.broadcast_to(np.asarray(s, dtype=float), (3,))
        m = np.eye(4)
        m[:3, :3] = np.diag(diag)
        return cls(m)

    def then(self, other: Transform) -> Transform:
        """This transform followed by `other`."""
        return Transform(other.matrix @ self.matrix)

    def inverse(self) -> Transform:
        return Transform(np.linalg.inv(self.matrix))

    def point(self, p):
        p = np.asarray(p, dtype=float)
        return (self.matrix @ np.append(p, 1.0))[:3]

    def direction(self, d):
        """Linear part applied to a direction (not normalized)."""
        return self.matrix[:3, :3] @ np.asarray(d, dtype=float)

    def normal(self, n):
        """Normals transform by the inverse-transpose of the linear part."""
        L = self.matrix[:3, :3]
        return normalize(np.linalg.inv(L).T @ np.asarray(n, dtype=float))


class Transformable(ABC):
    """Fluent affine-transform shorthands built on one primitive: `transformed`.

    Mixed into `Surface`, `core.Element`, and `core.Compound`. Subclasses supply
    `transformed`; the shorthands build the matching `Transform` and return a new
    transformed copy, so calls read as actions and chain:
    `roof.rotate_x(angle).move_by(2, 0, 0)`. Angles are in radians, consistent
    with `Transform`.

    Rotations are about the lab origin by default; pass `about=<point>` to pivot
    about another point. The idiom is to author an object at the origin, orient it
    there (where origin-rotation is center-rotation), then `move_by` to place it.
    Declaring `transformed` abstract here means any inheritor that omits it fails
    at class definition, not at the first shorthand call."""

    @abstractmethod
    def transformed(self, transform: Transform) -> "Transformable":
        """Return a copy of this object moved by `transform`."""
        ...

    def rotate(self, axis, angle, about=None):
        return self.transformed(Transform.rotation(axis, angle, about=about))

    def rotate_x(self, angle, about=None):
        return self.transformed(Transform.rotate_x(angle, about=about))

    def rotate_y(self, angle, about=None):
        return self.transformed(Transform.rotate_y(angle, about=about))

    def rotate_z(self, angle, about=None):
        return self.transformed(Transform.rotate_z(angle, about=about))

    def move_by(self, dx, dy=None, dz=None):
        """Translate by a 3-vector `move_by(v)` or three scalars `move_by(x, y, z)`."""
        delta = dx if dy is None else (dx, dy, dz)
        return self.transformed(Transform.translation(delta))

    def scale(self, factor):
        """Uniform scalar or per-axis (3-vector) scaling about the lab origin."""
        return self.transformed(Transform.scaling(factor))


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


class Surface(Transformable):
    """A shape a ray can interact with.

    Subclasses own geometry only. `normal_at` gives the outward normal at a
    point; `intersect` gives the ray parameter of the hit (the foundation for
    intersection-based tracing and visualization); `transformed` returns a copy
    moved by an affine transform (the foundation for compound objects).
    """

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
    """Infinite flat surface through `point` with the given `normal`."""

    def __init__(self, point=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0)):
        self.point = Point(point)
        self.normal = Normal(normal)

    def normal_at(self, point):
        return self.normal

    def intersect(self, origin, direction):
        return plane_hit(origin, direction, self.point, self.normal)

    def transformed(self, transform: Transform) -> Plane:
        return Plane(transform.point(self.point), transform.normal(self.normal))


class Disk(Surface):
    """Flat disk of `radius` centered at `center` with the given `normal`."""

    def __init__(self, center=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0), radius=1.0):
        self.center = Point(center)
        self.normal = Normal(normal)
        self.radius = float(radius)

    def normal_at(self, point):
        return self.normal

    def intersect(self, origin, direction):
        t = plane_hit(origin, direction, self.center, self.normal)
        if t is None:
            return None
        hit = np.asarray(origin, dtype=float) + t * np.asarray(direction, dtype=float)
        return t if np.linalg.norm(hit - self.center) <= self.radius else None

    def transformed(self, transform: Transform) -> Disk:
        axis = transform.direction(perp(self.normal))
        return Disk(transform.point(self.center), transform.normal(self.normal),
                    self.radius * float(np.linalg.norm(axis)))


class Rectangle(Surface):
    """Flat rectangle centered at `center`, spanning +/-`half_u` along the
    in-plane axis `u` and +/-`half_v` along `normal` x `u`."""

    def __init__(self, center, normal, u, half_u, half_v):
        self.center = Point(center)
        self.normal = Normal(normal)
        n = np.asarray(self.normal)
        u = np.asarray(u, dtype=float)
        self.u = Direction(u - (u @ n) * n)
        self.v = Direction(np.cross(n, self.u))
        self.half_u = float(half_u)
        self.half_v = float(half_v)

    def normal_at(self, point):
        return self.normal

    def intersect(self, origin, direction):
        t = plane_hit(origin, direction, self.center, self.normal)
        if t is None:
            return None
        d = np.asarray(origin, dtype=float) + t * np.asarray(direction, dtype=float) - self.center
        if abs(d @ self.u) <= self.half_u and abs(d @ self.v) <= self.half_v:
            return t
        return None

    def transformed(self, transform: Transform) -> Rectangle:
        u_t = transform.direction(self.u)
        v_t = transform.direction(self.v)
        return Rectangle(transform.point(self.center), transform.normal(self.normal),
                         u_t, self.half_u * np.linalg.norm(u_t),
                         self.half_v * np.linalg.norm(v_t))
