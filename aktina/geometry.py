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
    def orientation(cls, angles, about=None):
        """Orientation from intrinsic Euler angles `(rotx, roty, rotz)` [rad].

        Applied in X->Y->Z order about the body's own axes, i.e. the fixed-frame
        matrix `Rx @ Ry @ Rz`. Pivots about the lab origin, or `about=<point>`."""
        ax, ay, az = (float(a) for a in angles)
        rot = cls.rotate_z(az).then(cls.rotate_y(ay)).then(cls.rotate_x(ax))
        if about is None:
            return rot
        p = np.asarray(about, dtype=float)
        return cls.translation(-p).then(rot).then(cls.translation(p))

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

    def local_frame(self) -> "Frame":
        """The body's own coordinate frame, used by `tip`/`tilt`/`roll`.

        Defaults to the lab frame (facing +z): every object has a default normal
        so the tip/tilt/roll nomenclature is unambiguous. Objects that carry an
        orientation override this (an `Element` reads it from its surface normal,
        a `Compound` from the frame it has accumulated)."""
        return Frame()

    def rotate_local(self, axis, angle, frame=None):
        """Rotate about `axis` expressed in `frame`'s axes, pivoting at its origin.

        `frame` defaults to `self.local_frame()`. This is the rotation a mount
        applies: about the body's own axes, not the lab's."""
        frame = self.local_frame() if frame is None else frame
        return self.transformed(frame.rotation(axis, angle))

    def tip(self, angle, frame=None):
        """Rotate by `angle` [rad] about the local x-axis."""
        return self.rotate_local((1.0, 0.0, 0.0), angle, frame)

    def tilt(self, angle, frame=None):
        """Rotate by `angle` [rad] about the local y-axis."""
        return self.rotate_local((0.0, 1.0, 0.0), angle, frame)

    def roll(self, angle, frame=None):
        """Rotate by `angle` [rad] about the local z-axis."""
        return self.rotate_local((0.0, 0.0, 1.0), angle, frame)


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
    """A body's local coordinate frame in lab coordinates: an `origin` and three
    orthonormal axes `x`, `y`, `z`. The `z`-axis is the facing direction (the
    body's normal and the roll axis); `tip` rotates about `x`, `tilt` about `y`,
    `roll` about `z`, each pivoting at `origin`. So a mount adjusts a body about
    its own axes, not the lab's. `transformed` carries the whole frame rigidly,
    so it always reflects how its body is currently oriented.

    Defaults to the lab frame facing +z, the same default normal the surfaces use."""

    def __init__(self, origin=(0.0, 0.0, 0.0), x=(1.0, 0.0, 0.0),
                 y=(0.0, 1.0, 0.0), z=(0.0, 0.0, 1.0)):
        self.origin = Point(origin)
        self.x = Direction(x)
        self.y = Direction(y)
        self.z = Direction(z)

    @classmethod
    def from_surface(cls, surface) -> Frame:
        """Read a frame off a surface: `z` along its normal, the in-plane axes from
        the surface's own `u`/`v` when it has them, else an arbitrary transverse
        pair. The origin is the surface center (or a point on it)."""
        origin = getattr(surface, "center", getattr(surface, "point", (0.0, 0.0, 0.0)))
        z = np.asarray(surface.normal_at(origin), dtype=float)
        if hasattr(surface, "u"):
            x, y = np.asarray(surface.u, dtype=float), np.asarray(surface.v, dtype=float)
        else:
            x = perp(z)
            y = np.cross(z, x)
        return cls(origin, x, y, z)

    def axis(self, local) -> np.ndarray:
        """The lab-frame direction of a vector given in this frame's coordinates."""
        c = np.asarray(local, dtype=float)
        return c[0] * np.asarray(self.x) + c[1] * np.asarray(self.y) + c[2] * np.asarray(self.z)

    def rotation(self, axis, angle) -> Transform:
        """Rotation by `angle` [rad] about a local `axis`, pivoting at the origin."""
        return Transform.rotation(self.axis(axis), angle, about=self.origin)

    def transformed(self, transform: Transform) -> Frame:
        return Frame(transform.point(self.origin), transform.direction(self.x),
                     transform.direction(self.y), transform.direction(self.z))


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
    """Infinite flat surface through `point`, facing +z in its default frame.

    `angles=(rotx, roty, rotz)` [rad] orient it by intrinsic X->Y->Z rotations
    (`Transform.orientation`). It carries the full frame (u = +x, v = +y, normal =
    +z, all rotated by `angles`), so `tip`/`tilt`/`roll` act about the same axes a
    `Rectangle` of the same orientation would."""

    def __init__(self, point=(0.0, 0.0, 0.0), angles=(0.0, 0.0, 0.0)):
        R = Transform.orientation(angles)
        self.point = Point(point)
        self.u = Direction(R.direction((1.0, 0.0, 0.0)))
        self.v = Direction(R.direction((0.0, 1.0, 0.0)))
        self.normal = Normal(R.direction((0.0, 0.0, 1.0)))

    def normal_at(self, point):
        return self.normal

    def intersect(self, origin, direction):
        return plane_hit(origin, direction, self.point, self.normal)

    def transformed(self, transform: Transform) -> Plane:
        new = Plane.__new__(Plane)
        new.point = Point(transform.point(self.point))
        new.u = Direction(transform.direction(self.u))
        new.v = Direction(transform.direction(self.v))
        new.normal = Normal(np.cross(new.u, new.v))
        return new


class Disk(Surface):
    """Flat disk of `radius` centered at `center`, facing +z in its default frame.

    `angles=(rotx, roty, rotz)` [rad] orient it (see `Transform.orientation`); it
    carries the full frame (u, v, normal) so `tip`/`tilt`/`roll` are well-defined."""

    def __init__(self, center=(0.0, 0.0, 0.0), angles=(0.0, 0.0, 0.0), radius=1.0):
        R = Transform.orientation(angles)
        self.center = Point(center)
        self.u = Direction(R.direction((1.0, 0.0, 0.0)))
        self.v = Direction(R.direction((0.0, 1.0, 0.0)))
        self.normal = Normal(R.direction((0.0, 0.0, 1.0)))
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
        u_t = transform.direction(self.u)
        new = Disk.__new__(Disk)
        new.center = Point(transform.point(self.center))
        new.u = Direction(u_t)
        new.v = Direction(transform.direction(self.v))
        new.normal = Normal(np.cross(new.u, new.v))
        new.radius = self.radius * float(np.linalg.norm(u_t))
        return new


class Rectangle(Surface):
    """Flat rectangle centered at `center`, facing +z in its default frame.

    In that frame the in-plane axes are u = +x (sideways) and v = +y (up), and the
    rectangle spans +/-`half_u` along u and +/-`half_v` along v. `angles=(rotx,
    roty, rotz)` [rad] orient the whole frame by intrinsic X->Y->Z rotations
    (`Transform.orientation`), so normal = R z, u = R x, v = R y."""

    def __init__(self, center=(0.0, 0.0, 0.0), angles=(0.0, 0.0, 0.0),
                 half_u=1.0, half_v=1.0):
        R = Transform.orientation(angles)
        self.center = Point(center)
        self.u = Direction(R.direction((1.0, 0.0, 0.0)))
        self.v = Direction(R.direction((0.0, 1.0, 0.0)))
        self.normal = Normal(R.direction((0.0, 0.0, 1.0)))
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
        new = Rectangle.__new__(Rectangle)
        new.center = Point(transform.point(self.center))
        new.u = Direction(u_t)
        new.v = Direction(v_t)
        new.normal = Normal(np.cross(u_t, v_t))
        new.half_u = self.half_u * float(np.linalg.norm(u_t))
        new.half_v = self.half_v * float(np.linalg.norm(v_t))
        return new
