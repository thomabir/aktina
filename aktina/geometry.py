"""3D geometry primitives: homogeneous vectors, rigid frames, and planar shapes."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import NamedTuple, Self

import numpy as np
from numpy.typing import ArrayLike, NDArray

_COLLINEAR_TOL = 1e-9
_PARALLEL_TOL = 1e-12
_HIT_EPS = 1e-9


def normalize(v: ArrayLike) -> NDArray[np.float64]:
    """Return a unit-length copy of vector ``v``."""
    arr = np.asarray(v, dtype=float)
    return arr / np.linalg.norm(arr)


def perp(k: ArrayLike) -> NDArray[np.float64]:
    """Return an arbitrary unit vector perpendicular to ``k``."""
    k_arr = np.asarray(k, dtype=float)
    ref = np.array([1.0, 0.0, 0.0]) if abs(k_arr[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    return normalize(np.cross(k_arr, ref))


def rotation_matrix(n: ArrayLike | None = None, v: ArrayLike | None = None) -> NDArray[np.float64]:
    """Build a 3x3 right-handed rotation matrix with columns ``[u, v, n]``.

    ``n`` sets the local z-axis (default ``+z``). ``v`` is an up reference
    projected orthogonal to ``n`` (default ``+y``). ``u = v x n`` completes
    the basis. If ``v`` is parallel to ``n``, a fallback axis is chosen.
    """
    n_vec = np.array([0.0, 0.0, 1.0]) if n is None else normalize(n)
    v_vec = np.array([0.0, 1.0, 0.0]) if v is None else np.asarray(v, dtype=float)
    v_vec = v_vec - (v_vec @ n_vec) * n_vec
    v_vec = perp(n_vec) if np.linalg.norm(v_vec) < _COLLINEAR_TOL else normalize(v_vec)
    u_vec = np.cross(v_vec, n_vec)
    return np.column_stack([u_vec, v_vec, n_vec])


def translation(t: ArrayLike) -> NDArray[np.float64]:
    """Return a 4x4 homogeneous translation matrix for offset ``t``."""
    m = np.eye(4)
    m[:3, 3] = np.asarray(t, dtype=float)
    return m


def rotation(
    axis: ArrayLike,
    angle: float,
    about: ArrayLike = (0.0, 0.0, 0.0),
) -> NDArray[np.float64]:
    """Return a 4x4 rotation matrix of ``angle`` radians around ``axis`` through ``about``."""
    a = normalize(axis)
    c, s = np.cos(angle), np.sin(angle)
    k = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
    rot = np.eye(3) + s * k + (1.0 - c) * (k @ k)
    m = np.eye(4)
    m[:3, :3] = rot
    pivot = np.asarray(about, dtype=float)
    return translation(pivot) @ m @ translation(-pivot)


class Transformable(ABC):
    """Mixin providing fluent rigid translation and rotation methods.

    All methods return a transformed copy without mutating ``self``.
    Global methods (``move_x/y/z/xyz``, ``rotate_x/y/z``) act along lab axes.
    Local methods (``move_u/v/n/uvn``, ``rotate_u/v/n``) act along ``self.frame`` axes.
    Rotations pivot around ``self.frame.origin`` and take angles in radians.
    """

    @property
    def frame(self) -> Frame:
        """Coordinate frame of this object (defaults to the lab frame)."""
        return Frame()

    @abstractmethod
    def transformed(self, M: NDArray[np.float64]) -> Self:
        """Return a copy transformed by 4x4 rigid matrix ``M``."""

    def move_x(self, d: float) -> Self:
        return self.transformed(translation((d, 0.0, 0.0)))

    def move_y(self, d: float) -> Self:
        return self.transformed(translation((0.0, d, 0.0)))

    def move_z(self, d: float) -> Self:
        return self.transformed(translation((0.0, 0.0, d)))

    def move_xyz(self, dx: float, dy: float, dz: float) -> Self:
        return self.transformed(translation((dx, dy, dz)))

    def rotate_x(self, angle: float) -> Self:
        return self.transformed(rotation((1.0, 0.0, 0.0), angle, about=self.frame.origin))

    def rotate_y(self, angle: float) -> Self:
        return self.transformed(rotation((0.0, 1.0, 0.0), angle, about=self.frame.origin))

    def rotate_z(self, angle: float) -> Self:
        return self.transformed(rotation((0.0, 0.0, 1.0), angle, about=self.frame.origin))

    def move_u(self, d: float) -> Self:
        return self.transformed(translation(d * self.frame.x))

    def move_v(self, d: float) -> Self:
        return self.transformed(translation(d * self.frame.y))

    def move_n(self, d: float) -> Self:
        return self.transformed(translation(d * self.frame.z))

    def move_uvn(self, du: float, dv: float, dn: float) -> Self:
        f = self.frame
        return self.transformed(translation(du * f.x + dv * f.y + dn * f.z))

    def rotate_u(self, angle: float) -> Self:
        return self.transformed(rotation(self.frame.x, angle, about=self.frame.origin))

    def rotate_v(self, angle: float) -> Self:
        return self.transformed(rotation(self.frame.y, angle, about=self.frame.origin))

    def rotate_n(self, angle: float) -> Self:
        return self.transformed(rotation(self.frame.z, angle, about=self.frame.origin))


class Vec4(Transformable):
    """Homogeneous 3D vector ``(x, y, z, w)`` exposing its ``xyz`` part to NumPy."""

    _w: float = 0.0

    def __init__(self, x: ArrayLike | float, y: float | None = None, z: float | None = None):
        if y is None and z is None:
            raw = np.asarray(x, dtype=float).reshape(-1)
            if raw.size < 3:
                raise ValueError(f"Expected 3 components, got {raw.size}")
            xyz = raw[:3]
        elif y is not None and z is not None:
            xyz = np.array([x, y, z], dtype=float)
        else:
            raise TypeError("Pass either a 3-element sequence or three coordinates (x, y, z)")
        xyz = self._condition(xyz)
        self._a = np.array([xyz[0], xyz[1], xyz[2], self._w], dtype=float)

    @staticmethod
    def _condition(v: NDArray[np.float64]) -> NDArray[np.float64]:
        return v

    def transformed(self, M: NDArray[np.float64]) -> Self:
        return type(self)((M @ self._a)[:3])

    def __array__(self, dtype=None, copy: bool | None = None) -> np.ndarray:
        a = self._a[:3]
        if dtype is not None:
            return a.astype(dtype)
        return a.copy() if copy else a

    def __iter__(self):
        return iter(self._a[:3])

    def __len__(self) -> int:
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

    def __repr__(self) -> str:
        x, y, z = self._a[:3]
        return f"{type(self).__name__}({x:g}, {y:g}, {z:g})"


class Point(Vec4):
    """3D position vector (homogeneous ``w = 1``, affected by translation)."""

    _w = 1.0


class Direction(Vec4):
    """Unit 3D direction vector (homogeneous ``w = 0``, invariant under translation)."""

    _w = 0.0
    _condition = staticmethod(normalize)


class Frame(Transformable):
    """Rigid coordinate frame stored as a 4x4 local-to-world matrix ``[x, y, z, origin]``."""

    def __init__(
        self,
        origin: ArrayLike = (0.0, 0.0, 0.0),
        R: ArrayLike | None = None,
        M: ArrayLike | None = None,
    ):
        self._inv: NDArray[np.float64] | None = None
        if M is not None:
            self.M = np.asarray(M, dtype=float)
            return
        self.M = np.eye(4)
        if R is not None:
            self.M[:3, :3] = np.asarray(R, dtype=float)
        self.M[:3, 3] = np.asarray(origin, dtype=float)

    @classmethod
    def facing(
        cls,
        origin: ArrayLike = (0.0, 0.0, 0.0),
        n: ArrayLike | None = None,
        v: ArrayLike | None = None,
    ) -> Frame:
        """Create a frame at ``origin`` with z-axis ``n`` and up reference ``v``."""
        return cls(origin, rotation_matrix(n, v))

    @property
    def R(self) -> NDArray[np.float64]:
        """3x3 rotation matrix whose columns are the local ``x, y, z`` axes."""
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
    def inv(self) -> NDArray[np.float64]:
        """Cached 4x4 world-to-local inverse transform."""
        if self._inv is None:
            rot, origin = self.M[:3, :3], self.M[:3, 3]
            m = np.eye(4)
            m[:3, :3] = rot.T
            m[:3, 3] = -rot.T @ origin
            self._inv = m
        return self._inv

    def to_world(self, v: Vec4) -> Vec4:
        """Transform a ``Point`` or ``Direction`` from local to world coordinates."""
        return v.transformed(self.M)

    def to_local(self, v: Vec4) -> Vec4:
        """Transform a ``Point`` or ``Direction`` from world to local coordinates."""
        return v.transformed(self.inv)

    @property
    def frame(self) -> Frame:
        return self

    def transformed(self, M: NDArray[np.float64]) -> Frame:
        return Frame(M=M @ self.M)

    def __repr__(self) -> str:
        return f"Frame(origin={self.origin!r}, z={self.z!r})"


class Hit(NamedTuple):
    """Ray-surface intersection record."""

    t: float
    point: Point
    normal: Direction
    uv: tuple[float, float]
    element: object | None = None


class Shape(ABC):
    """Surface geometry defined in its canonical local frame (origin at 0, facing +z)."""

    @abstractmethod
    def intersect(self, origin: ArrayLike, direction: ArrayLike) -> Hit | None:
        """Intersect a local-frame ray with this shape, or return ``None``."""


class Planar(Shape):
    """Flat shape lying in the local ``z = 0`` plane with an aperture check."""

    def intersect(self, origin: ArrayLike, direction: ArrayLike) -> Hit | None:
        dz = direction[2]
        if abs(dz) < _PARALLEL_TOL:
            return None
        t = float(-origin[2] / dz)
        if t <= _HIT_EPS:
            return None
        p = np.asarray(origin, dtype=float) + t * np.asarray(direction, dtype=float)
        if not self.contains(float(p[0]), float(p[1])):
            return None
        return Hit(t, Point(p), Direction(0.0, 0.0, 1.0), (float(p[0]), float(p[1])))

    @abstractmethod
    def contains(self, x: float, y: float) -> bool:
        """Return whether local coordinates ``(x, y)`` lie inside the aperture."""


class Plane(Planar):
    """Infinite plane at ``z = 0``."""

    def contains(self, x: float, y: float) -> bool:
        return True

    def __repr__(self) -> str:
        return "Plane()"


class Disk(Planar):
    """Circular aperture of given ``diameter`` in the ``z = 0`` plane."""

    def __init__(self, diameter: float = 1.0):
        self.diameter = float(diameter)

    def contains(self, x: float, y: float) -> bool:
        return x * x + y * y <= (self.diameter / 2.0) ** 2

    def __repr__(self) -> str:
        return f"Disk(diameter={self.diameter:g})"


class Rectangle(Planar):
    """Rectangular aperture of size ``width`` (x) by ``height`` (y) at ``z = 0``."""

    def __init__(self, width: float = 1.0, height: float = 1.0):
        self.width = float(width)
        self.height = float(height)

    def contains(self, x: float, y: float) -> bool:
        return abs(x) <= self.width / 2.0 and abs(y) <= self.height / 2.0

    def __repr__(self) -> str:
        return f"Rectangle(width={self.width:g}, height={self.height:g})"
