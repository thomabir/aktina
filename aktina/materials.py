"""Optical materials, Fresnel equations, and surface field interactions."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from importlib.resources import files
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .geometry import normalize, perp

_NORMAL_INCIDENCE_TOL = 1e-9


def fresnel_coeffs(
    n1: complex | ArrayLike,
    n2: complex | ArrayLike,
    alpha: float | ArrayLike,
):
    """Compute Fresnel reflection and transmission coefficients ``(rs, rp, ts, tp)``.

    ``n1`` and ``n2`` may be real or complex. ``alpha`` is the angle of
    incidence in radians (scalar or array).
    """
    ci = np.cos(alpha)
    ct = np.lib.scimath.sqrt(1.0 - (n1 / n2 * np.sin(alpha)) ** 2)
    rs = (n1 * ci - n2 * ct) / (n1 * ci + n2 * ct)
    ts = (2.0 * n1 * ci) / (n1 * ci + n2 * ct)
    rp = (n2 * ci - n1 * ct) / (n2 * ci + n1 * ct)
    tp = (2.0 * n1 * ci) / (n2 * ci + n1 * ct)
    return rs, rp, ts, tp


class Incidence(NamedTuple):
    """Ray state at a surface intersection."""

    v_in: NDArray[np.float64]
    normal: NDArray[np.float64]
    point: NDArray[np.float64]
    n1: complex = 1.0
    wavelength: float | None = None


class Branch(NamedTuple):
    """Outgoing ray produced by a surface interaction."""

    operator: NDArray[np.complex128]
    direction: NDArray[np.float64]
    refractive_index: complex | None = None


def reflect(v_in: ArrayLike, normal: ArrayLike) -> NDArray[np.float64]:
    """Reflect unit vector ``v_in`` across a surface with unit ``normal``."""
    v = np.asarray(v_in, dtype=float)
    n = np.asarray(normal, dtype=float)
    return v - 2.0 * (v @ n) * n


def refract(
    v_in: ArrayLike,
    normal: ArrayLike,
    n1: float,
    n2: float,
) -> NDArray[np.float64] | None:
    """Refract unit vector ``v_in`` from index ``n1`` into ``n2``, or ``None`` on TIR."""
    v = np.asarray(v_in, dtype=float)
    n = np.asarray(normal, dtype=float)
    if v @ n >= 0.0:
        n = -n
    cosi = -(v @ n)
    eta = n1 / n2
    k = 1.0 - eta**2 * (1.0 - cosi**2)
    if k < 0.0:
        return None
    return normalize(eta * v + (eta * cosi - np.sqrt(k)) * n)


def sp_frame(
    v_in: ArrayLike,
    normal: ArrayLike,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return unit ``(s, p_in)`` basis vectors for the plane of incidence."""
    v = np.asarray(v_in, dtype=float)
    n = np.asarray(normal, dtype=float)
    cross = np.cross(v, n)
    s = perp(v) if np.linalg.norm(cross) < _NORMAL_INCIDENCE_TOL else normalize(cross)
    p_in = np.cross(v, s)
    return s, p_in


def jones3_mat(
    s: ArrayLike,
    p_in: ArrayLike,
    dir_out: ArrayLike,
    rs: complex,
    rp: complex,
) -> NDArray[np.complex128]:
    """Build the 3x3 field operator ``rs * (s s^T) + rp * (p_out p_in^T)``."""
    p_out = np.cross(dir_out, s)
    return rs * np.outer(s, s) + rp * np.outer(p_out, p_in)


class ConstantIndex:
    """Wavelength-independent refractive index."""

    def __init__(self, value: complex):
        self.value = complex(value)

    def __call__(self, wavelength: float | ArrayLike | None):
        if np.ndim(wavelength) == 0:
            return self.value
        return np.full(np.shape(wavelength), self.value)

    def __repr__(self) -> str:
        return f"ConstantIndex({self.value!r})"


class TabulatedIndex:
    """Complex refractive index interpolated linearly in log-wavelength."""

    def __init__(self, wavelength: ArrayLike, n: ArrayLike, k: ArrayLike):
        order = np.argsort(wavelength)
        self.wavelength = np.asarray(wavelength, dtype=float)[order]
        self.logwl = np.log(self.wavelength)
        self.n = np.asarray(n, dtype=float)[order]
        self.k = np.asarray(k, dtype=float)[order]

    def __call__(self, wavelength: float | ArrayLike | None):
        if wavelength is None:
            raise ValueError("TabulatedIndex requires a wavelength (got None)")
        wl = np.asarray(wavelength, dtype=float)
        lo, hi = self.wavelength[0], self.wavelength[-1]
        if np.any(wl < lo) or np.any(wl > hi):
            raise ValueError(f"Wavelength outside tabulated range [{lo:.3e}, {hi:.3e}] m")
        lw = np.log(wl)
        return np.interp(lw, self.logwl, self.n) + 1j * np.interp(lw, self.logwl, self.k)


def _load_table(
    filename: str,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    with files("aktina").joinpath("data", filename).open() as f:
        wl, n, k = np.loadtxt(f, delimiter=",", skiprows=1, unpack=True)
    return wl, n, k


_MATERIALS: dict[str, Callable] = {}


def register_material(name: str, index: complex | Callable) -> None:
    """Register a named material.

    ``index`` may be a constant (real or complex) or a callable taking
    wavelength in meters and returning a complex refractive index.
    """
    _MATERIALS[name] = index if callable(index) else ConstantIndex(index)


def index_of(name: str) -> Callable:
    """Return the refractive-index callable registered under ``name``."""
    try:
        return _MATERIALS[name]
    except KeyError:
        raise KeyError(f"Unknown material {name!r}; registered: {sorted(_MATERIALS)}") from None


register_material("vacuum", 1.0)
register_material("air", 1.0)
register_material("raw_gold", TabulatedIndex(*_load_table("gold_olmon2012.csv")))


class Interaction(ABC):
    """Surface physics model mapping an ``Incidence`` to zero or more outgoing ``Branch``es."""

    @abstractmethod
    def interact(self, hit: Incidence) -> list[Branch]:
        """Compute outgoing ray branches for ``hit``."""


class Absorber(Interaction):
    """Opaque beam block or sensor surface that terminates the ray."""

    def interact(self, hit: Incidence) -> list[Branch]:
        return []


class Reflector(Interaction):
    """One-sided specular reflector backed by a registered material.

    Rays hitting the front side (``v_in . normal <= 0``) reflect via Fresnel
    coefficients; rays hitting the back side are absorbed.
    """

    def __init__(self, material: str):
        self.material = material
        self.index = index_of(material)

    def interact(self, hit: Incidence) -> list[Branch]:
        dir_in, normal, n1 = hit.v_in, hit.normal, hit.n1
        cos_inc = float(dir_in @ normal)
        if cos_inc > 0.0:
            return []
        alpha = float(np.arccos(np.clip(-cos_inc, 0.0, 1.0)))
        dir_out = reflect(dir_in, normal)
        s, p_in = sp_frame(dir_in, normal)
        n2 = self.index(hit.wavelength)
        rs, rp, *_ = fresnel_coeffs(n1, n2, alpha)
        operator = jones3_mat(s, p_in, dir_out, rs, rp)
        return [Branch(operator, dir_out)]

    def __repr__(self) -> str:
        return f"Reflector({self.material!r})"
