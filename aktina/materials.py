"""
Materials layer: how the field transforms at a surface.
"""

from abc import ABC, abstractmethod
from collections.abc import Callable
from importlib.resources import files
from typing import NamedTuple

import numpy as np

from .geometry import normalize, perp


def fresnel_coeffs(n1, n2, alpha):
    """Fresnel coefficients at n1 -> n2 interface with angle of incidence alpha.

    n1, n2 may be complex."""
    ci = np.cos(alpha)
    ct = np.sqrt(1 - (n1 / n2 * np.sin(alpha)) ** 2)
    rs = (n1 * ci - n2 * ct) / (n1 * ci + n2 * ct)
    ts = (2 * n1 * ci) / (n1 * ci + n2 * ct)
    rp = (n2 * ci - n1 * ct) / (n2 * ci + n1 * ct)
    tp = (2 * n1 * ci) / (n2 * ci + n1 * ct)
    return rs, rp, ts, tp


class Incidence(NamedTuple):
    """Local geometry and state where a ray meets a surface.

    v_in and normal assumed unit vectors.
    n1 is the refractive index of the medium the ray is coming from.
    """

    v_in: np.ndarray  # incident unit direction
    normal: np.ndarray  # surface unit normal
    point: np.ndarray  # hit point in lab coordinates
    n1: complex = 1.0  # refractive index of the incident medium
    wavelength: float | None = None  # in meters (SI)


class Branch(NamedTuple):
    operator: np.ndarray  # 3x3 complex field operator
    direction: np.ndarray  # outgoing unit direction
    refractive_index: complex | None = None  # medium entered; None = unchanged


def reflect(v_in, normal):
    return v_in - 2 * (v_in @ normal) * normal


def refract(v_in, normal, n1, n2):
    n = normal if v_in @ normal < 0 else -normal  # face the normal into the ray
    cosi = -(v_in @ n)
    eta = n1 / n2
    k = 1 - eta**2 * (1 - cosi**2)
    if k < 0:
        return None
    return normalize(eta * v_in + (eta * cosi - np.sqrt(k)) * n)


def sp_frame(v_in, normal):
    c = np.cross(v_in, normal)
    s = perp(v_in) if np.linalg.norm(c) < 1e-9 else normalize(c)
    p_in = np.cross(v_in, s)
    return s, p_in


def jones3_mat(s, p_in, dir_out, rs, rp):
    p_out = np.cross(dir_out, s)
    return rs * np.outer(s, s) + rp * np.outer(p_out, p_in)


# --- materials: refractive index as a function of wavelength (meters) ---
#
# A material maps wavelength in meters to a complex refractive index. Materials
# are callable objects (not closures) built once at registration, so the trace
# hot path only reads instance attributes. Refer to a material by its registered
# name; register custom ones with register_material before tracing.


class ConstantIndex:
    """Wavelength-independent index (vacuum, air, or a user constant)."""

    def __init__(self, value):
        self.value = complex(value)

    def __call__(self, wavelength):
        if np.ndim(wavelength) == 0:
            return self.value
        return np.full(np.shape(wavelength), self.value)


class TabulatedIndex:
    """Complex index interpolated from a tabulated n, k dataset.

    Interpolation is linear in log-wavelength, robust across the decade-wide span
    of metal data. Wavelengths outside the table raise rather than extrapolate."""

    def __init__(self, wavelength, n, k):
        order = np.argsort(wavelength)
        self.wavelength = np.asarray(wavelength, dtype=float)[order]
        self.logwl = np.log(self.wavelength)
        self.n = np.asarray(n, dtype=float)[order]
        self.k = np.asarray(k, dtype=float)[order]

    def __call__(self, wavelength):
        if wavelength is None:
            raise ValueError("tabulated index requires a wavelength (got None)")
        wl = np.asarray(wavelength, dtype=float)
        lo, hi = self.wavelength[0], self.wavelength[-1]
        if np.any(wl < lo) or np.any(wl > hi):
            raise ValueError(f"wavelength outside tabulated range [{lo:.3e}, {hi:.3e}] m")
        lw = np.log(wl)
        return np.interp(lw, self.logwl, self.n) + 1j * np.interp(lw, self.logwl, self.k)


def _load_table(filename):
    """Read a shipped `wavelength_m,n,k` table from aktina/data."""
    with files("aktina").joinpath("data", filename).open() as f:
        wl, n, k = np.loadtxt(f, delimiter=",", skiprows=1, unpack=True)
    return wl, n, k


_MATERIALS: dict[str, Callable] = {}


def register_material(name, index):
    """Register a material under `name`. `index` is a callable wavelength(m)->complex
    refractive index, or a constant (wrapped as a ConstantIndex)."""
    _MATERIALS[name] = index if callable(index) else ConstantIndex(index)


def index_of(name):
    """The refractive-index function registered under `name`."""
    try:
        return _MATERIALS[name]
    except KeyError:
        raise KeyError(f"unknown material {name!r}; registered: {sorted(_MATERIALS)}") from None


register_material("vacuum", 1.0)
register_material("air", 1.0)
register_material("raw_gold", TabulatedIndex(*_load_table("gold_olmon2012.csv")))


class Interaction(ABC):
    """Maps an Incidence to outgoing branches; the branch count is the kind:
    0 = the path ends (detector, beam block), 1 = one ray (mirror, refraction),
    2+ = the path splits (beamsplitter, dielectric interface)."""

    @abstractmethod
    def interact(self, hit: Incidence) -> list[Branch]: ...


class Absorber(Interaction):
    """Terminates the path: emits no branches, ending the beam.

    The 0-branch interaction behind a detector sensor or a beam block."""

    def interact(self, hit: Incidence) -> list[Branch]:
        return []


class Reflector(Interaction):
    """Specular reflection off a registered material (referred to by name).
    M = rs (s s^T) + rp (p_out p_in^T).

    One-sided: it reflects only on the front (the side its normal faces, where the
    incident ray opposes the normal). A ray reaching the back hits opaque substrate,
    so it returns no branch and the path ends there, like a beam block."""

    def __init__(self, material: str):
        self.index = index_of(material)

    def interact(self, hit: Incidence) -> list[Branch]:
        dir_in, normal, n1 = hit.v_in, hit.normal, hit.n1
        cos_inc = dir_in @ normal
        if cos_inc > 0:  # back side (normal points downstream): opaque substrate, no reflection
            return []
        alpha = np.arccos(-cos_inc)  # angle of incidence
        dir_out = reflect(dir_in, normal)
        s, p_in = sp_frame(dir_in, normal)
        n2 = self.index(hit.wavelength)
        rs, rp, *_ = fresnel_coeffs(n1, n2, alpha)
        M = jones3_mat(s, p_in, dir_out, rs, rp)
        return [Branch(M, dir_out)]
