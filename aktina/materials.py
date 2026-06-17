"""
Materials layer: how the field transforms at a surface.
"""

from abc import ABC, abstractmethod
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
    wavelength: float | None = None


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


class Interaction(ABC):
    """Maps an Incidence to outgoing branches; the branch count is the kind:
    0 = the path ends (detector, beam block), 1 = one ray (mirror, refraction),
    2+ = the path splits (beamsplitter, dielectric interface)."""

    @abstractmethod
    def interact(self, hit: Incidence) -> list[Branch]: ...


class Reflector(Interaction):
    """Specular reflection off a material of refractive index `n` (a number, or
    a callable of wavelength for dispersion). M = rs (s s^T) + rp (p_out p_in^T)."""

    def __init__(self, n):
        self.n = n

    def interact(self, hit: Incidence) -> list[Branch]:
        dir_in, normal, n1 = hit.v_in, hit.normal, hit.n1
        alpha = np.arccos(abs(dir_in @ normal))  # angle of incidence
        dir_out = reflect(dir_in, normal)
        s, p_in = sp_frame(dir_in, normal)
        n2 = self.n(hit.wavelength) if callable(self.n) else self.n
        rs, rp, *_ = fresnel_coeffs(n1, n2, alpha)
        M = jones3_mat(s, p_in, dir_out, rs, rp)
        return [Branch(M, dir_out)]
