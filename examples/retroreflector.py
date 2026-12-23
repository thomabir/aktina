"""Roof retroreflector built as a Compound and rolled about its optical axis."""

import numpy as np

from aktina import Compound, Element, Point, Ray, Rectangle, Reflector, trace
from aktina.vis import show


def gold_mirror(center, width=1.0, height=1.0):
    return Element.facing(Rectangle(width, height), Reflector("raw_gold"), center=center)


def retroreflector(width=1.0, height=1.0):
    """Build a two-mirror roof retroreflector centered at z = 2."""
    half_x = (width / 2.0) * np.cos(np.pi / 4.0)
    a = gold_mirror((half_x, 0.0, 2.0), width=width, height=height).rotate_v(-3 * np.pi / 4)
    b = gold_mirror((-half_x, 0.0, 2.0), width=width, height=height).rotate_v(3 * np.pi / 4)
    return Compound([a, b])


assembly = retroreflector(width=1.4, height=1.2).rotate_n(np.deg2rad(20))

start = Point(0.5, 0.0, 0.0)
result = trace(Ray(direction=[0, 0, 1], origin=start, wavelength=1e-6), assembly)
print("k_in :", np.round(result.kin, 6))
print("k_out:", np.round(result.kout, 6))

e_in = np.array([1.0, 1.0j, 0.0]) / np.sqrt(2.0)  # circular polarization
show(result, assembly, e_in=e_in)
