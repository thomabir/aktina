"""Trace a ray through a two-mirror periscope and open the 3D viewer."""

import numpy as np

from aktina import Element, Ray, Rectangle, Reflector, trace
from aktina.vis import show


def gold_square(center, size=1.4):
    return Element.facing(Rectangle(size, size), Reflector("raw_gold"), center=center)


elements = [
    gold_square((0.0, 0.0, 2.0)).rotate_u(-3 * np.pi / 4),
    gold_square((0.0, 2.0, 2.0)).rotate_u(np.pi / 4).rotate_y(np.pi / 2),
]
result = trace(Ray(direction=[0, 0, 1], wavelength=1e-6), elements)

e_in = np.array([1.0, 1.0j, 0.0]) / np.sqrt(2.0)  # circular polarization
show(result, elements, e_in=e_in)
