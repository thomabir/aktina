"""Trace a ray through a two-mirror periscope and open the 3D viewer."""
import numpy as np
from aktina import Element, Ray, Rectangle, Reflector, trace
from aktina.vis import show


def gold_square(center, angles, half=0.7):
    """A square gold mirror centered at `center`, oriented by Euler `angles` [rad]."""
    return Element(Rectangle(center, angles, half, half), Reflector("raw_gold"))


# +z beam folded up to +y by M1, then back to +z by M2: a periscope that raises
# the beam by H. Each mirror faces the beam it receives (front side); M1 is the
# canonical mirror tilted -135 deg about x, M2 +45 deg.
H = 2.0
elements = [
    gold_square((0.0, 0.0, 2.0), (-3 * np.pi / 4, 0.0, 0.0)),  # +z -> +y
    gold_square((0.0, H, 2.0), (np.pi / 4, 0.0, 0.0)),         # +y -> +z
]
result = trace(Ray(direction=[0, 0, 1], wavelength=1e-6), elements)

# Circular input field transverse to the +z start, drawn as polarization ellipses
# along the path. Set e_in = None to hide polarization.
e_in = np.array([1.0, 1.0j, 0.0]) / np.sqrt(2.0)

show(result, elements, e_in=e_in)
