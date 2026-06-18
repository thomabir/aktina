"""Trace a ray through two gold mirrors and open the 3D viewer."""
import numpy as np
from aktina import Element, Ray, Rectangle, Reflector, trace
from aktina.vis import show


def gold_rectangle(center, normal, u, half=0.7):
    """A square gold mirror centered at `center`, facing `normal`."""
    return Element(Rectangle(center, normal, u, half, half), Reflector("raw_gold"))


# +x ray folded up to +z, then to +y, by two 45-degree gold mirrors.
elements = [
    gold_rectangle((2.0, 0.0, 0.0), [-1, 0, 1], u=[0, 1, 0]),
    gold_rectangle((2.0, 0.0, 2.0), [0, 1, -1], u=[1, 0, 0]),
]
result = trace(Ray(direction=[1, 0, 0], wavelength=1e-6), elements)

# Input field transverse to the +x start; circular here, drawn as polarization
# ellipses along the path. Set e_in = None to hide polarization.
e_in = np.array([0.0, 1.0, 1.0j]) / np.sqrt(2.0)

show(result, elements, e_in=e_in)
