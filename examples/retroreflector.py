"""A roof retroreflector built as a compound, rolled about its optical axis.
"""
import numpy as np
from aktina import Compound, Element, Point, Ray, Rectangle, Reflector, trace
from aktina.vis import show


def gold_mirror(center, width=1.0, height=1.0):
    return Element.facing(Rectangle(width, height), Reflector("raw_gold"), center=center)

def retroreflector(width=1.0, height=1.0):
    """A roof retroreflector built as a compound of two gold mirrors."""
    s = (width/2) * np.cos(np.pi/4)  # half the mirror width projected onto y
    a = gold_mirror((s, 0, 2), width=width, height=height).rotate_v(-3 * np.pi / 4)
    b = gold_mirror((-s, 0, 2), width=width, height=height).rotate_v(+3 * np.pi / 4)
    return Compound([a, b])

width = 1.4
height = 1.2
angle = np.deg2rad(20)


# Assemble the retroreflector from two mirrors, in a roof configuration
assembly = retroreflector(width=width, height=height).rotate_n(angle)  # roll the whole compound about its optical axis

start = Point(0.5, 0, 0)
result = trace(Ray(direction=[0, 0, 1], origin=start, wavelength=1e-6), assembly)
print("k_in :", np.round(result.kin, 6))
print("k_out:", np.round(result.kout, 6))

# input field
# e_in = np.array([0, 1, 0]) # linear
e_in = np.array([1, 1j, 0]) / np.sqrt(2.0) # circular

show(result, assembly, e_in=e_in)
