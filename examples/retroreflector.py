"""A roof retroreflector built as a compound, rolled about its optical axis.

The roof is two gold mirrors whose surface normals are perpendicular and both
lie in the z=0 plane, meeting at a ridge along z. A ray travelling +x strikes
one mirror, then the other, and leaves antiparallel (-x). Because the ridge is
perpendicular to the incoming ray, that retroreflection survives any roll of the
whole assembly about the x-axis, which this example demonstrates by moving and
rolling the two-mirror compound as one body via the fluent transform shorthands.
"""
import numpy as np
from aktina import Compound, Element, Point, Ray, Rectangle, Reflector, trace
from aktina.vis import show


def gold_mirror(center, normal, half_ridge=0.6, half_slope=0.7):
    """A rectangular gold mirror lying in a plane through the z-ridge."""
    surface = Rectangle(center, normal, u=(0, 0, 1), half_u=half_ridge, half_v=half_slope)
    return Element(surface, Reflector("raw_gold"))


def roof_retroreflector():
    """Two perpendicular mirrors forming a roof, ridge along z through the origin."""
    a = gold_mirror((-0.35, 0.35, 0.0), normal=(-1, -1, 0))   # plane x + y = 0
    b = gold_mirror((-0.35, -0.35, 0.0), normal=(-1, 1, 0))   # plane x - y = 0
    return Compound([a, b])


# The roof is authored with its ridge through the origin, so rolling it about the
# optical (x) axis is a plain origin rotation; then move_by places it at x=2. This
# is the idiom: orient at the origin first, position second.
angle = np.deg2rad(35.0)
assembly = roof_retroreflector().rotate_x(angle).move_by(2, 0, 0)

# Launch from the rolled-in offset so the ray enters the tilted V; the roll fixes
# the x-axis, so the exit direction is -x for any roll angle. The launch point
# rolls itself, the same verb the assembly uses.
start = Point(0.0, 0.3, 0.0).rotate_x(angle)
result = trace(Ray(direction=[1, 0, 0], origin=start, wavelength=1e-6), assembly)
print("k_in :", np.round(result.kin, 6))
print("k_out:", np.round(result.kout, 6))

e_in = np.array([0.0, 1.0, 0.0]) / np.sqrt(2.0)

show(result, assembly, e_in=e_in)
