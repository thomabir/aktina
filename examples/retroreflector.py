"""A roof retroreflector built as a compound, rolled about its optical axis.

The roof is two gold mirrors whose surface normals are perpendicular and both
lie in the z=0 plane, meeting at a ridge along z. A ray travelling +x strikes
one mirror, then the other, and leaves antiparallel (-x). Because the ridge is
perpendicular to the incoming ray, that retroreflection survives any roll of the
whole assembly about the x-axis, which this example demonstrates by nesting the
roof inside an outer compound and rolling that as one body.
"""
import numpy as np
from aktina import Compound, Element, Ray, Rectangle, Reflector, Transform, trace
from aktina.vis import show


def gold_mirror(center, normal, half_ridge=0.6, half_slope=0.7):
    """A rectangular gold mirror lying in a plane through the z-ridge."""
    surface = Rectangle(center, normal, u=(0, 0, 1), half_u=half_ridge, half_v=half_slope)
    return Element(surface, Reflector("raw_gold"))


def roof_retroreflector():
    """Two perpendicular mirrors forming a roof, ridge along z at x=2."""
    a = gold_mirror((1.65, 0.35, 0.0), normal=(-1, -1, 0))   # plane x + y = 2
    b = gold_mirror((1.65, -0.35, 0.0), normal=(-1, 1, 0))   # plane x - y = 2
    return Compound([a, b])


# Roll the whole assembly about the optical (x) axis. Nesting the roof in an
# outer compound shows that compounds compose: the roll reaches every mirror.
roll = Transform.rotation((1, 0, 0), np.deg2rad(35.0))
assembly = Compound([roof_retroreflector()]).transformed(roll)

# Launch the ray from the rolled-in offset so it enters the tilted V; the roll
# fixes the x-axis, so the exit direction is -x regardless of the roll angle.
start = roll.point((0.0, 0.3, 0.0))
result = trace(Ray(direction=[1, 0, 0], origin=start, wavelength=1e-6), assembly)
print("k_in :", np.round(result.kin, 6))
print("k_out:", np.round(result.kout, 6))

e_in = np.array([0.0, 1.0, 0.0]) / np.sqrt(2.0)

show(result, assembly, e_in=e_in)
