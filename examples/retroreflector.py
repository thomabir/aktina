"""A roof retroreflector built as a compound, rolled about its optical axis.

The roof is two gold mirrors whose surface normals are perpendicular and both
lie in the y-z plane, symmetric about the optical axis, meeting at a ridge along
x. A ray travelling +z strikes one mirror, then the other, and leaves antiparallel
(-z). Because the ridge is perpendicular to the incoming ray, that retroreflection
survives any roll of the whole assembly about the z-axis, which this example
demonstrates by rolling the two-mirror compound as one body via the fluent
transform shorthands.
"""
import numpy as np
from aktina import Compound, Element, Point, Ray, Rectangle, Reflector, trace
from aktina.vis import show


def gold_mirror(center, angles, half_ridge=0.6, half_slope=0.7):
    """A rectangular gold mirror oriented by Euler `angles` [rad], ridge edge along x."""
    surface = Rectangle(center, angles, half_u=half_ridge, half_v=half_slope)
    return Element(surface, Reflector("raw_gold"))


def roof_retroreflector():
    """Two perpendicular mirrors forming a roof, ridge along x through (0, 0, 2).

    The +z-facing mirror tilted +135 deg about x faces (0, -1, -1); tilted -135 deg
    it faces (0, 1, -1). The two are perpendicular, each at 45 deg to the beam.
    `s` offsets each center so its inner edge sits on the ridge."""
    s = 0.495   # half_slope * cos(45 deg)
    a = gold_mirror((0.0,  s, 1.505), angles=(3 * np.pi / 4, 0.0, 0.0))
    b = gold_mirror((0.0, -s, 1.505), angles=(-3 * np.pi / 4, 0.0, 0.0))
    return Compound([a, b])


# The ridge is perpendicular to the +z beam, so retroreflection survives any roll
# of the assembly about the optical (z) axis. Roll the assembly and the matching
# launch offset by the same angle to show the exit stays -z.
angle = np.deg2rad(35.0)
assembly = roof_retroreflector().rotate_z(angle)

start = Point(0.0, 0.3, 0.0).rotate_z(angle)
result = trace(Ray(direction=[0, 0, 1], origin=start, wavelength=1e-6), assembly)
print("k_in :", np.round(result.kin, 6))
print("k_out:", np.round(result.kout, 6))

e_in = np.array([0.0, 1.0, 0.0])

show(result, assembly, e_in=e_in)
