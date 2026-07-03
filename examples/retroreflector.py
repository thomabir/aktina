"""A roof retroreflector built as a compound, rolled about its optical axis.

The roof is two gold mirrors whose surface normals are perpendicular and both
lie in the y-z plane, symmetric about the optical axis, meeting at a ridge along
x. A ray travelling +z strikes one mirror, then the other, and leaves antiparallel
(-z). Because the ridge is perpendicular to the incoming ray, that retroreflection
survives any roll of the whole assembly about the z-axis, which this example
demonstrates by rolling the two-mirror compound as one body with a global
`rotate_z`.
"""
import numpy as np
from aktina import Compound, Element, Point, Ray, Rectangle, Reflector, trace
from aktina.vis import show


def gold_mirror(center, tilt, half_ridge=0.6, half_slope=0.7):
    """A rectangular gold mirror at `center`, spawned facing +z then tilted about
    its own u-axis (the ridge edge, along x) by `tilt` [rad]."""
    surface = Rectangle(center, half_u=half_ridge, half_v=half_slope).rotate_u(tilt)
    return Element(surface, Reflector("raw_gold"))


def roof_retroreflector():
    """Two perpendicular mirrors forming a roof, ridge along x through (0, 0, 1.505).

    Spawned facing +z, a local `rotate_u` of +135 deg tilts one to face (0, -1, -1)
    and -135 deg tilts the other to face (0, 1, -1). The two are perpendicular, each
    at 45 deg to the beam. `s` offsets each center so its inner edge sits on the
    ridge."""
    s = 0.495   # half_slope * cos(45 deg)
    a = gold_mirror((0.0,  s, 1.505),  3 * np.pi / 4)
    b = gold_mirror((0.0, -s, 1.505), -3 * np.pi / 4)
    return Compound([a, b])


# The ridge is perpendicular to the +z beam, so retroreflection survives any roll
# of the assembly about the optical (z) axis. A global rotate_z rolls the whole
# compound as one body about the lab z-axis; the exit stays -z.
angle = np.deg2rad(20.0)
assembly = roof_retroreflector().rotate_z(angle)

start = Point(0.0, 0.3, 0.0)
result = trace(Ray(direction=[0, 0, 1], origin=start, wavelength=1e-6), assembly)
print("k_in :", np.round(result.kin, 6))
print("k_out:", np.round(result.kout, 6))

e_in = np.array([0.0, 1.0, 0.0])

show(result, assembly, e_in=e_in)
