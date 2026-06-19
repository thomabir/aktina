"""Beam-walk a straightened Z onto a detector, reading shear and pointing.

A +x beam is folded to +y by mirror M1, then back to +x by M2, both at a nominal
45-degree angle of incidence, and lands on a detector facing the beam. With the
mirrors nominal the beam arrives centered and on-axis, so shear and pointing are
zero. Each mirror sits on a tip/tilt mount: `tip` rotates it about z (steering
the beam within the xy-plane, into the detector's local u), `tilt` rotates it
about x (steering out of plane, into local v). Perturbing one knob at a time
prints how that adjustment walks the landing spot (shear) and the arrival angle
(pointing) at the detector.
"""
import numpy as np
from aktina import Element, Plane, Ray, Reflector, detector, trace


def tiptilt_mirror(center, normal, tip=0.0, tilt=0.0):
    """A 45-degree gold fold mirror on a tip/tilt mount, pivoting about its center.

    `tip` rotates about the global z-axis, `tilt` about the global x-axis; both in
    radians."""
    m = Element(Plane(center, normal), Reflector("raw_gold"))
    return m.rotate_z(tip, about=center).rotate_x(tilt, about=center)


# Z geometry: M1 folds +x -> +y at (L1, 0), M2 folds +y -> +x at (L1, L2); the
# detector is L3 further downstream, facing the returning +x beam. Its local frame
# is u = +y (in plane), v = +z (out of plane), so shear and pointing read out in
# the same two axes the mirror knobs steer.
L1, L2, L3 = 2.0, 2.0, 2.0
DET = detector(center=(L1 + L3, L2, 0.0), normal=(1, 0, 0), up=(0, 0, 1),
               half_u=2.0, half_v=2.0)


def z_fold(m1=(0.0, 0.0), m2=(0.0, 0.0)):
    """The two-mirror Z plus detector for the given (tip, tilt) of M1 and M2."""
    M1 = tiptilt_mirror((L1, 0.0, 0.0), (-1, 1, 0), *m1)
    M2 = tiptilt_mirror((L1, L2, 0.0), (1, -1, 0), *m2)
    return [M1, M2, DET]


def landing(m1=(0.0, 0.0), m2=(0.0, 0.0)):
    """(shear, pointing) at the detector for the given mirror adjustments."""
    res = trace(Ray(direction=[1, 0, 0], wavelength=1e-6), z_fold(m1, m2))
    return res.shear, res.pointing


mrad = 1e-3
configs = [
    ("nominal",          (0.0, 0.0),  (0.0, 0.0)),
    ("M1 tip  +1 mrad",  (mrad, 0.0), (0.0, 0.0)),
    ("M1 tilt +1 mrad",  (0.0, mrad), (0.0, 0.0)),
    ("M2 tip  +1 mrad",  (0.0, 0.0),  (mrad, 0.0)),
    ("M2 tilt +1 mrad",  (0.0, 0.0),  (0.0, mrad)),
]

print(f"{'config':18}  {'shear (u, v)':>20}  {'pointing (u, v) [mrad]':>26}")
for name, m1, m2 in configs:
    shear, pointing = landing(m1, m2)
    s = f"({shear[0]:+.4f}, {shear[1]:+.4f})"
    p = f"({pointing[0] / mrad:+7.3f}, {pointing[1] / mrad:+7.3f})"
    print(f"{name:18}  {s:>20}  {p:>26}")
