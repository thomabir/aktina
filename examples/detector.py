"""Beam-walk a straightened Z onto a detector, reading shear and pointing.

A +x beam is folded to +y by mirror M1, then back to +x by M2, both at a nominal
45-degree angle of incidence, and lands on a detector facing the beam. With the
mirrors nominal the beam arrives centered and on-axis, so shear and pointing are
zero. Each mirror sits on a tip/tilt mount whose two knobs rotate it about the
mirror's own in-plane axes, which is why a 45-degree mirror must be adjusted in
its local frame rather than the lab's. The adjustments walk the landing spot
(shear) and the arrival angle (pointing), both read out at the detector.
"""
import numpy as np
from aktina import Element, Ray, Rectangle, Reflector, detector, trace
from aktina.vis import show


def tiptilt_mirror(center, normal, tip=0.0, tilt=0.0, half=0.7):
    """A 45-degree gold fold mirror on a tip/tilt mount, pivoting about its center.

    `tip` and `tilt` rotate about the mirror's own in-plane axes (its surface
    frame: x along the +z edge, y across the face), not the lab axes, so a tilted
    mirror still tips and tilts about its own face. Both in radians."""
    m = Element(Rectangle(center, normal, u=(0, 0, 1), half_u=half, half_v=half),
                Reflector("raw_gold"))
    return m.tip(tip).tilt(tilt)


L1, L2, L3 = 2.0, 2.0, 2.0



def z_fold(m1=(0.0, 0.0), m2=(0.0, 0.0)):
    """The two-mirror Z plus detector for the given (tip, tilt) of M1 and M2."""
    M1 = tiptilt_mirror((L1, 0.0, 0.0), (-1, 1, 0), *m1)
    M2 = tiptilt_mirror((L1, L2, 0.0), (1, -1, 0), *m2)
    DET = detector(center=(L1 + L3, L2, 0.0), normal=(1, 0, 0), up=(0, 0, 1),
               half_u=2.0, half_v=2.0)
    return [M1, M2, DET]


mrad = 1e-3
elements = z_fold(m1=(0 * mrad, 50 * mrad), m2=(0 * mrad, 50 * mrad))
result = trace(Ray(direction=[1, 0, 0], wavelength=1e-6), elements)

print("shear (u, v)         :", np.round(result.shear, 6))
print("pointing (u, v) [mrad]:", np.round(result.pointing / mrad, 4))

# Linear input field transverse to the +x start, drawn along the path.
e_in = np.array([0.0, 1.0, 1.0])
show(result, elements, e_in=e_in)
