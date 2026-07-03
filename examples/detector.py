"""Beam-walk a straightened Z onto a detector, reading shear and pointing.

A +z beam is folded to +x by mirror M1, then back to +z by the parallel mirror
M2, both at a nominal 45-degree angle of incidence, and lands on a detector
facing the beam. With the mirrors nominal the beam arrives centered and on-axis,
so shear and pointing are zero. Each mirror sits on a tip/tilt mount whose two
knobs rotate it about the mirror's own in-plane axes, `rotate_u` and `rotate_v`,
which is why a 45-degree mirror must be adjusted in its local frame rather than
the lab's. The adjustments walk the landing spot (shear) and the arrival angle
(pointing), both read out at the detector.
"""
import numpy as np
from aktina import Ray, mirror, detector, trace
from aktina.vis import show


def tiptilt_mirror(center, tip=0.0, tilt=0.0):
    """A gold fold mirror on a tip/tilt mount, spawned facing +z at `center`.

    `tip` rotates about the mirror's own u-axis and `tilt` about its v-axis
    (`rotate_u`/`rotate_v`), pivoting at its center, so a mirror already tilted to
    45 degrees still tips and tilts about its own face. All radians."""
    return mirror(center=center).rotate_u(tip).rotate_v(tilt)

L1, L2, L3 = 2.0, 2.0, 2.0


def z_fold(m1=(0.0, 0.0), m2=(0.0, 0.0)):
    """The two-mirror Z plus detector for the given (tip, tilt) of M1 and M2.

    Each mirror is set to its nominal 45-degree fold with a local `rotate_v`, on
    top of the mount's (tip, tilt) knobs."""
    M1 = tiptilt_mirror((0.0, 0.0, L1), *m1).rotate_v(3 * np.pi / 4)
    M2 = tiptilt_mirror((L2, 0.0, L1), *m2).rotate_v(-np.pi / 4)
    DET = detector(center=(L2, 0.0, L1 + L3), half_u=2.0, half_v=2.0)
    return [M1, M2, DET]


mrad = 1e-3
elements = z_fold(m1=(10 * mrad, 20 * mrad), m2=(0 * mrad, 0 * mrad))
result = trace(Ray(direction=[0, 0, 1], wavelength=1e-6), elements)

print("shear (u, v)         :", np.round(result.shear, 6))
print("pointing (u, v) [mrad]:", np.round(result.pointing / mrad, 4))

# Linear input field transverse to the +z start (vertical, along world up +y).
e_in = np.array([0.0, 1.0, 0.0])
show(result, elements, e_in=e_in)
