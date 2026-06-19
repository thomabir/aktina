"""Beam-walk a straightened Z onto a detector, reading shear and pointing.

A +z beam is folded to +x by mirror M1, then back to +z by the parallel mirror
M2, both at a nominal 45-degree angle of incidence, and lands on a detector
facing the beam. With the mirrors nominal the beam arrives centered and on-axis,
so shear and pointing are zero. Each mirror sits on a tip/tilt mount whose two
knobs rotate it about the mirror's own in-plane axes, which is why a 45-degree
mirror must be adjusted in its local frame rather than the lab's. The adjustments
walk the landing spot (shear) and the arrival angle (pointing), both read out at
the detector.
"""
import numpy as np
from aktina import Ray, mirror, detector, trace
from aktina.vis import show


def tiptilt_mirror(center, angles, tip=0.0, tilt=0.0):
    """A 45-degree gold fold mirror on a tip/tilt mount, pivoting about its center.

    `angles=(rotx, roty, rotz)` set the nominal orientation; `tip` and `tilt` then
    rotate about the mirror's own in-plane axes (its surface frame), not the lab
    axes, so a tilted mirror still tips and tilts about its own face. All radians."""
    m = mirror(angles=angles, center=center)
    return m.tip(tip).tilt(tilt)


# A 45-degree mirror is the canonical +z-facing mirror rotated -45 deg about y;
# its normal is then (-1, 0, 1)/sqrt2, which folds +z -> +x. The two mirrors are
# parallel, so the same orientation folds M2's +x back to +z.
FOLD = (0.0, -np.pi / 4, 0.0)
L1, L2, L3 = 2.0, 2.0, 2.0


def z_fold(m1=(0.0, 0.0), m2=(0.0, 0.0)):
    """The two-mirror Z plus detector for the given (tip, tilt) of M1 and M2."""
    M1 = tiptilt_mirror((0.0, 0.0, L1), FOLD, *m1)
    M2 = tiptilt_mirror((L2, 0.0, L1), FOLD, *m2)
    DET = detector(center=(L2, 0.0, L1 + L3), half_u=2.0, half_v=2.0)
    return [M1, M2, DET]


mrad = 1e-3
elements = z_fold(m1=(8 * mrad, 4 * mrad), m2=(-3 * mrad, 6 * mrad))
result = trace(Ray(direction=[0, 0, 1], wavelength=1e-6), elements)

print("shear (u, v)         :", np.round(result.shear, 6))
print("pointing (u, v) [mrad]:", np.round(result.pointing / mrad, 4))

# Linear input field transverse to the +z start (vertical, along world up +y).
e_in = np.array([0.0, 1.0, 0.0])
show(result, elements, e_in=e_in)
