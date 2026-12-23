"""Two-mirror steering setup terminating on a detector measuring shear and pointing."""

import numpy as np

from aktina import Disk, Element, Ray, Reflector, detector, trace
from aktina.vis import show

DEG = np.pi / 180.0


def gold_mirror(center, diameter=1.0):
    return Element.facing(Disk(diameter), Reflector("raw_gold"), center=center)


L1, L2, L3 = 2.0, 2.0, 2.0

# Mirror tip/tilt adjustments
M1_NOD, M1_YAW = 0.0 * DEG, 1.0 * DEG
M2_NOD, M2_YAW = 0.0 * DEG, 0.0 * DEG

m1 = gold_mirror((0.0, 0.0, L1)).rotate_v(3 * np.pi / 4).rotate_u(M1_NOD).rotate_v(M1_YAW)
m2 = gold_mirror((L2, 0.0, L1)).rotate_v(-np.pi / 4).rotate_u(M2_NOD).rotate_v(M2_YAW)
det = detector(center=(L2, 0.0, L1 + L3), width=4.0, height=4.0)

elements = [m1, m2, det]
result = trace(Ray(direction=[0, 0, 1], wavelength=1e-6), elements)

print("shear (u, v)         :", np.round(result.shear, 6))
print("pointing (u, v) (deg):", np.round(result.pointing / DEG, 6))
for i, element in enumerate(elements[:-1], start=1):
    print(f"Mirror {i} normal:", np.round(element.normal, 6))

e_in = np.array([0.0, 1.0, 0.0])  # vertical linear polarization
show(result, elements, e_in=e_in)
