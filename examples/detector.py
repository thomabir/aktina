import numpy as np
from aktina import Element, Point, Ray, Disk, Reflector, trace, detector
from aktina.vis import show

def gold_mirror(center, diameter=1):
    return Element(Disk(center, diameter), Reflector("raw_gold"))

L1, L2, L3 = 2.0, 2.0, 2.0

DEG = np.pi / 180.0

# tip/tilt commands
M1_NOD, M1_YAW = 0 * DEG, 1 * DEG
M2_YAW, M2_NOD = 0 * DEG, 0 * DEG

# mirrors in nominal positions
M1 = gold_mirror((0.0, 0.0, L1)).rotate_v(3 * np.pi / 4)
M2 = gold_mirror((L2, 0.0, L1)).rotate_v(-np.pi / 4)

# adjust the mirrors
M1 = M1.rotate_u(M1_NOD).rotate_v(M1_YAW)
M2 = M2.rotate_u(M2_NOD).rotate_v(M2_YAW)

# detector to record shear and pointing
DET = detector(center=(L2, 0.0, L1 + L3), width=4.0, height=4.0)

elements = [M1, M2, DET]

result = trace(Ray(direction=[0, 0, 1], wavelength=1e-6), elements)

print("shear (u, v)         :", result.shear, 6)
print("pointing (u, v) (deg):", result.pointing / DEG)

# print normal vectors of all mirrors
for i, element in enumerate(elements[:-1]):
    print(f"Mirror {i+1} normal:", element.surface.normal)

# Linear input field transverse to the +z start (vertical, along world up +y).
e_in = np.array([0.0, 1.0, 0.0])
show(result, elements, e_in=e_in)
