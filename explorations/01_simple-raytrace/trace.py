"""
jones_raytracer.py

3D field-operator raytracer for a chain of flat reflectors, mirroring
jonesRaytracer.wl. Each surface acts on the full 3D E-field via a rank-2
dyadic operator  M = rs (s s^T) + rp (pout pin^T). The chain is a left-
multiplication of these; 2D Jones frames are applied only at the ends.

Conventions: vectors in lab coordinates, geometric p = k x s, the sign of
rp must match this p convention (negate it if your Fresnel source differs).
"""

import numpy as np
import decompose_jones as dj
import decompose_null as dn


def normalize(v):
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)


def as_fun(x):
    """Number -> constant function; callable -> returned unchanged."""
    return x if callable(x) else (lambda a, _x=x: _x)


def fresnel_coeffs(n2, n1=1.0):
    """Fresnel reflection coeffs (ambient n1 -> material n2, complex ok)
    as functions of incidence angle alpha [rad]. Matches the p = k x s sign."""
    def rs(a):
        ci = np.cos(a)
        ct = np.sqrt(1 - (n1 / n2 * np.sin(a)) ** 2)
        return (n1 * ci - n2 * ct) / (n1 * ci + n2 * ct)

    def rp(a):
        ci = np.cos(a)
        ct = np.sqrt(1 - (n1 / n2 * np.sin(a)) ** 2)
        return (n2 * ci - n1 * ct) / (n2 * ci + n1 * ct)

    return rs, rp


def perp(k):
    """Some unit vector perpendicular to k."""
    ref = np.array([1.0, 0.0, 0.0]) if abs(k[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    return normalize(np.cross(k, ref))


def frame_from_up(k, up=(0.0, 0.0, 1.0)):
    """Orthonormal transverse frame (a, b) for direction k, as a 2x3 array."""
    k = normalize(k)
    up = normalize(np.asarray(up, dtype=float))
    a = perp(k) if abs(k @ up) > 0.99 else normalize(np.cross(k, up))
    b = np.cross(k, a)
    return np.array([a, b])


def reflect_op(kin, elem):
    """elem = (normal, rs, rp). Returns (3x3 complex operator, outgoing dir)."""
    nrm, rsF, rpF = normalize(elem[0]), as_fun(elem[1]), as_fun(elem[2])
    kdn = kin @ nrm
    alpha = np.arccos(abs(kdn))
    kout = kin - 2 * kdn * nrm
    c = np.cross(kin, nrm)
    s = perp(kin) if np.linalg.norm(c) < 1e-9 else normalize(c)
    pin = np.cross(kin, s)
    pout = np.cross(kout, s)
    M = rsF(alpha) * np.outer(s, s) + rpF(alpha) * np.outer(pout, pin)
    return M, kout


def trace_chain(kin0, elements):
    """elements: list of (normal, rs, rp), hit in order."""
    k = normalize(kin0)
    M = np.eye(3, dtype=complex)
    dirs = [k]
    for e in elements:
        mi, k = reflect_op(k, e)
        M = mi @ M
        dirs.append(k)
    return {"M": M, "kin": normalize(kin0), "kout": k, "directions": dirs}


def to_2x2(M, in_frame, out_frame):
    """in_frame, out_frame: 2x3 orthonormal frames. Returns 2x2 Jones.
    J[i, j] = out_frame[i] . M . in_frame[j]."""
    return out_frame @ M @ in_frame.T

# ===================== example =====================
if __name__ == "__main__":
    np.set_printoptions(precision=6, suppress=True)

    n_gold = 0.18 + 3.43j  # placeholder near 633 nm
    rs_au, rp_au = fresnel_coeffs(n_gold)

    kin = np.array([1.0, 0.0, 0.0])
    elements_1 = [
        (np.array([-1., 1., 0.]), rs_au, rp_au),   # mirror 1
        (np.array([1., -1., 0.]), rs_au, rp_au),   # mirror 2
    ]

    alpha = np.radians(3)
    elements_2 = [ # shear beam down
        (np.array([-1., 1., np.sin(-alpha)]), rs_au, rp_au),   # mirror 1
        (np.array([1., -1., np.sin(alpha)]), rs_au, rp_au),   # mirror 2
    ]

    


    res = trace_chain(kin, elements_1)
    M = res["M"]
    in_frame = frame_from_up(res["kin"])
    out_frame = frame_from_up(res["kout"])
    J = to_2x2(M, in_frame, out_frame)

    print("kout      =", res["kout"])
    print("in_frame  =\n", in_frame)
    print("out_frame =\n", out_frame)
    print("\nM (3x3) =\n", M)
    print("\nJ (2x2) =\n", J)


    res_2 = trace_chain(kin, elements_2)
    M2 = res_2["M"]
    in_frame2 = frame_from_up(res_2["kin"])
    out_frame2 = frame_from_up(res_2["kout"])
    J2 = to_2x2(M2, in_frame2, out_frame2)

    print("\n\nSheared beam:")
    print("kout      =", res_2["kout"])
    print("in_frame  =\n", in_frame2)
    print("out_frame =\n", out_frame2)  
    print("\nM (3x3) =\n", M2)
    print("\nJ (2x2) =\n", J2)

    # for both results, print decompositions
    U1, H1 = dj.jones_to_polar(J, "UH")
    pu1 = dj.extract_unitary_params(U1)
    ph1 = dj.extract_hermitian_params(H1)

    U2, H2 = dj.jones_to_polar(J2, "UH")
    pu2 = dj.extract_unitary_params(U2)
    ph2 = dj.extract_hermitian_params(H2)

    print("\n\nDecompositions:")
    print(f"\nphi: {pu1['phi']}, -> {pu2['phi']} (diff = {pu2['phi'] - pu1['phi']})")
    print(f"Gamma: {pu1['Gamma']}, -> {pu2['Gamma']} (diff = {pu2['Gamma'] - pu1['Gamma']})")
    # print(f"theta: {pu1['theta']}, -> {pu2['theta']} (diff = {pu2['theta'] - pu1['theta']})")
    print(f"alpha: {pu1['alpha']}, -> {pu2['alpha']} (diff = {pu2['alpha'] - pu1['alpha']})")

    print(f"\ndelta_eta: {ph1['delta_eta']}, -> {ph2['delta_eta']} (diff = {ph2['delta_eta'] - ph1['delta_eta']})")
    print(f"di: {ph1['di']}, -> {ph2['di']} (diff = {ph2['di'] - ph1['di']})")
    # print(f"beta: {ph1['beta']}, -> {ph2['beta']} (diff = {ph2['beta'] - ph1['beta']})")

    # null decomposition: x-polarized input
    E0x = np.array([1.0, 1.0])
    E1 = J @ E0x
    E2 = J2 @ E0x
    print("\n\nE1 (x-pol input) =", E1)
    print("E2 (x-pol input) =", E2)
    null_terms = dn.extract_error_terms(E1, E2)
    print("\n\nNull decomposition (x-pol input):")
    print(f"delta_phi: {null_terms['delta_phi']}")
    print(f"delta_phi_xy: {null_terms['delta_phi_xy']}")
    print(f"delta_i: {null_terms['delta_i']}")
    print(f"delta_i_xy: {null_terms['delta_i_xy']}")
    print(f"null_depth: {null_terms['null_depth']}")