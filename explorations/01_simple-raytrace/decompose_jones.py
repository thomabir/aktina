"""
Decompose an arbitrary 2x2 Jones matrix J into a unitary U and a Hermitian H
via polar decomposition, then extract the parameters of the Mathematica
parametrizations:

    Uni[phi, Gamma, theta, alpha] = e^{i phi} Rot[theta] . diag(e^{i G/2}, e^{-i G/2}) . Rot[-theta] . Rot[alpha]
    Hermit[deltaEta, di]          = k(deltaEta) Rot[beta] . diag(1 - di/2, 1 + di/2) . Rot[-beta]
        with k = sqrt(|1 - deltaEta| / (1 + deltaEta))

Side convention:
    'left'  -> J = U @ H      (U from polar, H = sqrtm(J^dag J))
    'right' -> J = H @ U
"""

import numpy as np
from scipy.linalg import polar


def Rot(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])


# ---------- construction (matches the Mathematica defs) ----------

def Uni(phi, Gamma, theta, alpha):
    D = np.diag([np.exp(1j * Gamma / 2), np.exp(-1j * Gamma / 2)])
    return np.exp(1j * phi) * (Rot(theta) @ D @ Rot(-theta) @ Rot(alpha))


def Hermit(delta_eta, di, beta):
    k = np.sqrt(abs(1 - delta_eta) / (1 + delta_eta))
    D = np.diag([1 - di / 2, 1 + di / 2])
    return k * (Rot(beta) @ D @ Rot(-beta))


# ---------- polar decomposition ----------

def jones_to_polar(J, order="UH"):
    # scipy.polar always returns (unitary, hermitian).
    # side='right' -> J = U @ H ;  side='left' -> J = H @ U
    if order == "UH":
        U, H = polar(J, side="right")     # J = U @ H
    elif order == "HU":
        U, H = polar(J, side="left")      # J = H @ U
    else:
        raise ValueError("order must be 'UH' or 'HU'")
    return U, H


# ---------- unitary parameter extraction ----------

def extract_unitary_params(U):
    # global phase: det(U) = e^{2 i phi}
    phi = 0.5 * np.angle(np.linalg.det(U))
    V = U * np.exp(-1j * phi)          # now in SU(2), V11 = conj(V00)
    re00, im00 = V[0, 0].real, V[0, 0].imag
    re10, im10 = V[1, 0].real, V[1, 0].imag

    alpha = np.arctan2(re10, re00)
    cosG2 = np.hypot(re00, re10)        # |cos(Gamma/2)|
    sinG2 = np.hypot(im00, im10)        # |sin(Gamma/2)|
    Gamma = 2 * np.arctan2(sinG2, cosG2)
    theta = 0.5 * (alpha + np.arctan2(im10, im00))
    return dict(phi=phi, Gamma=Gamma, theta=theta, alpha=alpha,
                axis_defined=sinG2 > 1e-9, rot_defined=cosG2 > 1e-9)


# ---------- hermitian parameter extraction ----------

def extract_hermitian_params(H):
    # how far H is from real-symmetric == strength of circular diattenuation
    circ = abs(H[0, 1].imag)
    Hs = 0.5 * (H + H.conj().T)         # enforce exact Hermitian
    w, vec = np.linalg.eigh(Hs.real)    # eigh on the real-symmetric part
    lam_s, lam_l = w[0], w[1]
    v_s = vec[:, 0]                     # eigenvector of the smaller eigenvalue
    beta = np.arctan2(v_s[1], v_s[0])
    k = 0.5 * (lam_s + lam_l)
    di = (lam_l - lam_s) / k
    delta_eta = (1 - k**2) / (1 + k**2)
    return dict(beta=beta, di=di, delta_eta=delta_eta, k=k,
                circular_diattenuation=circ)


# ---------- round-trip test ----------

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    max_err_u, max_err_h, max_err_j = 0, 0, 0

    for _ in range(2000):
        # ground-truth parameters
        phi = rng.uniform(-np.pi/2, np.pi/2)
        G = rng.uniform(0.05, np.pi - 0.05)
        th = rng.uniform(-np.pi/2, np.pi/2)
        al = rng.uniform(-np.pi/4, np.pi/4)
        be = rng.uniform(-np.pi/2, np.pi/2)
        di = rng.uniform(-1.5, 1.5)
        de = rng.uniform(-0.8, 0.8)

        U = Uni(phi, G, th, al)
        H = Hermit(de, di, be)          # real-symmetric (linear diattenuator)
        J = U @ H                       # order = "UH"

        Up, Hp = jones_to_polar(J, "UH")
        pu = extract_unitary_params(Up)
        ph = extract_hermitian_params(Hp)

        # reconstruct and compare to J directly (params have sign branches,
        # so compare reconstructed matrices, not raw parameters)
        Ur = Uni(pu["phi"], pu["Gamma"], pu["theta"], pu["alpha"])
        Hr = Hermit(ph["delta_eta"], ph["di"], ph["beta"])
        Jr = Ur @ Hr
        max_err_j = max(max_err_j, np.max(np.abs(Jr - J)))
        max_err_u = max(max_err_u, np.max(np.abs(Up @ Hp - J)))

    print(f"max polar reconstruction error  |U.H - J| : {max_err_u:.2e}")
    print(f"max param  reconstruction error |Jr  - J| : {max_err_j:.2e}")

    # demonstrate the failure mode: a Jones matrix with circular diattenuation
    Hc = np.array([[1.2, 0.3j], [-0.3j, 0.8]])      # complex Hermitian PD
    Jc = Uni(0.2, 1.0, 0.4, 0.1) @ Hc
    _, Hpc = jones_to_polar(Jc, "UH")
    phc = extract_hermitian_params(Hpc)
    print(f"\ncircular-diattenuation case: residual = "
          f"{phc['circular_diattenuation']:.3f} "
          f"(non-zero => real-symmetric Hermit form cannot represent H)")