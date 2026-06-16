import numpy as np

def extract_error_terms(E1, E2):
    phi_1_x = np.angle(E1[0])
    print("phi_1_x =", phi_1_x)
    phi_1_y = np.angle(E1[1])
    print("phi_1_y =", phi_1_y)
    phi_2_x = np.angle(E2[0])
    print("phi_2_x =", phi_2_x)
    phi_2_y = np.angle(E2[1])
    print("phi_2_y =", phi_2_y)
    delta_phi_x = phi_2_x - phi_1_x
    delta_phi_y = phi_2_y - phi_1_y
    delta_phi = (delta_phi_x + delta_phi_y) / 2
    delta_phi_xy = delta_phi_x - delta_phi_y

    i_1_x = np.abs(E1[0])**2
    print("i_1_x =", i_1_x)
    i_1_y = np.abs(E1[1])**2
    print("i_1_y =", i_1_y)
    i_2_x = np.abs(E2[0])**2
    print("i_2_x =", i_2_x)
    i_2_y = np.abs(E2[1])**2
    print("i_2_y =", i_2_y)
    delta_i_x = (i_2_x - i_1_x) / (i_2_x + i_1_x)
    delta_i_y = (i_2_y - i_1_y) / (i_2_y + i_1_y)
    delta_i = (delta_i_x + delta_i_y) / 2
    delta_i_xy = delta_i_x - delta_i_y

    null_depth = 1/4 * (delta_phi**2 + delta_i**2 + 1/4 * delta_phi_xy**2 + 1/4 * delta_i_xy**2)

    return {
        "delta_phi": delta_phi,
        "delta_phi_xy": delta_phi_xy,
        "delta_i": delta_i,
        "delta_i_xy": delta_i_xy,
        "null_depth": null_depth,
    }