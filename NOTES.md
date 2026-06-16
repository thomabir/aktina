# Compensator trade study

In case raytracing is not ready by SPIE, present a simplified model based on the influence matrix:

Setup_errors + Influence_matrix * Compensator_state = Output_errors -> Null_depth

The influence matrix has as input

```txt
    compensators_state = [
        delay_line_pos_um,
        wedge_pos_um,
        pointing_x_urad, (caution: pointing at stages causes both pointing and shear at output. Orthogonalize?)
        pointing_y_urad,
        shear_x_um,
        shear_y_um,
        retroreflector_roll_urad,
        k_mirror_urad,
    ]
```

and as output the terms in the error budget

``` txt
    [delta_phi, delta_I, delta_phi_xy, delta_I_xy, shear, pointing]
```

from which the null depth can be derived.

Assumptions:
    - all to first order only in error terms
    - We look only at one arm, assume the other is static
    - Input beams are equal
    - Ordering of compensators: Like in real setup
    - Gold coatings, ideal beamsplitters, KBr and CaF2 substrate

Steps:

- [X] Create a list of compensation mechanisms
- [ ] Derive first-order influence matrix of compensation mechanisms
  - Ray-trace compensation mechanism with nominal input by hand -> Jones matrix(alpha) -> error budget terms
  - [ ] Delay line
  - [ ] Wedge
    - Helps with alignment, uses multi-wavelength optimizer
  - [ ] Tip/tilt stages for pointing/shear actuation in x and y
  - [ ] Adaptive nuller
- [ ] Set up the influence matrix: wavelength bins
- [ ] Test 1: perturbed setup with only delay line and a pure phase error, monochromatic.
  - Test optimizer
  - Test evaluation criteria for matrix (diagonalizable etc.)
- [ ] Test 2: Set of actuators

Descopes in case not enough time:

- Only treat a limited set of actuators (delay line, wedge ...) -> Prioritize chromatic and polarization errors
- Present the method rather than the results (along with polarization analysis)
