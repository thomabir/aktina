# aktina

3D field-operator raytracer for polarization-resolved optical chains.

Each optical surface acts on the 3D electric field via a 3×3 complex operator.
Tracing multiplies these operators along the path and projects to a 2×2 Jones
matrix only at the input and output frames.

## Package overview

- `aktina.geometry` — homogeneous vectors (`Point`, `Direction`), rigid coordinate frames (`Frame`), transform mixin (`Transformable`), and planar shapes (`Plane`, `Disk`, `Rectangle`).
- `aktina.materials` — refractive-index registry (`register_material`, `index_of`), Fresnel equations (`fresnel_coeffs`), and surface interactions (`Reflector`, `Absorber`).
- `aktina.core` — rays, optical elements, detectors, compound assemblies, and sequential tracing (`Ray`, `Element`, `Detector`, `Compound`, `trace`).
- `aktina.analysis` — polarization observables from Jones matrices and fields (`jones_singular_values`, `diattenuation`, `retardance`, `ellipsometric_params`, `stokes`, `ellipse`).
- `aktina.vis` — interactive 3D OpenGL viewer (`build_render_scene`, `show`).

Wavelengths and coordinates use SI meters. Built-in materials are `"vacuum"`,
`"air"`, and `"raw_gold"` (Olmon et al. 2012 evaporated gold, 0.3–25 µm).

## Installation

```sh
pip install -e .
```

For development (tests and linting):

```sh
pip install -e ".[dev]"
```

## Quick start

```python
import numpy as np
from aktina import Ray, mirror, trace

# Gold mirror facing +z, rotated 135 deg around its v-axis to fold +z -> +x.
m = mirror("raw_gold").rotate_v(3 * np.pi / 4)

for wl in [500e-9, 1e-6, 10e-6]:
    res = trace(Ray(direction=[0, 0, 1], wavelength=wl), [m])
    print(wl, np.round(res.kout, 3), np.round(res.jones(), 3))
```

## Positioning and orientation

Elements start aligned with the lab frame `(u, v, n) = (x, y, z)`. You can set
orientation at construction with `n` (facing normal) and optional `v` (up
reference), or chain transform methods. Every transform returns a copy.

| Scope | Translate | Rotate (radians, pivots at origin/center) |
| --- | --- | --- |
| **Global** (lab `x`/`y`/`z`) | `move_x/y/z`, `move_xyz` | `rotate_x/y/z` |
| **Local** (body `u`/`v`/`n`) | `move_u/v/n`, `move_uvn` | `rotate_u/v/n` |

```python
from aktina import mirror

fold = mirror("raw_gold").rotate_v(3 * np.pi / 4).move_z(2.0)
```

## Custom materials

Register a constant index or a callable taking wavelength in meters:

```python
from aktina import register_material

register_material("bk7", 1.5168)
register_material("custom", lambda wl: 1.5 + 1e-14 / wl**2)
```

## Visualization

Run any of the example scripts to open the 3D viewer (WASD/arrows + mouse to
fly, right-click to toggle mouse capture, Esc to quit):

```sh
python examples/periscope.py
python examples/detector.py
python examples/retroreflector.py
```

Pass a transverse complex 3-vector `e_in` to `show(result, elements, e_in=...)`
to display propagated polarization ellipses along each segment.

## Development

```sh
pytest
ruff check .
```
