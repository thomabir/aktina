# aktina

3D field-operator raytracer for polarization-resolved optical chains.

Each surface acts on the full 3D E-field via a rank-2 dyadic operator; a path is
the left-multiplication of these operators, projected to a 2x2 Jones matrix only
at the ends, in frames you choose.

## Layers

- `geometry`: shapes and rigid poses (`Surface`, `Plane`, `Disk`, `Rectangle`, `Frame`, `Transform`)
- `materials`: named refractive-index materials (`register_material`, `index_of`) and field physics at a surface (`Interaction`, `Reflector`, `fresnel_coeffs`)
- `core`: rays, elements, and the sequential tracer (`Ray`, `Element`, `trace`)
- `vis`: interactive 3D viewer of a trace (`build_render_scene`, `show`)

Wavelengths are in meters (SI). Materials are referred to by name; `"raw_gold"`
ships built in (Olmon 2012 evaporated gold, 0.3-25 um). Register your own with
`register_material(name, index)`, where `index` is a constant or a callable of
wavelength in meters.

Implemented: flat surfaces, specular reflection, sequential tracing. The
abstractions are the seams for transmissive Fresnel interfaces, arbitrary shapes,
intersection-based tracing, compound objects, and visualization.

## Install

```sh
pip install -e .
```

## Quick start

```python
import numpy as np
from aktina import Ray, mirror, trace

# A gold mirror spawned facing +z, tilted 135 deg about its own v-axis to fold a
# +z beam to +x at 45 deg incidence.
m = mirror("raw_gold").rotate_v(3 * np.pi / 4)

# One geometric path per wavelength; loop over a spectrum externally.
for wl in [500e-9, 1e-6, 10e-6]:
    res = trace(Ray(direction=[0, 0, 1], wavelength=wl), [m])
    print(wl, np.round(res.kout, 3), res.jones())
```

## Placing and orienting

A body spawns lab-aligned: its local triad `(u, v, n)` coincides with the world
axes `(x, y, z)`, stored as a rigid pose (a 4x4 matrix whose columns are that
triad and the center). There is no angle argument at spawn, which would be
ambiguous; pass a facing normal `n` (and optionally an up-reference `v`) instead,
or spawn facing +z and orient with the verbs below. Every verb returns a moved
copy and chains.

| | translate | rotate |
| --- | --- | --- |
| **global** (lab axes, about the origin) | `move_x/y/z`, `move_xyz` | `rotate_x/y/z` |
| **local** (own `u`/`v`/`n` axes, about its center) | `move_u/v/n`, `move_uvn` | `rotate_u/v/n` |

Global rotations pre-multiply the pose (rigid about the lab origin); local
rotations post-multiply it (pivoting at the body's own center). Each rotate verb
is a single axis, so a chain like `.rotate_u(a).rotate_v(b)` states its order
outright and never hides a non-commuting composition in a triple. The idiom is to
author a body at the origin, orient it there with local rotates, then move it
into place:

```python
from aktina import mirror

fold = mirror("raw_gold").rotate_v(3 * np.pi / 4).move_z(2)   # oriented, then placed
```

Custom material:

```python
from aktina import register_material

register_material("bk7", lambda wl: 1.5168)  # constant; or any callable of wl [m]
```

## Visualization

```sh
python examples/demo.py
```

`show(result, elements, e_in=...)` opens an interactive viewer (WASD + mouse to fly,
Esc to quit). Pass a transverse complex `e_in` to draw the propagated polarization
ellipse along the path; `None` shows ray paths and mirrors only.

## Tests

```sh
pytest
```
