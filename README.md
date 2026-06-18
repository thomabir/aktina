# aktina

3D field-operator raytracer for polarization-resolved optical chains.

Each surface acts on the full 3D E-field via a rank-2 dyadic operator; a path is
the left-multiplication of these operators, projected to a 2x2 Jones matrix only
at the ends, in frames you choose.

## Layers

- `geometry`: shapes and affine transforms (`Surface`, `Plane`, `Disk`, `Rectangle`, `Transform`)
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

elements = [mirror([-1, 1, 0], "raw_gold"), mirror([1, -1, 0], "raw_gold")]

# One geometric path per wavelength; loop over a spectrum externally.
for wl in [500e-9, 1e-6, 10e-6]:
    res = trace(Ray(direction=[1, 0, 0], wavelength=wl), elements)
    print(wl, res.jones())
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
