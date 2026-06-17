# aktina

3D field-operator raytracer for polarization-resolved optical chains.

Each surface acts on the full 3D E-field via a rank-2 dyadic operator; a path is
the left-multiplication of these operators, projected to a 2x2 Jones matrix only
at the ends, in frames you choose.

## Layers

- `geometry`: shapes and affine transforms (`Surface`, `Plane`, `Disk`, `Rectangle`, `Transform`)
- `materials`: field physics at a surface (`Interaction`, `Reflector`, `fresnel_coeffs`)
- `core`: rays, elements, and the sequential tracer (`Ray`, `Element`, `trace`)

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

elements = [mirror([-1, 1, 0], 0.18 + 3.43j), mirror([1, -1, 0], 0.18 + 3.43j)]
res = trace(Ray(direction=[1, 0, 0]), elements)
print(res.jones())
```

## Tests

```sh
pytest
```
