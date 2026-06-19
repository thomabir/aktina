import importlib

import numpy as np

from aktina import Disk, Element, Ray, Reflector, mirror, trace
from aktina.vis import build_render_scene
from aktina.vis.geometry import FLOATS_PER_VERTEX, ellipse_locus
from aktina.vis.scene_builder import RenderScene


def two_mirror_trace():
    elements = [
        mirror(angles=(-3 * np.pi / 4, 0.0, 0.0), center=(0.0, 0.0, 2.0)),  # +z -> +y
        mirror(angles=(np.pi / 4, 0.0, 0.0), center=(0.0, 2.0, 2.0)),       # +y -> +z
    ]
    result = trace(Ray(direction=[0, 0, 1], wavelength=1e-6), elements)
    return result, elements


def test_render_scene_shapes_and_dtype():
    result, elements = two_mirror_trace()
    scene = build_render_scene(result, elements)
    assert isinstance(scene, RenderScene)
    for data in (scene.line_data, scene.triangle_data):
        assert data.dtype == np.float32
        assert data.ndim == 2
        assert data.shape[1] == FLOATS_PER_VERTEX
    # 3 axis arrows + 2 surface normals + 3 ray segments + 3 direction arrows
    assert len(scene.line_data) > 0
    assert len(scene.triangle_data) > 0


def test_field_adds_polarization_lines():
    result, elements = two_mirror_trace()
    without = build_render_scene(result, elements)
    e_in = np.array([0.0, 1.0, 1.0j]) / np.sqrt(2.0)
    with_field = build_render_scene(result, elements, e_in=e_in)
    assert len(with_field.line_data) > len(without.line_data)


def test_accepts_list_of_traces():
    result, elements = two_mirror_trace()
    single = build_render_scene(result, elements)
    pair = build_render_scene([result, result], elements)
    extra = len(pair.line_data) - len(single.line_data)
    # the second trace adds its ray/arrow lines but no new axes or surfaces
    assert extra > 0


def test_surface_kinds_render():
    disk = Element(Disk((0, 0, 0), radius=0.5), Reflector("raw_gold"))
    result = trace(Ray(direction=[0, 0, -1], origin=(0, 0, 3), wavelength=1e-6), [disk])
    scene = build_render_scene(result, [disk])
    assert len(scene.triangle_data) > 0


def test_ellipse_locus_linear_is_planar():
    locus = ellipse_locus(np.array([0.0, 1.0, 0.0]), np.zeros(3), 0.25)
    assert locus is not None
    assert np.allclose(locus[:, 0], 0.0) and np.allclose(locus[:, 2], 0.0)


def test_ellipse_locus_degenerate_is_none():
    assert ellipse_locus(np.zeros(3), np.zeros(3), 0.25) is None


def test_import_aktina_does_not_load_moderngl():
    # core import stays light; moderngl is pulled in lazily by show/make_renderer
    import sys
    importlib.import_module("aktina")
    importlib.import_module("aktina.vis")
    assert "moderngl" not in sys.modules
