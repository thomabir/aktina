import numpy as np
import pytest

from aktina import (
    Compound, Element, Plane, Ray, Rectangle, Reflector, Transform,
    flatten_elements, trace,
)


def mirror(angles=(0.0, 0.0, 0.0), point=(0, 0, 0)):
    return Element(Plane(point, angles), Reflector("raw_gold"))


def test_elements_flattens_nested_tree_depth_first():
    a, b, c = mirror(point=(0, 0, 0)), mirror(point=(0, 1, 0)), mirror(point=(1, 0, 0))
    breadboard = Compound([a, Compound([b, c])])
    assert breadboard.elements == [a, b, c]
    assert flatten_elements([a, Compound([b, c])]) == [a, b, c]
    assert flatten_elements(breadboard) == [a, b, c]


def test_transformed_moves_every_child_as_one():
    comp = Compound([mirror(point=(0, 0, 0)), mirror(point=(1, 0, 0))])
    moved = comp.transformed(Transform.translation((0, 0, 5)))
    assert np.allclose(moved.elements[0].surface.point, (0, 0, 5))
    assert np.allclose(moved.elements[1].surface.point, (1, 0, 5))
    assert np.allclose(comp.elements[0].surface.point, (0, 0, 0))  # original intact


def test_fluent_shorthands_transform_whole_compound():
    comp = Compound([mirror(point=(0, 0, 0)), mirror(point=(1, 0, 0))])
    moved = comp.move_by(0, 0, 5).rotate_z(np.pi / 2)
    assert np.allclose(moved.elements[0].surface.point, (0, 0, 5))
    assert np.allclose(moved.elements[1].surface.point, (0, 1, 5))  # (1,0,0) -> (0,1,0)


def test_transform_reaches_through_nesting():
    inner = Compound([mirror(point=(0, 0, 0))])
    outer = Compound([inner]).transformed(Transform.translation((0, 0, 2)))
    assert np.allclose(outer.elements[0].surface.point, (0, 0, 2))


def roof():
    """Two perpendicular mirrors, normals in the y-z plane, ridge along x at z=2."""
    a = mirror(angles=(3 * np.pi / 4, 0.0, 0.0), point=(0, 0, 2.0))
    b = mirror(angles=(-3 * np.pi / 4, 0.0, 0.0), point=(0, 0, 2.0))
    return Compound([a, b])


def test_roof_normals_are_perpendicular_and_in_yz_plane():
    a, b = roof().elements
    assert a.surface.normal @ b.surface.normal == pytest.approx(0.0)
    assert a.surface.normal[0] == pytest.approx(0.0)
    assert b.surface.normal[0] == pytest.approx(0.0)


@pytest.mark.parametrize("phi", [0.0, 0.3, 0.9, 1.4, -0.6])
def test_retroreflection_survives_roll_about_optical_axis(phi):
    roll = Transform.rotation((0, 0, 1), phi)   # roll about the +z optical axis
    assembly = Compound([roof()]).transformed(roll)
    start = roll.point((0.0, 0.3, 0.0))
    result = trace(Ray(direction=[0, 0, 1], origin=start, wavelength=1e-6), assembly)
    assert np.allclose(result.kout, (0, 0, -1), atol=1e-9)


def test_finite_roof_panels_are_actually_hit():
    """The example's rectangular panels are large enough to catch both bounces."""
    a = Element(Rectangle((0.0, 0.495, 1.505), (3 * np.pi / 4, 0.0, 0.0), 0.6, 0.7),
                Reflector("raw_gold"))
    b = Element(Rectangle((0.0, -0.495, 1.505), (-3 * np.pi / 4, 0.0, 0.0), 0.6, 0.7),
                Reflector("raw_gold"))
    result = trace(Ray(direction=[0, 0, 1], origin=(0, 0.3, 0), wavelength=1e-6), Compound([a, b]))
    assert len(result.vertices) == 2  # both panels were intersected
    assert np.allclose(result.kout, (0, 0, -1), atol=1e-9)
