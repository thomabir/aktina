import numpy as np
import pytest

from aktina import (
    Compound,
    Element,
    Plane,
    Ray,
    Rectangle,
    Reflector,
    flatten_elements,
    trace,
)


def mirror(tilt=0.0, point=(0, 0, 0)):
    """A gold plane mirror at `point`, spawned facing +z then tilted about its u-axis."""
    return Element.facing(Plane(), Reflector("raw_gold"), center=point).rotate_u(tilt)


def test_elements_flattens_nested_tree_depth_first():
    a, b, c = mirror(point=(0, 0, 0)), mirror(point=(0, 1, 0)), mirror(point=(1, 0, 0))
    breadboard = Compound([a, Compound([b, c])])
    assert breadboard.elements == [a, b, c]
    assert flatten_elements([a, Compound([b, c])]) == [a, b, c]
    assert flatten_elements(breadboard) == [a, b, c]


def test_move_carries_every_child_as_one():
    comp = Compound([mirror(point=(0, 0, 0)), mirror(point=(1, 0, 0))])
    moved = comp.move_z(5)
    assert np.allclose(moved.elements[0].center, (0, 0, 5))
    assert np.allclose(moved.elements[1].center, (1, 0, 5))
    assert np.allclose(comp.elements[0].center, (0, 0, 0))  # original intact


def test_global_rotate_swings_the_whole_compound_about_the_origin():
    comp = Compound([mirror(point=(0, 0, 0)), mirror(point=(1, 0, 0))])
    moved = comp.move_z(5).rotate_z(np.pi / 2)
    assert np.allclose(moved.elements[0].center, (0, 0, 5))
    assert np.allclose(moved.elements[1].center, (0, 1, 5))  # (1,0,5) -> (0,1,5)


def test_transform_reaches_through_nesting():
    inner = Compound([mirror(point=(0, 0, 0))])
    outer = Compound([inner]).move_z(2)
    assert np.allclose(outer.elements[0].center, (0, 0, 2))


def roof():
    """Two perpendicular mirrors, normals in the y-z plane, ridge along x at z=2."""
    a = mirror(tilt=3 * np.pi / 4, point=(0, 0, 2.0))
    b = mirror(tilt=-3 * np.pi / 4, point=(0, 0, 2.0))
    return Compound([a, b])


def test_roof_normals_are_perpendicular_and_in_yz_plane():
    a, b = roof().elements
    assert a.normal @ b.normal == pytest.approx(0.0)
    assert a.normal[0] == pytest.approx(0.0)
    assert b.normal[0] == pytest.approx(0.0)


@pytest.mark.parametrize("phi", [0.0, 0.3, 0.9, 1.4, -0.6])
def test_retroreflection_survives_roll_about_optical_axis(phi):
    assembly = Compound([roof()]).rotate_z(phi)   # roll about the +z optical axis
    start = (np.cos(phi) * 0.0 - np.sin(phi) * 0.3, np.sin(phi) * 0.0 + np.cos(phi) * 0.3, 0.0)
    result = trace(Ray(direction=[0, 0, 1], origin=start, wavelength=1e-6), assembly)
    assert np.allclose(result.kout, (0, 0, -1), atol=1e-9)


def test_finite_roof_panels_are_actually_hit():
    """The example's rectangular panels are large enough to catch both bounces."""
    a = Element.facing(Rectangle(1.2, 1.4), Reflector("raw_gold"),
                       center=(0.0, 0.495, 1.505)).rotate_u(3 * np.pi / 4)
    b = Element.facing(Rectangle(1.2, 1.4), Reflector("raw_gold"),
                       center=(0.0, -0.495, 1.505)).rotate_u(-3 * np.pi / 4)
    result = trace(Ray(direction=[0, 0, 1], origin=(0, 0.3, 0), wavelength=1e-6), Compound([a, b]))
    assert len(result.vertices) == 2  # both panels were intersected
    assert np.allclose(result.kout, (0, 0, -1), atol=1e-9)
