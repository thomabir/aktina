import numpy as np
import pytest

from aktina import Disk, Plane, Rectangle, Transform, normalize, plane_hit


def test_rotate_axis_shorthands_match_rotation():
    a = np.pi / 3
    assert np.allclose(Transform.rotate_x(a).matrix, Transform.rotation((1, 0, 0), a).matrix)
    assert np.allclose(Transform.rotate_y(a).matrix, Transform.rotation((0, 1, 0), a).matrix)
    assert np.allclose(Transform.rotate_z(a).matrix, Transform.rotation((0, 0, 1), a).matrix)


def test_surface_move_by_accepts_scalars_or_vector():
    by_scalars = Plane((0, 0, 0), (0, 0, 1)).move_by(1, 2, 3)
    by_vector = Plane((0, 0, 0), (0, 0, 1)).move_by((1, 2, 3))
    assert np.allclose(by_scalars.point, (1, 2, 3))
    assert np.allclose(by_vector.point, (1, 2, 3))


def test_surface_fluent_transforms_chain():
    d = Disk((0, 0, 0), (0, 0, 1), radius=1.0).scale(2.0).move_by(0, 0, 5).rotate_x(np.pi / 2)
    assert d.radius == pytest.approx(2.0)
    assert np.allclose(d.normal, (0, -1, 0))
    assert np.allclose(d.center, (0, -5, 0))


def test_transform_rotation_maps_normal():
    T = Transform.rotation((1, 0, 0), np.pi / 2)
    assert np.allclose(T.normal((0, 0, 1)), (0, -1, 0))


def test_transform_then_and_inverse():
    T = Transform.translation((1, 2, 3)).then(Transform.scaling(2))
    assert np.allclose(T.point((0, 0, 0)), (2, 4, 6))
    assert np.allclose(T.then(T.inverse()).point((5, 6, 7)), (5, 6, 7))


def test_plane_hit_and_parallel():
    assert plane_hit((0, 0, 5), (0, 0, -1), np.zeros(3), np.array([0, 0, 1.0])) == 5.0
    assert plane_hit((0, 0, 5), (1, 0, 0), np.zeros(3), np.array([0, 0, 1.0])) is None


def test_plane_behind_ray_is_none():
    assert Plane((0, 0, 0), (0, 0, 1)).intersect((0, 0, 5), (0, 0, 1)) is None


def test_disk_inside_and_outside():
    d = Disk((0, 0, 0), (0, 0, 1), radius=1.0)
    assert d.intersect((0.5, 0.0, 5), (0, 0, -1)) == 5.0
    assert d.intersect((1.5, 0.0, 5), (0, 0, -1)) is None


def test_disk_transformed_scales_radius_and_moves_center():
    d = Disk((0, 0, 0), (0, 0, 1), radius=1.0).transformed(Transform.scaling(2.0))
    assert d.radius == pytest.approx(2.0)
    assert d.intersect((1.5, 0.0, 5), (0, 0, -1)) == 5.0  # now inside r=2


def test_disk_rotation_preserves_radius():
    d = Disk((0, 0, 0), (0, 0, 1), radius=1.0).transformed(
        Transform.rotation((1, 0, 0), np.pi / 2))
    assert d.radius == pytest.approx(1.0)
    assert np.allclose(d.normal, (0, -1, 0))


def test_rectangle_inside_and_outside():
    r = Rectangle((0, 0, 0), (0, 0, 1), u=(1, 0, 0), half_u=2.0, half_v=1.0)
    assert r.intersect((1.5, 0.5, 5), (0, 0, -1)) == 5.0
    assert r.intersect((1.5, 1.5, 5), (0, 0, -1)) is None   # beyond half_v
    assert r.intersect((2.5, 0.0, 5), (0, 0, -1)) is None   # beyond half_u


def test_rectangle_u_is_orthogonalized():
    r = Rectangle((0, 0, 0), (0, 0, 1), u=(1, 0, 1), half_u=1.0, half_v=1.0)
    assert r.u @ r.normal == pytest.approx(0.0)
    assert np.allclose(r.u, normalize((1, 0, 0)))


def test_rectangle_rotation_swaps_extents_axis():
    r = Rectangle((0, 0, 0), (0, 0, 1), u=(1, 0, 0), half_u=2.0, half_v=1.0)
    r2 = r.transformed(Transform.rotation((0, 0, 1), np.pi / 2))
    assert np.allclose(r2.u, (0, 1, 0))                     # +x -> +y
    assert r2.intersect((0.0, 1.5, 5), (0, 0, -1)) == 5.0   # half_u now along y
