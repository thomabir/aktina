import numpy as np
import pytest

from aktina import (
    Direction, Disk, Normal, Plane, Point, Rectangle, Transform, normalize, plane_hit,
)


def test_point_rotates_itself_like_transform_point():
    angle = np.pi / 5
    p = Point(0.0, 0.3, 0.0).rotate_x(angle)
    assert np.allclose(p, Transform.rotate_x(angle).point((0.0, 0.3, 0.0)))
    assert isinstance(p, Point)


def test_point_translates_but_direction_and_normal_do_not():
    assert np.allclose(Point(1, 0, 0).move_by(0, 0, 5), (1, 0, 5))
    assert np.allclose(Direction(1, 0, 0).move_by(0, 0, 5), (1, 0, 0))   # no translation
    assert np.allclose(Normal(1, 0, 0).move_by(0, 0, 5), (1, 0, 0))


def test_direction_and_normal_are_unit_length():
    assert np.linalg.norm(Direction(3, 0, 4)) == pytest.approx(1.0)
    assert np.linalg.norm(Normal(0, 6, 8)) == pytest.approx(1.0)


def test_normal_uses_inverse_transpose_under_nonuniform_scale():
    # a plane normal (1,1,0) under x-stretch tilts toward y, not x.
    scaled = Normal(1, 1, 0).scale((2.0, 1.0, 1.0))
    assert np.allclose(scaled, normalize((1.0, 2.0, 0.0)))


def test_vec3_arithmetic_decays_to_ndarray():
    out = Point(1, 2, 3) + 2.0 * Direction(0, 1, 0)
    assert type(out) is np.ndarray
    assert np.allclose(out, (1, 4, 3))
    assert Direction(1, 0, 0) @ Normal(1, 0, 0) == pytest.approx(1.0)


def test_surface_fields_are_typed():
    p = Plane((0, 0, 1))
    assert isinstance(p.point, Point) and isinstance(p.normal, Normal)
    assert np.linalg.norm(p.normal) == pytest.approx(1.0)
    r = Rectangle((0, 0, 0))
    assert isinstance(r.u, Direction) and isinstance(r.v, Direction)


def test_default_surface_frame_is_lab_aligned():
    # No-arg surfaces face +z with the in-plane axes along +x (u) and +y (v).
    assert np.allclose(Plane().normal, (0, 0, 1))
    assert np.allclose(Disk().normal, (0, 0, 1))
    r = Rectangle()
    assert np.allclose(r.u, (1, 0, 0))
    assert np.allclose(r.v, (0, 1, 0))
    assert np.allclose(r.normal, (0, 0, 1))


def test_angles_orient_by_intrinsic_xyz():
    # A 45 deg rotation about y tilts the +z normal into the x-z plane.
    r = Rectangle(angles=(0.0, np.pi / 4, 0.0))
    assert np.allclose(r.normal, (np.sqrt(0.5), 0.0, np.sqrt(0.5)))
    assert np.allclose(r.u, (np.sqrt(0.5), 0.0, -np.sqrt(0.5)))
    assert np.allclose(r.v, (0, 1, 0))
    # Intrinsic X->Y->Z equals the fixed-frame product Rx @ Ry @ Rz.
    a = (0.3, -0.5, 0.7)
    expected = (Transform.rotate_x(a[0]).matrix @ Transform.rotate_y(a[1]).matrix
                @ Transform.rotate_z(a[2]).matrix)
    assert np.allclose(Transform.orientation(a).matrix, expected)


def test_rotate_axis_shorthands_match_rotation():
    a = np.pi / 3
    assert np.allclose(Transform.rotate_x(a).matrix, Transform.rotation((1, 0, 0), a).matrix)
    assert np.allclose(Transform.rotate_y(a).matrix, Transform.rotation((0, 1, 0), a).matrix)
    assert np.allclose(Transform.rotate_z(a).matrix, Transform.rotation((0, 0, 1), a).matrix)


def test_rotate_defaults_to_origin_pivot():
    p = Point(2, 0, 0).rotate_z(np.pi / 2)
    assert np.allclose(p, (0, 2, 0))   # swung around the origin, not held in place


def test_rotate_about_pivot_keeps_pivot_fixed():
    pivot = (2.0, 0.0, 0.0)
    assert np.allclose(Point(*pivot).rotate_z(1.1, about=pivot), pivot)


def test_rotate_about_pivot_is_translate_rotate_untranslate():
    a, pivot = np.pi / 3, np.array([1.0, 2.0, 3.0])
    got = Point(4, 0, 0).rotate_x(a, about=pivot)
    expected = Transform.rotate_x(a).point(np.asarray(Point(4, 0, 0)) - pivot) + pivot
    assert np.allclose(got, expected)


def test_surface_move_by_accepts_scalars_or_vector():
    by_scalars = Plane((0, 0, 0)).move_by(1, 2, 3)
    by_vector = Plane((0, 0, 0)).move_by((1, 2, 3))
    assert np.allclose(by_scalars.point, (1, 2, 3))
    assert np.allclose(by_vector.point, (1, 2, 3))


def test_surface_fluent_transforms_chain():
    d = Disk((0, 0, 0), radius=1.0).scale(2.0).move_by(0, 0, 5).rotate_x(np.pi / 2)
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
    assert Plane((0, 0, 0)).intersect((0, 0, 5), (0, 0, 1)) is None


def test_disk_inside_and_outside():
    d = Disk((0, 0, 0), radius=1.0)
    assert d.intersect((0.5, 0.0, 5), (0, 0, -1)) == 5.0
    assert d.intersect((1.5, 0.0, 5), (0, 0, -1)) is None


def test_disk_transformed_scales_radius_and_moves_center():
    d = Disk((0, 0, 0), radius=1.0).transformed(Transform.scaling(2.0))
    assert d.radius == pytest.approx(2.0)
    assert d.intersect((1.5, 0.0, 5), (0, 0, -1)) == 5.0  # now inside r=2


def test_disk_rotation_preserves_radius():
    d = Disk((0, 0, 0), radius=1.0).transformed(
        Transform.rotation((1, 0, 0), np.pi / 2))
    assert d.radius == pytest.approx(1.0)
    assert np.allclose(d.normal, (0, -1, 0))


def test_rectangle_inside_and_outside():
    r = Rectangle((0, 0, 0), half_u=2.0, half_v=1.0)
    assert r.intersect((1.5, 0.5, 5), (0, 0, -1)) == 5.0
    assert r.intersect((1.5, 1.5, 5), (0, 0, -1)) is None   # beyond half_v
    assert r.intersect((2.5, 0.0, 5), (0, 0, -1)) is None   # beyond half_u


def test_rectangle_axes_stay_orthonormal_under_orientation():
    r = Rectangle((0, 0, 0), angles=(0.4, -0.6, 0.2))
    assert r.u @ r.normal == pytest.approx(0.0)
    assert r.v @ r.normal == pytest.approx(0.0)
    assert r.u @ r.v == pytest.approx(0.0)
    assert np.allclose(np.cross(r.u, r.v), r.normal)        # right-handed


def test_rectangle_rotation_swaps_extents_axis():
    r = Rectangle((0, 0, 0), half_u=2.0, half_v=1.0)
    r2 = r.transformed(Transform.rotation((0, 0, 1), np.pi / 2))
    assert np.allclose(r2.u, (0, 1, 0))                     # +x -> +y
    assert r2.intersect((0.0, 1.5, 5), (0, 0, -1)) == 5.0   # half_u now along y
