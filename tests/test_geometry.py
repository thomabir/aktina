import numpy as np
import pytest

from aktina import (
    Direction, Disk, Frame, Normal, Plane, Point, Rectangle, Transform,
    frame_matrix, plane_hit,
)


# ---------- typed vectors ----------

def test_point_rotates_itself_like_transform_point():
    angle = np.pi / 5
    p = Point(0.0, 0.3, 0.0).rotate_x(angle)
    assert np.allclose(p, Transform.rotation((1, 0, 0), angle).point((0.0, 0.3, 0.0)))
    assert isinstance(p, Point)


def test_point_translates_but_direction_and_normal_do_not():
    assert np.allclose(Point(1, 0, 0).move_z(5), (1, 0, 5))
    assert np.allclose(Direction(1, 0, 0).move_z(5), (1, 0, 0))   # no translation
    assert np.allclose(Normal(1, 0, 0).move_z(5), (1, 0, 0))


def test_direction_and_normal_are_unit_length():
    assert np.linalg.norm(Direction(3, 0, 4)) == pytest.approx(1.0)
    assert np.linalg.norm(Normal(0, 6, 8)) == pytest.approx(1.0)


def test_vec3_arithmetic_decays_to_ndarray():
    out = Point(1, 2, 3) + 2.0 * Direction(0, 1, 0)
    assert type(out) is np.ndarray
    assert np.allclose(out, (1, 4, 3))
    assert Direction(1, 0, 0) @ Normal(1, 0, 0) == pytest.approx(1.0)


def test_point_rotates_about_the_lab_origin():
    # A Point's center is the lab origin, so it swings about the origin.
    p = Point(2, 0, 0).rotate_z(np.pi / 2)
    assert np.allclose(p, (0, 2, 0))


# ---------- spawning orientation from (n, v) ----------

def test_frame_matrix_default_is_identity():
    assert np.allclose(frame_matrix(), np.eye(3))


def test_spawn_facing_normal_orients_the_triad():
    # n primary; v projected perpendicular to it. Facing +x with up +z.
    r = Rectangle(n=(1, 0, 0), v=(0, 0, 1))
    assert np.allclose(r.normal, (1, 0, 0))
    assert np.allclose(r.v, (0, 0, 1))
    assert np.allclose(np.cross(r.u, r.v), r.normal)   # right-handed


def test_default_surface_frame_is_lab_aligned():
    # No-arg surfaces face +z with the in-plane axes along +x (u) and +y (v).
    assert np.allclose(Plane().normal, (0, 0, 1))
    assert np.allclose(Disk().normal, (0, 0, 1))
    r = Rectangle()
    assert np.allclose(r.u, (1, 0, 0))
    assert np.allclose(r.v, (0, 1, 0))
    assert np.allclose(r.normal, (0, 0, 1))


def test_surface_fields_are_typed():
    p = Plane((0, 0, 1))
    assert isinstance(p.point, Point) and isinstance(p.normal, Normal)
    assert np.linalg.norm(p.normal) == pytest.approx(1.0)
    r = Rectangle((0, 0, 0))
    assert isinstance(r.u, Direction) and isinstance(r.v, Direction)


# ---------- global vs local rotations ----------

def test_local_rotate_pivots_at_center_and_keeps_it_fixed():
    # rotate_u about the body's own u-axis (post-multiply R); center unchanged.
    r = Rectangle((0, 2, 0)).rotate_u(np.pi / 2)
    assert np.allclose(r.center, (0, 2, 0))                  # held in place
    assert np.allclose(r.normal, (0, -1, 0))                 # +z tipped toward -y
    assert np.allclose(r.u, (1, 0, 0))                       # u (the pivot) unmoved


def test_global_rotate_pivots_at_center_using_lab_axes():
    # rotate_x rotates about the lab x-axis but pivots at the body's own center,
    # so an off-origin body turns in place instead of swinging about the origin.
    r = Rectangle((0, 2, 0)).rotate_x(np.pi / 2)
    assert np.allclose(r.center, (0, 2, 0))                  # held in place
    assert np.allclose(r.normal, (0, -1, 0))                 # +z tipped toward -y


def test_global_and_local_rotate_differ_only_in_axis_off_origin():
    # Both pivot at the center; away from the origin they differ because the lab
    # axes and the body's own axes no longer coincide.
    oriented = Rectangle((0, 2, 0), n=(1, 0, 0))
    g = oriented.rotate_z(0.6)
    l = oriented.rotate_n(0.6)
    assert np.allclose(g.center, (0, 2, 0)) and np.allclose(l.center, (0, 2, 0))
    assert not np.allclose(g.frame.M, l.frame.M)


def test_local_and_global_agree_at_the_origin():
    a = Rectangle((0, 0, 0)).rotate_x(0.7)
    b = Rectangle((0, 0, 0)).rotate_u(0.7)
    assert np.allclose(a.frame.M, b.frame.M)                 # same pose at the origin


def test_local_move_is_along_the_bodys_own_axis():
    # face +x, then move along local n (the facing axis) by 3: moves in +x.
    r = Rectangle((0, 0, 0), n=(1, 0, 0)).move_n(3)
    assert np.allclose(r.center, (3, 0, 0))


def test_rotations_do_not_commute_and_order_is_explicit():
    forward = Rectangle().rotate_x(0.5).rotate_y(0.5)
    reverse = Rectangle().rotate_y(0.5).rotate_x(0.5)
    assert not np.allclose(forward.frame.M, reverse.frame.M)


# ---------- Transform engine ----------

def test_transform_rotation_about_pivot_keeps_pivot_fixed():
    pivot = (2.0, 0.0, 0.0)
    assert np.allclose(Transform.rotation((0, 0, 1), 1.1).about(pivot).point(pivot), pivot)


def test_transform_rotation_maps_normal():
    T = Transform.rotation((1, 0, 0), np.pi / 2)
    assert np.allclose(T.normal((0, 0, 1)), (0, -1, 0))


def test_transform_then_and_inverse():
    T = Transform.translation((1, 2, 3)).then(Transform.rotation((0, 0, 1), np.pi / 2))
    assert np.allclose(T.point((0, 0, 0)), (-2, 1, 3))
    assert np.allclose(T.then(T.inverse()).point((5, 6, 7)), (5, 6, 7))


# ---------- Frame pose ----------

def test_frame_pose_columns_are_triad_and_origin():
    f = Frame((1, 2, 3), frame_matrix(n=(1, 0, 0)))
    assert np.allclose(f.origin, (1, 2, 3))
    assert np.allclose(f.z, (1, 0, 0))                       # normal is the pose z column
    assert np.allclose(f.M[:3, 3], (1, 2, 3))


def test_frame_transformed_premultiplies_the_pose():
    f = Frame((0, 0, 5))
    T = Transform.rotation((1, 0, 0), np.pi / 2)
    assert np.allclose(f.transformed(T).M, T.matrix @ f.M)


def test_frame_to_lab_pivots_at_origin_about_local_axis():
    f = Frame((1, 2, 3), frame_matrix(n=(1, 0, 0)))
    T = f.to_lab(Transform.rotation((0, 0, 1), 0.7))
    assert np.allclose(T.point(f.origin), f.origin)     # pivots at the frame origin
    assert np.allclose(T.direction(f.z), f.z)           # rotates about the frame's own z


# ---------- surface intersection ----------

def test_plane_hit_and_parallel():
    assert plane_hit((0, 0, 5), (0, 0, -1), np.zeros(3), np.array([0, 0, 1.0])) == 5.0
    assert plane_hit((0, 0, 5), (1, 0, 0), np.zeros(3), np.array([0, 0, 1.0])) is None


def test_plane_behind_ray_is_none():
    assert Plane((0, 0, 0)).intersect((0, 0, 5), (0, 0, 1)) is None


def test_disk_inside_and_outside():
    d = Disk((0, 0, 0), diameter=2.0)
    assert d.intersect((0.5, 0.0, 5), (0, 0, -1)) == 5.0
    assert d.intersect((1.5, 0.0, 5), (0, 0, -1)) is None


def test_disk_diameter_is_invariant_under_rigid_motion():
    d = Disk((0, 0, 0), diameter=2.0).rotate_x(np.pi / 2).move_z(5)
    assert d.diameter == pytest.approx(2.0)
    assert np.allclose(d.normal, (0, -1, 0))
    assert np.allclose(d.center, (0, 0, 5))


def test_rectangle_inside_and_outside():
    r = Rectangle((0, 0, 0), width=4.0, height=2.0)
    assert r.intersect((1.5, 0.5, 5), (0, 0, -1)) == 5.0
    assert r.intersect((1.5, 1.5, 5), (0, 0, -1)) is None   # beyond height
    assert r.intersect((2.5, 0.0, 5), (0, 0, -1)) is None   # beyond width


def test_rectangle_axes_stay_orthonormal_under_rotation():
    r = Rectangle((0, 0, 0)).rotate_u(0.4).rotate_v(-0.6).rotate_n(0.2)
    assert r.u @ r.normal == pytest.approx(0.0)
    assert r.v @ r.normal == pytest.approx(0.0)
    assert r.u @ r.v == pytest.approx(0.0)
    assert np.allclose(np.cross(r.u, r.v), r.normal)        # right-handed


def test_rectangle_rotation_swaps_extents_axis():
    r = Rectangle((0, 0, 0), width=4.0, height=2.0)
    r2 = r.rotate_n(np.pi / 2)                              # roll about the normal
    assert np.allclose(r2.u, (0, 1, 0))                    # +x -> +y
    assert r2.intersect((0.0, 1.5, 5), (0, 0, -1)) == 5.0  # width now along y
