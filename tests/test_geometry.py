import numpy as np
import pytest

from aktina import (
    Direction,
    Disk,
    Element,
    Frame,
    Plane,
    Point,
    Ray,
    Rectangle,
    Reflector,
    rotation,
    rotation_matrix,
)


def refl():
    return Reflector("raw_gold")


# ---------- typed vectors ----------

def test_point_rotates_itself_like_the_rotation_matrix():
    angle = np.pi / 5
    p = Point(0.0, 0.3, 0.0).rotate_x(angle)
    expected = (rotation((1, 0, 0), angle) @ (0.0, 0.3, 0.0, 1.0))[:3]
    assert np.allclose(p, expected)
    assert isinstance(p, Point)


def test_point_translates_but_direction_does_not():
    assert np.allclose(Point(1, 0, 0).move_z(5), (1, 0, 5))
    assert np.allclose(Direction(1, 0, 0).move_z(5), (1, 0, 0))   # w=0, no translation


def test_direction_is_unit_length():
    assert np.linalg.norm(Direction(3, 0, 4)) == pytest.approx(1.0)
    assert np.linalg.norm(Direction(0, 6, 8)) == pytest.approx(1.0)


def test_vec4_arithmetic_decays_to_ndarray():
    out = Point(1, 2, 3) + 2.0 * Direction(0, 1, 0)
    assert type(out) is np.ndarray
    assert np.allclose(out, (1, 4, 3))
    assert Direction(1, 0, 0) @ Direction(1, 0, 0) == pytest.approx(1.0)


def test_point_rotates_about_the_lab_origin():
    # A Point's frame is the lab frame, so it swings about the origin.
    p = Point(2, 0, 0).rotate_z(np.pi / 2)
    assert np.allclose(p, (0, 2, 0))


def test_direction_maps_under_rotation():
    assert np.allclose(Direction(0, 0, 1).rotate_x(np.pi / 2), (0, -1, 0))


# ---------- frames ----------

def test_rotation_matrix_default_is_identity():
    assert np.allclose(rotation_matrix(), np.eye(3))


def test_frame_facing_orients_the_axes():
    # n primary; v projected perpendicular to it. Facing +x with up +z.
    f = Frame.facing(n=(1, 0, 0), v=(0, 0, 1))
    assert np.allclose(f.z, (1, 0, 0))                      # normal is the frame z axis
    assert np.allclose(f.y, (0, 0, 1))
    assert np.allclose(np.cross(f.x, f.y), f.z)             # right-handed


def test_default_frame_is_lab_aligned():
    f = Frame()
    assert np.allclose(f.x, (1, 0, 0))
    assert np.allclose(f.y, (0, 1, 0))
    assert np.allclose(f.z, (0, 0, 1))
    assert np.allclose(f.origin, (0, 0, 0))


def test_frame_columns_are_axes_and_origin():
    f = Frame((1, 2, 3), rotation_matrix(n=(1, 0, 0)))
    assert np.allclose(f.origin, (1, 2, 3))
    assert np.allclose(f.z, (1, 0, 0))
    assert np.allclose(f.M[:3, 3], (1, 2, 3))


def test_frame_to_local_and_to_world_round_trip():
    f = Frame.facing((1, 2, 3), n=(1, 0, 0), v=(0, 0, 1))
    p = Point(0.4, -0.2, 0.9)
    assert np.allclose(f.to_world(f.to_local(p)), p)       # points round-trip
    assert isinstance(f.to_local(p), Point)
    d = Direction(0, 0, 1)
    local_d = f.to_local(d)
    assert np.allclose(local_d, (0, 1, 0))                 # world +z is local +y here
    assert isinstance(local_d, Direction)


def test_frame_to_local_translates_points_but_not_directions():
    f = Frame((5, 0, 0))
    assert np.allclose(f.to_local(Point(7, 0, 0)), (2, 0, 0))
    assert np.allclose(f.to_local(Direction(1, 0, 0)), (1, 0, 0))  # translation ignored


def test_frame_transformed_premultiplies_the_matrix():
    f = Frame((0, 0, 5))
    M = rotation((1, 0, 0), np.pi / 2)
    assert np.allclose(f.transformed(M).M, M @ f.M)


def test_local_rotate_turns_about_the_frames_own_axis():
    f = Frame((1, 2, 3), rotation_matrix(n=(1, 0, 0)))
    turned = f.rotate_n(0.7)
    assert np.allclose(turned.origin, f.origin)            # pivots at the frame origin
    assert np.allclose(turned.z, f.z)                      # rotates about the frame's own z


# ---------- canonical shapes (local coordinates) ----------

def test_default_canonical_normal_is_plus_z():
    hit = Plane().intersect(Point(0, 0, 5), Direction(0, 0, -1))
    assert np.allclose(hit.normal, (0, 0, 1))
    assert np.allclose(hit.point, (0, 0, 0))


def test_plane_behind_ray_is_none():
    assert Plane().intersect(Point(0, 0, 5), Direction(0, 0, 1)) is None


def test_plane_parallel_ray_is_none():
    assert Plane().intersect(Point(0, 0, 5), Direction(1, 0, 0)) is None


def test_disk_inside_and_outside():
    d = Disk(diameter=2.0)
    assert d.intersect(Point(0.5, 0.0, 5), Direction(0, 0, -1)).t == 5.0
    assert d.intersect(Point(1.5, 0.0, 5), Direction(0, 0, -1)) is None


def test_rectangle_inside_and_outside():
    r = Rectangle(width=4.0, height=2.0)
    assert r.intersect(Point(1.5, 0.5, 5), Direction(0, 0, -1)).t == 5.0
    assert r.intersect(Point(1.5, 1.5, 5), Direction(0, 0, -1)) is None   # beyond height
    assert r.intersect(Point(2.5, 0.0, 5), Direction(0, 0, -1)) is None   # beyond width


def test_hit_carries_local_uv():
    hit = Rectangle(4.0, 2.0).intersect(Point(1.5, 0.5, 5), Direction(0, 0, -1))
    assert hit.uv == pytest.approx((1.5, 0.5))


# ---------- element pose (world coordinates) ----------

def test_element_facing_orients_and_exposes_axes():
    e = Element.facing(Rectangle(), refl(), n=(1, 0, 0), v=(0, 0, 1))
    assert np.allclose(e.normal, (1, 0, 0))
    assert np.allclose(e.v, (0, 0, 1))
    assert np.allclose(np.cross(e.u, e.v), e.normal)
    assert isinstance(e.normal, Direction)
    assert isinstance(e.center, Point)


def test_element_intersect_returns_world_hit():
    e = Element.facing(Rectangle(4, 2), refl(), center=(0, 0, 2))
    hit = e.intersect(Ray(direction=[0, 0, 1], origin=(0.3, -0.4, 0)))
    assert hit.t == pytest.approx(2.0)
    assert np.allclose(hit.point, (0.3, -0.4, 2))          # world hit point
    assert np.allclose(hit.normal, (0, 0, 1))
    assert hit.element is e
    assert hit.uv == pytest.approx((0.3, -0.4))


def test_element_miss_returns_none():
    e = Element.facing(Disk(2.0), refl(), center=(0, 0, 2))
    assert e.intersect(Ray(direction=[0, 0, 1], origin=(1.5, 0, 0))) is None


def test_local_rotate_pivots_at_center_and_keeps_it_fixed():
    e = Element.facing(Rectangle(), refl(), center=(0, 2, 0)).rotate_u(np.pi / 2)
    assert np.allclose(e.center, (0, 2, 0))                # held in place
    assert np.allclose(e.normal, (0, -1, 0))               # +z tipped toward -y
    assert np.allclose(e.u, (1, 0, 0))                     # u (the pivot) unmoved


def test_global_rotate_pivots_at_center_using_lab_axes():
    e = Element.facing(Rectangle(), refl(), center=(0, 2, 0)).rotate_x(np.pi / 2)
    assert np.allclose(e.center, (0, 2, 0))
    assert np.allclose(e.normal, (0, -1, 0))


def test_global_and_local_rotate_differ_only_off_origin():
    oriented = Element.facing(Rectangle(), refl(), center=(0, 2, 0), n=(1, 0, 0))
    glob = oriented.rotate_z(0.6)
    loc = oriented.rotate_n(0.6)
    assert np.allclose(glob.center, (0, 2, 0)) and np.allclose(loc.center, (0, 2, 0))
    assert not np.allclose(glob.frame.M, loc.frame.M)


def test_local_and_global_agree_at_the_origin():
    a = Element.facing(Rectangle(), refl()).rotate_x(0.7)
    b = Element.facing(Rectangle(), refl()).rotate_u(0.7)
    assert np.allclose(a.frame.M, b.frame.M)


def test_local_move_is_along_the_bodys_own_axis():
    e = Element.facing(Rectangle(), refl(), n=(1, 0, 0)).move_n(3)
    assert np.allclose(e.center, (3, 0, 0))


def test_rotations_do_not_commute_and_order_is_explicit():
    forward = Element.facing(Rectangle(), refl()).rotate_x(0.5).rotate_y(0.5)
    reverse = Element.facing(Rectangle(), refl()).rotate_y(0.5).rotate_x(0.5)
    assert not np.allclose(forward.frame.M, reverse.frame.M)


def test_disk_diameter_is_invariant_under_rigid_motion():
    e = Element.facing(Disk(2.0), refl()).rotate_x(np.pi / 2).move_z(5)
    assert e.shape.diameter == pytest.approx(2.0)          # a shape parameter, never scaled
    assert np.allclose(e.normal, (0, -1, 0))
    assert np.allclose(e.center, (0, 0, 5))


def test_rectangle_rotation_swaps_extents_axis():
    e = Element.facing(Rectangle(4.0, 2.0), refl()).rotate_n(np.pi / 2)  # roll about normal
    assert np.allclose(e.u, (0, 1, 0))                                   # +x -> +y
    assert e.intersect(Ray(direction=[0, 0, -1], origin=(0.0, 1.5, 5))).t == 5.0
    assert e.intersect(Ray(direction=[0, 0, -1], origin=(1.5, 0.0, 5))) is None


# ---------- transform builders ----------

def test_rotation_about_pivot_keeps_pivot_fixed():
    pivot = (2.0, 0.0, 0.0)
    M = rotation((0, 0, 1), 1.1, about=pivot)
    assert np.allclose((M @ (*pivot, 1.0))[:3], pivot)


def test_rotation_defaults_to_pivoting_at_the_origin():
    M = rotation((0, 0, 1), np.pi / 2)
    assert np.allclose((M @ (0.0, 0.0, 0.0, 1.0))[:3], (0, 0, 0))
    assert np.allclose((M @ (1.0, 0.0, 0.0, 1.0))[:3], (0, 1, 0))
