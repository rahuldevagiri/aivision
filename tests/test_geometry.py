"""Tests for turning a segmentation mask into a polygon (app/geometry.py)."""
import numpy as np
import pytest

from app.geometry import largest_region, mask_to_polygon, simplify, trace_boundary


def area(polygon) -> float:
    """Shoelace formula."""
    p = np.array(polygon)
    return 0.5 * abs(np.dot(p[:, 0], np.roll(p[:, 1], 1)) - np.dot(p[:, 1], np.roll(p[:, 0], 1)))


def square(size=10, at=(5, 5), shape=(30, 30)):
    mask = np.zeros(shape, bool)
    mask[at[1]:at[1] + size, at[0]:at[0] + size] = True
    return mask


def test_square_becomes_its_four_corners():
    polygon, box = mask_to_polygon(square())
    assert sorted(map(tuple, polygon)) == [(5.5, 5.5), (5.5, 14.5), (14.5, 5.5), (14.5, 14.5)]
    assert box == [5, 5, 10, 10]


def test_boundary_of_a_square_visits_every_edge_pixel_once():
    boundary = trace_boundary(square(size=4, at=(0, 0), shape=(6, 6)))
    assert len(boundary) == 12 and len(set(boundary)) == 12      # 4x4 square: 12 edge pixels


def test_l_shape_keeps_its_six_corners():
    mask = np.zeros((20, 20), bool)
    mask[2:12, 2:6] = True      # vertical bar
    mask[8:12, 2:14] = True     # horizontal bar
    polygon, _ = mask_to_polygon(mask)
    assert len(polygon) == 6


def test_only_the_largest_region_is_kept_and_holes_are_filled():
    mask = square(size=10, at=(2, 2)) | square(size=3, at=(20, 20))
    mask[6:8, 6:8] = False                                       # a hole inside the big square
    region = largest_region(mask)
    assert region.sum() == 100                                   # the hole is filled, the small blob gone
    _, box = mask_to_polygon(mask)
    assert box == [2, 2, 10, 10]


def test_round_shape_is_simplified_but_keeps_its_area():
    yy, xx = np.mgrid[:100, :100]
    disc = (xx - 50) ** 2 + (yy - 50) ** 2 <= 30 ** 2
    polygon, _ = mask_to_polygon(disc)
    boundary = trace_boundary(disc)
    assert len(polygon) < len(boundary) / 4                      # far fewer points than boundary pixels
    assert area(polygon) == pytest.approx(disc.sum(), rel=0.08)  # yet nearly the same area


def test_thin_diagonal_line_is_traced_without_looping_forever():
    mask = np.eye(12, dtype=bool)
    polygon, box = mask_to_polygon(mask)
    assert box == [0, 0, 12, 12] and len(polygon) >= 2


def test_single_pixel_and_empty_mask():
    one = np.zeros((5, 5), bool)
    one[2, 3] = True
    polygon, box = mask_to_polygon(one)
    assert box == [3, 2, 1, 1] and len(polygon) == 4             # falls back to its box
    assert mask_to_polygon(np.zeros((5, 5), bool)) is None


def test_simplify_drops_points_on_a_straight_line():
    points = np.array([[0, 0], [1, 0.1], [2, -0.1], [3, 0], [3, 3]], float)
    assert simplify(points, epsilon=0.5).tolist() == [[0, 0], [3, 0], [3, 3]]


def test_all_pieces_keeps_every_sizeable_piece_in_one_outline():
    mask = square(size=10, at=(2, 2)) | square(size=6, at=(20, 4))   # an object cut in two
    mask[25, 25] = True                                               # a speck: dropped
    polygon, box = mask_to_polygon(mask, all_pieces=True)
    assert box == [2, 2, 24, 10]                                      # covers both pieces, not the speck
    assert area(polygon) == pytest.approx(9 * 9 + 5 * 5, rel=0.02)    # bridges add no area
    _, largest_box = mask_to_polygon(mask)                            # default: the largest piece only
    assert largest_box == [2, 2, 10, 10]


def test_a_click_keeps_the_piece_it_hit_not_the_largest():
    mask = square(size=10, at=(2, 2)) | square(size=5, at=(20, 20))
    _, box = mask_to_polygon(mask, at=[(22.0, 21.0)])        # clicked the small piece
    assert box == [20, 20, 5, 5]
    _, box = mask_to_polygon(mask, at=[(29.0, 0.0)])         # click on background: the largest
    assert box == [2, 2, 10, 10]
