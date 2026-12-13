import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pickpath import (  # noqa: E402
    improvement_pct,
    naive_route,
    nearest_neighbour_route,
    optimize_route,
    two_opt,
)
from warehouse import manhattan, route_distance  # noqa: E402


def test_manhattan():
    assert manhattan((0, 0), (3, 4)) == 7
    assert manhattan((1, 1), (1, 1)) == 0


def test_route_distance_empty():
    assert route_distance([], (0, 0)) == 0.0


def test_route_distance_known():
    # depot -> (0,2) -> (0,4) -> depot = 2 + 2 + 4 = 8
    pts = [(0, 2), (0, 4)]
    assert route_distance(pts, (0, 0)) == 8


def test_naive_preserves_order():
    pts = [(5, 5), (1, 1), (3, 3)]
    assert naive_route(pts) == pts


def test_nearest_neighbour_visits_all():
    pts = [(5, 5), (1, 1), (3, 3), (2, 8)]
    route = nearest_neighbour_route(pts, (0, 0))
    assert sorted(route) == sorted(pts)
    assert len(route) == len(pts)


def test_optimize_never_worse_than_naive():
    # A deliberately bad ordering: zig-zag across the grid.
    pts = [(0, 10), (10, 0), (0, 8), (8, 0), (0, 6), (6, 0)]
    naive_d = route_distance(naive_route(pts), (0, 0))
    opt_d = route_distance(optimize_route(pts, (0, 0)), (0, 0))
    assert opt_d <= naive_d
    assert improvement_pct(naive_d, opt_d) > 0


def test_two_opt_improves_crossing_tour():
    # Points on a line; a crossing order should be fixed by 2-opt.
    pts = [(0, 1), (0, 3), (0, 2), (0, 4)]
    start = route_distance(pts, (0, 0))
    improved = two_opt(pts, (0, 0))
    assert route_distance(improved, (0, 0)) <= start


def test_improvement_pct_zero_baseline():
    assert improvement_pct(0, 0) == 0.0
