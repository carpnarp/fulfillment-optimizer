"""Order batching into pick waves.

Picking orders one at a time means a separate depot round-trip per order. If
several orders are picked together in one tour (a "wave" / "batch"), the picker
amortises travel across more lines. The trade-off is a capacity limit: a picker
can only carry so many order lines per tour (cart/tote capacity).

We use a savings-style greedy batcher (a Clarke-Wright flavour adapted to the
pick-path problem):

1. Cost each order on its own as a standalone optimised pick tour.
2. For every pair of orders, estimate the *saving* from combining them
   (sum of standalone tours minus the combined optimised tour).
3. Greedily merge the pair with the largest positive saving, respecting the
   capacity limit, until no beneficial merge remains.

Distances used here are the real optimised pick-path distances from pickpath.py.
"""

from __future__ import annotations

from itertools import combinations

from pickpath import optimize_route
from warehouse import route_distance


def order_points(order_lines: list[str],
                 coord_of_sku) -> list[tuple[float, float]]:
    """Map a list of SKU ids to their pick coordinates (de-duplicated)."""
    seen: dict[tuple[float, float], None] = {}
    for sku_id in order_lines:
        seen.setdefault(coord_of_sku(sku_id), None)
    return list(seen.keys())


def tour_distance(points: list[tuple[float, float]],
                  depot: tuple[float, float]) -> float:
    return route_distance(optimize_route(points, depot), depot)


def greedy_savings_batches(orders: dict[str, list[str]],
                           coord_of_sku,
                           depot: tuple[float, float],
                           capacity: int) -> list[list[str]]:
    """Group order ids into waves. `capacity` is the max order *lines* per wave.

    Returns a list of waves, each a list of order ids.
    """
    # Each wave starts as a single order.
    waves: dict[int, list[str]] = {i: [oid] for i, oid in enumerate(orders)}
    wave_points: dict[int, list[tuple[float, float]]] = {
        i: order_points(orders[oid], coord_of_sku) for i, oid in enumerate(orders)
    }
    wave_lines: dict[int, int] = {
        i: len(orders[oid]) for i, oid in enumerate(orders)
    }
    wave_dist: dict[int, float] = {
        i: tour_distance(pts, depot) for i, pts in wave_points.items()
    }

    while True:
        best_saving = 0.0
        best_pair: tuple[int, int] | None = None
        best_merge_points: list[tuple[float, float]] | None = None
        best_merge_dist = 0.0

        for a, b in combinations(waves.keys(), 2):
            if wave_lines[a] + wave_lines[b] > capacity:
                continue
            merged_pts = list(dict.fromkeys(wave_points[a] + wave_points[b]))
            merged_dist = tour_distance(merged_pts, depot)
            saving = wave_dist[a] + wave_dist[b] - merged_dist
            if saving > best_saving + 1e-9:
                best_saving = saving
                best_pair = (a, b)
                best_merge_points = merged_pts
                best_merge_dist = merged_dist

        if best_pair is None:
            break

        a, b = best_pair
        waves[a] = waves[a] + waves[b]
        wave_points[a] = best_merge_points  # type: ignore[assignment]
        wave_lines[a] = wave_lines[a] + wave_lines[b]
        wave_dist[a] = best_merge_dist
        del waves[b], wave_points[b], wave_lines[b], wave_dist[b]

    return list(waves.values())


def total_batched_distance(waves: list[list[str]],
                           orders: dict[str, list[str]],
                           coord_of_sku,
                           depot: tuple[float, float]) -> float:
    """Total optimised travel across all waves."""
    total = 0.0
    for wave in waves:
        pts: list[tuple[float, float]] = []
        for oid in wave:
            pts.extend(order_points(orders[oid], coord_of_sku))
        pts = list(dict.fromkeys(pts))
        total += tour_distance(pts, depot)
    return total


def total_unbatched_distance(orders: dict[str, list[str]],
                             coord_of_sku,
                             depot: tuple[float, float]) -> float:
    """Total optimised travel if every order is a separate tour."""
    total = 0.0
    for oid in orders:
        pts = order_points(orders[oid], coord_of_sku)
        total += tour_distance(pts, depot)
    return total
