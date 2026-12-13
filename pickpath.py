"""Pick-path routing.

Given a set of pick locations (bins) for one picker tour, find a short route
that starts and ends at the depot.

Two improvements over the naive baseline are provided:

1. Nearest-neighbour construction - repeatedly walk to the closest unvisited
   location. Fast (O(n^2)) and a good starting tour.
2. 2-opt improvement - repeatedly reverse route segments when doing so shortens
   the tour. Removes the long "crossing" edges nearest-neighbour tends to leave.

The naive baseline visits locations in the order the order lines were received
(i.e. no optimisation at all), which is what an un-optimised paper pick list
looks like. We report measured optimised distance against that baseline.
"""

from __future__ import annotations

from warehouse import manhattan, route_distance


def naive_route(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Baseline: visit points in the order given (as-received pick list)."""
    return list(points)


def nearest_neighbour_route(points: list[tuple[float, float]],
                            depot: tuple[float, float]) -> list[tuple[float, float]]:
    """Greedy nearest-neighbour tour starting from the depot."""
    remaining = list(points)
    route: list[tuple[float, float]] = []
    current = depot
    while remaining:
        nxt = min(remaining, key=lambda p: manhattan(current, p))
        route.append(nxt)
        remaining.remove(nxt)
        current = nxt
    return route


def two_opt(route: list[tuple[float, float]],
            depot: tuple[float, float],
            max_passes: int = 50) -> list[tuple[float, float]]:
    """Improve a tour by reversing segments while it reduces total distance."""
    if len(route) < 4:
        return list(route)

    best = list(route)
    best_dist = route_distance(best, depot)
    improved = True
    passes = 0
    while improved and passes < max_passes:
        improved = False
        passes += 1
        for i in range(len(best) - 1):
            for j in range(i + 1, len(best)):
                if j - i == 1:
                    continue
                candidate = best[:i] + best[i:j + 1][::-1] + best[j + 1:]
                cand_dist = route_distance(candidate, depot)
                if cand_dist + 1e-9 < best_dist:
                    best = candidate
                    best_dist = cand_dist
                    improved = True
    return best


def optimize_route(points: list[tuple[float, float]],
                   depot: tuple[float, float],
                   use_two_opt: bool = True) -> list[tuple[float, float]]:
    """Full optimisation: nearest-neighbour then optional 2-opt."""
    route = nearest_neighbour_route(points, depot)
    if use_two_opt:
        route = two_opt(route, depot)
    return route


def improvement_pct(naive_dist: float, optimized_dist: float) -> float:
    """Percentage reduction of optimised distance vs the naive baseline."""
    if naive_dist == 0:
        return 0.0
    return (naive_dist - optimized_dist) / naive_dist * 100.0
