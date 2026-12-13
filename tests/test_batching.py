import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from batching import (  # noqa: E402
    greedy_savings_batches,
    order_points,
    total_batched_distance,
    total_unbatched_distance,
)


def make_coord_fn(mapping):
    def coord(sku_id):
        return mapping[sku_id]
    return coord


def test_order_points_dedup():
    coord = make_coord_fn({"a": (1, 1), "b": (2, 2)})
    pts = order_points(["a", "b", "a"], coord)
    assert len(pts) == 2
    assert (1, 1) in pts and (2, 2) in pts


def test_batching_not_worse_than_unbatched():
    # Two orders that share nearby locations should benefit from batching.
    mapping = {
        "a": (0, 2), "b": (0, 4),
        "c": (0, 3), "d": (0, 5),
    }
    coord = make_coord_fn(mapping)
    orders = {"O1": ["a", "b"], "O2": ["c", "d"]}
    depot = (0, 0)

    unbatched = total_unbatched_distance(orders, coord, depot)
    waves = greedy_savings_batches(orders, coord, depot, capacity=10)
    batched = total_batched_distance(waves, orders, coord, depot)

    assert batched <= unbatched
    # Every order ends up in exactly one wave.
    flat = [oid for w in waves for oid in w]
    assert sorted(flat) == ["O1", "O2"]


def test_capacity_blocks_merge():
    mapping = {"a": (0, 2), "b": (0, 4)}
    coord = make_coord_fn(mapping)
    orders = {"O1": ["a"], "O2": ["b"]}
    # Capacity 1 line per wave: the two single-line orders cannot combine.
    waves = greedy_savings_batches(orders, coord, (0, 0), capacity=1)
    assert len(waves) == 2


def test_all_orders_present_after_batching():
    mapping = {f"s{i}": (0, i + 1) for i in range(6)}
    coord = make_coord_fn(mapping)
    orders = {
        "O1": ["s0", "s1"],
        "O2": ["s2", "s3"],
        "O3": ["s4", "s5"],
    }
    waves = greedy_savings_batches(orders, coord, (0, 0), capacity=6)
    flat = sorted(oid for w in waves for oid in w)
    assert flat == ["O1", "O2", "O3"]
