"""CLI pipeline for the fulfillment / pick-path optimizer.

Runs the full pipeline over the synthetic dataset and prints a summary:
  1. Generate the warehouse + a day of orders (deterministic, seeded).
  2. Pick-path optimisation: naive in-order vs nearest-neighbour + 2-opt.
  3. Order batching into pick waves (savings/greedy).
  4. Reorder-point / safety-stock policy for the busiest SKUs.

All data is synthetic. Numbers printed are measured from this run.
"""

from __future__ import annotations

import argparse

from batching import (
    greedy_savings_batches,
    order_points,
    total_batched_distance,
    total_unbatched_distance,
)
from generate_data import generate
from pickpath import improvement_pct, naive_route, optimize_route
from reorder import compute_policy
from warehouse import route_distance


def run(seed: int = 42, capacity: int = 12, verbose: bool = True) -> dict:
    ds = generate(seed=seed)
    wh = ds.warehouse
    depot = wh.depot
    coord = wh.coord_of_sku

    # ---- 1. Pick-path optimisation across all orders ------------------------
    naive_total = 0.0
    opt_total = 0.0
    orders_processed = 0
    total_lines = 0
    for oid, lines in ds.orders.items():
        pts = order_points(lines, coord)
        if not pts:
            continue
        orders_processed += 1
        total_lines += len(lines)
        naive_total += route_distance(naive_route(pts), depot)
        opt_total += route_distance(optimize_route(pts, depot), depot)

    pick_improvement = improvement_pct(naive_total, opt_total)

    # ---- 2. Order batching into waves ---------------------------------------
    unbatched = total_unbatched_distance(ds.orders, coord, depot)
    waves = greedy_savings_batches(ds.orders, coord, depot, capacity=capacity)
    batched = total_batched_distance(waves, ds.orders, coord, depot)
    batch_improvement = improvement_pct(unbatched, batched)

    # ---- 3. Reorder policy for the busiest SKUs -----------------------------
    busiest = sorted(ds.sku_ids,
                     key=lambda s: ds.popularity[s],
                     reverse=True)[:5]
    policies = [
        compute_policy(s, ds.demand_history[s], lead_time_days=3,
                       service_level=0.95)
        for s in busiest
    ]

    results = {
        "seed": seed,
        "orders_processed": orders_processed,
        "order_lines": total_lines,
        "naive_distance_m": naive_total,
        "optimized_distance_m": opt_total,
        "pick_improvement_pct": pick_improvement,
        "unbatched_distance_m": unbatched,
        "batched_distance_m": batched,
        "wave_count": len(waves),
        "batch_improvement_pct": batch_improvement,
        "capacity": capacity,
        "policies": policies,
    }

    if verbose:
        _print_summary(wh, results)
    return results


def _print_summary(wh, r: dict) -> None:
    print("=" * 66)
    print("  FULFILLMENT / PICK-PATH OPTIMIZER  (synthetic data)")
    print("=" * 66)
    print(f"Warehouse        : {wh.aisles} aisles x {wh.bins_per_aisle} bins "
          f"= {wh.bin_count} locations, depot at {wh.depot}")
    print(f"Orders processed : {r['orders_processed']} "
          f"({r['order_lines']} order lines)")
    print()
    print("-- Pick-path routing (per-order, start/end at depot) --------------")
    print(f"  Naive in-order route total   : {r['naive_distance_m']:9.1f} m")
    print(f"  Optimized (NN + 2-opt) total : {r['optimized_distance_m']:9.1f} m")
    print(f"  Measured improvement         : {r['pick_improvement_pct']:9.1f} %")
    print()
    print("-- Order batching into pick waves ---------------------------------")
    print(f"  Cart capacity (lines/wave)   : {r['capacity']}")
    print(f"  One tour per order (total)   : {r['unbatched_distance_m']:9.1f} m")
    print(f"  Batched into {r['wave_count']:>3} waves (total) : "
          f"{r['batched_distance_m']:9.1f} m")
    print(f"  Measured improvement         : {r['batch_improvement_pct']:9.1f} %")
    print()
    print("-- Reorder policy, 5 busiest SKUs (lead time 3d, 95% service) -----")
    print(f"  {'SKU':<10} {'avg/day':>8} {'std':>7} {'safety':>8} {'ROP':>8}")
    for p in r["policies"]:
        print(f"  {p.sku_id:<10} {p.avg_daily_demand:>8.2f} "
              f"{p.demand_std:>7.2f} {p.safety_stock:>8.2f} "
              f"{p.reorder_point:>8.2f}")
    print("=" * 66)
    print("All data is SYNTHETIC. Figures above are measured from this run.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--capacity", type=int, default=12,
                    help="max order lines per pick wave")
    args = ap.parse_args()
    run(seed=args.seed, capacity=args.capacity, verbose=True)


if __name__ == "__main__":
    main()
