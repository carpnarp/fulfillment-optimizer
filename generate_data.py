"""Deterministic synthetic data generator for the fulfillment optimizer.

Produces, from a fixed seed, a reproducible synthetic dataset:
  * a warehouse pick module (aisles x bins),
  * a catalogue of SKUs placed in bins, with a popularity weight,
  * a day of customer orders (each order is a list of SKU lines),
  * a demand history per SKU for reorder-point calculation.

NOTHING here is real. All SKUs, orders and demand are invented and clearly
labelled synthetic. The generator is seeded so every run yields identical data,
which makes the measured optimisation numbers reproducible.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from warehouse import SKU, Warehouse

SEED = 42

CATEGORIES = [
    "Bolt", "Bracket", "Cable", "Filter", "Gasket", "Hinge",
    "Label", "Motor", "Nozzle", "Panel", "Relay", "Seal",
    "Tube", "Valve", "Washer", "Bearing",
]


@dataclass
class Dataset:
    warehouse: Warehouse
    sku_ids: list[str]
    popularity: dict[str, float]
    orders: dict[str, list[str]]
    demand_history: dict[str, list[float]]


def build_warehouse(aisles: int = 12, bins_per_aisle: int = 20) -> Warehouse:
    wh = Warehouse(aisles=aisles, bins_per_aisle=bins_per_aisle)
    wh.build_grid()
    return wh


def generate(seed: int = SEED,
             aisles: int = 12,
             bins_per_aisle: int = 20,
             n_skus: int = 160,
             n_orders: int = 60,
             max_lines_per_order: int = 6,
             demand_days: int = 30) -> Dataset:
    rng = random.Random(seed)
    wh = build_warehouse(aisles, bins_per_aisle)

    # Assign SKUs to distinct bins.
    bin_ids = list(wh.bins.keys())
    rng.shuffle(bin_ids)
    n_skus = min(n_skus, len(bin_ids))
    sku_ids: list[str] = []
    popularity: dict[str, float] = {}
    for i in range(n_skus):
        sku_id = f"SKU-{i:04d}"
        cat = rng.choice(CATEGORIES)
        wh.add_sku(SKU(sku_id=sku_id,
                       description=f"{cat} variant {i:04d} (SYNTHETIC)",
                       bin_id=bin_ids[i]))
        sku_ids.append(sku_id)
        # Popularity follows a long-tail: a few fast movers, many slow movers.
        popularity[sku_id] = rng.paretovariate(1.5)

    # Build weighted sampling list for order generation.
    skus_for_sampling = sku_ids
    weights = [popularity[s] for s in sku_ids]

    # Generate a day of orders.
    orders: dict[str, list[str]] = {}
    for o in range(n_orders):
        n_lines = rng.randint(1, max_lines_per_order)
        lines = rng.choices(skus_for_sampling, weights=weights, k=n_lines)
        # Collapse duplicate SKUs within an order (one pick location visit).
        orders[f"ORD-{o:04d}"] = list(dict.fromkeys(lines))

    # Generate a synthetic demand history per SKU (Poisson-ish via popularity).
    demand_history: dict[str, list[float]] = {}
    for s in sku_ids:
        base = max(0.2, popularity[s])
        series = []
        for _ in range(demand_days):
            # Noisy daily demand around the base rate.
            val = max(0.0, rng.gauss(base, base * 0.5))
            series.append(round(val, 2))
        demand_history[s] = series

    return Dataset(
        warehouse=wh,
        sku_ids=sku_ids,
        popularity=popularity,
        orders=orders,
        demand_history=demand_history,
    )


if __name__ == "__main__":
    ds = generate()
    print("Synthetic dataset generated (seed=%d)" % SEED)
    print(f"  Warehouse: {ds.warehouse.aisles} aisles x "
          f"{ds.warehouse.bins_per_aisle} bins = {ds.warehouse.bin_count} bins")
    print(f"  SKUs: {len(ds.sku_ids)}")
    print(f"  Orders: {len(ds.orders)}")
    total_lines = sum(len(v) for v in ds.orders.values())
    print(f"  Order lines: {total_lines}")
    print(f"  Demand history: {len(ds.demand_history)} SKUs x "
          f"{len(next(iter(ds.demand_history.values())))} days")
    print("  NOTE: all data is synthetic.")
