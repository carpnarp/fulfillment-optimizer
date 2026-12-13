"""Reorder-point and safety-stock calculation for fulfillment throughput.

This is deliberately framed around keeping a pick face *replenished* so orders
never stall waiting on stock, rather than being a plain inventory count report.

Definitions
-----------
Given per-day demand observations for a SKU and a replenishment lead time:

    avg_daily_demand   mean of the daily demand samples
    demand_std         sample standard deviation of daily demand
    lead_time_days     days between raising a replenishment and stock arriving
    service_z          z-score for the target service level (fill rate)

    safety_stock       = service_z * demand_std * sqrt(lead_time_days)
    reorder_point      = avg_daily_demand * lead_time_days + safety_stock

When on-hand stock drops to or below the reorder point, raise a replenishment.
Safety stock buffers demand variability during the lead-time window so the pick
face does not run dry (which would block fulfillment).

Everything is computed from stdlib math only, over SYNTHETIC demand.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

# z-scores for common target service levels (cycle service level).
SERVICE_Z = {
    0.90: 1.2816,
    0.95: 1.6449,
    0.975: 1.9600,
    0.98: 2.0537,
    0.99: 2.3263,
}


def mean(samples: list[float]) -> float:
    if not samples:
        return 0.0
    return sum(samples) / len(samples)


def sample_std(samples: list[float]) -> float:
    """Sample standard deviation (n-1 denominator)."""
    n = len(samples)
    if n < 2:
        return 0.0
    mu = mean(samples)
    var = sum((x - mu) ** 2 for x in samples) / (n - 1)
    return math.sqrt(var)


def service_z(service_level: float) -> float:
    """Nearest tabulated z-score for a target service level."""
    if service_level in SERVICE_Z:
        return SERVICE_Z[service_level]
    closest = min(SERVICE_Z, key=lambda s: abs(s - service_level))
    return SERVICE_Z[closest]


@dataclass
class ReorderPolicy:
    sku_id: str
    avg_daily_demand: float
    demand_std: float
    lead_time_days: float
    service_level: float
    safety_stock: float
    reorder_point: float

    def should_reorder(self, on_hand: float) -> bool:
        return on_hand <= self.reorder_point


def compute_policy(sku_id: str,
                   daily_demand: list[float],
                   lead_time_days: float,
                   service_level: float = 0.95) -> ReorderPolicy:
    """Compute a reorder policy from a demand history."""
    avg = mean(daily_demand)
    std = sample_std(daily_demand)
    z = service_z(service_level)
    safety = z * std * math.sqrt(lead_time_days)
    rop = avg * lead_time_days + safety
    return ReorderPolicy(
        sku_id=sku_id,
        avg_daily_demand=avg,
        demand_std=std,
        lead_time_days=lead_time_days,
        service_level=service_level,
        safety_stock=safety,
        reorder_point=rop,
    )
