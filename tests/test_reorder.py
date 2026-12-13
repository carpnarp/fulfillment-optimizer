import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from reorder import (  # noqa: E402
    compute_policy,
    mean,
    sample_std,
    service_z,
)


def test_mean():
    assert mean([2, 4, 6]) == 4
    assert mean([]) == 0.0


def test_sample_std_known():
    # sample std of [2,4,4,4,5,5,7,9] is 2.138...
    data = [2, 4, 4, 4, 5, 5, 7, 9]
    assert abs(sample_std(data) - 2.13809) < 1e-4


def test_sample_std_single():
    assert sample_std([5]) == 0.0


def test_service_z_exact():
    assert service_z(0.95) == 1.6449


def test_service_z_nearest():
    # 0.96 is closest to the 0.95 tabulated value.
    assert service_z(0.96) == 1.6449


def test_compute_policy_formula():
    demand = [10.0] * 30  # zero variance
    p = compute_policy("SKU-X", demand, lead_time_days=4, service_level=0.95)
    assert p.avg_daily_demand == 10.0
    assert p.demand_std == 0.0
    # zero variance => zero safety stock
    assert p.safety_stock == 0.0
    # ROP = avg * lead_time + safety = 40
    assert p.reorder_point == 40.0


def test_compute_policy_with_variance():
    demand = [8, 12, 10, 9, 11, 10, 7, 13]
    lead = 3
    p = compute_policy("SKU-Y", demand, lead_time_days=lead, service_level=0.95)
    expected_safety = 1.6449 * sample_std(demand) * math.sqrt(lead)
    assert abs(p.safety_stock - expected_safety) < 1e-6
    expected_rop = mean(demand) * lead + expected_safety
    assert abs(p.reorder_point - expected_rop) < 1e-6


def test_should_reorder():
    demand = [10.0] * 30
    p = compute_policy("SKU-Z", demand, lead_time_days=4)
    assert p.should_reorder(40.0) is True
    assert p.should_reorder(39.0) is True
    assert p.should_reorder(41.0) is False
