"""Warehouse layout model.

Models a rectangular pick module as a grid of storage *bins* arranged in
parallel aisles. Each bin has an (x, y) coordinate so travel distance between
any two pick locations can be measured. A single depot (pack/dispatch station)
sits at the module entrance and is both the start and end of every pick tour.

Distance model
--------------
We use rectilinear (Manhattan) distance. In a real pick module a worker cannot
walk diagonally through racking: they travel along the cross-aisle (x) and then
down an aisle (y). Manhattan distance is the standard first-order approximation
of that constraint and keeps the model transparent and stdlib-only.

All data produced here is SYNTHETIC (see generate_data.py).
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Bin:
    """A single storage location in the warehouse grid."""

    bin_id: str
    aisle: int          # which aisle (column of racking)
    position: int       # slot index along the aisle
    x: float            # cross-aisle coordinate (metres)
    y: float            # along-aisle coordinate (metres)

    def coord(self) -> tuple[float, float]:
        return (self.x, self.y)


@dataclass
class SKU:
    """A stock-keeping unit stored at a specific bin."""

    sku_id: str
    description: str
    bin_id: str


@dataclass
class Warehouse:
    """A pick module: a grid of bins, a depot, and a SKU-to-bin map."""

    aisles: int
    bins_per_aisle: int
    aisle_spacing: float = 3.0      # metres between aisle centre-lines (cross-aisle)
    slot_spacing: float = 1.2       # metres between slots along an aisle
    depot: tuple[float, float] = (0.0, 0.0)

    bins: dict[str, Bin] = field(default_factory=dict)
    skus: dict[str, SKU] = field(default_factory=dict)

    def build_grid(self) -> None:
        """Populate the bin grid from the aisle/slot configuration."""
        self.bins.clear()
        for a in range(self.aisles):
            x = (a + 1) * self.aisle_spacing
            for p in range(self.bins_per_aisle):
                y = (p + 1) * self.slot_spacing
                bin_id = f"A{a:02d}-P{p:02d}"
                self.bins[bin_id] = Bin(bin_id=bin_id, aisle=a, position=p, x=x, y=y)

    def add_sku(self, sku: SKU) -> None:
        if sku.bin_id not in self.bins:
            raise KeyError(f"SKU {sku.sku_id} assigned to unknown bin {sku.bin_id}")
        self.skus[sku.sku_id] = sku

    def bin_of_sku(self, sku_id: str) -> Bin:
        return self.bins[self.skus[sku_id].bin_id]

    def coord_of_sku(self, sku_id: str) -> tuple[float, float]:
        return self.bin_of_sku(sku_id).coord()

    @property
    def bin_count(self) -> int:
        return len(self.bins)


def manhattan(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Rectilinear distance between two points."""
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def route_distance(points: list[tuple[float, float]],
                   depot: tuple[float, float]) -> float:
    """Total distance of a tour that starts at the depot, visits every point in
    order, and returns to the depot."""
    if not points:
        return 0.0
    total = manhattan(depot, points[0])
    for i in range(len(points) - 1):
        total += manhattan(points[i], points[i + 1])
    total += manhattan(points[-1], depot)
    return total
