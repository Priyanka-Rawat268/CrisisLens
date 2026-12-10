"""Decision Engine package: OR-Tools allocation and NetworkX/OSMnx safe routing."""

from src.decision.allocator import (
    benchmark_allocation,
    solve_nearest_first_baseline,
    solve_resource_allocation,
)
from src.decision.road_graph import (
    build_synthetic_road_graph,
    load_or_fetch_osm_graph,
)
from src.decision.router import (
    apply_hazards_to_graph,
    benchmark_routing,
    find_safe_route,
)

__all__ = [
    "solve_resource_allocation",
    "solve_nearest_first_baseline",
    "benchmark_allocation",
    "load_or_fetch_osm_graph",
    "build_synthetic_road_graph",
    "apply_hazards_to_graph",
    "find_safe_route",
    "benchmark_routing",
]
