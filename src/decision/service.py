"""Unified Decision Engine service combining OR-Tools allocation and safe routing."""

from src.contracts import (
    AffectedZone,
    Hospital,
    Incident,
    ResourceUnit,
    RoadHazard,
    RouteResult,
    RoutingAlgorithm,
    Shelter,
)
from src.decision.allocator import benchmark_allocation
from src.decision.router import apply_hazards_to_graph, benchmark_routing, find_safe_route


def run_decision_pipeline(
    incident: Incident,
    zones: list[AffectedZone],
    hospitals: list[Hospital],
    shelters: list[Shelter],
    units: list[ResourceUnit],
    road_hazards: list[RoadHazard],
    graph,
    algorithm: RoutingAlgorithm = "astar",
    risk_score_max: float = 10.0,
) -> dict:
    """Execute Member 3's Decision Engine end-to-end for a disaster incident.

    1. Benchmarks OR-Tools capacity-constrained allocation against nearest-first.
    2. Computes hazard-aware safe routes (unit -> zone -> hospital/shelter)
       for every optimized assignment and compares against hazard-unaware
       shortest-distance routing.
    """
    alloc_benchmark = benchmark_allocation(
        incident_id=incident.id,
        zones=zones,
        hospitals=hospitals,
        shelters=shelters,
        units=units,
        risk_score_max=risk_score_max,
    )

    optimized = alloc_benchmark["optimized"]
    safe_pair = apply_hazards_to_graph(graph, road_hazards)
    unit_by_id = {u.id: u for u in units}
    zone_by_id = {z.id: z for z in zones}
    dest_locations = {h.id: h.location for h in hospitals}
    dest_locations.update({s.id: s.location for s in shelters})

    mission_routes: list[dict] = []
    route_benchmarks: list[dict] = []

    for assignment in optimized.assignments:
        unit_loc = unit_by_id[assignment.unit_id].location
        zone_loc = zone_by_id[assignment.zone_id].centroid

        leg1: RouteResult = find_safe_route(
            graph,
            unit_loc,
            zone_loc,
            road_hazards,
            algorithm=algorithm,
            precomputed_safe=safe_pair,
        )

        if assignment.mission_mode == "reconnaissance" or assignment.destination_id not in dest_locations:
            leg2 = RouteResult(
                algorithm=algorithm,
                origin=zone_loc,
                destination=zone_loc,
                avoided_hazards=True,
                reachable=True,
                hazard_edges_crossed=0,
                total_distance_km=0.0,
                est_time_min=0.0,
                detour_overhead_pct=0.0,
                detour_efficiency=1.0,
            )
            baseline_leg2 = None
        else:
            dest_loc = dest_locations[assignment.destination_id]
            leg2_bench = benchmark_routing(
                graph,
                zone_loc,
                dest_loc,
                road_hazards,
                precomputed_safe=safe_pair,
            )
            leg2 = leg2_bench[algorithm]
            baseline_leg2 = leg2_bench["shortest_baseline"]
            route_benchmarks.append(
                {
                    "unit_code": assignment.unit_code,
                    "zone_id": assignment.zone_id,
                    "destination_id": assignment.destination_id,
                    **leg2_bench["comparison"],
                }
            )

        mission_routes.append(
            {
                "unit_id": assignment.unit_id,
                "unit_code": assignment.unit_code,
                "zone_id": assignment.zone_id,
                "destination_id": assignment.destination_id,
                "unit_to_zone_route": leg1,
                "zone_to_destination_route": leg2,
                "baseline_route": baseline_leg2,
            }
        )

    total_bench = len(route_benchmarks)
    safe_completed = sum(1 for rb in route_benchmarks if rb["astar_completed"])
    routing_summary = {
        "total_routes_evaluated": total_bench,
        "safe_routes_completed": safe_completed,
        "safe_completion_rate_pct": round(
            (safe_completed / total_bench * 100.0) if total_bench else 100.0, 2
        ),
        "safe_total_distance_km": round(
            sum(rb["astar_distance_km"] for rb in route_benchmarks), 3
        ),
        "safe_total_time_min": round(
            sum(rb["astar_time_min"] for rb in route_benchmarks), 2
        ),
        "safe_hazard_edges_crossed": sum(
            rb["astar_hazard_edges_crossed"] for rb in route_benchmarks
        ),
        "avg_detour_efficiency": round(
            (
                sum(rb["astar_detour_efficiency"] for rb in route_benchmarks)
                / total_bench
            )
            if total_bench
            else 1.0,
            4,
        ),
        "baseline_total_distance_km": round(
            sum(rb["baseline_distance_km"] for rb in route_benchmarks), 3
        ),
        "baseline_total_time_min": round(
            sum(rb["baseline_time_min"] for rb in route_benchmarks), 2
        ),
        "baseline_hazard_edges_crossed": sum(
            rb["baseline_hazard_edges_crossed"] for rb in route_benchmarks
        ),
    }

    return {
        "incident_id": incident.id,
        "allocation_benchmark": alloc_benchmark,
        "mission_routes": mission_routes,
        "route_benchmarks": route_benchmarks,
        "routing_summary": routing_summary,
    }
