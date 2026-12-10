"""CLI benchmark script for Member 3's Decision Engine (Synopsis Section 4.9)."""

import argparse

from src.db.seed_demo_data import get_dehradun_demo_scenario
from src.decision.road_graph import build_synthetic_road_graph, load_or_fetch_osm_graph
from src.decision.service import run_decision_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Crisis Lens Decision Engine benchmark")
    parser.add_argument(
        "--osm",
        action="store_true",
        help="Fetch/use real Dehradun OpenStreetMap drive graph via OSMnx",
    )
    args = parser.parse_args()

    scenario = get_dehradun_demo_scenario()
    incident = scenario["incident"]

    if args.osm:
        print("Loading Dehradun OpenStreetMap drive graph (cached if available)...")
        try:
            graph = load_or_fetch_osm_graph(
                bbox=(77.985, 30.265, 78.090, 30.375),
                timeout_sec=30,
            )
        except Exception as exc:
            print(f"OSM Overpass unavailable ({exc}); falling back to fine urban grid...")
            graph = build_synthetic_road_graph(
                origin_lat=30.260,
                origin_lon=77.980,
                rows=60,
                cols=55,
                step_deg=0.002,
            )
    else:
        print("Using deterministic local urban grid graph (pass --osm for live Dehradun streets)...")
        graph = build_synthetic_road_graph(
            origin_lat=30.260,
            origin_lon=77.980,
            rows=60,
            cols=55,
            step_deg=0.002,
        )

    print(f"Road graph loaded: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges")

    result = run_decision_pipeline(
        incident=incident,
        zones=scenario["zones"],
        hospitals=scenario["hospitals"],
        shelters=scenario["shelters"],
        units=scenario["units"],
        road_hazards=scenario["road_hazards"],
        graph=graph,
        algorithm="astar",
    )

    alloc = result["allocation_benchmark"]
    opt_m = alloc["optimized"].metrics
    base_m = alloc["baseline"].metrics

    print("\n=== RESOURCE ALLOCATION BENCHMARK (OR-Tools vs Nearest-First) ===")
    print(f"{'Metric':<34} | {'OR-Tools':>12} | {'Nearest-First':>14}")
    print("-" * 66)
    print(f"{'Total Demand':<34} | {opt_m.total_demand:>12} | {base_m.total_demand:>14}")
    print(f"{'Assigned Victims':<34} | {opt_m.total_assigned_victims:>12} | {base_m.total_assigned_victims:>14}")
    print(f"{'Unmet Victim Demand':<34} | {opt_m.unmet_demand:>12} | {base_m.unmet_demand:>14}")
    print(f"{'Critical/High Unmet Demand':<34} | {opt_m.critical_high_unmet_demand:>12} | {base_m.critical_high_unmet_demand:>14}")
    print(f"{'Capacity Violations (Hosp+Shelt)':<34} | {opt_m.capacity_violations:>12} | {base_m.capacity_violations:>14}")
    print(f"{'Incompatible Assignments':<34} | {opt_m.incompatible_assignments:>12} | {base_m.incompatible_assignments:>14}")
    print(f"{'Resource Utilization (%)':<34} | {opt_m.unit_utilization_pct:>12.1f} | {base_m.unit_utilization_pct:>14.1f}")
    print(f"{'Total Travel Time (min)':<34} | {opt_m.total_travel_time_min:>12.2f} | {base_m.total_travel_time_min:>14.2f}")
    print(f"{'Max Hospital Load (%)':<34} | {opt_m.hospital_max_load_pct:>12.1f} | {base_m.hospital_max_load_pct:>14.1f}")
    print(f"Dynamic Priority Multiplier Guarantee (C_max+1): {opt_m.priority_multiplier_guarantee}")

    print("\n=== DISPATCH ASSIGNMENTS (OR-Tools) ===")
    for a in alloc["optimized"].assignments:
        print(
            f"  {a.unit_code:<12} -> {a.zone_name:<28} "
            f"-> {a.destination_name:<38} | {a.assigned_victims:>2} victims | {a.est_time_min:>5.1f} min"
        )

    rs = result["routing_summary"]
    print("\n=== SAFE ROUTING SUMMARY (A* vs Hazard-Unaware Shortest Path) ===")
    print(
        f"  Safe A* Completion: {rs['safe_completion_rate_pct']}% "
        f"({rs['safe_routes_completed']}/{rs['total_routes_evaluated']}) | "
        f"Hazards Crossed: {rs['safe_hazard_edges_crossed']} vs Baseline {rs['baseline_hazard_edges_crossed']} | "
        f"Total Time: {rs['safe_total_time_min']} min vs {rs['baseline_total_time_min']} min | "
        f"Avg Detour Efficiency: {rs['avg_detour_efficiency']}"
    )
    for rb in result["route_benchmarks"]:
        print(
            f"  {rb['unit_code']:<12} ({rb['zone_id']} -> {rb['destination_id']}): "
            f"A* crossed {rb['astar_hazard_edges_crossed']} hazards "
            f"(eff={rb['astar_detour_efficiency']}, +{rb['astar_detour_overhead_pct']}%) | "
            f"Baseline crossed {rb['baseline_hazard_edges_crossed']} hazards"
        )


if __name__ == "__main__":
    main()
