"""Automated tests and baseline benchmarks for Member 3's Decision Engine."""

from src.contracts import GeoPoint, ResourceUnit, RoadHazard
from src.db.seed_demo_data import get_dehradun_demo_scenario
from src.decision.allocator import (
    benchmark_allocation,
    compute_zone_priority_int,
    normalize_risk_score,
    solve_nearest_first_baseline,
    solve_resource_allocation,
)
from src.decision.road_graph import build_synthetic_road_graph
from src.decision.router import apply_hazards_to_graph, benchmark_routing
from src.decision.service import run_decision_pipeline


def test_risk_score_normalization_preserves_tier_ordering():
    """Normalized risk_score in [0, 1] must never invert Critical > High > Medium > Low."""
    scenario = get_dehradun_demo_scenario()
    zones = scenario["zones"]
    critical_z = next(z for z in zones if z.risk_tier == "Critical")
    high_z = next(z for z in zones if z.risk_tier == "High")

    # Even if upstream sends an extreme 0-100 score, normalization clamps R_norm <= 1.0.
    high_extreme = high_z.model_copy(update={"risk_score": 99.0})
    assert normalize_risk_score(99.0, risk_score_max=100.0) == 0.99
    assert compute_zone_priority_int(critical_z, risk_score_max=100.0) > compute_zone_priority_int(
        high_extreme, risk_score_max=100.0
    )


def test_ortools_respects_hard_capacities_role_rules_and_beats_baseline():
    """OR-Tools enforces capacities & role compatibility and outperforms naive baseline."""
    scenario = get_dehradun_demo_scenario()
    result = benchmark_allocation(
        incident_id=scenario["incident"].id,
        zones=scenario["zones"],
        hospitals=scenario["hospitals"],
        shelters=scenario["shelters"],
        units=scenario["units"],
    )

    optimized = result["optimized"]
    baseline = result["baseline"]

    # Hard capacity & role compatibility checks on OR-Tools.
    assert optimized.metrics.capacity_violations == 0
    assert optimized.metrics.hospital_overflow_events == 0
    assert optimized.metrics.incompatible_assignments == 0
    assert optimized.metrics.hospital_max_load_pct <= 100.0
    assert optimized.metrics.priority_multiplier_guarantee is not None
    assert optimized.metrics.priority_multiplier_guarantee > 0
    assert all(rem >= 0 for rem in optimized.hospital_remaining_beds.values())
    assert all(rem >= 0 for rem in optimized.shelter_remaining_capacity.values())

    # Role check: ambulances only -> hospitals; rescue teams only -> shelters.
    for a in optimized.assignments:
        if a.unit_type == "ambulance":
            assert a.destination_type == "hospital"
        elif a.unit_type == "rescue_team":
            assert a.destination_type == "shelter"

    # Naive nearest-first suffers capacity violations and/or incompatible assignments.
    assert (
        baseline.metrics.capacity_violations > 0
        or baseline.metrics.incompatible_assignments > 0
    )
    assert optimized.metrics.critical_high_unmet_demand <= baseline.metrics.critical_high_unmet_demand
    assert optimized.metrics.total_assigned_victims > 0


def test_non_transport_reconnaissance_unit_uses_separate_dispatch_var():
    """Reconnaissance units can deploy to zones with 0 transported victims."""
    scenario = get_dehradun_demo_scenario()
    recon_unit = ResourceUnit(
        id="U-RECON-01",
        unit_code="RECON-UAV-01",
        unit_type="rescue_team",
        capacity_patients=0,
        can_transport_patients=False,
        mission_mode="reconnaissance",
        location=GeoPoint(lat=30.320, lon=78.040),
    )

    res = solve_resource_allocation(
        incident_id=scenario["incident"].id,
        zones=scenario["zones"],
        hospitals=scenario["hospitals"],
        shelters=scenario["shelters"],
        units=[recon_unit],
    )

    assert len(res.assignments) == 1
    assert res.assignments[0].mission_mode == "reconnaissance"
    assert res.assignments[0].assigned_victims == 0
    assert res.metrics.units_used == 1
    assert res.metrics.total_assigned_victims == 0


def test_ortools_handles_empty_units_gracefully():
    """Allocator returns clean zero-assignment metrics when no units are available."""
    scenario = get_dehradun_demo_scenario()
    offline_units = [u.model_copy(update={"status": "offline"}) for u in scenario["units"]]

    res = solve_resource_allocation(
        incident_id=scenario["incident"].id,
        zones=scenario["zones"],
        hospitals=scenario["hospitals"],
        shelters=scenario["shelters"],
        units=offline_units,
    )

    assert res.assignments == []
    assert res.metrics.units_available == 0
    assert res.metrics.total_assigned_victims == 0
    assert res.metrics.unmet_demand == sum(z.predicted_demand for z in scenario["zones"])


def test_nearest_first_baseline_executes_cleanly():
    """Baseline solver assigns every available unit when demand exists."""
    scenario = get_dehradun_demo_scenario()
    res = solve_nearest_first_baseline(
        incident_id=scenario["incident"].id,
        zones=scenario["zones"],
        hospitals=scenario["hospitals"],
        shelters=scenario["shelters"],
        units=scenario["units"],
    )
    assert res.solver_mode == "nearest_first"
    assert res.metrics.units_used == len(scenario["units"])


def test_safe_routing_avoids_flooded_and_blocked_edges():
    """A* and Dijkstra must detour around flooded/blocked roads crossed by baseline."""
    graph = build_synthetic_road_graph(
        origin_lat=30.280,
        origin_lon=78.000,
        rows=7,
        cols=7,
        step_deg=0.01,
    )

    origin = GeoPoint(lat=30.280, lon=78.000)
    destination = GeoPoint(lat=30.280, lon=78.060)

    hazards = [
        RoadHazard(
            id="HAZ-FLOOD-MID",
            incident_id="INC-TEST",
            hazard_status="flooded",
            center=GeoPoint(lat=30.280, lon=78.030),
            radius_meters=600.0,
            description="Bridge flooded on main southern road",
        )
    ]

    bench = benchmark_routing(graph, origin, destination, hazards)
    astar = bench["astar"]
    dijkstra = bench["dijkstra"]
    baseline = bench["shortest_baseline"]

    assert baseline.reachable is True
    assert baseline.hazard_edges_crossed > 0

    assert astar.reachable is True
    assert astar.avoided_hazards is True
    assert astar.hazard_edges_crossed == 0
    assert astar.detour_overhead_pct > 0.0
    assert 0.0 < astar.detour_efficiency < 1.0

    # Admissible A* must match Dijkstra optimal distance.
    assert dijkstra.reachable is True
    assert bench["comparison"]["astar_matches_dijkstra_distance"] is True
    assert astar.geojson["geometry"]["type"] == "LineString"


def test_damaged_road_applies_time_penalty():
    """Damaged roads remain passable but incur travel_time penalty."""
    graph = build_synthetic_road_graph(
        origin_lat=30.280, origin_lon=78.000, rows=3, cols=3, step_deg=0.01
    )
    hazards = [
        RoadHazard(
            id="HAZ-DMG",
            incident_id="INC-TEST",
            hazard_status="damaged",
            center=GeoPoint(lat=30.280, lon=78.010),
            radius_meters=300.0,
            severity_penalty=5.0,
        )
    ]

    safe_graph, affected = apply_hazards_to_graph(graph, hazards)
    assert len(affected) > 0
    assert safe_graph.number_of_edges() == graph.number_of_edges()


def test_end_to_end_decision_pipeline_on_dehradun_scenario():
    """Full Decision Engine pipeline produces allocations + safe routes + routing summary."""
    scenario = get_dehradun_demo_scenario()
    graph = build_synthetic_road_graph(
        origin_lat=30.260,
        origin_lon=77.980,
        rows=13,
        cols=12,
        step_deg=0.01,
    )

    output = run_decision_pipeline(
        incident=scenario["incident"],
        zones=scenario["zones"],
        hospitals=scenario["hospitals"],
        shelters=scenario["shelters"],
        units=scenario["units"],
        road_hazards=scenario["road_hazards"],
        graph=graph,
        algorithm="astar",
    )

    assert output["incident_id"] == "INC-DDN-2026-001"
    assert output["routing_summary"]["safe_completion_rate_pct"] == 100.0
    assert output["routing_summary"]["safe_hazard_edges_crossed"] == 0
    assert len(output["mission_routes"]) > 0
    for mr in output["mission_routes"]:
        assert mr["unit_to_zone_route"].reachable is True
        assert mr["zone_to_destination_route"].reachable is True
        assert mr["zone_to_destination_route"].hazard_edges_crossed == 0
