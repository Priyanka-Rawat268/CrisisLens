"""Capacity-constrained emergency resource & shelter allocation engine.

Implements:
1. Google OR-Tools CP-SAT optimization with:
   - Normalized risk score `R_norm in [0, 1]` added to tier weights (`P_z = W_z + R_norm`).
   - Mathematically guaranteed priority multiplier `M = C_max + 1` derived from
     the worst-case total travel-time + preference penalty `C_max`, proving
     victim rescue priority dominates travel-time savings.
   - Hard role-compatibility constraints (ambulances -> hospitals only;
     patient-evacuating rescue teams -> shelters only).
   - Separate dispatch variables `r_{u,z}` for non-transport reconnaissance /
     evacuation-assistance missions (which legitimately transport 0 victims).
2. Naive nearest-first baseline for Chapter 4.9 benchmarking.
"""

from collections import defaultdict
from dataclasses import dataclass
from typing import Callable
from uuid import uuid4

from ortools.sat.python import cp_model

from src.contracts import (
    AffectedZone,
    AllocationAssignment,
    AllocationMetrics,
    AllocationResult,
    DestinationType,
    GeoPoint,
    Hospital,
    ResourceUnit,
    RiskTier,
    Shelter,
    SolverMode,
)
from src.decision.geo import estimate_travel_minutes, haversine_km

RISK_TIER_PRIORITY: dict[RiskTier, int] = {
    "Critical": 40,
    "High": 25,
    "Medium": 12,
    "Low": 5,
}

# Integer precision scale for `P_z = W_z + R_norm` (two decimal places).
PRIORITY_PRECISION_SCALE = 100
TIME_COST_SCALE = 10
NON_TRAUMA_PENALTY = 100
RECON_MISSION_VALUE = 1

TravelFn = Callable[[GeoPoint, GeoPoint], tuple[float, float]]


@dataclass(frozen=True)
class _DestinationNode:
    id: str
    name: str
    dest_type: DestinationType
    capacity: int
    location: GeoPoint
    trauma_capable: bool = False


def normalize_risk_score(risk_score: float, risk_score_max: float = 10.0) -> float:
    """Normalize `risk_score` to `[0.0, 1.0]` on a documented upper bound.

    If an upstream model reports `0-100` scores while `risk_score_max` defaults
    to `10.0`, callers should pass `risk_score_max=100.0`; values above
    `risk_score_max` are clamped to `1.0` so tier ordering (`40 > 25 > 12 > 5`)
    can never be inverted.
    """
    if risk_score_max <= 0:
        raise ValueError("risk_score_max must be positive")
    return min(1.0, max(0.0, risk_score / risk_score_max))


def compute_zone_priority_int(
    zone: AffectedZone,
    risk_score_max: float = 10.0,
) -> int:
    """Compute scaled integer priority `int(round((W_z + R_norm) * 100))`."""
    r_norm = normalize_risk_score(zone.risk_score, risk_score_max=risk_score_max)
    p_z = RISK_TIER_PRIORITY[zone.risk_tier] + r_norm
    return int(round(p_z * PRIORITY_PRECISION_SCALE))


def is_role_compatible(
    unit: ResourceUnit,
    dest_type: DestinationType,
    trauma_capable: bool = True,
    require_trauma_hospital: bool = False,
) -> bool:
    """Enforce hard emergency role compatibility between unit and destination."""
    if unit.mission_mode == "reconnaissance" or not unit.can_transport_patients:
        return False
    if unit.unit_type == "ambulance":
        if dest_type != "hospital":
            return False
        if require_trauma_hospital and not trauma_capable:
            return False
        return True
    if unit.unit_type == "rescue_team":
        return dest_type == "shelter"
    return False


def _default_travel(a: GeoPoint, b: GeoPoint) -> tuple[float, float]:
    """Fallback straight-line road factor estimate when no graph matrix is passed."""
    road_km = haversine_km(a, b) * 1.25
    return road_km, estimate_travel_minutes(road_km, speed_kph=35.0)


def _collect_destinations(
    hospitals: list[Hospital],
    shelters: list[Shelter],
) -> list[_DestinationNode]:
    """Unify hospitals and shelters into a single typed destination list."""
    nodes = [
        _DestinationNode(
            id=h.id,
            name=h.name,
            dest_type="hospital",
            capacity=h.available_beds,
            location=h.location,
            trauma_capable=h.trauma_capable,
        )
        for h in hospitals
    ]
    nodes.extend(
        _DestinationNode(
            id=s.id,
            name=s.name,
            dest_type="shelter",
            capacity=s.available_capacity,
            location=s.location,
            trauma_capable=False,
        )
        for s in shelters
    )
    return nodes


def _build_result(
    run_id: str,
    incident_id: str,
    solver_mode: SolverMode,
    assignments: list[AllocationAssignment],
    zones: list[AffectedZone],
    hospitals: list[Hospital],
    shelters: list[Shelter],
    available_units: list[ResourceUnit],
    priority_multiplier_guarantee: int | None = None,
) -> AllocationResult:
    """Compute standardized evaluation metrics and remaining capacities."""
    zone_served: dict[str, int] = defaultdict(int)
    hospital_used: dict[str, int] = defaultdict(int)
    shelter_used: dict[str, int] = defaultdict(int)

    for a in assignments:
        if a.mission_mode == "transport":
            zone_served[a.zone_id] += a.assigned_victims
            if a.destination_type == "hospital":
                hospital_used[a.destination_id] += a.assigned_victims
            else:
                shelter_used[a.destination_id] += a.assigned_victims

    zone_unmet = {
        z.id: max(0, z.predicted_demand - zone_served[z.id]) for z in zones
    }
    hospital_remaining = {
        h.id: max(0, h.available_beds - hospital_used[h.id]) for h in hospitals
    }
    shelter_remaining = {
        s.id: max(0, s.available_capacity - shelter_used[s.id]) for s in shelters
    }

    total_demand = sum(z.predicted_demand for z in zones)
    total_assigned = sum(
        a.assigned_victims for a in assignments if a.mission_mode == "transport"
    )
    unmet_demand = max(0, total_demand - total_assigned)
    critical_high_unmet = sum(
        zone_unmet[z.id]
        for z in zones
        if z.risk_tier in ("Critical", "High")
    )

    hosp_overflow = sum(
        1 for h in hospitals if hospital_used[h.id] > h.available_beds
    )
    shelt_overflow = sum(
        1 for s in shelters if shelter_used[s.id] > s.available_capacity
    )
    max_load_pct = 0.0
    for h in hospitals:
        if h.available_beds > 0:
            load_pct = (hospital_used[h.id] / h.available_beds) * 100.0
            max_load_pct = max(max_load_pct, load_pct)
        elif hospital_used[h.id] > 0:
            max_load_pct = max(max_load_pct, 999.0)

    units_used = len({a.unit_id for a in assignments})
    units_avail = len(available_units)
    utilization_pct = (units_used / units_avail * 100.0) if units_avail else 0.0
    total_dist = sum(a.total_distance_km for a in assignments)
    total_time = sum(a.est_time_min for a in assignments)
    avg_time = (total_time / len(assignments)) if assignments else 0.0
    incompatible_count = sum(1 for a in assignments if not a.role_compatible)

    metrics = AllocationMetrics(
        solver_mode=solver_mode,
        total_demand=total_demand,
        total_assigned_victims=total_assigned,
        unmet_demand=unmet_demand,
        critical_high_unmet_demand=critical_high_unmet,
        units_used=units_used,
        units_available=units_avail,
        unit_utilization_pct=round(utilization_pct, 2),
        total_travel_distance_km=round(total_dist, 3),
        total_travel_time_min=round(total_time, 2),
        avg_response_time_min=round(avg_time, 2),
        hospital_overflow_events=hosp_overflow,
        shelter_overflow_events=shelt_overflow,
        capacity_violations=hosp_overflow + shelt_overflow,
        hospital_max_load_pct=round(max_load_pct, 2),
        incompatible_assignments=incompatible_count,
        priority_multiplier_guarantee=priority_multiplier_guarantee,
    )

    return AllocationResult(
        run_id=run_id,
        incident_id=incident_id,
        solver_mode=solver_mode,
        assignments=assignments,
        metrics=metrics,
        hospital_remaining_beds=hospital_remaining,
        shelter_remaining_capacity=shelter_remaining,
        zone_unmet_demand=zone_unmet,
    )


def solve_resource_allocation(
    incident_id: str,
    zones: list[AffectedZone],
    hospitals: list[Hospital],
    shelters: list[Shelter],
    units: list[ResourceUnit],
    travel_fn: TravelFn | None = None,
    run_id: str | None = None,
    time_limit_sec: float = 5.0,
    risk_score_max: float = 10.0,
    require_trauma_hospital: bool = False,
) -> AllocationResult:
    """Allocate available units to zones & destinations using Google OR-Tools CP-SAT.

    Enforces:
    - Hard hospital bed and shelter capacity caps (`<= capacity`).
    - Hard role compatibility (`ambulance -> hospital`, `rescue_team -> shelter`).
    - Separate binary variables `r_{u,z}` for non-transport reconnaissance units.
    - Mathematically guaranteed priority multiplier `M = C_max + 1`.
    """
    run_id = run_id or str(uuid4())
    travel = travel_fn or _default_travel
    available_units = [u for u in units if u.status == "available"]
    active_zones = [z for z in zones if z.predicted_demand > 0]
    destinations = [
        d for d in _collect_destinations(hospitals, shelters) if d.capacity > 0
    ]

    if not available_units or not active_zones or not destinations:
        return _build_result(
            run_id,
            incident_id,
            "ortools",
            [],
            zones,
            hospitals,
            shelters,
            available_units,
        )

    model = cp_model.CpModel()
    x: dict[tuple[int, int, int], cp_model.IntVar] = {}
    v: dict[tuple[int, int, int], cp_model.IntVar] = {}
    r: dict[tuple[int, int], cp_model.IntVar] = {}

    leg_metrics: dict[tuple[int, int, int], tuple[float, float, float, float]] = {}
    recon_metrics: dict[tuple[int, int], tuple[float, float]] = {}
    candidate_penalties: dict[tuple[int, int, int], int] = {}
    max_single_edge_cost = 0

    for ui, unit in enumerate(available_units):
        is_recon = (
            unit.mission_mode == "reconnaissance" or not unit.can_transport_patients
        )
        for zi, zone in enumerate(active_zones):
            u_to_z_km, u_to_z_min = travel(unit.location, zone.centroid)

            if is_recon:
                r_var = model.new_bool_var(f"r_{ui}_{zi}")
                r[(ui, zi)] = r_var
                recon_metrics[(ui, zi)] = (u_to_z_km, u_to_z_min)
                edge_cost = int(round(u_to_z_min * TIME_COST_SCALE))
                max_single_edge_cost = max(max_single_edge_cost, edge_cost)
                continue

            for di, dest in enumerate(destinations):
                if not is_role_compatible(
                    unit,
                    dest.dest_type,
                    trauma_capable=dest.trauma_capable,
                    require_trauma_hospital=require_trauma_hospital,
                ):
                    continue

                max_victims = min(
                    unit.capacity_patients, zone.predicted_demand, dest.capacity
                )
                if max_victims <= 0:
                    continue

                z_to_d_km, z_to_d_min = travel(zone.centroid, dest.location)
                total_km = u_to_z_km + z_to_d_km
                total_min = u_to_z_min + z_to_d_min

                x_var = model.new_bool_var(f"x_{ui}_{zi}_{di}")
                v_var = model.new_int_var(0, max_victims, f"v_{ui}_{zi}_{di}")
                model.add(v_var <= max_victims * x_var)
                model.add(v_var >= x_var)

                x[(ui, zi, di)] = x_var
                v[(ui, zi, di)] = v_var
                leg_metrics[(ui, zi, di)] = (u_to_z_km, z_to_d_km, total_km, total_min)

                pref_penalty = (
                    NON_TRAUMA_PENALTY
                    if (
                        unit.unit_type == "ambulance"
                        and dest.dest_type == "hospital"
                        and not dest.trauma_capable
                    )
                    else 0
                )
                edge_cost = int(round(total_min * TIME_COST_SCALE)) + pref_penalty
                candidate_penalties[(ui, zi, di)] = edge_cost
                max_single_edge_cost = max(max_single_edge_cost, edge_cost)

    # Worst-case total travel + preference penalty across all available units.
    c_max = len(available_units) * max_single_edge_cost
    # Guarantee 1 unit of scaled priority (0.01 * P_z) for 1 victim > C_max.
    victim_multiplier = c_max + 1

    objective_terms: list[cp_model.LinearExpr] = []
    zone_priorities = {
        zi: compute_zone_priority_int(zone, risk_score_max=risk_score_max)
        for zi, zone in enumerate(active_zones)
    }

    for (ui, zi, di), v_var in v.items():
        x_var = x[(ui, zi, di)]
        p_z_int = zone_priorities[zi]
        edge_cost = candidate_penalties[(ui, zi, di)]
        objective_terms.append(p_z_int * victim_multiplier * v_var)
        objective_terms.append(-edge_cost * x_var)

    for (ui, zi), r_var in r.items():
        p_z_int = zone_priorities[zi]
        _, u_to_z_min = recon_metrics[(ui, zi)]
        edge_cost = int(round(u_to_z_min * TIME_COST_SCALE))
        objective_terms.append(p_z_int * RECON_MISSION_VALUE * victim_multiplier * r_var)
        objective_terms.append(-edge_cost * r_var)

    # Constraint 1: Each available unit performs at most one mission per wave.
    for ui in range(len(available_units)):
        unit_vars = [x[k] for k in x if k[0] == ui] + [r[k] for k in r if k[0] == ui]
        if unit_vars:
            model.add(sum(unit_vars) <= 1)

    # Constraint 2: Never exceed predicted victim demand per zone.
    for zi, zone in enumerate(active_zones):
        zone_victims = [v[k] for k in v if k[1] == zi]
        if zone_victims:
            model.add(sum(zone_victims) <= zone.predicted_demand)

    # Constraint 3: Hard hospital bed & shelter capacity limits.
    for di, dest in enumerate(destinations):
        dest_victims = [v[k] for k in v if k[2] == di]
        if dest_victims:
            model.add(sum(dest_victims) <= dest.capacity)

    if objective_terms:
        model.maximize(sum(objective_terms))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit_sec
    status = solver.solve(model)

    assignments: list[AllocationAssignment] = []
    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        for (ui, zi, di), x_var in x.items():
            if solver.value(x_var) == 1:
                unit = available_units[ui]
                zone = active_zones[zi]
                dest = destinations[di]
                assigned_count = solver.value(v[(ui, zi, di)])
                u_to_z_km, z_to_d_km, total_km, total_min = leg_metrics[(ui, zi, di)]

                assignments.append(
                    AllocationAssignment(
                        unit_id=unit.id,
                        unit_code=unit.unit_code,
                        unit_type=unit.unit_type,
                        mission_mode="transport",
                        role_compatible=True,
                        zone_id=zone.id,
                        zone_name=zone.name,
                        destination_type=dest.dest_type,
                        destination_id=dest.id,
                        destination_name=dest.name,
                        assigned_victims=assigned_count,
                        unit_to_zone_km=round(u_to_z_km, 3),
                        zone_to_dest_km=round(z_to_d_km, 3),
                        total_distance_km=round(total_km, 3),
                        est_time_min=round(total_min, 2),
                    )
                )

        # Include any non-transport reconnaissance assignments (0 victims) cleanly.
        fallback_dest = destinations[0]
        for (ui, zi), r_var in r.items():
            if solver.value(r_var) == 1:
                unit = available_units[ui]
                zone = active_zones[zi]
                u_to_z_km, u_to_z_min = recon_metrics[(ui, zi)]
                assignments.append(
                    AllocationAssignment(
                        unit_id=unit.id,
                        unit_code=unit.unit_code,
                        unit_type=unit.unit_type,
                        mission_mode="reconnaissance",
                        role_compatible=True,
                        zone_id=zone.id,
                        zone_name=zone.name,
                        destination_type=fallback_dest.dest_type,
                        destination_id="RECON-ON-SCENE",
                        destination_name="On-Scene Reconnaissance / Support",
                        assigned_victims=0,
                        unit_to_zone_km=round(u_to_z_km, 3),
                        zone_to_dest_km=0.0,
                        total_distance_km=round(u_to_z_km, 3),
                        est_time_min=round(u_to_z_min, 2),
                    )
                )

    assignments.sort(key=lambda a: (a.est_time_min, a.unit_code))
    return _build_result(
        run_id,
        incident_id,
        "ortools",
        assignments,
        zones,
        hospitals,
        shelters,
        available_units,
        priority_multiplier_guarantee=victim_multiplier,
    )


def solve_nearest_first_baseline(
    incident_id: str,
    zones: list[AffectedZone],
    hospitals: list[Hospital],
    shelters: list[Shelter],
    units: list[ResourceUnit],
    travel_fn: TravelFn | None = None,
    run_id: str | None = None,
) -> AllocationResult:
    """Naive nearest-first baseline for evaluating OR-Tools optimization.

    Dispatches each available unit to its geographically closest zone with
    remaining demand, and routes victims to the closest facility overall
    regardless of capacity limits or medical role compatibility.
    """
    run_id = run_id or str(uuid4())
    travel = travel_fn or _default_travel
    available_units = [u for u in units if u.status == "available"]
    remaining_demand = {z.id: z.predicted_demand for z in zones if z.predicted_demand > 0}
    zone_by_id = {z.id: z for z in zones}
    all_destinations = _collect_destinations(hospitals, shelters)

    assignments: list[AllocationAssignment] = []

    for unit in available_units:
        active_zone_ids = [zid for zid, rem in remaining_demand.items() if rem > 0]
        if not active_zone_ids or not all_destinations:
            break

        best_zone = min(
            (zone_by_id[zid] for zid in active_zone_ids),
            key=lambda z: travel(unit.location, z.centroid)[1],
        )

        # Naive nearest-first picks closest facility without capacity/role optimization.
        best_dest = min(
            all_destinations,
            key=lambda d: travel(best_zone.centroid, d.location)[1],
        )

        if unit.mission_mode == "reconnaissance" or not unit.can_transport_patients:
            victims = 0
            mission_mode = "reconnaissance"
            compatible = True
        else:
            victims = min(unit.capacity_patients, remaining_demand[best_zone.id])
            remaining_demand[best_zone.id] -= victims
            mission_mode = "transport"
            compatible = is_role_compatible(
                unit,
                best_dest.dest_type,
                trauma_capable=best_dest.trauma_capable,
            )

        u_to_z_km, u_to_z_min = travel(unit.location, best_zone.centroid)
        z_to_d_km, z_to_d_min = travel(best_zone.centroid, best_dest.location)

        assignments.append(
            AllocationAssignment(
                unit_id=unit.id,
                unit_code=unit.unit_code,
                unit_type=unit.unit_type,
                mission_mode=mission_mode,
                role_compatible=compatible,
                zone_id=best_zone.id,
                zone_name=best_zone.name,
                destination_type=best_dest.dest_type,
                destination_id=best_dest.id,
                destination_name=best_dest.name,
                assigned_victims=victims,
                unit_to_zone_km=round(u_to_z_km, 3),
                zone_to_dest_km=round(z_to_d_km, 3),
                total_distance_km=round(u_to_z_km + z_to_d_km, 3),
                est_time_min=round(u_to_z_min + z_to_d_min, 2),
            )
        )

    return _build_result(
        run_id,
        incident_id,
        "nearest_first",
        assignments,
        zones,
        hospitals,
        shelters,
        available_units,
    )


def benchmark_allocation(
    incident_id: str,
    zones: list[AffectedZone],
    hospitals: list[Hospital],
    shelters: list[Shelter],
    units: list[ResourceUnit],
    travel_fn: TravelFn | None = None,
    risk_score_max: float = 10.0,
) -> dict:
    """Run both OR-Tools and Nearest-First baseline and return side-by-side deltas."""
    optimized = solve_resource_allocation(
        incident_id,
        zones,
        hospitals,
        shelters,
        units,
        travel_fn=travel_fn,
        risk_score_max=risk_score_max,
    )
    baseline = solve_nearest_first_baseline(
        incident_id, zones, hospitals, shelters, units, travel_fn=travel_fn
    )

    return {
        "optimized": optimized,
        "baseline": baseline,
        "comparison": {
            "capacity_violations_prevented": (
                baseline.metrics.capacity_violations
                - optimized.metrics.capacity_violations
            ),
            "overflow_events_prevented": (
                baseline.metrics.hospital_overflow_events
                - optimized.metrics.hospital_overflow_events
            ),
            "incompatible_assignments_prevented": (
                baseline.metrics.incompatible_assignments
                - optimized.metrics.incompatible_assignments
            ),
            "critical_high_unmet_reduction": (
                baseline.metrics.critical_high_unmet_demand
                - optimized.metrics.critical_high_unmet_demand
            ),
            "unmet_demand_delta": (
                optimized.metrics.unmet_demand - baseline.metrics.unmet_demand
            ),
            "total_travel_time_delta_min": round(
                optimized.metrics.total_travel_time_min
                - baseline.metrics.total_travel_time_min,
                2,
            ),
            "avg_response_time_delta_min": round(
                optimized.metrics.avg_response_time_min
                - baseline.metrics.avg_response_time_min,
                2,
            ),
        },
    }
