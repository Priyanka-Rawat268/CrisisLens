"""Shared Pydantic data contracts between Members 1, 2, and 3.

Member 1 supplies normalized incidents, civic infrastructure (hospitals,
shelters, resource units), and road hazard geometries.
Member 2 supplies affected zones with risk scores, risk tiers, and predicted
victim demand.
Member 3 consumes these contracts to run the Decision Engine (OR-Tools
allocation + NetworkX hazard-aware routing), Grounded RAG reporting, and the
Emergency Console frontend.
"""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


HazardType = Literal["earthquake", "flood"]
RiskTier = Literal["Low", "Medium", "High", "Critical"]
UnitType = Literal["ambulance", "rescue_team"]
UnitStatus = Literal["available", "dispatched", "offline"]
DestinationType = Literal["hospital", "shelter"]
RoadHazardStatus = Literal["flooded", "blocked", "damaged"]
SolverMode = Literal["ortools", "nearest_first"]
RoutingAlgorithm = Literal["astar", "dijkstra", "shortest_baseline"]


class GeoPoint(BaseModel):
    """WGS84 geographic point."""

    lat: float = Field(..., ge=-90.0, le=90.0)
    lon: float = Field(..., ge=-180.0, le=180.0)


class Incident(BaseModel):
    """Normalized hazard event produced by Member 1's ingestion pipeline."""

    id: str
    hazard_type: HazardType
    title: str
    severity: float = Field(..., ge=0.0, description="Normalized severity on 0-10 scale")
    location: GeoPoint
    occurred_at: datetime
    magnitude: float | None = None
    depth_km: float | None = None
    rainfall_mm_hr: float | None = None
    river_discharge_m3s: float | None = None


class AffectedZone(BaseModel):
    """Risk-scored geographic zone produced by Member 2's intelligence layer."""

    id: str
    name: str
    centroid: GeoPoint
    polygon: list[tuple[float, float]] = Field(
        default_factory=list,
        description="List of (lat, lon) vertices defining the zone boundary",
    )
    population: int = Field(..., ge=0)
    vulnerability_index: float = Field(0.5, ge=0.0, le=1.0)
    risk_score: float = Field(..., ge=0.0)
    risk_tier: RiskTier
    predicted_demand: int = Field(..., ge=0, description="Estimated victims needing evacuation/care")


class Hospital(BaseModel):
    """Hospital facility and real-time bed capacity from Member 1."""

    id: str
    name: str
    location: GeoPoint
    total_beds: int = Field(..., ge=0)
    available_beds: int = Field(..., ge=0)
    trauma_capable: bool = True


class Shelter(BaseModel):
    """Emergency shelter facility and remaining capacity from Member 1."""

    id: str
    name: str
    location: GeoPoint
    total_capacity: int = Field(..., ge=0)
    available_capacity: int = Field(..., ge=0)


class ResourceUnit(BaseModel):
    """Dispatchable ambulance or rescue team from Member 1."""

    id: str
    unit_code: str
    unit_type: UnitType
    capacity_patients: int = Field(..., ge=0)
    can_transport_patients: bool = True
    mission_mode: Literal["transport", "reconnaissance"] = "transport"
    status: UnitStatus = "available"
    location: GeoPoint


class RoadHazard(BaseModel):
    """Flooded, blocked, or seismically damaged road zone from Member 1."""

    id: str
    incident_id: str
    hazard_status: RoadHazardStatus
    center: GeoPoint
    radius_meters: float = Field(..., gt=0.0)
    severity_penalty: float = Field(
        default=5.0,
        ge=1.0,
        description="Travel cost multiplier when status is 'damaged'; blocked/flooded are impassable",
    )
    description: str = ""


class AllocationAssignment(BaseModel):
    """Single dispatch assignment: unit -> affected zone -> hospital/shelter."""

    unit_id: str
    unit_code: str
    unit_type: UnitType
    mission_mode: Literal["transport", "reconnaissance"] = "transport"
    role_compatible: bool = True
    zone_id: str
    zone_name: str
    destination_type: DestinationType
    destination_id: str
    destination_name: str
    assigned_victims: int = Field(..., ge=0)
    unit_to_zone_km: float = Field(..., ge=0.0)
    zone_to_dest_km: float = Field(..., ge=0.0)
    total_distance_km: float = Field(..., ge=0.0)
    est_time_min: float = Field(..., ge=0.0)


class AllocationMetrics(BaseModel):
    """Evaluation metrics for benchmarking OR-Tools vs Nearest-First baseline."""

    solver_mode: SolverMode
    total_demand: int
    total_assigned_victims: int
    unmet_demand: int
    critical_high_unmet_demand: int
    units_used: int
    units_available: int
    unit_utilization_pct: float
    total_travel_distance_km: float
    total_travel_time_min: float
    avg_response_time_min: float
    hospital_overflow_events: int
    shelter_overflow_events: int = 0
    capacity_violations: int = 0
    hospital_max_load_pct: float
    incompatible_assignments: int = 0
    priority_multiplier_guarantee: int | None = None


class AllocationResult(BaseModel):
    """Full output of the resource & shelter allocation engine."""

    run_id: str
    incident_id: str
    solver_mode: SolverMode
    assignments: list[AllocationAssignment]
    metrics: AllocationMetrics
    hospital_remaining_beds: dict[str, int]
    shelter_remaining_capacity: dict[str, int]
    zone_unmet_demand: dict[str, int]


class RouteResult(BaseModel):
    """Output of safe road routing between two points."""

    algorithm: RoutingAlgorithm
    origin: GeoPoint
    destination: GeoPoint
    avoided_hazards: bool
    reachable: bool
    hazard_edges_crossed: int
    total_distance_km: float
    est_time_min: float
    detour_overhead_pct: float = 0.0
    detour_efficiency: float = 1.0
    coordinates: list[tuple[float, float]] = Field(
        default_factory=list,
        description="Ordered (lat, lon) path coordinates for Leaflet Polyline",
    )
    geojson: dict = Field(default_factory=dict)
