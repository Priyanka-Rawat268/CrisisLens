"""Realistic Dehradun, Uttarakhand earthquake demo dataset matching Member 1 & 2 contracts.

Provides an M5.6 Dehradun Seismic Zone IV earthquake scenario so Member 3's
Decision Engine, RAG pipeline, and Emergency Console align directly with
Members 1 and 2's earthquake outputs.
"""

from datetime import datetime, timezone

from src.contracts import (
    AffectedZone,
    GeoPoint,
    Hospital,
    Incident,
    ResourceUnit,
    RoadHazard,
    Shelter,
)


def get_dehradun_demo_scenario() -> dict:
    """Return a strongly-typed Dehradun earthquake emergency scenario."""
    incident = Incident(
        id="INC-DDN-2026-001",
        hazard_type="earthquake",
        title="M5.6 Sub-Himalayan Earthquake (Dehradun Seismic Zone IV)",
        severity=8.4,
        magnitude=5.6,
        depth_km=12.4,
        rainfall_mm_hr=None,
        river_discharge_m3s=None,
        location=GeoPoint(lat=30.3255, lon=78.0437),
        occurred_at=datetime(2026, 9, 14, 6, 30, tzinfo=timezone.utc),
    )

    zones = [
        AffectedZone(
            id="Z-CLOCK",
            name="Clock Tower / Paltan Bazar",
            centroid=GeoPoint(lat=30.3245, lon=78.0419),
            polygon=[
                (30.331, 78.034),
                (30.331, 78.050),
                (30.318, 78.050),
                (30.318, 78.034),
            ],
            population=42000,
            vulnerability_index=0.84,
            risk_score=9.1,
            risk_tier="Critical",
            predicted_demand=22,
        ),
        AffectedZone(
            id="Z-RISPANA",
            name="Rispana Pul Riverbank",
            centroid=GeoPoint(lat=30.3015, lon=78.0558),
            polygon=[
                (30.308, 78.048),
                (30.308, 78.064),
                (30.295, 78.064),
                (30.295, 78.048),
            ],
            population=31500,
            vulnerability_index=0.79,
            risk_score=8.5,
            risk_tier="Critical",
            predicted_demand=18,
        ),
        AffectedZone(
            id="Z-PATEL",
            name="Patel Nagar / ISBT Corridor",
            centroid=GeoPoint(lat=30.2962, lon=78.0124),
            polygon=[
                (30.303, 78.004),
                (30.303, 78.021),
                (30.289, 78.021),
                (30.289, 78.004),
            ],
            population=28000,
            vulnerability_index=0.65,
            risk_score=6.8,
            risk_tier="High",
            predicted_demand=14,
        ),
        AffectedZone(
            id="Z-RAJPUR",
            name="Rajpur Road Foothills",
            centroid=GeoPoint(lat=30.3540, lon=78.0660),
            polygon=[
                (30.361, 78.058),
                (30.361, 78.074),
                (30.347, 78.074),
                (30.347, 78.058),
            ],
            population=19500,
            vulnerability_index=0.45,
            risk_score=4.9,
            risk_tier="Medium",
            predicted_demand=8,
        ),
        AffectedZone(
            id="Z-CLEMENT",
            name="Clement Town",
            centroid=GeoPoint(lat=30.2686, lon=77.9930),
            polygon=[
                (30.275, 77.985),
                (30.275, 78.001),
                (30.262, 78.001),
                (30.262, 77.985),
            ],
            population=24000,
            vulnerability_index=0.38,
            risk_score=3.2,
            risk_tier="Low",
            predicted_demand=4,
        ),
    ]

    # Intentionally constrained beds at Doon Hospital so nearest-first overflows it
    # while OR-Tools balances load across SMI Hospital, Max, and Coronation!
    hospitals = [
        Hospital(
            id="H-DOON",
            name="Government Doon Medical College Hospital",
            location=GeoPoint(lat=30.3198, lon=78.0372),
            total_beds=220,
            available_beds=10,
            trauma_capable=True,
        ),
        Hospital(
            id="H-SMI",
            name="Shri Mahant Indiresh Hospital",
            location=GeoPoint(lat=30.3038, lon=78.0195),
            total_beds=300,
            available_beds=24,
            trauma_capable=True,
        ),
        Hospital(
            id="H-CORONATION",
            name="Coronation District Hospital",
            location=GeoPoint(lat=30.3267, lon=78.0531),
            total_beds=140,
            available_beds=14,
            trauma_capable=False,
        ),
        Hospital(
            id="H-MAX",
            name="Max Super Speciality Hospital Dehradun",
            location=GeoPoint(lat=30.3712, lon=78.0815),
            total_beds=200,
            available_beds=22,
            trauma_capable=True,
        ),
    ]

    shelters = [
        Shelter(
            id="S-PARADE",
            name="Parade Ground Relief Camp",
            location=GeoPoint(lat=30.3238, lon=78.0462),
            total_capacity=400,
            available_capacity=120,
        ),
        Shelter(
            id="S-ISBT",
            name="ISBT Community Relief Shelter",
            location=GeoPoint(lat=30.2891, lon=77.9985),
            total_capacity=350,
            available_capacity=150,
        ),
    ]

    units = [
        ResourceUnit(
            id="U-AMB-01",
            unit_code="AMB-108-01",
            unit_type="ambulance",
            capacity_patients=4,
            location=GeoPoint(lat=30.3210, lon=78.0385),
        ),
        ResourceUnit(
            id="U-AMB-02",
            unit_code="AMB-108-02",
            unit_type="ambulance",
            capacity_patients=4,
            location=GeoPoint(lat=30.3150, lon=78.0450),
        ),
        ResourceUnit(
            id="U-AMB-03",
            unit_code="AMB-108-03",
            unit_type="ambulance",
            capacity_patients=4,
            location=GeoPoint(lat=30.3080, lon=78.0250),
        ),
        ResourceUnit(
            id="U-AMB-04",
            unit_code="AMB-108-04",
            unit_type="ambulance",
            capacity_patients=4,
            location=GeoPoint(lat=30.3340, lon=78.0550),
        ),
        ResourceUnit(
            id="U-AMB-05",
            unit_code="AMB-108-05",
            unit_type="ambulance",
            capacity_patients=4,
            location=GeoPoint(lat=30.2950, lon=78.0100),
        ),
        ResourceUnit(
            id="U-AMB-06",
            unit_code="AMB-108-06",
            unit_type="ambulance",
            capacity_patients=4,
            location=GeoPoint(lat=30.3520, lon=78.0650),
        ),
        ResourceUnit(
            id="U-SDRF-01",
            unit_code="SDRF-TEAM-01",
            unit_type="rescue_team",
            capacity_patients=10,
            location=GeoPoint(lat=30.3100, lon=78.0510),
        ),
        ResourceUnit(
            id="U-SDRF-02",
            unit_code="SDRF-TEAM-02",
            unit_type="rescue_team",
            capacity_patients=10,
            location=GeoPoint(lat=30.2990, lon=78.0180),
        ),
        ResourceUnit(
            id="U-NDRF-01",
            unit_code="NDRF-TEAM-01",
            unit_type="rescue_team",
            capacity_patients=12,
            location=GeoPoint(lat=30.2740, lon=77.9970),
        ),
    ]

    road_hazards = [
        RoadHazard(
            id="HAZ-RISPANA-COLLAPSE",
            incident_id=incident.id,
            hazard_status="blocked",
            center=GeoPoint(lat=30.3075, lon=78.0525),
            radius_meters=350.0,
            severity_penalty=10.0,
            description="Rispana Bridge abutment structural collapse blocking crossing",
        ),
        RoadHazard(
            id="HAZ-PRINCECHOWK-BLOCK",
            incident_id=incident.id,
            hazard_status="blocked",
            center=GeoPoint(lat=30.3175, lon=78.0385),
            radius_meters=220.0,
            severity_penalty=10.0,
            description="Building debris collapse blocking Prince Chowk arterial intersection",
        ),
        RoadHazard(
            id="HAZ-ECROAD-DAMAGED",
            incident_id=incident.id,
            hazard_status="damaged",
            center=GeoPoint(lat=30.3230, lon=78.0490),
            radius_meters=250.0,
            severity_penalty=4.5,
            description="Seismic pavement fissures along EC Road; reduced emergency vehicle speed",
        ),
    ]

    return {
        "incident": incident,
        "zones": zones,
        "hospitals": hospitals,
        "shelters": shelters,
        "units": units,
        "road_hazards": road_hazards,
    }
