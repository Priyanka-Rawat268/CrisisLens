"""PostGIS & pgvector repository queries for Crisis Lens.

Implements:
- Upserting and loading Member 1 & Member 2 contract entities via PostGIS.
- Spatial queries using ST_DWithin, ST_Distance, and ST_Intersects (Synopsis §4.5).
- Persisting Member 3 allocations, safe routes, guideline embeddings, and reports.
- Cosine similarity vector search via pgvector `<=>` operator (Synopsis §4.7).
"""

import json
from typing import Any

from sqlalchemy import text
from sqlalchemy.engine import Connection

from src.contracts import (
    AffectedZone,
    AllocationResult,
    GeoPoint,
    Hospital,
    Incident,
    ResourceUnit,
    RoadHazard,
    RouteResult,
    Shelter,
)


def _polygon_to_wkt(
    coords: list[tuple[float, float]],
    fallback_centroid: GeoPoint | None = None,
) -> str:
    """Convert (lat, lon) polygon ring to closed WGS84 WKT POLYGON((lon lat, ...))."""
    if not coords or len(coords) < 3:
        if fallback_centroid is None:
            raise ValueError("Polygon must have at least 3 points")
        d = 0.005
        c = fallback_centroid
        coords = [
            (c.lat + d, c.lon - d),
            (c.lat + d, c.lon + d),
            (c.lat - d, c.lon + d),
            (c.lat - d, c.lon - d),
        ]
    ring = list(coords)
    if ring[0] != ring[-1]:
        ring.append(ring[0])
    pairs = ", ".join(f"{lon} {lat}" for lat, lon in ring)
    return f"POLYGON(({pairs}))"


def _point_wkt(pt: GeoPoint) -> str:
    return f"SRID=4326;POINT({pt.lon} {pt.lat})"


def _vec_literal(embedding: list[float]) -> str:
    return "[" + ",".join(f"{x:.8f}" for x in embedding) + "]"


def upsert_zones_to_db(
    conn: Connection,
    zones: list[AffectedZone],
    replace_existing: bool = False,
) -> int:
    """Insert or update Member 2's risk-scored zones in PostGIS."""
    if replace_existing and zones:
        keep_ids = [z.id for z in zones]
        placeholders = ", ".join(f":id_{i}" for i in range(len(keep_ids)))
        params = {f"id_{i}": zid for i, zid in enumerate(keep_ids)}
        conn.execute(
            text(f"DELETE FROM zones WHERE id NOT IN ({placeholders})"),
            params,
        )

    for z in zones:
        conn.execute(
            text(
                """
                INSERT INTO zones (
                    id, name, boundary, centroid, population,
                    vulnerability_index, risk_score, risk_tier, predicted_demand
                )
                VALUES (
                    :id, :name, ST_GeomFromText(:poly_wkt, 4326),
                    ST_GeogFromText(:centroid_wkt), :population,
                    :vulnerability_index, :risk_score, :risk_tier, :predicted_demand
                )
                ON CONFLICT (id) DO UPDATE SET
                    name = EXCLUDED.name,
                    boundary = EXCLUDED.boundary,
                    centroid = EXCLUDED.centroid,
                    population = EXCLUDED.population,
                    vulnerability_index = EXCLUDED.vulnerability_index,
                    risk_score = EXCLUDED.risk_score,
                    risk_tier = EXCLUDED.risk_tier,
                    predicted_demand = EXCLUDED.predicted_demand,
                    updated_at = NOW()
                """
            ),
            {
                "id": z.id,
                "name": z.name,
                "poly_wkt": _polygon_to_wkt(z.polygon, fallback_centroid=z.centroid),
                "centroid_wkt": _point_wkt(z.centroid),
                "population": z.population,
                "vulnerability_index": z.vulnerability_index,
                "risk_score": z.risk_score,
                "risk_tier": z.risk_tier,
                "predicted_demand": z.predicted_demand,
            },
        )
    return len(zones)


def seed_scenario_to_db(conn: Connection, scenario: dict[str, Any]) -> None:
    """Upsert a demo/upstream scenario into PostGIS tables."""
    inc: Incident = scenario["incident"]
    conn.execute(
        text(
            """
            INSERT INTO incidents (
                id, hazard_type, title, severity, magnitude, depth_km,
                rainfall_mm_hr, river_discharge_m3s, location, occurred_at
            )
            VALUES (
                :id, :hazard_type, :title, :severity, :magnitude, :depth_km,
                :rainfall_mm_hr, :river_discharge_m3s,
                ST_GeogFromText(:loc_wkt), :occurred_at
            )
            ON CONFLICT (id) DO UPDATE SET
                title = EXCLUDED.title,
                severity = EXCLUDED.severity,
                magnitude = EXCLUDED.magnitude,
                rainfall_mm_hr = EXCLUDED.rainfall_mm_hr,
                river_discharge_m3s = EXCLUDED.river_discharge_m3s,
                location = EXCLUDED.location
            """
        ),
        {
            "id": inc.id,
            "hazard_type": inc.hazard_type,
            "title": inc.title,
            "severity": inc.severity,
            "magnitude": inc.magnitude,
            "depth_km": inc.depth_km,
            "rainfall_mm_hr": inc.rainfall_mm_hr,
            "river_discharge_m3s": inc.river_discharge_m3s,
            "loc_wkt": _point_wkt(inc.location),
            "occurred_at": inc.occurred_at,
        },
    )

    upsert_zones_to_db(conn, scenario["zones"], replace_existing=False)

    for h in scenario["hospitals"]:
        conn.execute(
            text(
                """
                INSERT INTO hospitals (id, name, total_beds, available_beds, trauma_capable, location)
                VALUES (:id, :name, :total_beds, :available_beds, :trauma_capable, ST_GeogFromText(:loc_wkt))
                ON CONFLICT (id) DO UPDATE SET
                    available_beds = EXCLUDED.available_beds,
                    total_beds = EXCLUDED.total_beds
                """
            ),
            {
                "id": h.id,
                "name": h.name,
                "total_beds": h.total_beds,
                "available_beds": h.available_beds,
                "trauma_capable": h.trauma_capable,
                "loc_wkt": _point_wkt(h.location),
            },
        )

    for s in scenario["shelters"]:
        conn.execute(
            text(
                """
                INSERT INTO shelters (id, name, total_capacity, available_capacity, location)
                VALUES (:id, :name, :total_capacity, :available_capacity, ST_GeogFromText(:loc_wkt))
                ON CONFLICT (id) DO UPDATE SET
                    available_capacity = EXCLUDED.available_capacity,
                    total_capacity = EXCLUDED.total_capacity
                """
            ),
            {
                "id": s.id,
                "name": s.name,
                "total_capacity": s.total_capacity,
                "available_capacity": s.available_capacity,
                "loc_wkt": _point_wkt(s.location),
            },
        )

    for u in scenario["units"]:
        conn.execute(
            text(
                """
                INSERT INTO resource_units (id, unit_code, unit_type, capacity_patients, status, location)
                VALUES (:id, :unit_code, :unit_type, :capacity_patients, :status, ST_GeogFromText(:loc_wkt))
                ON CONFLICT (id) DO UPDATE SET
                    status = EXCLUDED.status,
                    location = EXCLUDED.location
                """
            ),
            {
                "id": u.id,
                "unit_code": u.unit_code,
                "unit_type": u.unit_type,
                "capacity_patients": u.capacity_patients,
                "status": u.status,
                "loc_wkt": _point_wkt(u.location),
            },
        )

    for haz in scenario["road_hazards"]:
        conn.execute(
            text(
                """
                INSERT INTO road_hazards (
                    id, incident_id, hazard_status, severity_penalty, affected_area, description
                )
                VALUES (
                    :id, :incident_id, :hazard_status, :severity_penalty,
                    ST_Buffer(ST_GeogFromText(:center_wkt), :radius_m)::geometry,
                    :description
                )
                ON CONFLICT (id) DO UPDATE SET
                    hazard_status = EXCLUDED.hazard_status,
                    severity_penalty = EXCLUDED.severity_penalty,
                    affected_area = EXCLUDED.affected_area,
                    description = EXCLUDED.description
                """
            ),
            {
                "id": haz.id,
                "incident_id": haz.incident_id,
                "hazard_status": haz.hazard_status,
                "severity_penalty": haz.severity_penalty,
                "center_wkt": _point_wkt(haz.center),
                "radius_m": haz.radius_meters,
                "description": haz.description,
            },
        )


def find_hospitals_within_radius(
    conn: Connection,
    incident_id: str,
    radius_meters: float = 10_000.0,
) -> list[dict]:
    """PostGIS ST_DWithin spatial query finding hospitals near an incident epicenter."""
    rows = conn.execute(
        text(
            """
            SELECT
                h.id,
                h.name,
                h.available_beds,
                h.total_beds,
                h.trauma_capable,
                ST_Y(h.location::geometry) AS lat,
                ST_X(h.location::geometry) AS lon,
                ROUND((ST_Distance(h.location, i.location) / 1000.0)::numeric, 3) AS distance_km
            FROM hospitals h
            JOIN incidents i ON i.id = :incident_id
            WHERE ST_DWithin(h.location, i.location, :radius_m)
            ORDER BY distance_km ASC
            """
        ),
        {"incident_id": incident_id, "radius_m": radius_meters},
    ).mappings()
    return [dict(r) for r in rows]


def find_zones_intersecting_hazards(conn: Connection, incident_id: str) -> list[dict]:
    """PostGIS spatial join identifying affected zones overlapping road hazards."""
    rows = conn.execute(
        text(
            """
            SELECT
                z.id AS zone_id,
                z.name AS zone_name,
                z.risk_tier,
                rh.id AS hazard_id,
                rh.hazard_status,
                rh.description
            FROM zones z
            JOIN road_hazards rh
              ON ST_Intersects(z.boundary, rh.affected_area)
            WHERE rh.incident_id = :incident_id
            ORDER BY z.risk_score DESC
            """
        ),
        {"incident_id": incident_id},
    ).mappings()
    return [dict(r) for r in rows]


def save_allocation_and_routes(
    conn: Connection,
    allocation_result: AllocationResult,
    mission_routes: list[dict],
) -> list[int]:
    """Persist OR-Tools/baseline allocations and associated safe routes into PostgreSQL."""
    route_by_unit = {r["unit_id"]: r["zone_to_destination_route"] for r in mission_routes}
    inserted_ids: list[int] = []

    for a in allocation_result.assignments:
        alloc_id = conn.execute(
            text(
                """
                INSERT INTO allocations (
                    run_id, incident_id, solver_mode, unit_id, zone_id,
                    destination_type, destination_id, assigned_victims,
                    est_distance_km, est_time_min
                )
                VALUES (
                    :run_id, :incident_id, :solver_mode, :unit_id, :zone_id,
                    :destination_type, :destination_id, :assigned_victims,
                    :est_distance_km, :est_time_min
                )
                RETURNING id
                """
            ),
            {
                "run_id": allocation_result.run_id,
                "incident_id": allocation_result.incident_id,
                "solver_mode": allocation_result.solver_mode,
                "unit_id": a.unit_id,
                "zone_id": a.zone_id,
                "destination_type": a.destination_type,
                "destination_id": a.destination_id,
                "assigned_victims": a.assigned_victims,
                "est_distance_km": a.total_distance_km,
                "est_time_min": a.est_time_min,
            },
        ).scalar_one()
        inserted_ids.append(alloc_id)

        route: RouteResult | None = route_by_unit.get(a.unit_id)
        if route is not None:
            conn.execute(
                text(
                    """
                    INSERT INTO routes (
                        allocation_id, algorithm, avoided_hazards,
                        hazard_edges_crossed, total_distance_km, est_time_min, path_geojson
                    )
                    VALUES (
                        :allocation_id, :algorithm, :avoided_hazards,
                        :hazard_edges_crossed, :total_distance_km, :est_time_min,
                        CAST(:path_geojson AS jsonb)
                    )
                    """
                ),
                {
                    "allocation_id": alloc_id,
                    "algorithm": route.algorithm,
                    "avoided_hazards": route.avoided_hazards,
                    "hazard_edges_crossed": route.hazard_edges_crossed,
                    "total_distance_km": route.total_distance_km,
                    "est_time_min": route.est_time_min,
                    "path_geojson": json.dumps(route.geojson),
                },
            )

    return inserted_ids


def upsert_guideline_chunks(
    conn: Connection,
    chunks: list[dict[str, Any]],
) -> int:
    """Insert or replace NDMA/SDMA guideline chunks with pgvector embeddings."""
    if not chunks:
        return 0
    source_files = sorted({c["source_file"] for c in chunks})
    for src_file in source_files:
        conn.execute(
            text("DELETE FROM guideline_chunks WHERE source_file = :src"),
            {"src": src_file},
        )

    for ch in chunks:
        conn.execute(
            text(
                """
                INSERT INTO guideline_chunks (
                    source_file, page_number, chunk_index, hazard_type, content, embedding
                )
                VALUES (
                    :source_file, :page_number, :chunk_index, :hazard_type,
                    :content, CAST(:embedding AS vector)
                )
                """
            ),
            {
                "source_file": ch["source_file"],
                "page_number": ch["page_number"],
                "chunk_index": ch["chunk_index"],
                "hazard_type": ch["hazard_type"],
                "content": ch["content"],
                "embedding": _vec_literal(ch["embedding"]),
            },
        )
    return len(chunks)


def search_guidelines_pgvector(
    conn: Connection,
    query_embedding: list[float],
    hazard_type: str | None = None,
    top_k: int = 4,
) -> list[dict[str, Any]]:
    """Retrieve top-K protocol chunks from pgvector using cosine similarity (`1 - <=>`)."""
    where_clause = (
        "WHERE hazard_type IN (:hazard_type, 'general')"
        if hazard_type in ("earthquake", "flood")
        else ""
    )
    rows = conn.execute(
        text(
            f"""
            SELECT
                id,
                source_file,
                page_number,
                chunk_index,
                hazard_type,
                content,
                1 - (embedding <=> CAST(:qvec AS vector)) AS similarity
            FROM guideline_chunks
            {where_clause}
            ORDER BY embedding <=> CAST(:qvec AS vector) ASC
            LIMIT :top_k
            """
        ),
        {
            "qvec": _vec_literal(query_embedding),
            "hazard_type": hazard_type,
            "top_k": top_k,
        },
    ).mappings()
    return [dict(r) for r in rows]


def save_situation_report(
    conn: Connection,
    incident_id: str,
    run_id: str,
    report_markdown: str,
    cited_protocols: list[dict[str, Any]],
    validation_passed: bool,
    groundedness_score: float,
    flagged_claims: list[dict[str, Any]],
) -> int:
    """Persist a verified RAG situation report in PostgreSQL."""
    return conn.execute(
        text(
            """
            INSERT INTO situation_reports (
                incident_id, run_id, report_markdown, cited_protocols,
                validation_passed, groundedness_score, flagged_claims
            )
            VALUES (
                :incident_id, :run_id, :report_markdown, CAST(:cited_protocols AS jsonb),
                :validation_passed, :groundedness_score, CAST(:flagged_claims AS jsonb)
            )
            RETURNING id
            """
        ),
        {
            "incident_id": incident_id,
            "run_id": run_id,
            "report_markdown": report_markdown,
            "cited_protocols": json.dumps(cited_protocols),
            "validation_passed": validation_passed,
            "groundedness_score": groundedness_score,
            "flagged_claims": json.dumps(flagged_claims),
        },
    ).scalar_one()


def load_scenario_from_db(conn: Connection, incident_id: str) -> dict[str, Any] | None:
    """Reconstruct Member 1 & Member 2 Pydantic contracts from PostGIS tables."""
    inc_row = conn.execute(
        text(
            """
            SELECT
                id, hazard_type, title, severity, magnitude, depth_km,
                rainfall_mm_hr, river_discharge_m3s, occurred_at,
                ST_Y(location::geometry) AS lat,
                ST_X(location::geometry) AS lon
            FROM incidents WHERE id = :id
            """
        ),
        {"id": incident_id},
    ).mappings().first()

    if inc_row is None:
        return None

    incident = Incident(
        id=inc_row["id"],
        hazard_type=inc_row["hazard_type"],
        title=inc_row["title"],
        severity=inc_row["severity"],
        magnitude=inc_row["magnitude"],
        depth_km=inc_row["depth_km"],
        rainfall_mm_hr=inc_row["rainfall_mm_hr"],
        river_discharge_m3s=inc_row["river_discharge_m3s"],
        occurred_at=inc_row["occurred_at"],
        location=GeoPoint(lat=inc_row["lat"], lon=inc_row["lon"]),
    )

    zone_rows = conn.execute(
        text(
            """
            SELECT
                id, name, population, vulnerability_index, risk_score, risk_tier,
                predicted_demand,
                ST_Y(centroid::geometry) AS clat,
                ST_X(centroid::geometry) AS clon,
                ST_AsGeoJSON(boundary) AS boundary_geojson
            FROM zones
            """
        )
    ).mappings()
    zones: list[AffectedZone] = []
    for zr in zone_rows:
        ring = json.loads(zr["boundary_geojson"])["coordinates"][0]
        zones.append(
            AffectedZone(
                id=zr["id"],
                name=zr["name"],
                centroid=GeoPoint(lat=zr["clat"], lon=zr["clon"]),
                polygon=[(pt[1], pt[0]) for pt in ring],
                population=zr["population"],
                vulnerability_index=zr["vulnerability_index"],
                risk_score=zr["risk_score"],
                risk_tier=zr["risk_tier"],
                predicted_demand=zr["predicted_demand"],
            )
        )

    hosp_rows = conn.execute(
        text(
            """
            SELECT id, name, total_beds, available_beds, trauma_capable,
                   ST_Y(location::geometry) AS lat, ST_X(location::geometry) AS lon
            FROM hospitals
            """
        )
    ).mappings()
    hospitals = [
        Hospital(
            id=hr["id"],
            name=hr["name"],
            total_beds=hr["total_beds"],
            available_beds=hr["available_beds"],
            trauma_capable=hr["trauma_capable"],
            location=GeoPoint(lat=hr["lat"], lon=hr["lon"]),
        )
        for hr in hosp_rows
    ]

    shelt_rows = conn.execute(
        text(
            """
            SELECT id, name, total_capacity, available_capacity,
                   ST_Y(location::geometry) AS lat, ST_X(location::geometry) AS lon
            FROM shelters
            """
        )
    ).mappings()
    shelters = [
        Shelter(
            id=sr["id"],
            name=sr["name"],
            total_capacity=sr["total_capacity"],
            available_capacity=sr["available_capacity"],
            location=GeoPoint(lat=sr["lat"], lon=sr["lon"]),
        )
        for sr in shelt_rows
    ]

    unit_rows = conn.execute(
        text(
            """
            SELECT id, unit_code, unit_type, capacity_patients, status,
                   ST_Y(location::geometry) AS lat, ST_X(location::geometry) AS lon
            FROM resource_units
            """
        )
    ).mappings()
    units = [
        ResourceUnit(
            id=ur["id"],
            unit_code=ur["unit_code"],
            unit_type=ur["unit_type"],
            capacity_patients=ur["capacity_patients"],
            status=ur["status"],
            location=GeoPoint(lat=ur["lat"], lon=ur["lon"]),
        )
        for ur in unit_rows
    ]

    haz_rows = conn.execute(
        text(
            """
            SELECT id, incident_id, hazard_status, severity_penalty, description,
                   ST_Y(ST_Centroid(affected_area)) AS lat,
                   ST_X(ST_Centroid(affected_area)) AS lon,
                   SQRT(ST_Area(affected_area::geography) / PI()) AS radius_m
            FROM road_hazards
            WHERE incident_id = :incident_id
            """
        ),
        {"incident_id": incident_id},
    ).mappings()
    road_hazards = [
        RoadHazard(
            id=hr["id"],
            incident_id=hr["incident_id"],
            hazard_status=hr["hazard_status"],
            severity_penalty=hr["severity_penalty"],
            center=GeoPoint(lat=hr["lat"], lon=hr["lon"]),
            radius_meters=max(50.0, float(hr["radius_m"] or 250.0)),
            description=hr["description"] or "",
        )
        for hr in haz_rows
    ]

    return {
        "incident": incident,
        "zones": zones,
        "hospitals": hospitals,
        "shelters": shelters,
        "units": units,
        "road_hazards": road_hazards,
    }
