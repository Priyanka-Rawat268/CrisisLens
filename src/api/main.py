"""FastAPI backend exposing Member 3 Decision Engine and Grounded RAG endpoints."""

from functools import lru_cache
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.api.auth import TokenRequest, TokenResponse, create_access_token, verify_jwt_token
from src.config import get_settings
from src.contracts import (
    AffectedZone,
    GeoPoint,
    Hospital,
    Incident,
    ResourceUnit,
    RoadHazard,
    RoutingAlgorithm,
    Shelter,
)
from src.db.repository import (
    find_hospitals_within_radius,
    find_zones_intersecting_hazards,
    load_scenario_from_db,
    save_allocation_and_routes,
    save_situation_report,
    seed_scenario_to_db,
    upsert_zones_to_db,
)
from src.db.seed_demo_data import get_dehradun_demo_scenario
from src.db.session import check_db_health, db_connection
from src.decision.road_graph import build_synthetic_road_graph, fetch_osm_overpass_graph
from src.decision.router import benchmark_routing
from src.decision.service import run_decision_pipeline
from src.rag.indexer import index_guidelines
from src.rag.workflow import build_crisis_report_graph

app = FastAPI(
    title="Crisis Lens — Decision & Grounded RAG API",
    version="0.1.0",
    description="Member 3 API: OR-Tools Allocation, NetworkX/OSM Safe Routing, and LangGraph RAG Reporting",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@lru_cache
def get_road_graph(use_live_osm: bool = False):
    """Return cached OpenStreetMap graph if available, else urban grid fallback."""
    if use_live_osm:
        try:
            return fetch_osm_overpass_graph(cache_dir=get_settings().osm_cache_dir)
        except Exception:
            pass
    return build_synthetic_road_graph(
        origin_lat=30.260,
        origin_lon=77.980,
        rows=60,
        cols=55,
        step_deg=0.002,
    )


# In-memory active upstream payload store so Member 1 & 2 pushes work even when DB is offline.
_ACTIVE_SCENARIO_STORE: dict[str, dict[str, Any]] = {}


def _load_active_scenario(incident_id: str | None = None) -> tuple[dict[str, Any], str]:
    """Load scenario from PostGIS, active upstream push cache, or Dehradun demo seed."""
    demo = get_dehradun_demo_scenario()
    target_id = incident_id or demo["incident"].id

    if target_id in _ACTIVE_SCENARIO_STORE:
        return _ACTIVE_SCENARIO_STORE[target_id], "upstream_push"

    try:
        with db_connection() as conn:
            loaded = load_scenario_from_db(conn, target_id)
            if loaded is not None:
                return loaded, "postgis"
    except Exception:
        pass
    return demo, "demo_memory"


class RouteRequest(BaseModel):
    origin: GeoPoint
    destination: GeoPoint
    incident_id: str | None = None


class UpstreamZonesRequest(BaseModel):
    """Payload from Member 2 (zone risk scores & predicted victim demand)."""

    incident_id: str | None = None
    zones: list[AffectedZone] = Field(..., min_length=1)
    replace_existing: bool = True


class UpstreamScenarioRequest(BaseModel):
    """Combined payload from Member 1 (incident/infrastructure/hazards) & Member 2 (zones)."""

    incident: Incident
    zones: list[AffectedZone] = Field(..., min_length=1)
    hospitals: list[Hospital] | None = None
    shelters: list[Shelter] | None = None
    units: list[ResourceUnit] | None = None
    road_hazards: list[RoadHazard] = Field(default_factory=list)


class DecisionRunRequest(BaseModel):
    incident_id: str | None = None
    algorithm: RoutingAlgorithm = "astar"
    zones: list[AffectedZone] | None = Field(
        default=None,
        description="Optional inline Member 2 zones override for one-shot optimization",
    )
    risk_score_max: float = Field(default=10.0, gt=0.0)
    persist_to_db: bool = True


class ReportRequest(BaseModel):
    incident_id: str | None = None
    algorithm: RoutingAlgorithm = "astar"
    zones: list[AffectedZone] | None = None
    use_live_llm: bool = True
    persist_to_db: bool = True


class IngestRequest(BaseModel):
    documents_dir: str = Field(default="documents")
    use_live_api: bool = True


@app.post("/api/auth/token", response_model=TokenResponse)
def login_for_access_token(body: TokenRequest) -> TokenResponse:
    """Issue a Bearer JWT for protected emergency coordinator endpoints."""
    settings = get_settings()
    if (
        body.username != settings.coordinator_username
        or body.password != settings.coordinator_password
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid coordinator credentials",
        )
    token = create_access_token(subject=body.username, role="coordinator")
    return TokenResponse(
        access_token=token,
        expires_in_minutes=settings.jwt_expire_minutes,
    )


@app.get("/api/health")
def health() -> dict[str, Any]:
    """Report database (PostGIS + pgvector) and road graph status."""
    graph = get_road_graph(use_live_osm=False)
    return {
        "status": "ok",
        "database": check_db_health(),
        "road_graph": {
            "nodes": graph.number_of_nodes(),
            "edges": graph.number_of_edges(),
        },
    }


@app.post("/api/db/seed")
def seed_demo_database(_user: dict = Depends(verify_jwt_token)) -> dict[str, Any]:
    """Seed the Dehradun compound scenario into PostgreSQL + PostGIS (requires JWT)."""
    demo = get_dehradun_demo_scenario()
    with db_connection() as conn:
        seed_scenario_to_db(conn, demo)
        nearby_hospitals = find_hospitals_within_radius(conn, demo["incident"].id, 10_000.0)
        hazard_zones = find_zones_intersecting_hazards(conn, demo["incident"].id)
    return {
        "seeded_incident_id": demo["incident"].id,
        "postgis_hospitals_within_10km": len(nearby_hospitals),
        "postgis_zones_intersecting_hazards": len(hazard_zones),
    }


@app.get("/api/dashboard/overview")
def dashboard_overview(incident_id: str | None = None) -> dict[str, Any]:
    """Return normalized incident, zones, hospitals, shelters, units, and hazards for Leaflet."""
    scenario, source = _load_active_scenario(incident_id)
    return {
        "data_source": source,
        "incident": scenario["incident"].model_dump(),
        "zones": [z.model_dump() for z in scenario["zones"]],
        "hospitals": [h.model_dump() for h in scenario["hospitals"]],
        "shelters": [s.model_dump() for s in scenario["shelters"]],
        "units": [u.model_dump() for u in scenario["units"]],
        "road_hazards": [rh.model_dump() for rh in scenario["road_hazards"]],
    }


@app.post("/api/upstream/zones")
def ingest_member2_zones(
    body: UpstreamZonesRequest,
    _user: dict = Depends(verify_jwt_token),
) -> dict[str, Any]:
    """Receive Member 2's risk-scored zones & predicted demand (requires JWT)."""
    scenario, _ = _load_active_scenario(body.incident_id)
    target_id = body.incident_id or scenario["incident"].id

    updated_scenario = dict(scenario)
    if body.replace_existing:
        updated_scenario["zones"] = body.zones
    else:
        existing = {z.id: z for z in scenario["zones"]}
        for z in body.zones:
            existing[z.id] = z
        updated_scenario["zones"] = list(existing.values())

    _ACTIVE_SCENARIO_STORE[target_id] = updated_scenario

    stored_db = False
    try:
        with db_connection() as conn:
            upsert_zones_to_db(conn, body.zones, replace_existing=body.replace_existing)
        stored_db = True
    except Exception:
        stored_db = False

    return {
        "incident_id": target_id,
        "zones_received": len(body.zones),
        "total_active_zones": len(updated_scenario["zones"]),
        "stored_in_postgis": stored_db,
        "zones": [z.model_dump() for z in updated_scenario["zones"]],
    }


@app.post("/api/upstream/scenario")
def ingest_upstream_scenario(
    body: UpstreamScenarioRequest,
    _user: dict = Depends(verify_jwt_token),
) -> dict[str, Any]:
    """Receive full Member 1 (incident/civic/hazards) + Member 2 (zones) load (requires JWT)."""
    demo = get_dehradun_demo_scenario()
    scenario_dict = {
        "incident": body.incident,
        "zones": body.zones,
        "hospitals": body.hospitals if body.hospitals is not None else demo["hospitals"],
        "shelters": body.shelters if body.shelters is not None else demo["shelters"],
        "units": body.units if body.units is not None else demo["units"],
        "road_hazards": body.road_hazards,
    }
    _ACTIVE_SCENARIO_STORE[body.incident.id] = scenario_dict

    stored_db = False
    try:
        with db_connection() as conn:
            seed_scenario_to_db(conn, scenario_dict)
        stored_db = True
    except Exception:
        stored_db = False

    return {
        "incident_id": body.incident.id,
        "zones_received": len(scenario_dict["zones"]),
        "hospitals_count": len(scenario_dict["hospitals"]),
        "shelters_count": len(scenario_dict["shelters"]),
        "units_count": len(scenario_dict["units"]),
        "road_hazards_count": len(scenario_dict["road_hazards"]),
        "stored_in_postgis": stored_db,
    }


@app.post("/api/decision/run")
def run_decision_endpoint(
    body: DecisionRunRequest,
    _user: dict = Depends(verify_jwt_token),
) -> dict[str, Any]:
    """Run OR-Tools vs Nearest-First allocation and hazard-aware routing (requires JWT)."""
    scenario, source = _load_active_scenario(body.incident_id)
    zones = body.zones if body.zones is not None else scenario["zones"]
    if body.zones is not None:
        source = "inline_payload"
    graph = get_road_graph(use_live_osm=False)

    result = run_decision_pipeline(
        incident=scenario["incident"],
        zones=zones,
        hospitals=scenario["hospitals"],
        shelters=scenario["shelters"],
        units=scenario["units"],
        road_hazards=scenario["road_hazards"],
        graph=graph,
        algorithm=body.algorithm,
        risk_score_max=body.risk_score_max,
    )

    persisted_ids: list[int] = []
    if body.persist_to_db and source == "postgis":
        try:
            with db_connection() as conn:
                persisted_ids = save_allocation_and_routes(
                    conn,
                    result["allocation_benchmark"]["optimized"],
                    result["mission_routes"],
                )
        except Exception:
            persisted_ids = []

    return {
        "data_source": source,
        "persisted_allocation_ids": persisted_ids,
        "incident_id": result["incident_id"],
        "allocation_benchmark": {
            "optimized": result["allocation_benchmark"]["optimized"].model_dump(),
            "baseline": result["allocation_benchmark"]["baseline"].model_dump(),
            "comparison": result["allocation_benchmark"]["comparison"],
        },
        "mission_routes": [
            {
                "unit_id": mr["unit_id"],
                "unit_code": mr["unit_code"],
                "zone_id": mr["zone_id"],
                "destination_id": mr["destination_id"],
                "unit_to_zone_route": mr["unit_to_zone_route"].model_dump(),
                "zone_to_destination_route": mr["zone_to_destination_route"].model_dump(),
            }
            for mr in result["mission_routes"]
        ],
        "route_benchmarks": result["route_benchmarks"],
        "routing_summary": result["routing_summary"],
    }


@app.post("/api/decision/route")
def route_comparison_endpoint(body: RouteRequest) -> dict[str, Any]:
    """Compare safe A*/Dijkstra routes against hazard-unaware shortest baseline."""
    scenario, _ = _load_active_scenario(body.incident_id)
    graph = get_road_graph(use_live_osm=False)
    bench = benchmark_routing(
        graph, body.origin, body.destination, scenario["road_hazards"]
    )
    return {
        "astar": bench["astar"].model_dump(),
        "dijkstra": bench["dijkstra"].model_dump(),
        "shortest_baseline": bench["shortest_baseline"].model_dump(),
        "comparison": bench["comparison"],
    }


@app.post("/api/rag/ingest")
def ingest_rag_guidelines(
    body: IngestRequest,
    _user: dict = Depends(verify_jwt_token),
) -> dict[str, Any]:
    """Chunk PDFs in `documents/` with PyMuPDF and upsert embeddings into pgvector (requires JWT)."""
    res = index_guidelines(
        documents_dir=body.documents_dir,
        persist_to_db=True,
        use_live_api=body.use_live_api,
    )
    return {
        "chunks_indexed": res["chunks_indexed"],
        "embedding_provider": res["embedding_provider"],
        "stored_in_pgvector": res["stored_in_pgvector"],
    }


@app.post("/api/reports/generate")
def generate_grounded_report(
    body: ReportRequest,
    _user: dict = Depends(verify_jwt_token),
) -> dict[str, Any]:
    """Run the 5-node LangGraph pipeline to produce a verified situation report (requires JWT)."""
    scenario, source = _load_active_scenario(body.incident_id)
    zones = body.zones if body.zones is not None else scenario["zones"]
    graph = get_road_graph(use_live_osm=False)

    workflow = build_crisis_report_graph()
    final_state = workflow.invoke(
        {
            "incident_id": scenario["incident"].id,
            "algorithm": body.algorithm,
            "use_live_llm": body.use_live_llm,
            "incident": scenario["incident"],
            "zones": zones,
            "hospitals": scenario["hospitals"],
            "shelters": scenario["shelters"],
            "units": scenario["units"],
            "road_hazards": scenario["road_hazards"],
            "graph": graph,
        }
    )

    alloc = final_state["decision_output"]["allocation_benchmark"]["optimized"]
    persisted_report_id = None
    if body.persist_to_db and source == "postgis":
        try:
            with db_connection() as conn:
                persisted_report_id = save_situation_report(
                    conn=conn,
                    incident_id=scenario["incident"].id,
                    run_id=alloc.run_id,
                    report_markdown=final_state["validated_report"],
                    cited_protocols=final_state["retrieved_protocols"],
                    validation_passed=final_state["validation_passed"],
                    groundedness_score=final_state["groundedness_score"],
                    flagged_claims=final_state["flagged_claims"],
                )
        except Exception:
            persisted_report_id = None

    return {
        "incident_id": scenario["incident"].id,
        "run_id": alloc.run_id,
        "persisted_report_id": persisted_report_id,
        "rag_query": final_state["rag_query"],
        "retrieval_backend": final_state["retrieval_backend"],
        "llm_provider": final_state["llm_provider"],
        "validation_passed": final_state["validation_passed"],
        "groundedness_score": final_state["groundedness_score"],
        "flagged_claims": final_state["flagged_claims"],
        "cited_protocols": final_state["retrieved_protocols"],
        "report_markdown": final_state["validated_report"],
    }
