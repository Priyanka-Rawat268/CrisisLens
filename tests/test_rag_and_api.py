"""Tests for Grounded RAG, Numerical Validator, LangGraph workflow, and FastAPI JWT API."""

from fastapi.testclient import TestClient

from src.api.main import app
from src.config import get_settings
from src.db.seed_demo_data import get_dehradun_demo_scenario
from src.decision.allocator import solve_resource_allocation
from src.pdf_processor import chunk_pages
from src.rag.validator import collect_verified_numbers, validate_report_numbers
from src.rag.workflow import build_crisis_report_graph


def test_pdf_chunk_pages_preserves_metadata_and_overlap():
    """Chunker preserves page metadata and infers hazard types."""
    pages = [
        {
            "source_file": "NDMA_Flood_Manual.pdf",
            "page_number": 4,
            "text": ("Flood evacuation requires clear riverbanks and shelter capacity. " * 25).strip(),
        }
    ]
    chunks = chunk_pages(pages, chunk_size=300, chunk_overlap=50)
    assert len(chunks) >= 2
    assert all(c["source_file"] == "NDMA_Flood_Manual.pdf" for c in chunks)
    assert all(c["page_number"] == 4 for c in chunks)
    assert all(c["hazard_type"] == "flood" for c in chunks)


def test_numerical_validator_strips_hallucinated_numbers():
    """Validator passes verified DB metrics and strips sentences with fabricated figures."""
    scenario = get_dehradun_demo_scenario()
    alloc = solve_resource_allocation(
        incident_id=scenario["incident"].id,
        zones=scenario["zones"],
        hospitals=scenario["hospitals"],
        shelters=scenario["shelters"],
        units=scenario["units"],
    )
    verified = collect_verified_numbers(
        incident=scenario["incident"],
        zones=scenario["zones"],
        hospitals=scenario["hospitals"],
        shelters=scenario["shelters"],
        road_hazards=scenario["road_hazards"],
        allocation=alloc,
    )

    draft = (
        f"Severity is {scenario['incident'].severity} and {alloc.metrics.total_assigned_victims} victims were assigned. "
        "However, 99999 victims require immediate airlift to 777 temporary beds."
    )
    audit = validate_report_numbers(draft, verified)

    assert audit["validation_passed"] is False
    assert audit["groundedness_score"] == 0.5
    assert len(audit["flagged_claims"]) == 1
    assert "99999" not in audit["validated_markdown"]
    assert str(alloc.metrics.total_assigned_victims) in audit["validated_markdown"]


def test_langgraph_workflow_runs_end_to_end():
    """5-node LangGraph workflow produces a 100% grounded situation report."""
    graph = build_crisis_report_graph()
    final_state = graph.invoke({"use_live_llm": False, "algorithm": "astar"})

    assert final_state["validation_passed"] is True
    assert final_state["groundedness_score"] == 1.0
    assert len(final_state["retrieved_protocols"]) >= 1
    assert "Situation Briefing" in final_state["validated_report"]


def test_fastapi_jwt_auth_and_endpoints():
    """Protected endpoints require Bearer JWT; authenticated workflow returns valid payloads."""
    client = TestClient(app)
    settings = get_settings()

    # Health & overview are accessible
    health_resp = client.get("/api/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["status"] == "ok"

    overview_resp = client.get("/api/dashboard/overview")
    assert overview_resp.status_code == 200
    assert len(overview_resp.json()["zones"]) == 5

    # Protected route rejects missing JWT
    unauth = client.post("/api/decision/run", json={"algorithm": "astar"})
    assert unauth.status_code == 401

    # Obtain JWT
    tok_resp = client.post(
        "/api/auth/token",
        json={
            "username": settings.coordinator_username,
            "password": settings.coordinator_password,
        },
    )
    assert tok_resp.status_code == 200
    token = tok_resp.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    # Run Decision Engine via API
    dec_resp = client.post(
        "/api/decision/run",
        json={"algorithm": "astar", "persist_to_db": False},
        headers=headers,
    )
    assert dec_resp.status_code == 200
    dec_data = dec_resp.json()
    assert dec_data["allocation_benchmark"]["optimized"]["metrics"]["hospital_overflow_events"] == 0

    # Generate Grounded RAG Report via API
    rep_resp = client.post(
        "/api/reports/generate",
        json={"algorithm": "astar", "use_live_llm": False, "persist_to_db": False},
        headers=headers,
    )
    assert rep_resp.status_code == 200
    rep_data = rep_resp.json()
    assert rep_data["validation_passed"] is True
    assert rep_data["groundedness_score"] == 1.0


def test_upstream_zones_push_and_inline_decision_override():
    """Member 2 can push zones via /api/upstream/zones or inline on /api/decision/run."""
    from src.api.main import _ACTIVE_SCENARIO_STORE

    client = TestClient(app)
    settings = get_settings()

    tok_resp = client.post(
        "/api/auth/token",
        json={
            "username": settings.coordinator_username,
            "password": settings.coordinator_password,
        },
    )
    headers = {"Authorization": f"Bearer {tok_resp.json()['access_token']}"}

    member2_zones = [
        {
            "id": "Z-M2-TEST",
            "name": "Ballupur Chowk Sector",
            "centroid": {"lat": 30.330, "lon": 78.015},
            "polygon": [
                [30.335, 78.010],
                [30.335, 78.020],
                [30.325, 78.020],
                [30.325, 78.010],
            ],
            "population": 18500,
            "vulnerability_index": 0.72,
            "risk_score": 88.0,
            "risk_tier": "Critical",
            "predicted_demand": 15,
        }
    ]

    try:
        # 1. Invalid risk_tier must be rejected with 422
        bad_resp = client.post(
            "/api/upstream/zones",
            json={"zones": [{**member2_zones[0], "risk_tier": "EXTREME"}]},
            headers=headers,
        )
        assert bad_resp.status_code == 422

        # 2. Push valid Member 2 zones payload
        push_resp = client.post(
            "/api/upstream/zones",
            json={"zones": member2_zones},
            headers=headers,
        )
        assert push_resp.status_code == 200
        assert push_resp.json()["zones_received"] == 1

        # 3. Overview & Decision Engine reflect pushed Member 2 zones
        ov = client.get("/api/dashboard/overview").json()
        assert ov["data_source"] == "upstream_push"
        assert ov["zones"][0]["id"] == "Z-M2-TEST"

        dec = client.post(
            "/api/decision/run",
            json={"algorithm": "astar", "risk_score_max": 100.0, "persist_to_db": False},
            headers=headers,
        )
        assert dec.status_code == 200
        assert dec.json()["allocation_benchmark"]["optimized"]["metrics"]["total_demand"] == 15

        # 4. Inline zones override works in a single call
        inline_dec = client.post(
            "/api/decision/run",
            json={
                "algorithm": "astar",
                "zones": [{**member2_zones[0], "predicted_demand": 9}],
                "risk_score_max": 100.0,
                "persist_to_db": False,
            },
            headers=headers,
        )
        assert inline_dec.status_code == 200
        assert inline_dec.json()["data_source"] == "inline_payload"
        assert inline_dec.json()["allocation_benchmark"]["optimized"]["metrics"]["total_demand"] == 9
    finally:
        _ACTIVE_SCENARIO_STORE.clear()
