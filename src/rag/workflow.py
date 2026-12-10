"""LangGraph stateful workflow orchestrating Decision Engine + Grounded RAG (Synopsis §4.8).

Most nodes are deterministic functions (DB fetch, OR-Tools + NetworkX routing,
pgvector retrieval, numerical claim validation). Only one node invokes the LLM.
"""

import json
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from src.config import get_settings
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
from src.db.seed_demo_data import get_dehradun_demo_scenario
from src.decision.road_graph import build_synthetic_road_graph
from src.decision.service import run_decision_pipeline
from src.rag.indexer import retrieve_relevant_protocols
from src.rag.validator import collect_verified_numbers, validate_report_numbers


class CrisisReportState(TypedDict, total=False):
    incident_id: str
    algorithm: RoutingAlgorithm
    use_live_llm: bool
    incident: Incident
    zones: list[AffectedZone]
    hospitals: list[Hospital]
    shelters: list[Shelter]
    units: list[ResourceUnit]
    road_hazards: list[RoadHazard]
    graph: Any
    decision_output: dict[str, Any]
    rag_query: str
    retrieved_protocols: list[dict[str, Any]]
    retrieval_backend: str
    draft_report: str
    llm_provider: str
    validated_report: str
    validation_passed: bool
    groundedness_score: float
    flagged_claims: list[dict[str, Any]]


def _node_load_context(state: CrisisReportState) -> dict[str, Any]:
    """Node 1 (Deterministic): Load scenario contracts if not pre-supplied."""
    if state.get("incident") is not None:
        return {}
    scenario = get_dehradun_demo_scenario()
    graph = state.get("graph") or build_synthetic_road_graph(
        origin_lat=30.260,
        origin_lon=77.980,
        rows=60,
        cols=55,
        step_deg=0.002,
    )
    return {
        "incident": scenario["incident"],
        "zones": scenario["zones"],
        "hospitals": scenario["hospitals"],
        "shelters": scenario["shelters"],
        "units": scenario["units"],
        "road_hazards": scenario["road_hazards"],
        "graph": graph,
    }


def _node_run_decision(state: CrisisReportState) -> dict[str, Any]:
    """Node 2 (Deterministic): Execute OR-Tools allocation & hazard-aware safe routing."""
    if state.get("decision_output") is not None:
        return {}
    decision_output = run_decision_pipeline(
        incident=state["incident"],
        zones=state["zones"],
        hospitals=state["hospitals"],
        shelters=state["shelters"],
        units=state["units"],
        road_hazards=state["road_hazards"],
        graph=state["graph"],
        algorithm=state.get("algorithm", "astar"),
    )
    return {"decision_output": decision_output}


def _node_retrieve_protocols(state: CrisisReportState) -> dict[str, Any]:
    """Node 3 (Deterministic): Retrieve NDMA/SDMA SOP chunks from pgvector."""
    query_text, protocols, backend = retrieve_relevant_protocols(
        incident=state["incident"],
        zones=state["zones"],
        top_k=3,
        use_live_api=state.get("use_live_llm", True),
    )
    return {
        "rag_query": query_text,
        "retrieved_protocols": protocols,
        "retrieval_backend": backend,
    }


def _build_deterministic_fallback_report(state: CrisisReportState) -> str:
    """Grounded structured situation briefing when no LLM API key is configured."""
    inc = state["incident"]
    zones = sorted(state["zones"], key=lambda z: z.risk_score, reverse=True)
    alloc = state["decision_output"]["allocation_benchmark"]["optimized"]
    m = alloc.metrics
    protocols = state.get("retrieved_protocols", [])

    top_zones = ", ".join(
        f"{z.name} ({z.risk_tier}, risk score {z.risk_score}, demand {z.predicted_demand})"
        for z in zones[:3]
    )
    dispatch_lines = "\n".join(
        f"- {a.unit_code} dispatched to {a.zone_name} transporting {a.assigned_victims} victims to {a.destination_name} ({a.est_time_min} min, {a.total_distance_km} km)."
        for a in alloc.assignments[:5]
    )
    proto_lines = "\n".join(
        f"- [{p['source_file']}, Page {p['page_number']}] {p['content']}"
        for p in protocols
    )

    return (
        f"## Situation Briefing: {inc.title}\n\n"
        f"**Verified Telemetry:** Hazard type is {inc.hazard_type} with severity {inc.severity}. "
        f"Highest-risk zones: {top_zones}.\n\n"
        f"**Allocation Summary:** OR-Tools assigned {m.total_assigned_victims} of {m.total_demand} predicted victims "
        f"across {m.units_used} units with {m.hospital_overflow_events} hospital overflow events "
        f"(max hospital load {m.hospital_max_load_pct}%, average response time {m.avg_response_time_min} min).\n\n"
        f"**Priority Dispatches:**\n{dispatch_lines}\n\n"
        f"**Applicable NDMA/SDMA Protocols:**\n{proto_lines}"
    )


def _node_generate_report(state: CrisisReportState) -> dict[str, Any]:
    """Node 4 (LLM Step): Generate plain-English briefing grounded strictly in verified facts."""
    settings = get_settings()
    use_live = state.get("use_live_llm", True)
    has_key = bool(
        settings.gemini_api_key and not settings.gemini_api_key.startswith("your_")
    )

    if not (use_live and has_key):
        return {
            "draft_report": _build_deterministic_fallback_report(state),
            "llm_provider": "deterministic_template_fallback",
        }

    from google import genai

    inc = state["incident"]
    alloc = state["decision_output"]["allocation_benchmark"]["optimized"]
    verified_payload = {
        "incident": {
            "id": inc.id,
            "hazard_type": inc.hazard_type,
            "title": inc.title,
            "severity": inc.severity,
            "magnitude": inc.magnitude,
            "rainfall_mm_hr": inc.rainfall_mm_hr,
            "river_discharge_m3s": inc.river_discharge_m3s,
        },
        "zones": [
            {
                "name": z.name,
                "risk_tier": z.risk_tier,
                "risk_score": z.risk_score,
                "predicted_demand": z.predicted_demand,
                "population": z.population,
            }
            for z in state["zones"]
        ],
        "allocation_metrics": alloc.metrics.model_dump(),
        "assignments": [a.model_dump() for a in alloc.assignments],
        "road_hazards": [
            {
                "id": h.id,
                "status": h.hazard_status,
                "description": h.description,
            }
            for h in state["road_hazards"]
        ],
    }

    protocols_text = "\n\n".join(
        f"[{p['source_file']} Page {p['page_number']}]: {p['content']}"
        for p in state.get("retrieved_protocols", [])
    )

    prompt = (
        "You are an emergency operations briefing assistant for Crisis Lens.\n"
        "STRICT GROUNDING RULES:\n"
        "1. Use ONLY the verified numbers present in VERIFIED_FACTS_JSON below.\n"
        "2. Do NOT perform new math, totals, or estimates; do NOT invent casualties, beds, or times.\n"
        "3. Cite relevant SOP actions from RETRIEVED_PROTOCOLS.\n"
        "4. Write a concise Markdown Situation Report with sections: Incident Overview, Priority Dispatch Plan, Hazard-Safe Routing, and SOP Actions.\n\n"
        f"VERIFIED_FACTS_JSON:\n{json.dumps(verified_payload, indent=2)}\n\n"
        f"RETRIEVED_PROTOCOLS:\n{protocols_text}"
    )

    client = genai.Client(api_key=settings.gemini_api_key)
    last_err: Exception | None = None
    for model_name in dict.fromkeys([settings.gemini_model, "gemini-3.5-flash"]):
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
            )
            if response.text:
                return {
                    "draft_report": response.text,
                    "llm_provider": f"gemini:{model_name}",
                }
        except Exception as exc:
            last_err = exc

    err_label = type(last_err).__name__ if last_err else "EmptyResponse"
    return {
        "draft_report": _build_deterministic_fallback_report(state),
        "llm_provider": f"deterministic_template_fallback ({err_label})",
    }


def _node_validate_report(state: CrisisReportState) -> dict[str, Any]:
    """Node 5 (Deterministic): Verify every number in draft_report against DB/Decision facts."""
    alloc = state["decision_output"]["allocation_benchmark"]["optimized"]
    routes: list[RouteResult] = []
    for mr in state["decision_output"].get("mission_routes", []):
        routes.append(mr["unit_to_zone_route"])
        routes.append(mr["zone_to_destination_route"])

    verified_nums = collect_verified_numbers(
        incident=state["incident"],
        zones=state["zones"],
        hospitals=state["hospitals"],
        shelters=state["shelters"],
        road_hazards=state["road_hazards"],
        allocation=alloc,
        routes=routes,
    )

    audit = validate_report_numbers(state["draft_report"], verified_nums)
    return {
        "validated_report": audit["validated_markdown"],
        "validation_passed": audit["validation_passed"],
        "groundedness_score": audit["groundedness_score"],
        "flagged_claims": audit["flagged_claims"],
    }


def build_crisis_report_graph():
    """Compile the 5-node LangGraph StateGraph for Crisis Lens."""
    builder = StateGraph(CrisisReportState)
    builder.add_node("load_context", _node_load_context)
    builder.add_node("run_decision", _node_run_decision)
    builder.add_node("retrieve_protocols", _node_retrieve_protocols)
    builder.add_node("generate_report", _node_generate_report)
    builder.add_node("validate_report", _node_validate_report)

    builder.add_edge(START, "load_context")
    builder.add_edge("load_context", "run_decision")
    builder.add_edge("run_decision", "retrieve_protocols")
    builder.add_edge("retrieve_protocols", "generate_report")
    builder.add_edge("generate_report", "validate_report")
    builder.add_edge("validate_report", END)

    return builder.compile()
