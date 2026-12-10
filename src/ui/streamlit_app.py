"""Crisis Lens — Member 3 Emergency Console (Streamlit + Leaflet/Folium Demo).

Run with:
    .\\.venv\\Scripts\\python.exe -m streamlit run src/ui/streamlit_app.py
"""

from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import folium
from folium.plugins import HeatMap
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from src.config import get_settings
from src.contracts import RiskTier, RoutingAlgorithm
from src.db.repository import load_scenario_from_db
from src.db.seed_demo_data import get_dehradun_demo_scenario
from src.db.session import check_db_health, db_connection
from src.decision.road_graph import build_synthetic_road_graph
from src.decision.service import run_decision_pipeline
from src.rag.indexer import index_guidelines
from src.rag.validator import collect_verified_numbers, validate_report_numbers
from src.rag.workflow import build_crisis_report_graph

RISK_COLORS: dict[RiskTier, str] = {
    "Critical": "#dc2626",
    "High": "#ea580c",
    "Medium": "#eab308",
    "Low": "#16a34a",
}

HAZARD_COLORS: dict[str, str] = {
    "flooded": "#2563eb",
    "blocked": "#7c2d12",
    "damaged": "#d97706",
}


@st.cache_resource
def load_road_graph():
    """Cache the 3,300-node Dehradun urban road graph across Streamlit reruns."""
    return build_synthetic_road_graph(
        origin_lat=30.260,
        origin_lon=77.980,
        rows=60,
        cols=55,
        step_deg=0.002,
    )


@st.cache_data(ttl=15)
def get_cached_db_status() -> dict:
    """Cache DB connectivity check briefly so UI interactions stay snappy."""
    return check_db_health()


def load_active_scenario(db_connected: bool) -> tuple[dict, str]:
    """Load scenario from PostGIS if running and seeded, else Dehradun demo data."""
    demo = get_dehradun_demo_scenario()
    if db_connected:
        try:
            with db_connection() as conn:
                loaded = load_scenario_from_db(conn, demo["incident"].id)
                if loaded is not None:
                    return loaded, "PostgreSQL + PostGIS"
        except Exception:
            pass
    return demo, "Dehradun Demo Scenario (In-Memory)"


def build_emergency_map(
    scenario: dict,
    decision_output: dict | None,
    graph,
    show_heatmap: bool,
    show_safe_routes: bool,
    show_baseline_routes: bool,
) -> folium.Map:
    """Render Leaflet map with incident, risk polygons, heatmap, hospitals, hazards, and routes."""
    inc = scenario["incident"]
    m = folium.Map(
        location=[inc.location.lat, inc.location.lon],
        zoom_start=12,
        tiles="OpenStreetMap",
    )

    # 1. Risk Heatmap weighted by zone risk_score
    if show_heatmap:
        heat_points = [
            [z.centroid.lat, z.centroid.lon, min(1.0, z.risk_score / 10.0)]
            for z in scenario["zones"]
        ]
        HeatMap(heat_points, radius=42, blur=28, min_opacity=0.35).add_to(m)

    # 2. Affected Zones (Member 2 input)
    for z in scenario["zones"]:
        color = RISK_COLORS[z.risk_tier]
        if z.polygon:
            folium.Polygon(
                locations=z.polygon,
                color=color,
                weight=2,
                fill=True,
                fill_color=color,
                fill_opacity=0.22,
                tooltip=(
                    f"{z.name} | {z.risk_tier} (score {z.risk_score}) | "
                    f"Demand: {z.predicted_demand} | Pop: {z.population:,}"
                ),
            ).add_to(m)

    # 3. Road Hazards (Member 1 input)
    for haz in scenario["road_hazards"]:
        h_color = HAZARD_COLORS.get(haz.hazard_status, "#dc2626")
        folium.Circle(
            location=[haz.center.lat, haz.center.lon],
            radius=haz.radius_meters,
            color=h_color,
            fill=True,
            fill_color=h_color,
            fill_opacity=0.35,
            tooltip=f"{haz.hazard_status.upper()}: {haz.description}",
        ).add_to(m)

    # 4. Incident Epicenter
    extra_line = (
        f"Rainfall: {inc.rainfall_mm_hr} mm/hr | Discharge: {inc.river_discharge_m3s} m³/s"
        if inc.rainfall_mm_hr is not None
        else f"Focal Depth: {inc.depth_km} km | Hazard: {inc.hazard_type.title()}"
    )
    folium.Marker(
        location=[inc.location.lat, inc.location.lon],
        popup=(
            f"<b>{inc.title}</b><br>"
            f"Severity: {inc.severity}/10 | M{inc.magnitude}<br>"
            f"{extra_line}"
        ),
        tooltip=f"Epicenter: {inc.title}",
        icon=folium.Icon(color="red", icon="exclamation-sign"),
    ).add_to(m)

    # 5. Hospitals & Shelters
    rem_beds = (
        decision_output["allocation_benchmark"]["optimized"].hospital_remaining_beds
        if decision_output
        else {}
    )
    for h in scenario["hospitals"]:
        rem = rem_beds.get(h.id, h.available_beds)
        folium.Marker(
            location=[h.location.lat, h.location.lon],
            tooltip=f"Hospital: {h.name} | Beds left: {rem}/{h.available_beds} (Total {h.total_beds})",
            icon=folium.Icon(color="blue", icon="plus-sign"),
        ).add_to(m)

    rem_shelt = (
        decision_output["allocation_benchmark"]["optimized"].shelter_remaining_capacity
        if decision_output
        else {}
    )
    for s in scenario["shelters"]:
        rem = rem_shelt.get(s.id, s.available_capacity)
        folium.Marker(
            location=[s.location.lat, s.location.lon],
            tooltip=f"Shelter: {s.name} | Capacity left: {rem}/{s.available_capacity}",
            icon=folium.Icon(color="green", icon="home"),
        ).add_to(m)

    # 6. Units
    for u in scenario["units"]:
        folium.CircleMarker(
            location=[u.location.lat, u.location.lon],
            radius=5,
            color="#1e293b",
            fill=True,
            fill_color="#38bdf8" if u.unit_type == "ambulance" else "#a855f7",
            fill_opacity=0.95,
            tooltip=f"{u.unit_code} ({u.unit_type}, cap {u.capacity_patients})",
        ).add_to(m)

    # 7. Safe Routes & Baseline Comparison Routes
    if decision_output:
        for mr in decision_output["mission_routes"]:
            if show_safe_routes:
                leg1 = mr["unit_to_zone_route"]
                leg2 = mr["zone_to_destination_route"]
                if leg1.reachable and leg1.coordinates:
                    folium.PolyLine(
                        locations=leg1.coordinates,
                        color="#0284c7",
                        weight=3,
                        opacity=0.8,
                        tooltip=f"{mr['unit_code']} -> {mr['zone_id']} ({leg1.est_time_min} min)",
                    ).add_to(m)
                if leg2.reachable and leg2.coordinates:
                    folium.PolyLine(
                        locations=leg2.coordinates,
                        color="#15803d",
                        weight=4,
                        opacity=0.9,
                        tooltip=(
                            f"SAFE ({leg2.algorithm.upper()}): {mr['zone_id']} -> {mr['destination_id']} | "
                            f"{leg2.total_distance_km} km, {leg2.est_time_min} min, "
                            f"Hazards crossed: {leg2.hazard_edges_crossed}"
                        ),
                    ).add_to(m)

            if show_baseline_routes:
                base = mr.get("baseline_route")
                if base and base.reachable and base.coordinates and base.hazard_edges_crossed > 0:
                    folium.PolyLine(
                        locations=base.coordinates,
                        color="#dc2626",
                        weight=3,
                        dash_array="6 6",
                        opacity=0.9,
                        tooltip=(
                            f"NAIVE BASELINE (UNSAFE): {mr['zone_id']} -> {mr['destination_id']} | "
                            f"Crossed {base.hazard_edges_crossed} hazard edges!"
                        ),
                    ).add_to(m)

    return m


def main() -> None:
    st.set_page_config(
        page_title="Crisis Lens — Emergency Decision Console",
        page_icon="🚨",
        layout="wide",
    )

    st.title("🚨 Crisis Lens — Earthquake Decision & Grounded RAG Console")
    st.caption(
        "Dehradun Seismic Zone IV Demo: OR-Tools Capacity Allocation • NetworkX Seismic-Safe Routing • LangGraph + Gemini Grounded Reporting"
    )

    settings = get_settings()
    has_gemini_key = bool(
        settings.gemini_api_key and not settings.gemini_api_key.startswith("your_")
    )
    graph = load_road_graph()
    db_status = get_cached_db_status()
    scenario, data_source = load_active_scenario(db_status.get("connected", False))

    # Sidebar Controls
    with st.sidebar:
        st.header("Control Panel")
        st.info(f"**Data Source:** {data_source}")

        if db_status.get("connected"):
            st.success(
                f"PostgreSQL Connected (PostGIS {db_status.get('postgis_version')}, "
                f"pgvector {db_status.get('pgvector_version')})"
            )
        else:
            st.warning("PostgreSQL offline — using Dehradun M5.6 Earthquake demo + cosine fallback")

        algorithm: RoutingAlgorithm = st.selectbox(
            "Safe Routing Algorithm",
            options=["astar", "dijkstra"],
            index=0,
        )
        use_live_llm = st.checkbox(
            f"Use Live Gemini LLM ({settings.gemini_model})",
            value=has_gemini_key,
            disabled=not has_gemini_key,
        )
        if not has_gemini_key:
            st.caption("Add GEMINI_API_KEY in .env to enable live Gemini.")

        st.divider()
        st.subheader("Map Layers")
        show_heatmap = st.checkbox("Risk Heatmap", value=True)
        show_safe_routes = st.checkbox("Safe A*/Dijkstra Routes", value=True)
        show_baseline_routes = st.checkbox("Show Unsafe Baseline Detour", value=True)

        st.divider()
        with st.expander("Simulate Member 2 Zone Input", expanded=False):
            st.caption("Adjust predicted victim demand or risk tier to test live re-optimization:")
            for idx, z in enumerate(scenario["zones"]):
                col_a, col_b = st.columns([2, 1])
                new_demand = col_a.number_input(
                    f"{z.name} demand",
                    min_value=0,
                    max_value=200,
                    value=z.predicted_demand,
                    key=f"demand_{z.id}_{idx}",
                )
                new_tier = col_b.selectbox(
                    "Tier",
                    options=["Critical", "High", "Medium", "Low"],
                    index=["Critical", "High", "Medium", "Low"].index(z.risk_tier),
                    key=f"tier_{z.id}_{idx}",
                )
                scenario["zones"][idx] = z.model_copy(
                    update={"predicted_demand": int(new_demand), "risk_tier": new_tier}
                )

        run_btn = st.button(
            "⚡ Run Decision Engine & Generate Report",
            type="primary",
            width="stretch",
        )

    # Run on button click or initial page load
    if run_btn or "pipeline_result" not in st.session_state:
        with st.spinner("Running OR-Tools solver, hazard-safe routing, and LangGraph RAG..."):
            decision_output = run_decision_pipeline(
                incident=scenario["incident"],
                zones=scenario["zones"],
                hospitals=scenario["hospitals"],
                shelters=scenario["shelters"],
                units=scenario["units"],
                road_hazards=scenario["road_hazards"],
                graph=graph,
                algorithm=algorithm,
            )
            workflow = build_crisis_report_graph()
            rag_state = workflow.invoke(
                {
                    "incident_id": scenario["incident"].id,
                    "algorithm": algorithm,
                    "use_live_llm": use_live_llm,
                    "incident": scenario["incident"],
                    "zones": scenario["zones"],
                    "hospitals": scenario["hospitals"],
                    "shelters": scenario["shelters"],
                    "units": scenario["units"],
                    "road_hazards": scenario["road_hazards"],
                    "graph": graph,
                    "decision_output": decision_output,
                }
            )
            st.session_state["pipeline_result"] = {
                "decision_output": decision_output,
                "rag_state": rag_state,
            }

    decision_output = st.session_state["pipeline_result"]["decision_output"]
    rag_state = st.session_state["pipeline_result"]["rag_state"]

    opt = decision_output["allocation_benchmark"]["optimized"]
    base = decision_output["allocation_benchmark"]["baseline"]
    opt_m = opt.metrics
    base_m = base.metrics
    rs = decision_output["routing_summary"]

    # Top KPI Row
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric(
        "Victims Assigned (OR-Tools)",
        f"{opt_m.total_assigned_victims} / {opt_m.total_demand}",
        delta=f"{opt_m.total_assigned_victims - base_m.total_assigned_victims:+d} vs Nearest-First",
    )
    k2.metric(
        "Critical/High Unmet",
        opt_m.critical_high_unmet_demand,
        delta=f"{opt_m.critical_high_unmet_demand - base_m.critical_high_unmet_demand:+d} vs Baseline",
        delta_color="inverse",
    )
    k3.metric(
        "Incompatible / Overflow",
        f"{opt_m.incompatible_assignments} / {opt_m.capacity_violations}",
        delta=f"Baseline: {base_m.incompatible_assignments} incompat, {base_m.capacity_violations} overflow",
        delta_color="off",
    )
    k4.metric(
        "Safe Route Completion",
        f"{rs['safe_completion_rate_pct']}%",
        delta=f"{rs['safe_hazard_edges_crossed']} hazards (Baseline: {rs['baseline_hazard_edges_crossed']})",
        delta_color="off",
    )
    k5.metric(
        "Report Groundedness",
        f"{int(rag_state['groundedness_score'] * 100)}%",
        delta="Verified" if rag_state["validation_passed"] else "Claims Stripped",
    )

    tab_map, tab_alloc, tab_rag, tab_pdfs = st.tabs(
        [
            "🗺️ Interactive Map",
            "🚑 Dispatch & Benchmarks",
            "📄 Grounded AI Briefing",
            "📚 NDMA/SDMA PDFs",
        ]
    )

    with tab_map:
        st.caption(
            "Green lines = safe detour routes • Dashed red lines = naive shortest path crossing collapsed/blocked roads • Circles = collapsed/blocked/fissured road hazards"
        )
        fmap = build_emergency_map(
            scenario,
            decision_output,
            graph,
            show_heatmap=show_heatmap,
            show_safe_routes=show_safe_routes,
            show_baseline_routes=show_baseline_routes,
        )
        st_folium(fmap, width=None, height=560, returned_objects=[])

    with tab_alloc:
        col_left, col_right = st.columns([3, 2])
        with col_left:
            st.subheader("OR-Tools Optimized Dispatch Plan")
            assign_df = pd.DataFrame([a.model_dump() for a in opt.assignments])
            if not assign_df.empty:
                st.dataframe(
                    assign_df[
                        [
                            "unit_code",
                            "unit_type",
                            "zone_name",
                            "destination_name",
                            "assigned_victims",
                            "total_distance_km",
                            "est_time_min",
                            "role_compatible",
                        ]
                    ],
                    width="stretch",
                    hide_index=True,
                )

            st.subheader("Safe Routing Benchmark (Per Mission)")
            route_df = pd.DataFrame(decision_output["route_benchmarks"])
            if not route_df.empty:
                st.dataframe(route_df, width="stretch", hide_index=True)

        with col_right:
            st.subheader("OR-Tools vs. Nearest-First")
            bench_df = pd.DataFrame(
                [
                    ("Total Demand", opt_m.total_demand, base_m.total_demand),
                    ("Assigned Victims", opt_m.total_assigned_victims, base_m.total_assigned_victims),
                    ("Unmet Demand", opt_m.unmet_demand, base_m.unmet_demand),
                    ("Critical/High Unmet", opt_m.critical_high_unmet_demand, base_m.critical_high_unmet_demand),
                    ("Capacity Violations", opt_m.capacity_violations, base_m.capacity_violations),
                    ("Incompatible Assignments", opt_m.incompatible_assignments, base_m.incompatible_assignments),
                    ("Total Travel Time (min)", opt_m.total_travel_time_min, base_m.total_travel_time_min),
                    ("Max Hospital Load (%)", opt_m.hospital_max_load_pct, base_m.hospital_max_load_pct),
                ],
                columns=["Metric", "OR-Tools", "Nearest-First"],
            )
            st.dataframe(bench_df, width="stretch", hide_index=True)
            st.caption(
                f"Mathematical Priority Multiplier Guarantee (`C_max + 1`): **{opt_m.priority_multiplier_guarantee}**"
            )

            st.subheader("Facility Remaining Capacity")
            hosp_rows = [
                {
                    "Facility": h.name,
                    "Type": "Hospital",
                    "Used": h.available_beds - opt.hospital_remaining_beds.get(h.id, h.available_beds),
                    "Available": h.available_beds,
                }
                for h in scenario["hospitals"]
            ] + [
                {
                    "Facility": s.name,
                    "Type": "Shelter",
                    "Used": s.available_capacity - opt.shelter_remaining_capacity.get(s.id, s.available_capacity),
                    "Available": s.available_capacity,
                }
                for s in scenario["shelters"]
            ]
            st.dataframe(pd.DataFrame(hosp_rows), width="stretch", hide_index=True)

    with tab_rag:
        c1, c2, c3 = st.columns(3)
        c1.write(f"**LLM Provider:** `{rag_state['llm_provider']}`")
        c2.write(f"**Retrieval Backend:** `{rag_state['retrieval_backend']}`")
        c3.write(f"**Flagged Hallucinations:** `{len(rag_state['flagged_claims'])}`")

        st.markdown(rag_state["validated_report"])

        with st.expander("Retrieved NDMA / SDMA Protocols (RAG Context)", expanded=False):
            for proto in rag_state["retrieved_protocols"]:
                st.markdown(
                    f"**{proto['source_file']}** (Page {proto['page_number']}, "
                    f"similarity `{proto['similarity']}`): {proto['content']}"
                )

        with st.expander("Live Anti-Hallucination Validator Demo", expanded=False):
            st.caption(
                "Inject a fake number below to demonstrate how `validate_report_numbers` strips unverified claims:"
            )
            fake_sentence = st.text_input(
                "Test sentence",
                value="Severity is 8.4 and 54 victims were assigned. However, 99999 victims need airlift to 777 fake beds.",
            )
            if st.button("Audit Test Sentence"):
                routes_list = []
                for mr in decision_output["mission_routes"]:
                    routes_list.extend(
                        [mr["unit_to_zone_route"], mr["zone_to_destination_route"]]
                    )
                vnums = collect_verified_numbers(
                    scenario["incident"],
                    scenario["zones"],
                    scenario["hospitals"],
                    scenario["shelters"],
                    scenario["road_hazards"],
                    opt,
                    routes_list,
                )
                audit = validate_report_numbers(fake_sentence, vnums)
                st.json(audit)

    with tab_pdfs:
        st.subheader("NDMA / SDMA Guideline PDF Ingestion (`documents/`)")
        docs_dir = ROOT_DIR / "documents"
        docs_dir.mkdir(exist_ok=True)
        uploaded = st.file_uploader("Upload NDMA/SDMA PDF", type=["pdf"])
        if uploaded is not None:
            target = docs_dir / uploaded.name
            target.write_bytes(uploaded.getvalue())
            st.success(f"Saved {uploaded.name} to documents/")

        pdfs = sorted(docs_dir.glob("*.pdf"))
        st.write(f"PDF files currently in `documents/`: **{len(pdfs)}**")
        for p in pdfs:
            st.write(f"- `{p.name}`")

        if st.button("Re-Index Guidelines into RAG"):
            res = index_guidelines(
                documents_dir=docs_dir,
                persist_to_db=db_status.get("connected", False),
                use_live_api=has_gemini_key,
            )
            st.success(
                f"Indexed {res['chunks_indexed']} chunks using `{res['embedding_provider']}` "
                f"(stored in pgvector: {res['stored_in_pgvector']})."
            )


if __name__ == "__main__":
    main()
