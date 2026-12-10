"""Offline NDMA/SDMA guideline indexing & pgvector retrieval (Synopsis §4.7)."""

import math
from pathlib import Path
from typing import Any

from src.contracts import AffectedZone, Incident
from src.db.repository import search_guidelines_pgvector, upsert_guideline_chunks
from src.db.session import db_connection
from src.pdf_processor import chunk_pages, extract_directory
from src.rag.embeddings import embed_texts

# Built-in reference SOPs used only when documents/ has no PDF files yet.
BUILTIN_NDMA_SOPS: list[dict[str, Any]] = [
    {
        "source_file": "NDMA_Earthquake_SOP_Reference.txt",
        "page_number": 1,
        "chunk_index": 0,
        "hazard_type": "earthquake",
        "content": (
            "NDMA Earthquake Immediate Response Protocol: For earthquakes M5.0 and above, "
            "prioritize search-and-rescue dispatch to Critical and High risk zones with dense "
            "older masonry structures. Route trauma casualties to trauma-capable hospitals "
            "while enforcing hospital bed caps so no single medical facility exceeds capacity."
        ),
    },
    {
        "source_file": "NDMA_Earthquake_Triage_SOP_Reference.txt",
        "page_number": 2,
        "chunk_index": 0,
        "hazard_type": "earthquake",
        "content": (
            "NDMA Seismic Structural & Road Corridor SOP: Mark collapsed bridges and debris-blocked "
            "urban intersections as impassable for emergency vehicles, route SDRF/NDRF teams to "
            "open relief camps for displaced residents, and detour around fissured arterial roads."
        ),
    },
    {
        "source_file": "NDMA_Flood_SOP_Reference.txt",
        "page_number": 1,
        "chunk_index": 0,
        "hazard_type": "flood",
        "content": (
            "NDMA Urban & Riverine Flood Protocol: Immediately mark submerged bridges and "
            "low-lying riverbank corridors as impassable for ambulances. Evacuate riverbank "
            "settlements via SDRF/NDRF rescue teams to elevated relief camps and shelters, "
            "and use detour-safe routes avoiding flooded segments."
        ),
    },
    {
        "source_file": "SDMA_Uttarakhand_Seismic_SOP_Reference.txt",
        "page_number": 1,
        "chunk_index": 0,
        "hazard_type": "general",
        "content": (
            "SDMA Uttarakhand Seismic Response Coordination SOP: In Seismic Zone IV/V urban centers, "
            "inspect arterial bridges for structural damage, redistribute trauma casualties across "
            "secondary hospitals to prevent overcrowding, and issue verified situation briefings "
            "citing exact unit and bed figures."
        ),
    },
]


def prepare_guideline_chunks(documents_dir: Path | str = "documents") -> list[dict[str, Any]]:
    """Load & chunk PDFs from `documents/` via PyMuPDF, falling back to built-in SOPs."""
    doc_path = Path(documents_dir)
    if doc_path.exists():
        pages = extract_directory(doc_path)
        if pages:
            return chunk_pages(pages)
    return [dict(item) for item in BUILTIN_NDMA_SOPS]


def index_guidelines(
    documents_dir: Path | str = "documents",
    persist_to_db: bool = True,
    use_live_api: bool = True,
) -> dict[str, Any]:
    """Chunk guidelines, embed them, and upsert into pgvector."""
    chunks = prepare_guideline_chunks(documents_dir)
    embeddings, provider = embed_texts(
        [c["content"] for c in chunks], use_live_api=use_live_api
    )
    for chunk, vec in zip(chunks, embeddings):
        chunk["embedding"] = vec

    stored_in_db = False
    if persist_to_db:
        try:
            with db_connection() as conn:
                upsert_guideline_chunks(conn, chunks)
            stored_in_db = True
        except Exception:
            stored_in_db = False

    return {
        "chunks_indexed": len(chunks),
        "embedding_provider": provider,
        "stored_in_pgvector": stored_in_db,
        "chunks": chunks,
    }


def build_rag_query(incident: Incident, zones: list[AffectedZone]) -> str:
    """Construct a structured retrieval query from verified incident telemetry."""
    critical_zones = [z.name for z in zones if z.risk_tier in ("Critical", "High")]
    zone_summary = ", ".join(critical_zones[:4]) if critical_zones else "affected zones"
    parts = [
        f"Emergency response protocol for {incident.hazard_type}",
        f"severity {incident.severity:.1f}",
        f"title {incident.title}",
        f"priority zones {zone_summary}",
    ]
    if incident.magnitude is not None:
        parts.append(f"earthquake magnitude {incident.magnitude:.1f}")
    if incident.rainfall_mm_hr is not None and incident.rainfall_mm_hr > 0:
        parts.append(f"heavy rainfall {incident.rainfall_mm_hr:.1f} mm/hr flood risk")
    return "; ".join(parts)


def _cosine_sim(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)


def retrieve_relevant_protocols(
    incident: Incident,
    zones: list[AffectedZone],
    top_k: int = 3,
    fallback_chunks: list[dict[str, Any]] | None = None,
    use_live_api: bool = True,
) -> tuple[str, list[dict[str, Any]], str]:
    """Query pgvector using cosine similarity, with in-memory fallback if DB is offline."""
    query_text = build_rag_query(incident, zones)
    q_vecs, provider = embed_texts([query_text], use_live_api=use_live_api)
    q_vec = q_vecs[0]

    try:
        with db_connection() as conn:
            rows = search_guidelines_pgvector(
                conn, q_vec, hazard_type=incident.hazard_type, top_k=top_k
            )
            if rows:
                return query_text, rows, "pgvector"
    except Exception:
        pass

    # Fallback when PostgreSQL container isn't running yet
    pool = fallback_chunks
    if not pool:
        pool = index_guidelines(persist_to_db=False, use_live_api=use_live_api)["chunks"]

    scored = []
    for ch in pool:
        if ch["hazard_type"] not in (incident.hazard_type, "general"):
            continue
        sim = _cosine_sim(q_vec, ch["embedding"])
        scored.append(
            {
                "source_file": ch["source_file"],
                "page_number": ch["page_number"],
                "chunk_index": ch["chunk_index"],
                "hazard_type": ch["hazard_type"],
                "content": ch["content"],
                "similarity": round(sim, 4),
            }
        )
    scored.sort(key=lambda r: r["similarity"], reverse=True)
    return query_text, scored[:top_k], f"in_memory_cosine({provider})"
