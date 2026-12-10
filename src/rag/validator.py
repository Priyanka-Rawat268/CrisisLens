"""Deterministic numerical grounding validator for LLM situation reports (Synopsis §4.7).

Scans every sentence of the generated briefing and checks every quantitative
number against the verified database/Decision Engine fact set. Any sentence
containing an unverified number (potential hallucination) is flagged and
removed before the report reaches emergency coordinators.
"""

import re
from typing import Any

from src.contracts import (
    AffectedZone,
    AllocationResult,
    Hospital,
    Incident,
    RoadHazard,
    RouteResult,
    Shelter,
)

# Matches numbers (integers, decimals, comma-separated) while capturing optional context.
NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_.-])(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)(?![A-Za-z0-9_.-])")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")

# Harmless non-quantitative tokens such as list bullets ("1."), section refs, or unit codes.
LIST_BULLET_RE = re.compile(r"^\s*(?:[-*]|\d+[.)])\s*$")
NON_METRIC_CONTEXT_RE = re.compile(
    r"(?:page|section|sop|ndma|sdma|amb|sdrf|ndrf|inc|ddn|id|zone|haz|utc|ist)\s*[-:#]?\s*$",
    re.IGNORECASE,
)


def collect_verified_numbers(
    incident: Incident,
    zones: list[AffectedZone],
    hospitals: list[Hospital],
    shelters: list[Shelter],
    road_hazards: list[RoadHazard],
    allocation: AllocationResult,
    routes: list[RouteResult] | None = None,
) -> set[float]:
    """Gather all exact verified numbers from DB state and Decision Engine outputs."""
    nums: set[float] = set()

    def add_num(val: int | float | None) -> None:
        if val is not None:
            f = float(val)
            nums.add(f)
            nums.add(round(f, 1))
            nums.add(round(f, 2))
            nums.add(float(round(f)))

    add_num(incident.severity)
    add_num(incident.magnitude)
    add_num(incident.depth_km)
    add_num(incident.rainfall_mm_hr)
    add_num(incident.river_discharge_m3s)
    add_num(incident.occurred_at.year)
    add_num(incident.occurred_at.day)

    add_num(len(zones))
    add_num(len(hospitals))
    add_num(len(shelters))
    add_num(len(road_hazards))

    for z in zones:
        add_num(z.population)
        add_num(z.risk_score)
        add_num(z.predicted_demand)
        add_num(allocation.zone_unmet_demand.get(z.id))

    for h in hospitals:
        add_num(h.total_beds)
        add_num(h.available_beds)
        add_num(allocation.hospital_remaining_beds.get(h.id))

    for s in shelters:
        add_num(s.total_capacity)
        add_num(s.available_capacity)
        add_num(allocation.shelter_remaining_capacity.get(s.id))

    for haz in road_hazards:
        add_num(haz.radius_meters)
        add_num(haz.severity_penalty)

    m = allocation.metrics
    for field_val in (
        m.total_demand,
        m.total_assigned_victims,
        m.unmet_demand,
        m.critical_high_unmet_demand,
        m.units_used,
        m.units_available,
        m.unit_utilization_pct,
        m.total_travel_distance_km,
        m.total_travel_time_min,
        m.avg_response_time_min,
        m.hospital_overflow_events,
        m.shelter_overflow_events,
        m.capacity_violations,
        m.hospital_max_load_pct,
        m.incompatible_assignments,
    ):
        add_num(field_val)

    for a in allocation.assignments:
        add_num(a.assigned_victims)
        add_num(a.unit_to_zone_km)
        add_num(a.zone_to_dest_km)
        add_num(a.total_distance_km)
        add_num(a.est_time_min)

    for r in routes or []:
        add_num(r.hazard_edges_crossed)
        add_num(r.total_distance_km)
        add_num(r.est_time_min)
        add_num(r.detour_overhead_pct)
        add_num(r.detour_efficiency)

    return nums


def _is_number_verified(value: float, verified: set[float], tol: float = 0.06) -> bool:
    return any(abs(value - v) <= tol for v in verified)


def _is_non_metric_token(line: str, match: re.Match) -> bool:
    """Ignore markdown numbering prefixes (e.g. '1. ') and identifier prefixes ('AMB-108', 'Page 1')."""
    prefix = line[: match.start()]
    suffix = line[match.end() :]
    if re.match(r"^\s*(?:[-*]\s*)?$", prefix) and re.match(r"^\s*[.)]\s+", suffix):
        return True
    if prefix.rstrip().endswith(("-", "#", "M")) and (
        suffix.startswith("-") or prefix.rstrip().endswith("M") is False
    ):
        return True
    # Identifiers like AMB-108-01 or INC-DDN-2026-001
    if match.start() > 0 and line[match.start() - 1] == "-":
        return True
    if match.end() < len(line) and line[match.end()] == "-":
        return True
    if NON_METRIC_CONTEXT_RE.search(prefix):
        return True
    return False


def validate_report_numbers(
    draft_markdown: str,
    verified_numbers: set[float],
) -> dict[str, Any]:
    """Audit `draft_markdown`, strip sentences with unverified numbers, and score groundedness."""
    lines = draft_markdown.splitlines()
    clean_lines: list[str] = []
    flagged_claims: list[dict[str, Any]] = []
    total_numeric_sentences = 0
    verified_numeric_sentences = 0

    for line in lines:
        stripped = line.strip()
        if not stripped:
            clean_lines.append(line)
            continue

        # Split prose lines into sentences so only offending sentences are dropped.
        sentences = [s for s in SENTENCE_SPLIT_RE.split(line) if s.strip()]
        kept_sentences: list[str] = []

        for sent in sentences:
            unverified_vals: list[str] = []
            saw_metric_number = False

            for match in NUMBER_RE.finditer(sent):
                if _is_non_metric_token(sent, match):
                    continue
                saw_metric_number = True
                raw_token = match.group(1)
                numeric_val = float(raw_token.replace(",", ""))
                if not _is_number_verified(numeric_val, verified_numbers):
                    unverified_vals.append(raw_token)

            if saw_metric_number:
                total_numeric_sentences += 1
                if unverified_vals:
                    flagged_claims.append(
                        {
                            "sentence": sent.strip(),
                            "unverified_numbers": unverified_vals,
                        }
                    )
                else:
                    verified_numeric_sentences += 1
                    kept_sentences.append(sent)
            else:
                kept_sentences.append(sent)

        if kept_sentences:
            clean_lines.append(" ".join(kept_sentences))

    groundedness_score = (
        verified_numeric_sentences / total_numeric_sentences
        if total_numeric_sentences > 0
        else 1.0
    )

    return {
        "validated_markdown": "\n".join(clean_lines).strip(),
        "validation_passed": len(flagged_claims) == 0,
        "groundedness_score": round(groundedness_score, 4),
        "total_numeric_sentences": total_numeric_sentences,
        "verified_numeric_sentences": verified_numeric_sentences,
        "flagged_claims": flagged_claims,
    }
