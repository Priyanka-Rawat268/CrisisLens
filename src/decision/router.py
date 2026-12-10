"""Hazard-aware emergency road routing using NetworkX (A* and Dijkstra).

Supports:
- Dynamic edge blocking for 'flooded' and 'blocked' RoadHazards.
- Travel-time penalties for 'damaged' RoadHazards.
- Admissible Haversine heuristic for A* routing.
- Hazard-unaware shortest-distance baseline for Chapter 4.9 benchmarking.
"""

from typing import Literal

import networkx as nx
import numpy as np

from src.contracts import GeoPoint, RoadHazard, RouteResult, RoutingAlgorithm
from src.decision.geo import coords_to_geojson_linestring, haversine_km, haversine_meters

# Upper-bound road speed (km/h) so A* heuristic never overestimates travel time.
MAX_HEURISTIC_SPEED_MPS = 120.0 * 1000.0 / 3600.0


def find_nearest_node(graph: nx.MultiDiGraph, point: GeoPoint) -> int:
    """Snap a WGS84 point to the closest node in `graph` via vectorized Haversine."""
    if graph.number_of_nodes() == 0:
        raise ValueError("Cannot route on an empty road graph")

    node_ids = list(graph.nodes)
    lats = np.array([float(graph.nodes[n]["y"]) for n in node_ids], dtype=float)
    lons = np.array([float(graph.nodes[n]["x"]) for n in node_ids], dtype=float)

    lat1 = np.radians(point.lat)
    lon1 = np.radians(point.lon)
    lat2 = np.radians(lats)
    lon2 = np.radians(lons)

    dlat = lat2 - lat1
    dlon = lon2 - lon1
    h = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    idx = int(np.argmin(h))
    return node_ids[idx]


def _edge_midpoint(graph: nx.MultiDiGraph, u: int, v: int, data: dict) -> GeoPoint:
    """Compute representative midpoint of an edge (uses Shapely geometry if present)."""
    geom = data.get("geometry")
    if geom is not None and hasattr(geom, "interpolate"):
        mid = geom.interpolate(0.5, normalized=True)
        return GeoPoint(lat=float(mid.y), lon=float(mid.x))
    lat = (float(graph.nodes[u]["y"]) + float(graph.nodes[v]["y"])) / 2.0
    lon = (float(graph.nodes[u]["x"]) + float(graph.nodes[v]["x"])) / 2.0
    return GeoPoint(lat=lat, lon=lon)


def _edge_hazard_match(
    graph: nx.MultiDiGraph,
    u: int,
    v: int,
    data: dict,
    hazards: list[RoadHazard],
) -> RoadHazard | None:
    """Return the most severe hazard affecting edge (u, v), or None if clear."""
    p_u = GeoPoint(lat=float(graph.nodes[u]["y"]), lon=float(graph.nodes[u]["x"]))
    p_v = GeoPoint(lat=float(graph.nodes[v]["y"]), lon=float(graph.nodes[v]["x"]))
    p_mid = _edge_midpoint(graph, u, v, data)

    matched: list[RoadHazard] = []
    for hazard in hazards:
        if any(
            haversine_meters(pt, hazard.center) <= hazard.radius_meters
            for pt in (p_u, p_v, p_mid)
        ):
            matched.append(hazard)

    if not matched:
        return None

    # Impassable hazards take precedence over damaged penalties.
    for hazard in matched:
        if hazard.hazard_status in ("flooded", "blocked"):
            return hazard
    return max(matched, key=lambda h: h.severity_penalty)


def apply_hazards_to_graph(
    graph: nx.MultiDiGraph,
    hazards: list[RoadHazard],
) -> tuple[nx.MultiDiGraph, set[tuple[int, int, int]]]:
    """Return a hazard-adjusted copy of `graph` and the set of affected edge keys.

    - 'flooded' and 'blocked' edges are removed (impassable).
    - 'damaged' edges stay passable with `travel_time *= severity_penalty`.
    """
    safe_graph = graph.copy()
    hazard_edges: set[tuple[int, int, int]] = set()

    if not hazards:
        return safe_graph, hazard_edges

    to_remove: list[tuple[int, int, int]] = []
    for u, v, k, data in safe_graph.edges(keys=True, data=True):
        hazard = _edge_hazard_match(safe_graph, u, v, data, hazards)
        if hazard is None:
            continue
        hazard_edges.add((u, v, k))
        if hazard.hazard_status in ("flooded", "blocked"):
            to_remove.append((u, v, k))
        else:
            data["travel_time"] = float(data["travel_time"]) * hazard.severity_penalty
            data["hazard_status"] = hazard.hazard_status

    for edge_key in to_remove:
        safe_graph.remove_edge(*edge_key)

    return safe_graph, hazard_edges


def _extract_path_details(
    graph: nx.MultiDiGraph,
    node_path: list[int],
    weight_attr: str,
    hazard_edges: set[tuple[int, int, int]],
) -> tuple[list[tuple[float, float]], float, float, int]:
    """Collect ordered (lat, lon) coordinates, total distance (km), time (min), and hazard crossings."""
    coords: list[tuple[float, float]] = []
    total_meters = 0.0
    total_seconds = 0.0
    crossed = 0

    for idx in range(len(node_path) - 1):
        u = node_path[idx]
        v = node_path[idx + 1]
        edge_dict = graph.get_edge_data(u, v)
        best_key, best_data = min(
            edge_dict.items(),
            key=lambda item: float(item[1].get(weight_attr, 1e12)),
        )
        total_meters += float(best_data.get("length", 0.0))
        total_seconds += float(best_data.get("travel_time", 0.0))
        if (u, v, best_key) in hazard_edges:
            crossed += 1

        geom = best_data.get("geometry")
        if geom is not None and hasattr(geom, "coords"):
            seg_coords = [(float(lat), float(lon)) for lon, lat in geom.coords]
        else:
            seg_coords = [
                (float(graph.nodes[u]["y"]), float(graph.nodes[u]["x"])),
                (float(graph.nodes[v]["y"]), float(graph.nodes[v]["x"])),
            ]

        if not coords:
            coords.extend(seg_coords)
        else:
            coords.extend(seg_coords[1:] if seg_coords[0] == coords[-1] else seg_coords)

    if not coords and node_path:
        n = node_path[0]
        coords.append((float(graph.nodes[n]["y"]), float(graph.nodes[n]["x"])))

    return coords, total_meters / 1000.0, total_seconds / 60.0, crossed


def _run_pathfinder(
    graph: nx.MultiDiGraph,
    src_node: int,
    dst_node: int,
    algorithm: Literal["astar", "dijkstra"],
    weight_attr: str,
) -> list[int]:
    """Execute A* or Dijkstra on `graph`."""
    if algorithm == "dijkstra":
        return nx.dijkstra_path(graph, src_node, dst_node, weight=weight_attr)

    def heuristic(u: int, v: int) -> float:
        p_u = GeoPoint(lat=float(graph.nodes[u]["y"]), lon=float(graph.nodes[u]["x"]))
        p_v = GeoPoint(lat=float(graph.nodes[v]["y"]), lon=float(graph.nodes[v]["x"]))
        if weight_attr == "length":
            return haversine_meters(p_u, p_v)
        return haversine_meters(p_u, p_v) / MAX_HEURISTIC_SPEED_MPS

    return nx.astar_path(graph, src_node, dst_node, heuristic=heuristic, weight=weight_attr)


def find_safe_route(
    graph: nx.MultiDiGraph,
    origin: GeoPoint,
    destination: GeoPoint,
    hazards: list[RoadHazard] | None = None,
    algorithm: RoutingAlgorithm = "astar",
    precomputed_safe: tuple[nx.MultiDiGraph, set[tuple[int, int, int]]] | None = None,
) -> RouteResult:
    """Compute a route from `origin` to `destination`.

    When `algorithm` is 'astar' or 'dijkstra', flooded/blocked edges are removed
    and damaged edges are penalized. When `algorithm` is 'shortest_baseline',
    hazards are ignored (evaluating naive shortest-distance routing).
    """
    hazards = hazards or []
    if precomputed_safe is not None:
        safe_graph, hazard_edges = precomputed_safe
    else:
        safe_graph, hazard_edges = apply_hazards_to_graph(graph, hazards)

    src_node = find_nearest_node(graph, origin)
    dst_node = find_nearest_node(graph, destination)

    if algorithm == "shortest_baseline":
        try:
            node_path = _run_pathfinder(graph, src_node, dst_node, "dijkstra", "length")
        except nx.NetworkXNoPath:
            return RouteResult(
                algorithm=algorithm,
                origin=origin,
                destination=destination,
                avoided_hazards=False,
                reachable=False,
                hazard_edges_crossed=0,
                total_distance_km=0.0,
                est_time_min=0.0,
                detour_efficiency=0.0,
            )

        coords, dist_km, time_min, crossed = _extract_path_details(
            graph, node_path, "length", hazard_edges
        )
        return RouteResult(
            algorithm=algorithm,
            origin=origin,
            destination=destination,
            avoided_hazards=crossed == 0,
            reachable=True,
            hazard_edges_crossed=crossed,
            total_distance_km=round(dist_km, 3),
            est_time_min=round(time_min, 2),
            detour_overhead_pct=0.0,
            detour_efficiency=1.0,
            coordinates=coords,
            geojson=coords_to_geojson_linestring(
                coords,
                {"algorithm": algorithm, "hazard_edges_crossed": crossed},
            ),
        )

    # Safe hazard-aware route
    if src_node not in safe_graph or dst_node not in safe_graph:
        return RouteResult(
            algorithm=algorithm,
            origin=origin,
            destination=destination,
            avoided_hazards=False,
            reachable=False,
            hazard_edges_crossed=0,
            total_distance_km=0.0,
            est_time_min=0.0,
            detour_efficiency=0.0,
        )

    try:
        node_path = _run_pathfinder(safe_graph, src_node, dst_node, algorithm, "travel_time")
    except nx.NetworkXNoPath:
        return RouteResult(
            algorithm=algorithm,
            origin=origin,
            destination=destination,
            avoided_hazards=False,
            reachable=False,
            hazard_edges_crossed=0,
            total_distance_km=0.0,
            est_time_min=0.0,
            detour_efficiency=0.0,
        )

    coords, dist_km, time_min, crossed = _extract_path_details(
        safe_graph, node_path, "travel_time", hazard_edges
    )

    # Compute detour overhead and efficiency relative to naive shortest path.
    baseline_dist_km = dist_km
    try:
        base_path = _run_pathfinder(graph, src_node, dst_node, "dijkstra", "length")
        _, baseline_dist_km, _, _ = _extract_path_details(
            graph, base_path, "length", hazard_edges
        )
    except nx.NetworkXNoPath:
        pass

    detour_pct = (
        ((dist_km - baseline_dist_km) / baseline_dist_km) * 100.0
        if baseline_dist_km > 0
        else 0.0
    )
    detour_eff = (
        min(1.0, baseline_dist_km / dist_km) if dist_km > 0 else 1.0
    )

    return RouteResult(
        algorithm=algorithm,
        origin=origin,
        destination=destination,
        avoided_hazards=True,
        reachable=True,
        hazard_edges_crossed=crossed,
        total_distance_km=round(dist_km, 3),
        est_time_min=round(time_min, 2),
        detour_overhead_pct=round(max(0.0, detour_pct), 2),
        detour_efficiency=round(detour_eff, 4),
        coordinates=coords,
        geojson=coords_to_geojson_linestring(
            coords,
            {
                "algorithm": algorithm,
                "avoided_hazards": True,
                "total_distance_km": round(dist_km, 3),
                "est_time_min": round(time_min, 2),
            },
        ),
    )


def benchmark_routing(
    graph: nx.MultiDiGraph,
    origin: GeoPoint,
    destination: GeoPoint,
    hazards: list[RoadHazard],
    precomputed_safe: tuple[nx.MultiDiGraph, set[tuple[int, int, int]]] | None = None,
) -> dict:
    """Compare hazard-aware A* and Dijkstra against hazard-unaware shortest baseline."""
    safe_pair = precomputed_safe or apply_hazards_to_graph(graph, hazards)
    astar = find_safe_route(
        graph, origin, destination, hazards, algorithm="astar", precomputed_safe=safe_pair
    )
    dijkstra = find_safe_route(
        graph, origin, destination, hazards, algorithm="dijkstra", precomputed_safe=safe_pair
    )
    baseline = find_safe_route(
        graph,
        origin,
        destination,
        hazards,
        algorithm="shortest_baseline",
        precomputed_safe=safe_pair,
    )

    return {
        "astar": astar,
        "dijkstra": dijkstra,
        "shortest_baseline": baseline,
        "comparison": {
            "baseline_hazard_edges_crossed": baseline.hazard_edges_crossed,
            "astar_hazard_edges_crossed": astar.hazard_edges_crossed,
            "astar_distance_km": astar.total_distance_km,
            "astar_time_min": astar.est_time_min,
            "baseline_distance_km": baseline.total_distance_km,
            "baseline_time_min": baseline.est_time_min,
            "astar_completed": astar.reachable,
            "baseline_completed": baseline.reachable,
            "astar_detour_overhead_pct": astar.detour_overhead_pct,
            "astar_detour_efficiency": astar.detour_efficiency,
            "astar_matches_dijkstra_distance": abs(
                astar.total_distance_km - dijkstra.total_distance_km
            )
            < 0.01,
        },
    }
