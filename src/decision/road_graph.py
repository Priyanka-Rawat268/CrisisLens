"""OpenStreetMap road graph loader with local GraphML caching and synthetic fallback."""

from pathlib import Path

import httpx
import networkx as nx
import osmnx as ox
from shapely.geometry import LineString

from src.contracts import GeoPoint
from src.decision.geo import haversine_meters

DEFAULT_CACHE_DIR = Path("data/osm_cache")
DEFAULT_SPEED_KPH = 35.0
OVERPASS_ENDPOINTS = (
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
)
HIGHWAY_SPEEDS_KPH = {
    "motorway": 70.0,
    "trunk": 55.0,
    "primary": 45.0,
    "secondary": 40.0,
    "tertiary": 35.0,
    "unclassified": 30.0,
    "residential": 25.0,
}


def _ensure_edge_travel_times(graph: nx.MultiDiGraph) -> nx.MultiDiGraph:
    """Guarantee every edge has numeric length (m) and travel_time (sec)."""
    for u, v, k, data in graph.edges(keys=True, data=True):
        if "length" not in data or data["length"] is None:
            p_u = GeoPoint(lat=float(graph.nodes[u]["y"]), lon=float(graph.nodes[u]["x"]))
            p_v = GeoPoint(lat=float(graph.nodes[v]["y"]), lon=float(graph.nodes[v]["x"]))
            data["length"] = max(1.0, haversine_meters(p_u, p_v))
        else:
            data["length"] = float(data["length"])

        if "travel_time" not in data or data["travel_time"] is None:
            speed_kph = float(data.get("speed_kph", DEFAULT_SPEED_KPH))
            speed_mps = max(1.0, speed_kph * 1000.0 / 3600.0)
            data["travel_time"] = data["length"] / speed_mps
        else:
            data["travel_time"] = float(data["travel_time"])
    return graph


def load_or_fetch_osm_graph(
    place_name: str = "Dehradun, Uttarakhand, India",
    cache_dir: Path | str = DEFAULT_CACHE_DIR,
    center_point: GeoPoint | None = None,
    dist_meters: int = 8000,
    bbox: tuple[float, float, float, float] | None = None,
    timeout_sec: int = 30,
) -> nx.MultiDiGraph:
    """Load a cached OSMnx drive graph or fetch it from OpenStreetMap.

    Priority:
    1. Local `.graphml` cache under `cache_dir` (instant offline load).
    2. `bbox` = `(west, south, east, north)` if provided.
    3. `center_point` + `dist_meters` if provided.
    4. `place_name` geocoded query.
    """
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)

    if bbox is not None:
        slug = f"bbox_{bbox[0]:.3f}_{bbox[1]:.3f}_{bbox[2]:.3f}_{bbox[3]:.3f}"
    elif center_point is not None:
        slug = f"point_{center_point.lat:.4f}_{center_point.lon:.4f}_{dist_meters}"
    else:
        slug = place_name.lower().replace(",", "").replace(" ", "_")

    graph_file = cache_path / f"{slug}.graphml"

    if graph_file.exists():
        graph = ox.load_graphml(graph_file)
        return _ensure_edge_travel_times(graph)

    ox.settings.requests_timeout = timeout_sec
    ox.settings.use_cache = True
    ox.settings.cache_folder = str(cache_path)

    if bbox is not None:
        graph = ox.graph_from_bbox(
            bbox,
            network_type="drive",
            simplify=True,
            truncate_by_edge=True,
        )
    elif center_point is not None:
        graph = ox.graph_from_point(
            (center_point.lat, center_point.lon),
            dist=dist_meters,
            network_type="drive",
            simplify=True,
        )
    else:
        graph = ox.graph_from_place(place_name, network_type="drive", simplify=True)

    graph = ox.add_edge_speeds(graph, fallback=DEFAULT_SPEED_KPH)
    graph = ox.add_edge_travel_times(graph)
    ox.save_graphml(graph, graph_file)
    return _ensure_edge_travel_times(graph)


def fetch_osm_overpass_graph(
    bbox: tuple[float, float, float, float] = (77.985, 30.265, 78.090, 30.375),
    cache_dir: Path | str = DEFAULT_CACHE_DIR,
    timeout_sec: int = 20,
) -> nx.MultiDiGraph:
    """Fetch OpenStreetMap drive roads directly via Overpass API into NetworkX + Shapely.

    `bbox` is `(west, south, east, north)`. Caches locally to GraphML so subsequent
    calls load offline in milliseconds.
    """
    west, south, east, north = bbox
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    graph_file = cache_path / f"overpass_{west:.3f}_{south:.3f}_{east:.3f}_{north:.3f}.graphml"

    if graph_file.exists():
        graph = ox.load_graphml(graph_file)
        return _ensure_edge_travel_times(graph)

    query = f"""
    [out:json][timeout:{timeout_sec}];
    (
      way["highway"~"motorway|trunk|primary|secondary|tertiary|unclassified|residential"]
         ({south},{west},{north},{east});
    );
    (._;>;);
    out body;
    """

    data = None
    last_err: Exception | None = None
    for endpoint in OVERPASS_ENDPOINTS:
        try:
            resp = httpx.post(endpoint, data={"data": query}, timeout=timeout_sec + 5)
            resp.raise_for_status()
            data = resp.json()
            break
        except Exception as exc:
            last_err = exc

    if data is None:
        raise RuntimeError(f"All Overpass endpoints failed: {last_err}")

    nodes_by_id: dict[int, tuple[float, float]] = {}
    ways: list[dict] = []
    for el in data.get("elements", []):
        if el.get("type") == "node":
            nodes_by_id[int(el["id"])] = (float(el["lat"]), float(el["lon"]))
        elif el.get("type") == "way" and len(el.get("nodes", [])) >= 2:
            ways.append(el)

    graph = nx.MultiDiGraph(crs="epsg:4326")
    for nid, (lat, lon) in nodes_by_id.items():
        graph.add_node(nid, y=lat, x=lon)

    for way in ways:
        tags = way.get("tags", {})
        highway = str(tags.get("highway", "residential"))
        speed_kph = HIGHWAY_SPEEDS_KPH.get(highway, DEFAULT_SPEED_KPH)
        speed_mps = speed_kph * 1000.0 / 3600.0
        oneway = str(tags.get("oneway", "no")).lower() in ("yes", "true", "1")
        nd_refs = [int(n) for n in way["nodes"] if int(n) in nodes_by_id]

        for idx in range(len(nd_refs) - 1):
            u, v = nd_refs[idx], nd_refs[idx + 1]
            lat_u, lon_u = nodes_by_id[u]
            lat_v, lon_v = nodes_by_id[v]
            length_m = max(1.0, haversine_meters(GeoPoint(lat=lat_u, lon=lon_u), GeoPoint(lat=lat_v, lon=lon_v)))
            travel_s = length_m / speed_mps
            geom = LineString([(lon_u, lat_u), (lon_v, lat_v)])
            graph.add_edge(u, v, length=length_m, speed_kph=speed_kph, travel_time=travel_s, highway=highway, geometry=geom)
            if not oneway:
                rev_geom = LineString([(lon_v, lat_v), (lon_u, lat_u)])
                graph.add_edge(v, u, length=length_m, speed_kph=speed_kph, travel_time=travel_s, highway=highway, geometry=rev_geom)

    # Keep largest strongly connected component so routing stays connected.
    if graph.number_of_nodes() > 0:
        largest_scc = max(nx.strongly_connected_components(graph), key=len)
        graph = graph.subgraph(largest_scc).copy()

    ox.save_graphml(graph, graph_file)
    return _ensure_edge_travel_times(graph)


def build_synthetic_road_graph(
    origin_lat: float = 30.2900,
    origin_lon: float = 78.0000,
    rows: int = 8,
    cols: int = 8,
    step_deg: float = 0.01,
    speed_kph: float = DEFAULT_SPEED_KPH,
) -> nx.MultiDiGraph:
    """Build a deterministic bidirectional grid road network in OSMnx schema.

    Useful for fast, offline automated tests and fallback demos when OSM
    Overpass cannot be reached.
    """
    graph = nx.MultiDiGraph(crs="epsg:4326")
    speed_mps = speed_kph * 1000.0 / 3600.0

    def node_id(r: int, c: int) -> int:
        return r * cols + c + 1

    for r in range(rows):
        for c in range(cols):
            nid = node_id(r, c)
            lat = origin_lat + r * step_deg
            lon = origin_lon + c * step_deg
            graph.add_node(nid, y=lat, x=lon)

    for r in range(rows):
        for c in range(cols):
            u = node_id(r, c)
            p_u = GeoPoint(lat=graph.nodes[u]["y"], lon=graph.nodes[u]["x"])
            for dr, dc in ((0, 1), (1, 0)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols:
                    v = node_id(nr, nc)
                    p_v = GeoPoint(lat=graph.nodes[v]["y"], lon=graph.nodes[v]["x"])
                    length_m = haversine_meters(p_u, p_v)
                    travel_s = length_m / speed_mps
                    graph.add_edge(u, v, length=length_m, speed_kph=speed_kph, travel_time=travel_s)
                    graph.add_edge(v, u, length=length_m, speed_kph=speed_kph, travel_time=travel_s)

    return graph
