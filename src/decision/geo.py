"""Shared geospatial distance, travel-time, and GeoJSON helpers."""

import math

from src.contracts import GeoPoint

EARTH_RADIUS_KM = 6371.0088


def haversine_km(a: GeoPoint, b: GeoPoint) -> float:
    """Compute great-circle distance in kilometers between two WGS84 points."""
    lat1, lon1 = math.radians(a.lat), math.radians(a.lon)
    lat2, lon2 = math.radians(b.lat), math.radians(b.lon)

    dlat = lat2 - lat1
    dlon = lon2 - lon1
    sin_dlat = math.sin(dlat / 2.0)
    sin_dlon = math.sin(dlon / 2.0)

    h = sin_dlat * sin_dlat + math.cos(lat1) * math.cos(lat2) * sin_dlon * sin_dlon
    return 2.0 * EARTH_RADIUS_KM * math.asin(min(1.0, math.sqrt(h)))


def haversine_meters(a: GeoPoint, b: GeoPoint) -> float:
    """Compute great-circle distance in meters between two WGS84 points."""
    return haversine_km(a, b) * 1000.0


def estimate_travel_minutes(distance_km: float, speed_kph: float = 35.0) -> float:
    """Estimate emergency vehicle travel time in minutes for a road distance."""
    if speed_kph <= 0:
        raise ValueError("speed_kph must be positive")
    return (distance_km / speed_kph) * 60.0


def coords_to_geojson_linestring(
    coordinates: list[tuple[float, float]],
    properties: dict | None = None,
) -> dict:
    """Convert (lat, lon) tuples into a standard GeoJSON LineString Feature."""
    return {
        "type": "Feature",
        "properties": properties or {},
        "geometry": {
            "type": "LineString",
            "coordinates": [[lon, lat] for lat, lon in coordinates],
        },
    }
