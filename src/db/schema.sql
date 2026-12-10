-- Crisis Lens: Shared PostGIS + pgvector Schema
-- Combines Member 1 (ingestion/civic data), Member 2 (risk/demand),
-- and Member 3 (decision engine, RAG guidelines, grounded reports).

CREATE EXTENSION IF NOT EXISTS postgis;
CREATE EXTENSION IF NOT EXISTS vector;

-- =========================
-- MEMBER 1: UPSTREAM DATA
-- =========================

CREATE TABLE IF NOT EXISTS incidents (
    id TEXT PRIMARY KEY,
    external_id TEXT,
    hazard_type TEXT NOT NULL CHECK (hazard_type IN ('earthquake', 'flood')),
    title TEXT NOT NULL,
    severity DOUBLE PRECISION NOT NULL CHECK (severity >= 0),
    magnitude DOUBLE PRECISION,
    depth_km DOUBLE PRECISION,
    rainfall_mm_hr DOUBLE PRECISION,
    river_discharge_m3s DOUBLE PRECISION,
    location GEOGRAPHY(POINT, 4326) NOT NULL,
    occurred_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS hospitals (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    total_beds INTEGER NOT NULL CHECK (total_beds >= 0),
    available_beds INTEGER NOT NULL CHECK (available_beds >= 0),
    trauma_capable BOOLEAN NOT NULL DEFAULT TRUE,
    location GEOGRAPHY(POINT, 4326) NOT NULL
);

CREATE TABLE IF NOT EXISTS shelters (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    total_capacity INTEGER NOT NULL CHECK (total_capacity >= 0),
    available_capacity INTEGER NOT NULL CHECK (available_capacity >= 0),
    location GEOGRAPHY(POINT, 4326) NOT NULL
);

CREATE TABLE IF NOT EXISTS resource_units (
    id TEXT PRIMARY KEY,
    unit_code TEXT NOT NULL UNIQUE,
    unit_type TEXT NOT NULL CHECK (unit_type IN ('ambulance', 'rescue_team')),
    capacity_patients INTEGER NOT NULL CHECK (capacity_patients > 0),
    status TEXT NOT NULL DEFAULT 'available' CHECK (status IN ('available', 'dispatched', 'offline')),
    location GEOGRAPHY(POINT, 4326) NOT NULL
);

CREATE TABLE IF NOT EXISTS road_hazards (
    id TEXT PRIMARY KEY,
    incident_id TEXT REFERENCES incidents(id) ON DELETE CASCADE,
    hazard_status TEXT NOT NULL CHECK (hazard_status IN ('flooded', 'blocked', 'damaged')),
    severity_penalty DOUBLE PRECISION NOT NULL DEFAULT 1.0,
    affected_area GEOMETRY(GEOMETRY, 4326) NOT NULL,
    description TEXT,
    reported_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- =========================
-- MEMBER 2: RISK & DEMAND
-- =========================

CREATE TABLE IF NOT EXISTS zones (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    boundary GEOMETRY(POLYGON, 4326) NOT NULL,
    centroid GEOGRAPHY(POINT, 4326) NOT NULL,
    population INTEGER NOT NULL CHECK (population >= 0),
    vulnerability_index DOUBLE PRECISION NOT NULL DEFAULT 0.5,
    risk_score DOUBLE PRECISION NOT NULL CHECK (risk_score >= 0),
    risk_tier TEXT NOT NULL CHECK (risk_tier IN ('Low', 'Medium', 'High', 'Critical')),
    predicted_demand INTEGER NOT NULL CHECK (predicted_demand >= 0),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- =========================
-- MEMBER 3: DECISION ENGINE
-- =========================

CREATE TABLE IF NOT EXISTS allocations (
    id SERIAL PRIMARY KEY,
    run_id TEXT NOT NULL,
    incident_id TEXT NOT NULL REFERENCES incidents(id) ON DELETE CASCADE,
    solver_mode TEXT NOT NULL CHECK (solver_mode IN ('ortools', 'nearest_first')),
    unit_id TEXT NOT NULL REFERENCES resource_units(id),
    zone_id TEXT NOT NULL REFERENCES zones(id),
    destination_type TEXT NOT NULL CHECK (destination_type IN ('hospital', 'shelter')),
    destination_id TEXT NOT NULL,
    assigned_victims INTEGER NOT NULL CHECK (assigned_victims >= 0),
    est_distance_km DOUBLE PRECISION NOT NULL,
    est_time_min DOUBLE PRECISION NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS routes (
    id SERIAL PRIMARY KEY,
    allocation_id INTEGER REFERENCES allocations(id) ON DELETE CASCADE,
    algorithm TEXT NOT NULL CHECK (algorithm IN ('astar', 'dijkstra', 'shortest_baseline')),
    avoided_hazards BOOLEAN NOT NULL,
    hazard_edges_crossed INTEGER NOT NULL DEFAULT 0,
    total_distance_km DOUBLE PRECISION NOT NULL,
    est_time_min DOUBLE PRECISION NOT NULL,
    path_geojson JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- =========================
-- MEMBER 3: GROUNDED RAG
-- =========================

CREATE TABLE IF NOT EXISTS guideline_chunks (
    id SERIAL PRIMARY KEY,
    source_file TEXT NOT NULL,
    page_number INTEGER NOT NULL,
    chunk_index INTEGER NOT NULL,
    hazard_type TEXT NOT NULL CHECK (hazard_type IN ('earthquake', 'flood', 'general')),
    content TEXT NOT NULL,
    embedding vector(768) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS situation_reports (
    id SERIAL PRIMARY KEY,
    incident_id TEXT NOT NULL REFERENCES incidents(id) ON DELETE CASCADE,
    run_id TEXT NOT NULL,
    report_markdown TEXT NOT NULL,
    cited_protocols JSONB NOT NULL DEFAULT '[]'::jsonb,
    validation_passed BOOLEAN NOT NULL,
    groundedness_score DOUBLE PRECISION NOT NULL,
    flagged_claims JSONB NOT NULL DEFAULT '[]'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- =========================
-- SPATIAL & VECTOR INDEXES
-- =========================

CREATE INDEX IF NOT EXISTS idx_incidents_location ON incidents USING GIST (location);
CREATE INDEX IF NOT EXISTS idx_hospitals_location ON hospitals USING GIST (location);
CREATE INDEX IF NOT EXISTS idx_shelters_location ON shelters USING GIST (location);
CREATE INDEX IF NOT EXISTS idx_resource_units_location ON resource_units USING GIST (location);
CREATE INDEX IF NOT EXISTS idx_road_hazards_area ON road_hazards USING GIST (affected_area);
CREATE INDEX IF NOT EXISTS idx_zones_boundary ON zones USING GIST (boundary);
CREATE INDEX IF NOT EXISTS idx_guideline_chunks_embedding ON guideline_chunks USING hnsw (embedding vector_cosine_ops);
