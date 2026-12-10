
from enum import Enum
from pydantic import BaseModel, Field, ConfigDict


# Reject unexpected fields in our input data
class BaseDataModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


# 1. Risk categories
class RiskTier(str, Enum):
    CRITICAL = "Critical"
    HIGH = "High"
    MEDIUM = "Medium"
    LOW = "Low"


# 2. Emergency unit categories
class UnitType(str, Enum):
    AMBULANCE = "ambulance"
    RESCUE_TEAM = "rescue_team"


# 3. Geographic location
class GeoPoint(BaseDataModel):
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)


# 4. Affected disaster zone
class DisasterZone(BaseDataModel):
    zone_id: str = Field(min_length=1)
    risk_tier: RiskTier
    risk_score: float = Field(ge=0, le=100)
    estimated_victims: int = Field(ge=0)
    location: GeoPoint


# 5. Emergency unit
class EmergencyUnit(BaseDataModel):
    unit_id: str = Field(min_length=1)
    unit_type: UnitType
    transport_capacity: int = Field(ge=0)
    can_transport_patients: bool
    available: bool = True
    location: GeoPoint


# 6. Hospital
class Hospital(BaseDataModel):
    hospital_id: str = Field(min_length=1)
    available_beds: int = Field(ge=0)
    trauma_capable: bool = False
    location: GeoPoint


# 7. Emergency shelter
class Shelter(BaseDataModel):
    shelter_id: str = Field(min_length=1)
    available_capacity: int = Field(ge=0)
    location: GeoPoint
