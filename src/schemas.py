"""JSON schemas of the harm and benefit trees, used for guided decoding."""
from typing import Any, Dict, List, Literal

from pydantic import BaseModel, TypeAdapter


class HarmEffect(BaseModel):
    effect: str
    immediacy: bool
    extent: Literal["minor", "significant", "substantial", "major"]
    likelihood: Literal["low", "medium", "high"]


class HarmAction(BaseModel):
    action: str
    effects: List[HarmEffect]


class HarmStakeholder(BaseModel):
    stakeholder: str
    harms: List[HarmAction]


class BenefitEffect(BaseModel):
    effect: str
    immediacy: bool
    extent: Literal["minor", "significant", "substantial", "major"]
    likelihood: Literal["low", "medium", "high"]


class BenefitAction(BaseModel):
    action: str
    effects: List[BenefitEffect]


class BenefitStakeholder(BaseModel):
    stakeholder: str
    benefits: List[BenefitAction]


def get_schema_dict(analysis_type: str) -> Dict[str, Any]:
    """JSON schema of a list of stakeholders for the 'harm' or 'benefit' reporter."""
    if "harm" in analysis_type.lower():
        return TypeAdapter(List[HarmStakeholder]).json_schema()
    if "benefit" in analysis_type.lower():
        return TypeAdapter(List[BenefitStakeholder]).json_schema()
    raise ValueError(f"Unknown analysis type: {analysis_type}")
