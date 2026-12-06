"""Pydantic request & response schemas with physical industrial constraints."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


WeekStatusType = Literal["Weekday", "Weekend"]
DayOfWeekType = Literal[
    "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"
]
LoadType = Literal["Light_Load", "Medium_Load", "Maximum_Load"]


class SensorInput(BaseModel):
    """Single 15-minute industrial electrical & schedule reading (Anti-Data-Leakage: no CO2 input)."""

    lagging_reactive_power_kvarh: float = Field(
        default=13.04,
        ge=0.0,
        le=150.0,
        description="Lagging Current Reactive Power (kVarh)",
    )
    leading_reactive_power_kvarh: float = Field(
        default=3.87,
        ge=0.0,
        le=60.0,
        description="Leading Current Reactive Power (kVarh)",
    )
    lagging_power_factor: float = Field(
        default=80.58,
        ge=0.0,
        le=100.0,
        description="Lagging Current Power Factor (%)",
    )
    leading_power_factor: float = Field(
        default=84.37,
        ge=0.0,
        le=100.0,
        description="Leading Current Power Factor (%)",
    )
    nsm: int = Field(
        default=42750,
        ge=0,
        le=86400,
        description="Number of Seconds from Midnight (0 - 86400 s)",
    )
    week_status: WeekStatusType = Field(default="Weekday")
    day_of_week: DayOfWeekType = Field(default="Wednesday")
    load_type: LoadType = Field(default="Medium_Load")


class SinglePredictRequest(SensorInput):
    tariff_idr_per_kwh: float = Field(
        default=1114.74,
        gt=0.0,
        le=20000.0,
        description="Tarif listrik industri (Rp/kWh, default PLN I-3 TM)",
    )
    co2_factor_kg_per_kwh: float = Field(
        default=0.78,
        gt=0.0,
        le=5.0,
        description="Faktor emisi grid (kg CO2/kWh, default grid Indonesia 0.78)",
    )


class ShapFeatureContribution(BaseModel):
    feature: str
    feature_label: str
    input_value: float
    shap_value_kwh: float
    direction: Literal["increase", "decrease", "neutral"]


class SinglePredictResponse(BaseModel):
    model_id: str
    predicted_usage_kwh: float
    load_severity: Literal["Low", "Moderate", "High", "Peak"]
    estimated_cost_idr: float
    projected_hourly_cost_idr: float
    estimated_co2_kg: float
    estimated_co2_ton_uci: float
    inference_time_ms: float
    shap_base_value_kwh: float
    shap_contributions: list[ShapFeatureContribution]
    operational_recommendations: list[str]


class WhatIfRequest(BaseModel):
    baseline: SensorInput
    scenario: SensorInput
    tariff_idr_per_kwh: float = Field(default=1114.74, gt=0.0, le=20000.0)
    co2_factor_kg_per_kwh: float = Field(default=0.78, gt=0.0, le=5.0)
    operating_hours_per_day: float = Field(default=8.0, gt=0.0, le=24.0)
    operating_days_per_year: int = Field(default=260, gt=0, le=366)


class WhatIfResponse(BaseModel):
    model_id: str
    baseline_kwh: float
    scenario_kwh: float
    delta_kwh: float
    savings_pct: float
    interval_savings_idr: float
    annualized_savings_kwh: float
    annualized_savings_idr: float
    annualized_co2_saved_kg: float
    summary_message: str
