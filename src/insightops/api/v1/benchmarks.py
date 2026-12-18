"""Scientific benchmark summary REST endpoint serving Milestone 6 ablation artifacts."""

import json
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, ConfigDict, Field

from insightops.api.dependencies import get_app_settings
from insightops.core.config import Settings

router = APIRouter(prefix="/benchmarks", tags=["benchmarks"])


class AblationBenchmarkResponse(BaseModel):
    """Structured Milestone 6 3-arm ablation summary served to the workspace UI."""

    model_config = ConfigDict(frozen=True, extra="allow")

    generated_at: str
    model_name: str
    hardware: str
    scenario_count: int = Field(ge=0)
    total_runs: int = Field(ge=0)
    cooldown_seconds: float = Field(ge=0.0)
    max_iterations: int = Field(ge=1)
    arms: list[dict[str, Any]]
    scenarios: list[dict[str, Any]]
    mlflow_run_ids: dict[str, str] = Field(default_factory=dict)


@router.get(
    "/ablation",
    response_model=AblationBenchmarkResponse,
    summary="Fetch structured Milestone 6 3-arm neuro-symbolic ablation results",
)
async def get_ablation_benchmark(
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> AblationBenchmarkResponse:
    """Load the generated M6 ablation JSON summary artifact from disk."""
    summary_path = Path(settings.ablation_summary_path)
    if not summary_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Ablation benchmark summary artifact not found at '{summary_path}'.",
        )
    raw = json.loads(summary_path.read_text(encoding="utf-8"))
    return AblationBenchmarkResponse.model_validate(raw)
