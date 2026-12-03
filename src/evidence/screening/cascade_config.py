"""configs/frozen/cascade.yaml: stage A's model and threshold, and the screener's frozen settings.

Two scripts write it, each its own block: `eval/stage_a.py --freeze` (stage_a, from train) and
`eval/screening.py --split dev --freeze` (screener, from dev). `eval/screening.py --final` reads it
only once it is committed and unmodified.
"""

from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict

from evidence.config import PROJECT_ROOT
from evidence.screening.baseline import StageAModel

CASCADE_PATH = PROJECT_ROOT / "configs" / "frozen" / "cascade.yaml"

HEADER = (
    "# Frozen screening cascade. stage_a is written by `eval/stage_a.py --freeze` (train only);\n"
    "# screener by `eval/screening.py --split dev --freeze` (dev only). `eval/screening.py\n"
    "# --split test --final` reads this file only once it is committed and unmodified.\n"
)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class StageAConfig(_Strict):
    chosen_on: str
    selection_rule: str
    threshold: float
    model: StageAModel
    rerank_depth: int


class ScreenerConfig(_Strict):
    chosen_on: str
    selection_rule: str
    model: str
    reasoning_effort: str | None
    strategy: Literal["zero_shot", "few_shot", "criteria"]
    prompt_name: str
    prompt_version: int
    criteria_prompt_version: int
    criteria_model: str
    criteria_reasoning_effort: str | None
    criteria_max_output_tokens: int
    few_shot_seed: int | None


class CascadeConfig(_Strict):
    stage_a: StageAConfig
    screener: ScreenerConfig


def load_cascade(missing_ok: bool = False) -> dict:
    if not CASCADE_PATH.exists():
        if missing_ok:
            return {}
        raise FileNotFoundError(CASCADE_PATH)
    with open(CASCADE_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_frozen() -> CascadeConfig:
    return CascadeConfig.model_validate(load_cascade())


def write_cascade(data: dict) -> None:
    CASCADE_PATH.parent.mkdir(parents=True, exist_ok=True)
    order = {k: data[k] for k in ("stage_a", "screener") if k in data}
    CASCADE_PATH.write_text(HEADER + yaml.safe_dump(order, sort_keys=False, width=100))
