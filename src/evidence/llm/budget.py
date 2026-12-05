"""Prices, cost per call, and the Phase budget guard (D11, D12).

Two checks. Before a run, `preflight` refuses it when its estimate exceeds what is left of
PHASE_BUDGET_USD. During a run, `BudgetGuard.charge` stops it as soon as actual spend would pass
what was left, so a bad estimate cannot overspend.
"""

import math
import threading
from datetime import date
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, model_validator

from evidence.config import PROJECT_ROOT, get_settings

PRICES_PATH = PROJECT_ROOT / "configs" / "prices.yaml"

Tier = Literal["standard", "batch"]


class BudgetExceededError(RuntimeError):
    pass


class Rate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    input: float
    output: float


class PriceSource(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: str
    checked: date


class ModelPrices(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: str
    standard: Rate
    batch: Rate


class PriceTable(BaseModel):
    """USD per 1M tokens; thinking tokens bill at the output rate."""

    model_config = ConfigDict(extra="forbid")

    thinking_billed_as: Literal["output"]
    providers: dict[str, PriceSource]
    models: dict[str, ModelPrices]

    @model_validator(mode="after")
    def _known_providers(self):
        for name, m in self.models.items():
            if m.provider not in self.providers:
                raise ValueError(f"{name}: provider {m.provider!r} has no source entry")
        return self

    def check_model(self, model: str) -> None:
        if model not in self.models:
            raise KeyError(f"no price for {model!r} in configs/prices.yaml; add it before calling")

    def cost(self, model: str, usage, tier: Tier = "standard") -> float:
        rate = getattr(self.models[model], tier)
        billed_out = usage.output_tokens + usage.thinking_tokens
        return (usage.input_tokens * rate.input + billed_out * rate.output) / 1_000_000

    def estimate(
        self,
        model: str,
        calls: int,
        input_tokens: float,
        output_tokens: float,
        tier: Tier = "standard",
    ) -> float:
        """Cost of `calls` calls with the given mean tokens per call (output includes thinking)."""
        rate = getattr(self.models[model], tier)
        return calls * (input_tokens * rate.input + output_tokens * rate.output) / 1_000_000


def load_prices(path: Path = PRICES_PATH) -> PriceTable:
    with open(path, encoding="utf-8") as f:
        return PriceTable.model_validate(yaml.safe_load(f))


def remaining_usd(spent: float, budget: float | None = None) -> float:
    budget = get_settings().phase_budget_usd if budget is None else budget
    return budget - spent


def preflight(estimate_usd: float, remaining: float, *, confirm_spend: bool) -> None:
    """Print the estimate and what is left, then refuse unless it fits and spend is confirmed."""
    print(f"estimated cost: ${estimate_usd:.4f}; remaining Phase budget: ${remaining:.4f}")
    if estimate_usd > remaining:
        raise BudgetExceededError(
            f"estimate ${estimate_usd:.4f} exceeds the remaining Phase budget ${remaining:.4f}"
        )
    if not confirm_spend:
        raise SystemExit("dry run: rerun with --confirm-spend to make paid calls")


class BudgetGuard:
    """Tracks actual spend in this run against what was left when it started."""

    def __init__(self, remaining: float):
        if not math.isfinite(remaining):
            raise ValueError("remaining budget must be finite")
        self.remaining = remaining
        self.spent = 0.0
        self.lock = threading.Lock()

    def check_can_spend(self) -> None:
        with self.lock:
            if self.spent >= self.remaining:
                raise BudgetExceededError(
                    f"run spent ${self.spent:.4f} of ${self.remaining:.4f} remaining; stopping"
                )

    def charge(self, cost: float) -> None:
        with self.lock:
            self.spent += cost
            over = self.spent > self.remaining
        if over:
            raise BudgetExceededError(
                f"run spent ${self.spent:.4f}, more than the ${self.remaining:.4f} remaining"
            )
