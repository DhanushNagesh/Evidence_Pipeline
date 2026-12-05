"""LLM spend and local model compute -> results/spend.json.

    uv run python -m eval.spend

LLM spend comes from the `llm_calls` trace table (D11): one row per generate() call, cache hits
included at $0, so the sum of `cost_usd` is what the API billed for traced calls. Local compute
comes from the `runtime.logged_compute` blocks that eval/retrieval.py already wrote into
results/retrieval_train.json and results/retrieval_test.json; nothing here reruns a model.

Not covered: the live smoke tests (`uv run pytest -m live`) trace to memory, not to `llm_calls`,
so their few calls are not in the totals.
"""

import argparse
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import UTC, datetime

from evidence.config import PROJECT_ROOT, get_settings
from evidence.db import connect

RESULTS = PROJECT_ROOT / "results"
OUT = RESULTS / "spend.json"
RETRIEVAL_FILES = {"train": "retrieval_train.json", "test": "retrieval_test.json"}

# OpenAI returns HTTP 400 with one of these messages when it refuses a prompt. Matched on the
# error text the provider stored; a new wording lands in "other" rather than being guessed at.
API_ERROR_CLASSES = [
    ("refused: flagged under usage policy", re.compile(r"flagged as potentially violating")),
    ("refused: request blocked", re.compile(r"Request blocked")),
    ("no credit or spend limit", re.compile(r"insufficient_quota|billing|spend limit", re.I)),
    ("rate limit", re.compile(r"\b429\b|rate limit", re.I)),
]

CALLS_SQL = """
SELECT run_label, model, prompt_name || '/' || prompt_version AS prompt,
       count(*) AS calls,
       count(*) FILTER (WHERE cache_hit) AS cache_hits,
       count(*) FILTER (WHERE NOT cache_hit AND error_kind = 'api') AS api_errors,
       coalesce(sum(input_tokens) FILTER (WHERE NOT cache_hit), 0) AS input_tokens,
       coalesce(sum(output_tokens) FILTER (WHERE NOT cache_hit), 0) AS output_tokens,
       coalesce(sum(thinking_tokens) FILTER (WHERE NOT cache_hit), 0) AS thinking_tokens,
       sum(cost_usd) AS cost_usd,
       min(created_at) AS first_call, max(created_at) AS last_call
FROM llm_calls
GROUP BY run_label, model, prompt
ORDER BY min(created_at)
"""


def classify_api_error(text: str | None) -> str:
    for name, pattern in API_ERROR_CLASSES:
        if text and pattern.search(text):
            return name
    return "other"


def llm_section(conn) -> dict:
    rows = []
    for r in conn.execute(CALLS_SQL).fetchall():
        (label, model, prompt, calls, hits, api, tin, tout, tthink, cost, first, last) = r
        rows.append(
            {
                "run_label": label,
                "model": model,
                "prompt": prompt,
                "calls": calls,
                "cache_hits": hits,
                "api_calls": calls - hits,
                "api_errors": api,
                "input_tokens": int(tin),
                "output_tokens": int(tout),
                "thinking_tokens": int(tthink),
                "cost_usd": round(float(cost), 6),
                "first_call": first.date().isoformat(),
                "last_call": last.date().isoformat(),
            }
        )
    by_model: dict[str, Counter] = defaultdict(Counter)
    for r in rows:
        for k in ("calls", "cache_hits", "api_calls", "input_tokens", "output_tokens"):
            by_model[r["model"]][k] += r[k]
        by_model[r["model"]]["cost_usd"] += r["cost_usd"]
    errors: dict[str, Counter] = defaultdict(Counter)
    for label, text in conn.execute(
        "SELECT run_label, error FROM llm_calls WHERE error_kind = 'api' AND NOT cache_hit"
    ):
        errors[label][classify_api_error(text)] += 1
    total = sum(r["cost_usd"] for r in rows)
    return {
        "source": "llm_calls (one row per call; cache hits cost 0)",
        "by_run": rows,
        "by_model": {
            m: dict(c) | {"cost_usd": round(c["cost_usd"], 6)} for m, c in sorted(by_model.items())
        },
        "api_errors_by_run": {k: dict(v) for k, v in sorted(errors.items())},
        "api_errors_note": "counts logged attempts: a call that failed at the API left nothing "
        "in the cache, so each restart of a run sent it again and logged it again",
        "total_calls": sum(r["calls"] for r in rows),
        "total_cache_hits": sum(r["cache_hits"] for r in rows),
        "total_usd": round(total, 6),
    }


def compute_section() -> dict:
    out = {}
    for split, name in RETRIEVAL_FILES.items():
        path = RESULTS / name
        if not path.exists():
            continue
        runtime = json.loads(path.read_text(encoding="utf-8"))["runtime"]
        out[split] = {
            "source": f"results/{name} runtime.logged_compute",
            "jobs": [
                {k: job[k] for k in ("kind", "model_id", "device", "items", "seconds")}
                | {"items_per_second": job["items_per_second"]}
                for job in runtime["logged_compute"]
            ],
            "seconds": round(sum(j["seconds"] for j in runtime["logged_compute"]), 1),
            "hardware": runtime["hardware"],
        }
    return out


def run() -> dict:
    budget = get_settings().phase_budget_usd
    with connect() as conn:
        llm = llm_section(conn)
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=False
    ).stdout.strip()
    return {
        "generated_by": "eval/spend.py",
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": commit,
        "phase_budget_usd": budget,
        "spent_usd": llm["total_usd"],
        "remaining_usd": round(budget - llm["total_usd"], 6),
        "llm": llm,
        "local_compute": compute_section(),
        "not_covered": "live smoke tests trace to memory, not llm_calls",
    }


def _hours(seconds: float) -> str:
    return f"{seconds / 3600:.2f}"


def readme_table(d: dict) -> str:
    """README block for results/spend.json: one row per (run label, model), prompts in a cell."""
    llm = d["llm"]
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in llm["by_run"]:
        groups[(r["run_label"], r["model"])].append(r)
    lines = [
        "LLM spend, from the per-call trace. A cache hit costs $0, so rerunning an eval replays "
        "earlier replies for free (D42).",
        "",
        "| Run | Model | Calls | Cache hits | Cost (USD) | Cost by prompt version |",
        "|---|---|---|---|---|---|",
    ]
    for (label, model), rows in groups.items():
        by_prompt = ", ".join(f"`{r['prompt']}` {r['cost_usd']:.4f}" for r in rows)
        lines.append(
            f"| `{label}` | `{model}` | {sum(r['calls'] for r in rows):,} "
            f"| {sum(r['cache_hits'] for r in rows):,} "
            f"| {sum(r['cost_usd'] for r in rows):.4f} | {by_prompt} |"
        )
    lines += [
        f"| **Total** | | {llm['total_calls']:,} | {llm['total_cache_hits']:,} "
        f"| **{llm['total_usd']:.4f}** | |",
        "",
        f"Phase 1 budget ${d['phase_budget_usd']:.2f} (D12): ${d['spent_usd']:.4f} spent, "
        f"${d['remaining_usd']:.4f} left. `screen:test:criteria` includes the stopped first start "
        "of the sealed run under an earlier screener (D50). Not covered: the live smoke tests, "
        "which trace to memory.",
        "",
        "API errors logged, by kind (attempts, not records: a call that failed at the API cached "
        "nothing, so each restart of a run sent it again):",
        "",
    ]
    for label, kinds in llm["api_errors_by_run"].items():
        lines.append(f"- `{label}`: " + ", ".join(f"{n:,} {k}" for k, n in sorted(kinds.items())))
    lines += [
        "",
        "Local model compute (embedding and reranking on one machine, $0):",
        "",
        "| Split | Job | Model | Device | Items | Hours | Items per second |",
        "|---|---|---|---|---|---|---|",
    ]
    for split, c in d["local_compute"].items():
        for j in c["jobs"]:
            lines.append(
                f"| {split} | {j['kind']} | `{j['model_id']}` | {j['device']} | {j['items']:,} "
                f"| {_hours(j['seconds'])} | {j['items_per_second']} |"
            )
    hw = next(iter(d["local_compute"].values()))["hardware"]
    total = sum(c["seconds"] for c in d["local_compute"].values())
    lines += [
        "",
        f"Hardware: {hw['cpu']}, {int(hw['ram_bytes']) / 2**30:.0f} GB RAM, torch {hw['torch']}. "
        f"Total logged model time: {_hours(total)} hours.",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.parse_args(argv)
    out = run()
    OUT.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(PROJECT_ROOT)}: ${out['spent_usd']:.4f} spent")
    return 0


if __name__ == "__main__":
    sys.exit(main())
