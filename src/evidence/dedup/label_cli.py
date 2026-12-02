"""Hand-label candidate duplicate pairs, side by side, resumably.

    uv run python -m evidence.dedup.label_cli sample        # once: draw the 200 pairs
    uv run python -m evidence.dedup.label_cli check-sample  # once: draw the 50-pair check subset
    uv run python -m evidence.dedup.label_cli label         # label; quit any time, rerun to resume
    uv run python -m evidence.dedup.label_cli status        # progress

Labeling protocol (D39): Claude labels all 200 pairs (data/labels/dedup_pairs_claude.jsonl,
one reason per answer) and Dhanush labels a seeded random 50 of them blind, without seeing
Claude's answers (data/labels/dedup_pairs.jsonl). When the check subset exists, `label` shows
only those 50; `--all` shows every pair. eval/dedup.py reports the agreement between the two.

The sample (data/labels/dedup_sample.jsonl) is drawn once with a fixed seed and stores a
snapshot of both records' metadata, so the strata, scores, and shown fields never change.
Abstracts are left out of the committed file (publisher abstracts may be copyrighted, which is
also why data/raw is gitignored); `label` reads them from corpus_records by source_id.
Each answer is appended to data/labels/dedup_pairs.jsonl; when a pair is answered twice (after
undo), the last answer wins.
Pass scores are not shown while labeling, so they cannot anchor the answer.
"""

import argparse
import json
import random
import shutil
import sys
import textwrap
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from evidence.config import PROJECT_ROOT
from evidence.dedup.records import DedupRecord
from evidence.dedup.sampling import (
    HARD_KINDS,
    band_edges,
    candidate_scores,
    hard_case_pools,
    sample_candidates,
    sample_hard_cases,
)

LABELS_DIR = PROJECT_ROOT / "data" / "labels"
SAMPLE_PATH = LABELS_DIR / "dedup_sample.jsonl"
LABELS_PATH = LABELS_DIR / "dedup_pairs.jsonl"
CLAUDE_LABELS_PATH = LABELS_DIR / "dedup_pairs_claude.jsonl"
CHECK_PATH = LABELS_DIR / "dedup_check.txt"
# Check pairs whose answer Claude gave away while Dhanush was labeling; agreement is also
# reported without them.
DISCUSSED_PATH = LABELS_DIR / "dedup_check_discussed.jsonl"
# Dhanush's final calls on Claude-vs-Dhanush disagreements; they override the labels of record.
ADJUDICATED_PATH = LABELS_DIR / "dedup_adjudicated.jsonl"
CHECK_N = 50
SEED = 20261130
TOTAL = 200
HARD_CASES = 50
EXACT = 10

DEFINITION = """\
Is this the SAME PUBLICATION?
  y  same article: two database copies, or a preprint and its published version
  n  different: another paper (even by the same authors), a conference abstract vs the full
     paper, an erratum / comment / retraction notice vs the article it is about
  s  skip (cannot tell)      u  undo the previous answer      q  quit (progress is saved)
"""

ANSWERS = {"y": "y", "yes": "y", "n": "n", "no": "n", "s": "skip", "skip": "skip"}


def pair_id(a: str, b: str) -> str:
    return "|".join(sorted((a, b)))


def snapshot(r: DedupRecord) -> dict:
    return {
        "source_id": r.source_id,
        "title": r.title,
        "authors": r.authors,
        "year": r.year,
        "journal": r.journal,
        "doi": r.doi,
        "pmid": r.pmid,
        "pub_types": r.pub_types,
    }


def draw_sample(conn, fuzzy_cfg, embed_cfg, seed: int = SEED) -> list[dict]:
    from evidence.dedup.records import fetch_records

    records = {r.id: r for r in fetch_records(conn)}
    scores = candidate_scores(conn)
    rng = random.Random(seed)
    fuzzy_edges = band_edges(fuzzy_cfg.floor, fuzzy_cfg.threshold)
    embed_edges = band_edges(embed_cfg.floor, embed_cfg.threshold)
    picked = sample_candidates(scores, fuzzy_edges, embed_edges, TOTAL - HARD_CASES, EXACT, rng)
    shortfall = TOTAL - HARD_CASES - len(picked)
    pools = hard_case_pools(list(records.values()))
    kinds_of: dict = {}
    for kind in HARD_KINDS:
        for p in pools[kind]:
            kinds_of.setdefault(p, []).append(kind)
    picked += sample_hard_cases(
        pools,
        scores,
        HARD_CASES + shortfall,
        rng,
        exclude={p.pair for p in picked},
    )
    # Shuffle so strata and score order are not visible in the labeling sequence.
    rng.shuffle(picked)
    rows = []
    for p in picked:
        a, b = records[p.pair[0]], records[p.pair[1]]
        rows.append(
            {
                "pair_id": pair_id(a.source_id, b.source_id),
                "design": p.design,
                "stratum": p.stratum,
                "stratum_size": p.stratum_size,
                "scores": p.scores,
                # Hard-negative rules this pair matches, whichever design drew it.
                "hard_kinds": kinds_of.get(p.pair, []),
                "a": snapshot(a),
                "b": snapshot(b),
            }
        )
    return rows


def draw_check(sample: list[dict], n: int = CHECK_N, seed: int = SEED + 1) -> list[str]:
    """A uniform random n of the sampled pair ids, in sample order. Depends on nothing but the
    sample and the seed, so it cannot be steered by anyone's labels."""
    chosen = set(random.Random(seed).sample(sorted(row["pair_id"] for row in sample), n))
    return [row["pair_id"] for row in sample if row["pair_id"] in chosen]


def read_check(path: Path = CHECK_PATH) -> list[str]:
    if not path.exists():
        return []
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def current_labels(path: Path = LABELS_PATH) -> dict[str, str]:
    """pair_id -> last answer ('y', 'n', 'skip'). An 'undo' row removes the answer."""
    out: dict[str, str] = {}
    for row in read_jsonl(path):
        if row["label"] == "undo":
            out.pop(row["pair_id"], None)
        else:
            out[row["pair_id"]] = row["label"]
    return out


def _append(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()


def _value(rec: dict, field: str, abstract_chars: int) -> str:
    v = rec.get(field)
    if field == "authors":
        names = v or []
        return ", ".join(names[:4]) + (f", ... ({len(names)} authors)" if len(names) > 4 else "")
    if field == "pub_types":
        return "; ".join(v or [])
    if field == "abstract" and v and len(v) > abstract_chars:
        return v[:abstract_chars].rstrip() + " ..."
    return "" if v is None else str(v)


FIELDS = (
    "source_id",
    "title",
    "authors",
    "year",
    "journal",
    "doi",
    "pmid",
    "pub_types",
    "abstract",
)


def render_pair(row: dict, width: int, abstract_chars: int = 600) -> str:
    """Both records in two columns. '=' marks a field identical in both, '~' one that differs."""
    col = max(20, (width - 15) // 2)
    lines = []
    for field in FIELDS:
        va = _value(row["a"], field, abstract_chars)
        vb = _value(row["b"], field, abstract_chars)
        mark = "=" if va == vb else "~"
        left = textwrap.wrap(va, col) or [""]
        right = textwrap.wrap(vb, col) or [""]
        for i in range(max(len(left), len(right))):
            label = f"{mark} {field:<10}" if i == 0 else " " * 12
            lft = left[i] if i < len(left) else ""
            rgt = right[i] if i < len(right) else ""
            lines.append(f"{label}{lft:<{col}} | {rgt}")
        lines.append("")
    return "\n".join(lines)


def label_loop(
    sample: list[dict],
    labels_path: Path,
    ask: Callable[[str], str] = input,
    show: Callable[[str], None] = print,
    width: int | None = None,
    revisit_skips: bool = False,
    abstracts: dict[str, str | None] | None = None,
) -> Counter:
    """Ask about every sampled pair without an answer yet. Returns this session's answers."""
    width = width or shutil.get_terminal_size((160, 40)).columns
    done = current_labels(labels_path)
    if revisit_skips:
        done = {k: v for k, v in done.items() if v != "skip"}
    todo = [row for row in sample if row["pair_id"] not in done]
    session: Counter = Counter()
    history: list[str] = []
    show(DEFINITION)
    i = 0
    while i < len(todo):
        row = todo[i]
        answered = len(sample) - len(todo) + i
        show(f"\n--- pair {answered + 1} of {len(sample)} " + "-" * 40)
        shown = row
        if abstracts is not None:
            shown = row | {
                side: row[side]
                | {"abstract": abstracts.get(row[side]["source_id"], "(not in database)")}
                for side in ("a", "b")
            }
        show(render_pair(shown, width))
        reply = ask("same publication? [y/n/s/u/q] ").strip().lower()
        if reply == "q":
            break
        if reply == "u":
            if not history:
                show("nothing to undo in this session")
                continue
            last = history.pop()
            _append(labels_path, {"pair_id": last, "label": "undo", "at": _now()})
            session["undo"] += 1
            i -= 1
            continue
        if reply not in ANSWERS:
            show(DEFINITION)
            continue
        label = ANSWERS[reply]
        _append(
            labels_path,
            {"pair_id": row["pair_id"], "label": label, "at": _now()},
        )
        history.append(row["pair_id"])
        session[label] += 1
        i += 1
    final = current_labels(labels_path)
    remaining = sum(1 for row in sample if row["pair_id"] not in final)
    show(f"\nthis session: {dict(session)}; {remaining} pairs left")
    return session


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def status(sample: list[dict], labels: dict[str, str]) -> dict:
    out: dict[str, Counter] = {}
    for row in sample:
        key = f"{row['design']}: {row['stratum']}"
        out.setdefault(key, Counter())[labels.get(row["pair_id"], "todo")] += 1
    return {k: dict(v) for k, v in sorted(out.items())}


def load_abstracts(sample: list[dict]) -> dict[str, str | None] | None:
    """source_id -> abstract for every sampled record, or None if Postgres is unreachable."""
    import psycopg

    from evidence.db import connect

    ids = sorted({row[s]["source_id"] for row in sample for s in ("a", "b")})
    try:
        with connect() as conn:
            rows = conn.execute(
                "SELECT source_id, abstract FROM corpus_records WHERE source_id = ANY(%s)", (ids,)
            ).fetchall()
    except (psycopg.OperationalError, RuntimeError) as exc:
        print(f"abstracts unavailable ({exc}); start Postgres with `docker compose up -d db`")
        return None
    return dict(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Hand-label candidate duplicate pairs.")
    parser.add_argument("command", choices=["sample", "check-sample", "label", "status"])
    parser.add_argument("--force", action="store_true", help="redraw the sample (no labels yet)")
    parser.add_argument("--revisit-skips", action="store_true", help="ask skipped pairs again")
    parser.add_argument("--all", action="store_true", help="label all pairs, not the check subset")
    args = parser.parse_args(argv)

    if args.command == "sample":
        if SAMPLE_PATH.exists() and not args.force:
            print(f"{SAMPLE_PATH} exists; labels refer to it. Use --force to redraw.")
            return 1
        if current_labels():
            print(f"{LABELS_PATH} has answers for the current sample; refusing to redraw.")
            return 1
        from evidence.db import connect
        from evidence.dedup.pipeline import load_config

        config = load_config()
        with connect() as conn:
            rows = draw_sample(conn, config.fuzzy, config.embed)
        LABELS_DIR.mkdir(parents=True, exist_ok=True)
        SAMPLE_PATH.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
        )
        print(json.dumps(status(rows, {}), indent=1))
        print(f"wrote {len(rows)} pairs to {SAMPLE_PATH}")
        return 0

    sample = read_jsonl(SAMPLE_PATH)
    if not sample:
        print(f"no sample at {SAMPLE_PATH}; run the 'sample' command first")
        return 1
    if args.command == "check-sample":
        if CHECK_PATH.exists():
            print(f"{CHECK_PATH} exists; the check subset is drawn once.")
            return 1
        CHECK_PATH.write_text("".join(p + "\n" for p in draw_check(sample)), encoding="utf-8")
        print(f"wrote {CHECK_N} pair ids to {CHECK_PATH}")
        return 0
    check = set(read_check())
    if args.command == "status":
        labels = current_labels()
        print(json.dumps(status(sample, labels), indent=1))
        print(f"your answers: {len(labels)} of {len(sample)}: {dict(Counter(labels.values()))}")
        if check:
            done = sum(1 for p in check if p in labels)
            print(f"check subset: {done} of {len(check)} answered")
        # Counts only: Claude's answers stay hidden so the check stays blind.
        print(f"Claude's answers: {len(current_labels(CLAUDE_LABELS_PATH))} of {len(sample)}")
        return 0
    if check and not args.all:
        sample = [row for row in sample if row["pair_id"] in check]
        print(f"labeling the {len(sample)}-pair check subset (--all for every pair)")
    try:
        label_loop(
            sample,
            LABELS_PATH,
            revisit_skips=args.revisit_skips,
            abstracts=load_abstracts(sample),
        )
    except (KeyboardInterrupt, EOFError):
        print("\nstopped; answers so far are saved")
    return 0


if __name__ == "__main__":
    sys.exit(main())
