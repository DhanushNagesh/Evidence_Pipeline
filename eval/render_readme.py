"""Rewrite the README's results blocks from results/*.json.

    uv run python -m eval.render_readme          # rewrite README.md
    uv run python -m eval.render_readme --check  # exit 1 if README.md is out of date

Each `<!-- results:NAME -->` ... `<!-- /results:NAME -->` block is replaced by RENDERERS[NAME]
applied to results/NAME.json. A block whose renderer or JSON does not exist yet is left as it is,
so the TBD tables of later phases survive. Each eval script that writes a results file the README
shows adds its own entry to RENDERERS.
"""

import argparse
import json
import re
import sys
from collections.abc import Callable
from pathlib import Path

from eval.dedup import readme_table as dedup_table
from eval.profile_synergy import split_table
from eval.retrieval import test_table as retrieval_test_table
from eval.retrieval import train_table as retrieval_train_table
from eval.screening import dev_table as screening_dev_table
from eval.screening import test_table as screening_test_table
from eval.spend import readme_table as spend_table
from eval.stage_a import train_table as stage_a_train_table
from evidence.config import PROJECT_ROOT

README = PROJECT_ROOT / "README.md"
RESULTS = PROJECT_ROOT / "results"

RENDERERS: dict[str, Callable[[dict], str]] = {
    "synergy_profile": split_table,
    "dedup": dedup_table,
    "retrieval_train": retrieval_train_table,
    "retrieval_test": retrieval_test_table,
    "stage_a_train": stage_a_train_table,
    "screening_dev": screening_dev_table,
    "screening_test": screening_test_table,
    "spend": spend_table,
}

BLOCK = re.compile(
    r"(?P<open><!-- results:(?P<name>[a-z0-9_]+) -->\n)"
    r"(?P<body>.*?)"
    r"(?P<close><!-- /results:(?P=name) -->)",
    re.DOTALL,
)


class ReadmeError(Exception):
    pass


def render(text: str, results_dir: Path = RESULTS) -> tuple[str, list[str]]:
    """Return the rewritten text and the names of the blocks that were rendered."""
    opens = re.findall(r"<!-- results:([a-z0-9_]+) -->", text)
    closes = re.findall(r"<!-- /results:([a-z0-9_]+) -->", text)
    if opens != closes or len(set(opens)) != len(opens):
        raise ReadmeError(f"unbalanced or repeated results markers: opens {opens}, closes {closes}")

    rendered: list[str] = []

    def replace(m: re.Match) -> str:
        name = m["name"]
        path = results_dir / f"{name}.json"
        if name not in RENDERERS or not path.exists():
            return m[0]
        rendered.append(name)
        body = RENDERERS[name](json.loads(path.read_text(encoding="utf-8")))
        return m["open"] + body + m["close"]

    return BLOCK.sub(replace, text), rendered


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="fail if README.md is out of date")
    args = parser.parse_args(argv)

    old = README.read_text(encoding="utf-8")
    new, rendered = render(old)
    print(f"rendered: {', '.join(rendered) or 'none'}")
    if args.check:
        if new != old:
            print("README.md is out of date; run `uv run python -m eval.render_readme`")
            return 1
        return 0
    README.write_text(new, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
