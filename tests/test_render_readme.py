import json

import pytest

from eval import render_readme as rr

TEXT = """# Title

<!-- results:alpha -->
| a |
|---|
| TBD |
<!-- /results:alpha -->

<!-- results:beta -->
| b |
|---|
| TBD |
<!-- /results:beta -->
"""


@pytest.fixture
def results_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(rr, "RENDERERS", {"alpha": lambda d: f"| a |\n|---|\n| {d['n']} |\n"})
    (tmp_path / "alpha.json").write_text(json.dumps({"n": 7}))
    return tmp_path


def test_renders_blocks_with_a_renderer_and_json(results_dir):
    new, rendered = rr.render(TEXT, results_dir)
    assert rendered == ["alpha"]
    assert "| 7 |\n<!-- /results:alpha -->" in new
    assert "| b |\n|---|\n| TBD |" in new


def test_leaves_block_alone_without_json(results_dir):
    (results_dir / "alpha.json").unlink()
    assert rr.render(TEXT, results_dir) == (TEXT, [])


def test_rendering_twice_changes_nothing(results_dir):
    once, _ = rr.render(TEXT, results_dir)
    assert rr.render(once, results_dir)[0] == once


@pytest.mark.parametrize(
    "text",
    [
        "<!-- results:alpha -->\nx\n",
        "<!-- results:alpha -->\nx\n<!-- /results:beta -->\n",
        TEXT + TEXT,
    ],
)
def test_rejects_broken_markers(text, results_dir):
    with pytest.raises(rr.ReadmeError):
        rr.render(text, results_dir)


def test_committed_readme_matches_results():
    """Nobody edited a rendered block by hand, and no results JSON changed without a rerender."""
    text = rr.README.read_text(encoding="utf-8")
    new, rendered = rr.render(text)
    assert "synergy_profile" in rendered
    assert new == text


def test_every_renderer_has_a_readme_block_and_results_file():
    text = rr.README.read_text(encoding="utf-8")
    for name in rr.RENDERERS:
        assert f"<!-- results:{name} -->" in text, name
        assert (rr.RESULTS / f"{name}.json").exists(), name


def test_no_rendered_block_says_tbd():
    text = rr.README.read_text(encoding="utf-8")
    for m in rr.BLOCK.finditer(text):
        if m["name"] in rr.RENDERERS:
            assert "TBD" not in m["body"], m["name"]


def test_failure_kinds_reads_as_words():
    from eval.screening import _failure_kinds

    assert _failure_kinds({"parse": 16, "api": 2171}) == "2,171 at the API, 16 on parsing"
    assert _failure_kinds({}) == "none"


def test_api_errors_are_classified_by_their_text():
    from eval.spend import classify_api_error

    flagged = "Error code: 400 - Invalid prompt: your prompt was flagged as potentially violating"
    assert classify_api_error(flagged) == "refused: flagged under usage policy"
    assert classify_api_error("{'message': 'Request blocked.'}") == "refused: request blocked"
    assert classify_api_error("connection reset") == "other"
    assert classify_api_error(None) == "other"
