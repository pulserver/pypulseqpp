"""Executable snippets in the user guide and the explanations run as written."""

import doctest
import re
from pathlib import Path

import pytest

DOCS = Path(__file__).parents[1] / "docs"
GUIDES = sorted(
    [*(DOCS / "user-guide").glob("*.md"), *(DOCS / "explanations").glob("*.md")]
)


def test_the_user_guide_directory_is_not_empty():
    assert GUIDES


@pytest.mark.parametrize("guide", GUIDES, ids=lambda path: path.stem)
def test_a_guide_runs_as_it_is_written(guide, monkeypatch, tmp_path):
    """A guide that cannot be followed literally is a guide that is wrong."""
    monkeypatch.setenv("MPLBACKEND", "Agg")
    monkeypatch.chdir(tmp_path)
    # A closing code fence ends an example's expected output.
    text = re.sub(r"^```\s*$", "", guide.read_text(encoding="utf-8"), flags=re.M)
    test = doctest.DocTestParser().get_doctest(text, {}, guide.stem, str(guide), 0)
    runner = doctest.DocTestRunner(
        optionflags=doctest.ELLIPSIS | doctest.NORMALIZE_WHITESPACE, verbose=False
    )
    failures, _ = runner.run(test)
    assert not failures
