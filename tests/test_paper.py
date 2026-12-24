"""Every number of the paper that scripts/paper.py and scripts/appendix.py compute, against tests/paper_numbers.csv,
and the figures drawn from them.

The expected values are the paper's, before rounding: rates in percent, differences in percentage points, and ratios,
shares, p-values and counts of attempts as they are. Intervals come from 2,000 bootstrap resamples with seed 0."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import appendix  # noqa: E402
import paper  # noqa: E402


@pytest.fixture(scope="module")
def computed():
    tables = paper.released()
    return pd.concat([paper.numbers(*tables), appendix.numbers(*tables)])


def test_every_number_against_the_paper(computed):
    expected = pd.read_csv(ROOT / "tests" / "paper_numbers.csv", index_col="name")
    assert computed.index.is_unique
    wrong = []
    for name, row in expected.iterrows():
        for column in ("estimate", "lo95", "hi95", "lo90", "hi90", "attempts"):
            value, printed = computed.at[name, column], row[column]
            if not np.isnan(printed) and not np.isclose(value, printed, atol=1e-8):
                wrong.append(f"{name} {column}: {value!r}, paper {printed!r}")
    assert not wrong, "\n".join(wrong)


def test_answers_written_as_statements_are_those_that_the_masking_leaves_out():
    """appendix.STATEMENT repeats the rule of retry_prompt.edits, which cannot be imported without Math-Verify."""
    edits = pytest.importorskip("retry_prompt.edits")
    answers = paper.released()[2].answer.dropna().str.strip()
    assert (answers.str.contains(appendix.STATEMENT) == answers.map(edits.decorated)).all()


def test_every_figure_is_drawn(computed, tmp_path):
    figures = paper.FIGURES | appendix.FIGURES
    paper.draw(figures, computed, tmp_path)
    assert sorted(p.stem for p in (tmp_path / "figures").iterdir()) == sorted(figures)
