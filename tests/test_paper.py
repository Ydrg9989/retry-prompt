"""Every number of the paper that scripts/paper.py computes, against tests/paper_numbers.csv, and the tables and
figures drawn from them.

The expected values are the submitted paper's, as recorded from the frozen analysis outputs: rates in percent,
differences in percentage points, and ratios, shares, p-values and counts of attempts as they are. Where a value
changed on purpose, the file's `note` says why (intervals under the single bootstrap rule of 2,000 resamples with
seed 0, and one attempt set made equal to the text's)."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "release"
spec = importlib.util.spec_from_file_location("paper", ROOT / "scripts" / "paper.py")
paper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(paper)


@pytest.fixture(scope="module")
def computed():
    tables = [pd.read_parquet(DATA / f"{name}.parquet") for name in ("retries", "first_attempts", "attempts")]
    return paper.numbers(*tables)


def test_every_number_against_the_paper(computed):
    expected = pd.read_csv(ROOT / "tests" / "paper_numbers.csv", index_col="name")
    wrong = []
    for name, row in expected.iterrows():
        for column in ("estimate", "lo95", "hi95", "lo90", "hi90", "attempts"):
            value, printed = computed.at[name, column], row[column]
            if not np.isnan(printed) and not np.isclose(value, printed, atol=1e-8):
                wrong.append(f"{name} {column}: {value!r}, paper {printed!r}")
    assert not wrong, "\n".join(wrong)


def test_tables_and_figures_print_the_papers_values(computed, tmp_path):
    paper.render(computed, tmp_path)
    assert sorted(p.stem for p in (tmp_path / "figures").iterdir()) == sorted(paper.FIGURES)
    printed = {  # one row of each table as the paper prints it
        "retry_rules": "\\hspace{0.6em}one retry & 27.0 & {\\scriptsize[23.4, 30.6]} & 21.2K \\\\",
        "policy": "Final response + note & 27.0 & 82.2 & 40.8 & 54.6 \\\\",
        "adoption": "Its own full attempt & 89.7 & 44.4 & $+45.3$ & {\\scriptsize[$40.6$, $50.0$]} \\\\",
        "false_note": "\\hspace{0.6em}Puzzles & 11.0 & $-1.6$ & $-2.8$ & $-2.4$ & $\\mathbf{-9.1}$ \\\\",
        "false_note_by_setting": "\\hspace{0.6em}Olmo-3-7B-Instruct & $-1.4$ & $\\mathbf{-5.1}$ & -- & $\\mathbf{-7.0}$ \\\\",
        "registered_by_setting": "\\quad gpt-oss-120b & $-23.5$ & $-5.4$ & $-15.9$ & $-2.1$ & $-3.1$$^\\dagger$ \\\\",
    }
    for name, line in printed.items():
        assert line in (tmp_path / "tables" / f"{name}.tex").read_text().splitlines(), name
