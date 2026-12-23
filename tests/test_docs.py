"""The written results must not drift from the generated ones."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "RESULTS.md"
TABLES = ROOT / "results" / "tables" / "RESULTS_TABLES.md"
DECIMAL = re.compile(r"(?<![\w.])\d+\.\d+(?!\w|\.\d)")  # a sentence-final "." is fine


@pytest.mark.skipif(not (DOC.exists() and TABLES.exists()), reason="results not generated")
def test_every_number_in_results_doc_comes_from_generated_tables():
    generated = set(DECIMAL.findall(TABLES.read_text()))
    written = set(DECIMAL.findall(DOC.read_text()))
    assert sorted(written - generated) == []
