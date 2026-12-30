"""Tests for the scripts that write the paper's tables."""

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "paper_tables", ROOT / "src" / "load" / "01_make_paper_tables.py"
)
paper_tables = importlib.util.module_from_spec(spec)
spec.loader.exec_module(paper_tables)


@pytest.fixture
def summaries(tmp_path):
    pd.DataFrame(
        {
            "country_code": ["WORLD", "BR", "FR"],
            "country": ["World", "Brazil", "France"],
            "publications": [100, 10, 20],
            "citations": [1000, 50, 400],
        }
    ).to_parquet(tmp_path / "country_totals.parquet")
    pd.DataFrame(
        {
            "country_code": ["WORLD", "BR", "BR", "FR"],
            "publications": [100, 1, 9, 20],
            "mean_fwci": [1.0, 2.0, 1.0, 1.5],
        }
    ).to_parquet(tmp_path / "country_year_fwci.parquet")
    pd.DataFrame(
        {
            "country_code": ["WORLD", "BR", "BR", "BR", "FR"],
            "countries_per_work": [2, 1, 2, 3, 2],
            "publications": [15, 7, 2, 1, 10],
        }
    ).to_parquet(tmp_path / "country_countries_per_work.parquet")
    pd.DataFrame(
        {
            "country_code": ["WORLD", "BR", "BR", "FR"],
            "language_code": ["en", "en", "pt", "en"],
            "publications": [90, 6, 4, 19],
        }
    ).to_parquet(tmp_path / "country_language.parquet")
    return tmp_path


def test_ranking_values(summaries):
    table = paper_tables.country_ranking(summaries).set_index("country_code")
    assert list(table.index) == ["FR", "BR", "WORLD"]
    assert table.loc["BR", "ratio"] == 5
    assert table.loc["BR", "international"] == pytest.approx(30)
    assert table.loc["BR", "english"] == pytest.approx(60)
    assert table.loc["BR", "fwci"] == pytest.approx(1.1)  # weighted by year, not (2 + 1) / 2


def test_missing_value_stops_the_table(summaries):
    path = summaries / "country_countries_per_work.parquet"
    pd.read_parquet(path).query("country_code != 'FR'").to_parquet(path)
    with pytest.raises(ValueError, match="missing"):
        paper_tables.country_ranking(summaries)


def test_flow_ends_with_the_clean_dataset():
    flow = pd.DataFrame(
        {
            "step": list(paper_tables.RULE_NAMES),
            "before": [1000, 1000, 1000, 990],
            "removed": [0, 0, 10, 5],
            "after": [1000, 1000, 990, 985],
        }
    )
    rows = paper_tables.flow_rows(flow)
    assert rows[0].endswith(r"1,000 \\")
    assert r"\textbf{15}" in rows[-1] and r"\textbf{985}" in rows[-1]
