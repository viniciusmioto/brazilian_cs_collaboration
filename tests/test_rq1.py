"""Tests for the statistics and for the RQ1 analyses, on small cases with a known answer."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from common.citations import fit, team_size_label
from common.statistics import (
    bootstrap_interval,
    probability_higher,
    standardized_rate,
    wilson_interval,
)

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / "transform" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


rates = load("02_international_collaboration")
citations = load("03_citation_comparison")
ties = load("04_former_ties")


# --- Statistics ---------------------------------------------------------------


def test_wilson_interval_matches_the_published_example():
    # Newcombe (1998), 81 of 263: 0.2553 to 0.3662.
    assert wilson_interval(81, 263) == pytest.approx((0.2553, 0.3662), abs=1e-4)


def test_wilson_interval_stays_between_0_and_1():
    assert wilson_interval(0, 10)[0] == pytest.approx(0, abs=1e-12)
    assert wilson_interval(10, 10)[1] == pytest.approx(1)


def test_probability_higher():
    assert probability_higher(np.array([3, 4]), np.array([1, 2])) == 1
    assert probability_higher(np.array([1, 2]), np.array([1, 2])) == 0.5
    assert probability_higher(np.array([1, 3]), np.array([2, 2])) == 0.5


def test_one_extreme_value_does_not_change_the_probability():
    normal = probability_higher(np.array([5, 6, 7]), np.array([1, 6, 9]))
    assert probability_higher(np.array([5, 6, 7]), np.array([1, 6, 9_000])) == normal


def test_bootstrap_is_repeatable_and_contains_the_mean():
    values = np.arange(100)
    first = bootstrap_interval(values, np.mean, 200, seed=1)
    assert first == bootstrap_interval(values, np.mean, 200, seed=1)
    assert first[0] < values.mean() < first[1]


def test_fixed_mix_removes_a_change_caused_only_by_the_mix():
    """Rates by language never change; only the share of English papers does."""
    rows = []
    for year, english, other in ((2015, 80, 20), (2016, 40, 60)):
        rows += [(year, True, i < english / 2) for i in range(english)]
        rows += [(year, False, i < other / 10) for i in range(other)]
    data = pd.DataFrame(rows, columns=["year", "english", "international"])
    observed = data.groupby("year")["international"].mean()
    assert observed[2015] == 0.42 and observed[2016] == 0.26
    fixed = standardized_rate(data, "international", "year", ["english"])
    assert fixed[2015] == pytest.approx(fixed[2016]) == pytest.approx(0.6 * 0.5 + 0.4 * 0.1)


# --- Rates and partners -------------------------------------------------------


def papers(*rows):
    table = pd.DataFrame(rows, columns=["publication_id", "collaboration", "countries"])
    return table.assign(subfield="Software", publication_year=2020, language="en")


SAMPLE = papers(
    ("P1", "international", ["BR", "FR", "US"]),
    ("P2", "international", ["BR", "FR"]),
    ("P3", "domestic", ["BR"]),
    ("P4", "domestic_or_unknown", ["BR"]),
)


def test_unknown_papers_are_a_class_of_their_own():
    row = rates.rates(SAMPLE, ["subfield"]).iloc[0]
    assert (row["share_international"], row["share_domestic"], row["share_unknown"]) == (
        0.5,
        0.25,
        0.25,
    )
    assert row["share_maximum"] == 0.75


def test_partner_counts_once_per_paper_and_home_is_not_a_partner():
    table = rates.partners(SAMPLE, [], "BR").set_index("country")
    assert table["papers"].to_dict() == {"FR": 2, "US": 1}
    assert table.loc["US", "share_of_international"] == 0.5
    assert table.loc["US", "share_of_papers"] == 0.25


def test_strict_definition_needs_an_author_who_is_only_abroad():
    authors = pd.DataFrame(
        {
            "publication_id": ["P1", "P2", "P2", "P3"],
            "countries": [["BR", "FR"], ["BR"], ["FR"], []],
        }
    )
    assert rates.strictly_international(SAMPLE, authors, "BR").tolist() == [
        False,
        True,
        False,
        False,
    ]


# --- Citations ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("authors", "label"),
    [(1, "1"), (3, "3"), (4, "4-5"), (5, "4-5"), (10, "6-10"), (11, "11+"), (2883, "11+")],
)
def test_team_size_groups(authors, label):
    assert team_size_label(authors, [1, 2, 3, 5, 10]) == label


def test_distribution_keeps_papers_without_citations():
    data = pd.DataFrame(
        {"collaboration": ["domestic"] * 4 + ["international"] * 2, "fwci": [0, 0, 1, 5, 0, 2]}
    )
    table = citations.fwci_distribution(data)
    domestic = table[table["collaboration"] == "domestic"].set_index("fwci")["share_at_least"]
    assert domestic.iloc[0] == 1  # all papers, zeros included
    assert domestic.iloc[1] == 0.5  # half have some impact


def test_controls_remove_a_difference_caused_only_by_team_size():
    """Large teams are cited more and are more international; collaboration adds nothing."""
    generator = np.random.default_rng(0)
    large = generator.random(20_000) < 0.5
    international = generator.random(20_000) < np.where(large, 0.8, 0.2)
    data = pd.DataFrame(
        {
            "in_first_group": international.astype(int),
            "team_size": np.where(large, "11+", "2"),
            "citations": generator.poisson(np.where(large, 6, 2)),
            "top_10": (generator.random(20_000) < np.where(large, 0.3, 0.1)).astype(int),
            "venue_group": np.arange(20_000).astype(str),
        }
    )
    plain = {r["outcome"]: r for r in fit(("t", "1", "", data))}
    adjusted = {r["outcome"]: r for r in fit(("t", "2", " + C(team_size)", data))}
    assert plain["citation_ratio"]["low"] > 1.5 and plain["top_10_points"]["low"] > 5
    assert adjusted["citation_ratio"]["estimate"] == pytest.approx(1, abs=0.05)
    assert adjusted["top_10_points"]["estimate"] == pytest.approx(0, abs=1.5)


# --- Former ties --------------------------------------------------------------


def tie_entries(*records, look_back=5):
    """records: (paper, author, year, countries). Returns the entries abroad."""
    authors = pd.DataFrame(
        [{"publication_id": p, "author_id": a, "countries": c, "orcid": None}
         for p, a, _, c in records]
    )  # fmt: skip
    papers = pd.DataFrame(
        [{"publication_id": p, "publication_year": y} for p, _, y, _ in records]
    ).drop_duplicates()
    papers = papers.assign(subfield="Software", authors_count=2)
    known = ties.known_affiliations(papers, authors, "BR")
    abroad = known[~known["at_home"]].copy()
    before = ties.earlier_home_papers(abroad, known[known["at_home"]], look_back)
    return abroad.assign(former_tie=before > 0, before=before)


def test_earlier_brazilian_affiliation_is_a_former_tie():
    entries = tie_entries(("P1", "A", 2018, ["BR"]), ("P2", "A", 2020, ["FR"]))
    assert entries["former_tie"].tolist() == [True]


@pytest.mark.parametrize("year", [2020, 2021])
def test_same_or_later_year_is_not_a_former_tie(year):
    entries = tie_entries(("P1", "A", year, ["BR"]), ("P2", "A", 2020, ["FR"]))
    assert entries["former_tie"].tolist() == [False]


def test_ties_older_than_the_search_are_not_counted():
    records = [("P1", "A", 2014, ["BR"]), ("P2", "A", 2020, ["FR"])]
    assert tie_entries(*records)["former_tie"].tolist() == [False]
    assert tie_entries(*records, look_back=6)["former_tie"].tolist() == [True]


def test_authors_without_id_are_never_linked():
    entries = tie_entries(("P1", None, 2018, ["BR"]), ("P2", None, 2020, ["FR"]))
    assert entries["former_tie"].tolist() == [False]


def test_author_still_in_brazil_is_not_abroad():
    entries = tie_entries(("P1", "A", 2018, ["BR"]), ("P2", "A", 2020, ["BR", "FR"]))
    assert len(entries) == 0


def test_paper_counts_once_whatever_the_number_of_ties():
    entries = tie_entries(
        ("P1", "A", 2018, ["BR"]),
        ("P1", "B", 2018, ["BR"]),
        ("P2", "A", 2020, ["FR"]),
        ("P2", "B", 2020, ["FR"]),
        ("P3", "C", 2020, ["FR"]),
    )
    row = ties.shares(entries, []).iloc[0]
    assert (row["papers"], row["with_former_tie"], row["share"]) == (2, 1, 0.5)
