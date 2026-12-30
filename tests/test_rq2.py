"""Tests for the RQ2 analyses, on small cases with a known answer."""

import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

from common.citations import Comparison, compare_group, prepare, run_models
from common.subfields import alternative_rules, classify

ROOT = Path(__file__).resolve().parents[1]
AI, VISION, SOFTWARE = (
    "Artificial Intelligence",
    "Computer Vision and Pattern Recognition",
    "Software",
)


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / "transform" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


subfields = load("05_author_subfields")
collaboration = load("06_subfield_collaboration")


# --- Primary subfield ---------------------------------------------------------


def dataset(*papers):
    """papers: (id, subfield, year, authors). An author None has no ID."""
    table = pd.DataFrame(
        [{"publication_id": i, "subfield": s, "publication_year": y, "authors_count": len(a)}
         for i, s, y, a in papers]
    )  # fmt: skip
    authors = pd.DataFrame(
        [{"publication_id": i, "author_order": n, "author_id": a}
         for i, _, _, names in papers for n, a in enumerate(names, 1)]
    )  # fmt: skip
    linked = subfields.link(table, authors)
    counts = subfields.subfield_counts(linked)
    return table, subfields.primary_from_others(linked, counts), subfields.author_table(counts)


def primary(entries, paper, author, column="primary_subfield"):
    row = entries[(entries["publication_id"] == paper) & (entries["author_id"] == author)]
    value = row[column].iloc[0]
    return None if pd.isna(value) else value


def test_author_with_one_paper_is_unknown():
    _, entries, _ = dataset(("P1", AI, 2020, ["Ana"]))
    assert primary(entries, "P1", "Ana") is None


def test_the_paper_being_classified_is_left_out():
    """With P1 included, Ana would have a tie. Without it, only Software is left."""
    _, entries, _ = dataset(("P1", AI, 2020, ["Ana"]), ("P2", SOFTWARE, 2021, ["Ana"]))
    assert primary(entries, "P1", "Ana") == SOFTWARE
    assert primary(entries, "P2", "Ana") == AI


def test_most_frequent_subfield_wins():
    _, entries, authors = dataset(
        ("P1", AI, 2020, ["Ana"]),
        ("P2", AI, 2020, ["Ana"]),
        ("P3", AI, 2020, ["Ana"]),
        ("P4", SOFTWARE, 2020, ["Ana"]),
    )
    assert [primary(entries, p, "Ana") for p in ("P1", "P2", "P3", "P4")] == [AI] * 4
    assert authors.iloc[0][["primary_subfield", "publications_in_primary"]].tolist() == [AI, 3]


def test_tie_is_unknown_and_only_the_check_uses_the_year():
    _, entries, authors = dataset(
        ("P1", VISION, 2018, ["Ana"]),
        ("P2", AI, 2020, ["Ana"]),
        ("P3", SOFTWARE, 2021, ["Ana"]),
    )
    assert primary(entries, "P1", "Ana") is None
    assert primary(entries, "P1", "Ana", "primary_subfield_by_year") == SOFTWARE
    assert primary(entries, "P3", "Ana", "primary_subfield_by_year") == AI
    assert authors.iloc[0]["tied"] and pd.isna(authors.iloc[0]["primary_subfield"])


def test_tie_in_the_same_year_stays_unknown():
    assert subfields.recent_winner([(AI, 2020), (SOFTWARE, 2020)]) is None


def test_authors_without_id_are_unknown_and_are_not_joined():
    _, entries, authors = dataset(("P1", AI, 2020, [None, "Ana"]), ("P2", AI, 2021, [None]))
    assert entries["primary_subfield"].isna().all()
    assert authors["author_id"].tolist() == ["Ana"]


# --- Classes ------------------------------------------------------------------


def classes(papers, known):
    """known: (paper, primary subfield of each author), None when unknown."""
    entries = pd.DataFrame(
        [{"publication_id": p, "primary_subfield": s, "others": 1, "primary_subfield_by_year": s}
         for p, names in known.items() for s in names]
    )  # fmt: skip
    table = pd.DataFrame(
        [{"publication_id": p, "authors_count": len(names)} for p, names in known.items()]
    )
    return table, entries, classify(table, entries).set_index("publication_id")


@pytest.mark.parametrize(
    ("authors", "expected"),
    [
        ([AI, AI], "single_subfield"),
        ([AI, SOFTWARE], "multi_subfield"),
        ([AI, AI, SOFTWARE], "multi_subfield"),
        ([AI, SOFTWARE, None], "multi_subfield"),  # the example of the paper
        ([AI, AI, None], "single_subfield"),
        ([AI, None], "unknown"),
        ([None, None], "unknown"),
        ([AI], "single_author"),
        ([None], "single_author"),
    ],
)
def test_classes(authors, expected):
    _, _, result = classes(None, {"P1": authors})
    assert result.loc["P1", "subfield_class"] == expected


def test_alternative_rules():
    papers, entries, _ = classes(None, {"P1": [AI, VISION], "P2": [AI, SOFTWARE, None]})
    rules = {n: t["subfield_class"].tolist() for n, t in alternative_rules(papers, entries).items()}
    assert rules["AI and Vision as one subfield"] == ["single_subfield", "multi_subfield"]
    assert rules["All authors classified"] == ["multi_subfield", "unknown"]
    assert rules["At least two other publications"] == ["unknown", "unknown"]


# --- Rates, partners, authors and teams ---------------------------------------


def test_rate_ignores_single_authors_and_unknown():
    kinds = ["multi_subfield"] + ["single_subfield"] * 3 + ["single_author", "unknown"]
    papers = pd.DataFrame({"subfield": AI, "subfield_class": kinds})
    row = collaboration.rates(papers, ["subfield"]).iloc[0]
    assert (row["papers"], row["classified"], row["rate"]) == (6, 4, 0.25)
    assert row["share_multi_subfield"] == pytest.approx(1 / 6)


def test_partner_counts_once_per_paper():
    papers = pd.DataFrame(
        {
            "publication_id": ["P1", "P2", "P3"],
            "subfield": [AI, AI, SOFTWARE],
            "subfield_class": ["multi_subfield", "single_subfield", "multi_subfield"],
        }
    )
    entries = pd.DataFrame(
        [("P1", AI), ("P1", SOFTWARE), ("P1", SOFTWARE), ("P2", AI), ("P2", AI),
         ("P3", VISION), ("P3", SOFTWARE), ("P3", None)],
        columns=["publication_id", "primary_subfield"],
    )  # fmt: skip
    table = collaboration.partner_subfields(papers, entries).set_index(["subfield", "partner"])
    assert table.loc[(AI, SOFTWARE), "papers"] == 1
    assert table.loc[(AI, SOFTWARE), "share_of_papers"] == 0.5
    assert table.loc[(AI, AI), "share_of_papers"] == 1
    # AI papers receive 2 authors from outside, both from Software. In the whole
    # dataset, Software has 3 of the 4 authors who are not from AI.
    assert table.loc[(AI, SOFTWARE), "affinity"] == pytest.approx(1 / (3 / 4))
    assert pd.isna(table.loc[(AI, AI), "affinity"])


def test_authors_across_subfields_uses_only_authors_with_enough_papers():
    papers, entries, authors = dataset(
        ("P1", AI, 2020, ["Ana", "Bia"]),
        ("P2", AI, 2020, ["Ana", "Bia"]),
        ("P3", AI, 2020, ["Bia"]),
        ("P4", SOFTWARE, 2020, ["Ana"]),
        ("P5", SOFTWARE, 2020, ["Caio"]),
        ("P6", VISION, 2020, ["Ana"]),
        ("P7", VISION, 2020, ["Dora", "Dora2"]),
        ("P8", VISION, 2020, ["Ana2"]),
    )
    of = papers.set_index("publication_id")["subfield"]
    table = collaboration.authors_across_subfields(authors, entries, of, 3)
    row = table[table["primary_subfield"] == AI].iloc[0]
    assert (row["authors"], row["crossing"], row["share_crossing"]) == (2, 1, 0.5)
    assert row["share_outside"] == pytest.approx((2 / 4 + 0) / 2)
    assert {row["second"], row["third"]} == {SOFTWARE, VISION}


def test_huge_teams_do_not_control_the_mean():
    papers = pd.DataFrame({"subfield": AI, "authors_count": [1, 3, 8, 2883]})
    row = collaboration.team_size(papers, mean_limit=100, large=6).iloc[0]
    assert (row["mean"], row["median"], row["maximum"]) == (4, 5.5, 2883)
    assert (row["share_single_author"], row["share_large_team"]) == (0.25, 0.5)


# --- Shared citation code -----------------------------------------------------

CHOICES = {
    "citations_last_year": 2024,
    "team_size_limits": [1, 2, 3, 5, 10],
    "bootstrap": {"repetitions": 50, "seed": 1},
}
COMPARISON = Comparison("subfield_class", "multi_subfield", "single_subfield", ("unknown",))


def test_other_classes_are_described_but_not_compared():
    papers = pd.DataFrame(
        {
            "publication_id": list("ABCDE"),
            "publication_year": [2020, 2020, 2020, 2020, 2025],
            "language": "en",
            "authors_count": 2,
            "subfield_class": [
                "multi_subfield",
                "single_subfield",
                "unknown",
                "unknown",
                "unknown",
            ],
            "is_top_10_percent": False,
            "venue_id": None,
            "fwci": [2.0, 1.0, 50.0, 50.0, 50.0],
            "citations": [2, 1, 50, 50, 50],
        }
    )
    data = prepare(papers, COMPARISON, CHOICES)
    assert len(data) == 4  # the paper of 2025 is too recent
    rows = {r["subfield_class"]: r for r in compare_group(("all", "T", data, COMPARISON, CHOICES))}
    assert rows["unknown"]["papers"] == 2
    assert rows["multi_subfield"]["probability_multi_subfield_higher"] == 1
    assert rows["unknown"]["probability_multi_subfield_higher"] is None


def test_extra_steps_only_in_the_main_sample(monkeypatch):
    seen = []

    class Pool:
        def __init__(self, *_): ...
        def __enter__(self):
            return self

        def __exit__(self, *_): ...
        def map(self, _, jobs):
            seen.extend(jobs)
            return [[{}] for _ in jobs]

    monkeypatch.setattr("common.citations.ProcessPoolExecutor", Pool)
    columns = ["top_10", "citations", "in_first_group", "publication_year", "subfield",
               "language_group", "team_size", "venue_group", "collaboration"]  # fmt: skip
    two = pd.DataFrame([["x"] * len(columns)] * 2, columns=columns).assign(
        language_group=["English", "Other"]
    )
    run_models({"Main": two, "English only": two.head(1)}, {"5. More": " + C(collaboration)"})
    main = [job for job in seen if job[0] == "Main"]
    assert len(main) == 5 and main[-1][2].endswith("C(team_size) + C(collaboration)")
    assert "collaboration" in main[-1][3] and "collaboration" not in main[0][3]
    assert "language_group" not in seen[-1][2]
