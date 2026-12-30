"""Tests for the cleaning rules in docs/data_cleaning.md."""

import importlib.util
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "clean", ROOT / "src" / "transform" / "01_clean_publications.py"
)
clean = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = clean  # dataclasses look their module up here
spec.loader.exec_module(clean)
CRITERIA = yaml.safe_load((ROOT / "config" / "cleaning.yaml").read_text(encoding="utf-8"))


def record(id="W1", doi="10.1/a", title="Deep learning for soil maps", year=2020, **changes):
    values = {
        "id": id,
        "doi": doi,
        "title": title,
        "plain_title": clean.plain_text(title),
        "year": year,
        "name_words": frozenset({"maria", "silva", "joao", "souza"}),
        "venue": "IEEE Access",
        "venue_kind": "journal",
        "citations": 0,
        "fingerprint": id,
    }
    return clean.Record(**(values | changes))


def removed(*records):
    return {
        (r["removed_id"], r["kept_id"], r["rule"])
        for r in clean.find_removals(list(records), CRITERIA)
    }


def test_papers_without_doi_are_not_duplicates_of_each_other():
    """The mistake of the earlier study."""
    papers = [record(f"W{n}", None, f"A different title {n}") for n in range(5)]
    assert removed(*papers) == set()


def test_repeated_id_is_removed_once():
    twice = [record("W1"), record("W1")]
    assert removed(*twice) == {("W1", "W1", clean.SAME_ID)}
    assert len(clean.find_removals(twice, CRITERIA)) == 1


def test_same_doi_is_one_paper():
    a, b = record("W1", "10.1/a", citations=3), record("W2", "10.1/a", "Other title")
    assert removed(a, b) == {("W2", "W1", clean.SAME_DOI)}


def test_copy_without_doi_is_removed_and_the_doi_record_stays():
    copy = record("W1", None, title="Deep Learning for soil-maps", citations=9)
    assert removed(copy, record("W2")) == {("W1", "W2", clean.SECOND_RECORD)}


def test_conference_paper_and_journal_version_both_stay():
    conference = record("W1", None, venue="SBSI", venue_kind="conference")
    assert removed(conference, record("W2")) == set()


def test_same_title_with_other_authors_stays():
    other = record("W1", None, name_words=frozenset({"ana", "costa"}))
    assert removed(other, record("W2")) == set()


@pytest.mark.parametrize(("year", "count"), [(2021, 1), (2022, 0)])
def test_copies_are_at_most_one_year_apart(year, count):
    assert len(removed(record("W1", None, year=year), record("W2"))) == count


def test_similar_titles_are_not_merged():
    a = record("W1", None, "ALIN results for OAEI 2022")
    b = record("W2", None, "ALIN results for OAEI 2023")
    assert removed(a, b) == set()


def test_repository_copy_loses_to_the_published_paper():
    copy = record("W1", "10.5281/z", venue="Zenodo", venue_kind="repository", citations=50)
    assert removed(copy, record("W2")) == {("W1", "W2", clean.SECOND_RECORD)}


def test_copy_does_not_join_two_different_publications():
    journal = record("W1", "10.1/j", citations=5)
    conference = record("W2", "10.1/c", venue="SBSI", venue_kind="conference")
    copy = record("W3", None, venue="UNICAMP Library", venue_kind="repository")
    assert removed(journal, conference, copy) == {("W3", "W1", clean.SECOND_RECORD)}


def test_records_without_title_are_not_compared():
    assert removed(record("W1", None, ""), record("W2", None, "")) == set()


@pytest.mark.parametrize(
    ("title", "is_paper"),
    [
        ("Proceedings of the 12th Workshop on Software Testing", False),
        ("Apresentação e Organização", False),
        ("Resenha do livro Ética e IA", False),
        ("Normas Espanhol", False),
        ("Normas para a Catalogação de Livros Raros", True),
        ("Apresentação de Recomendações em Ambientes Educacionais", True),
        ("Editorial Faithfulness in Reasoning Models", True),
        ("Introduction to Human-Computer Interaction", True),
        ("Poster: Reconstructing LLM Training Workloads", True),
    ],
)
def test_only_non_research_titles_are_removed(title, is_paper):
    assert (clean.not_research_reason(record(title=title), CRITERIA) is None) == is_paper


@pytest.mark.parametrize(
    ("name", "label", "kind"),
    [
        ("Anais da Brazilian Conference on Intelligent Systems", "journal", "conference"),
        ("Simpósio Brasileiro de Bancos de Dados", "journal", "conference"),
        ("IEEE Access", "journal", "journal"),
        ("Zenodo", "repository", "repository"),
        ("DROPS (Schloss Dagstuhl – Leibniz Center)", "repository", "conference"),
        (None, None, "unknown"),
    ],
)
def test_venue_kind_trusts_the_name_before_the_label(name, label, kind):
    assert clean.venue_kind(name, label, CRITERIA) == kind


def author(author_id, countries, corresponding=False):
    return {
        "author": {"id": author_id},
        "countries": countries,
        "institutions": [{"id": country} for country in countries],
        "is_corresponding": corresponding,
    }


def test_repeated_author_becomes_one_entry_with_all_countries():
    merged = clean.merge_repeated_authors(
        [author("A1", ["BR"]), author("A2", ["BR"]), author("A1", ["BR", "FR"], True)]
    )
    assert [(a["author"]["id"], a["countries"]) for a in merged] == [
        ("A1", ["BR", "FR"]),
        ("A2", ["BR"]),
    ]
    assert merged[0]["is_corresponding"]


def test_authors_without_id_are_kept_apart():
    assert len(clean.merge_repeated_authors([author(None, ["BR"]), author(None, [])])) == 2


@pytest.mark.parametrize(
    ("countries", "expected"),
    [
        ([["BR"], ["BR"]], "domestic"),
        ([["BR"], []], "domestic_or_unknown"),
        ([["BR"], [], ["FR"]], "international"),
    ],
)
def test_collaboration_class(countries, expected):
    authors = [author(f"A{n}", c) for n, c in enumerate(countries)]
    assert clean.collaboration_class(authors, "BR") == expected
