"""Tests for the collection scripts. The first cases repeat errors of the old study."""

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "src" / "extract"


def load(name: str):
    """Import a numbered script, which a normal import statement cannot do."""
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


summaries = load("01_collect_country_summaries")
publications = load("02_collect_publications")


def author(author_id, *countries):
    return {"author": {"id": author_id}, "countries": list(countries)}


def work(**changes):
    record = {
        "id": "https://openalex.org/W1",
        "doi": None,
        "title": "A title",
        "publication_year": 2020,
        "type": "article",
        "language": "en",
        "primary_topic": {
            "score": 0.9,
            "field": {"id": "https://openalex.org/fields/17"},
            "subfield": {"id": "https://openalex.org/subfields/1702"},
        },
        "primary_location": {"source": None},
        "cited_by_count": 3,
        "fwci": 1.2,
        "is_retracted": False,
        "is_pulled": False,
        "is_xpac": False,
        "authorships": [author("A1", "BR")],
        "countries_distinct_count": 1,
        "is_authors_truncated": False,
        "abstract_inverted_index": None,
        "funders": [],
        "corresponding_author_ids": [],
    }
    return record | changes


def test_apostrophes_do_not_change_the_countries_of_a_work():
    title = "D'Ávila's \"quoted\" method"
    row = publications.describe(
        work(title=title, authorships=[author("A1", "BR"), author("A2", "FR")])
    )
    assert row["title"] == title
    assert row["countries"] == {"BR", "FR"}


def test_repeated_and_missing_author_ids_are_reported_separately():
    row = publications.describe(
        work(authorships=[author("A1", "BR"), author("A1", "BR"), author(None), author(None)])
    )
    assert row["authors"] == 4
    assert row["repeated_author_ids"] == 1
    assert row["authors_without_id"] == 2
    assert row["authors_without_country"] == 2


def test_missing_optional_values_do_not_break_the_reading():
    row = publications.describe(work(primary_topic=None, primary_location=None, language=None))
    assert (row["field_id"], row["subfield_id"], row["language"]) == (None, 0, "unknown")


class FakeClient:
    def __init__(self, announced, pages):
        self.announced, self.content = announced, pages

    def pages(self, path, params):
        for ids in self.content:
            results = [{"id": work_id} for work_id in ids]
            yield {"response": {"meta": {"count": self.announced}, "results": results}}


def test_complete_walk_is_accepted():
    client = FakeClient(3, [["W1", "W2"], ["W3"], []])
    assert len(list(publications.complete_walk(client, {}))) == 3


@pytest.mark.parametrize("pages", [[["W1", "W2"]], [["W1", "W2"], ["W2"]], [["W1", "W1", "W2"]]])
def test_missing_or_repeated_works_reject_the_year(pages):
    with pytest.raises(publications.IncompleteWalk):
        list(publications.complete_walk(FakeClient(3, pages), {}))


def test_scope_is_read_from_the_stored_request():
    settings = summaries.load_settings()

    def scope(**arguments):
        request = {"params": {"filter": settings.works_filter(**arguments)}}
        return summaries.scope_of({"request": request})

    assert scope(country="BR", year=2020) == {"country_code": "BR", "publication_year": "2020"}
    assert scope()["country_code"] == "WORLD"


def test_descriptions_become_one_row_per_work():
    rows = pd.DataFrame(publications.describe(w) for w in [work(), work(id="https://x/W2")])
    assert rows["id"].tolist() == ["W1", "W2"]
