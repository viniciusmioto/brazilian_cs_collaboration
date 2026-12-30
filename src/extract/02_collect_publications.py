"""Collect the full record of every Brazilian computer science publication.

Feeds
    RQ1 (international collaboration), RQ2 (subfields), RQ3 (networks), and the
    language analysis. Everything the paper says about Brazil starts here.

Population
    Defined in config/study.yaml, and identical to 01_collect_country_summaries.py.
    A publication is Brazilian when at least one author has a Brazilian affiliation.

Decisions
    - Complete records are kept, not selected fields, so a new question does not
      need a new collection.
    - One file per publication year. Each year is read with a cursor and accepted
      only if the number of distinct works equals the total OpenAlex announced.
    - Lists return at most 100 authors per work. Works with more are requested
      again one by one, because missing authors would remove network edges.
    - No record is corrected or removed here. Problems are reported below and
      handled, visibly, in the transform step.

Requires
    A complete 01_collect_country_summaries.py run in the same collection. Its
    totals for Brazil are the target this script has to reach.

Output
    data/raw/<collection>/publications/works_<year>.jsonl.gz    pages as received
    data/raw/<collection>/publications/full_author_lists.jsonl.gz
    data/raw/<collection>/publications/totals_end.jsonl.gz
    data/manifests/<collection>/publications.json               provenance
    docs/collection_reports/<collection>/02_publications.md

Usage
    uv run python src/extract/02_collect_publications.py --trial
    uv run python src/extract/02_collect_publications.py
    uv run python src/extract/02_collect_publications.py --check-only
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from common.checks import Audit
from common.collection import Collection
from common.openalex import OpenAlexClient, short_id
from common.settings import Settings, load_api_key, load_settings

NAME = "publications"
SUMMARIES = "country_summaries"  # output of script 01
WALK_ATTEMPTS = 3
# Citations can grow between the two scripts; counts of papers must not differ.
CITATION_TOLERANCE = 0.001


class IncompleteWalk(RuntimeError):
    """A year did not return every work exactly once."""


# --- Collection ---------------------------------------------------------------


def collect(
    collection: Collection, client: OpenAlexClient, years: list[int], subfield_id: int | None
) -> None:
    """Collect all years, then the complete author lists, then a final recount."""
    settings = collection.settings
    api = settings.config["api"]
    base = {"corpus": settings.config["population"]["corpus"]}

    def collect_year(year: int) -> None:
        params = base | {
            "filter": settings.works_filter(settings.country, year, subfield_id),
            # A stored field gives a stable order, so the cursor neither repeats
            # nor skips works (the API's advice for long walks).
            "sort": "publication_date:desc",
            "per_page": api["records_per_page"],
        }
        for attempt in range(1, WALK_ATTEMPTS + 1):
            try:
                is_new = collection.save_part(f"works_{year}", complete_walk(client, params))
                print(f"  works_{year}: {'saved' if is_new else 'already on disk'}", flush=True)
                return
            except IncompleteWalk as problem:
                print(f"  works_{year}: attempt {attempt} rejected. {problem}", flush=True)
        raise IncompleteWalk(f"{year} was incomplete {WALK_ATTEMPTS} times")

    with ThreadPoolExecutor(api["parallel_requests"]) as pool:
        list(pool.map(collect_year, years))

    truncated = [
        short_id(work["id"])
        for year in years
        for work in works_on_pages(collection, year)
        if work["is_authors_truncated"]
    ]
    collection.save_part(
        "full_author_lists", (client.get(f"works/{work_id}", {}) for work_id in truncated)
    )
    print(f"  full_author_lists: {len(truncated)} works with more than 100 authors")

    # Same question as at the start, to detect changes during the collection.
    collection.save_part(
        "totals_end",
        (
            client.get(
                "works",
                base
                | {
                    "filter": settings.works_filter(settings.country, year, subfield_id),
                    "cited_by_count_sum": "true",
                    "select": "id",
                    "per_page": 1,
                },
            )
            for year in years
        ),
    )


def complete_walk(client: OpenAlexClient, params: dict) -> Iterator[dict]:
    """Yield all pages, and raise at the end if any work is missing or repeated.

    Raising here makes `save_part` discard the file, so an incomplete year can
    never be mistaken for a complete one.
    """
    announced, received = None, []
    for page in client.pages("works", params):
        announced = page["response"]["meta"]["count"]
        received += [work["id"] for work in page["response"]["results"]]
        yield page
    if len(received) != announced or len(set(received)) != announced:
        raise IncompleteWalk(
            f"Announced {announced}, received {len(received)}, distinct {len(set(received))}"
        )


# --- Reading the raw responses ------------------------------------------------


def works_on_pages(collection: Collection, year: int) -> Iterator[dict]:
    """The works of one year as they appear in the list pages."""
    for page in collection.read_part(f"works_{year}"):
        yield from page["response"]["results"]


def read_works(collection: Collection, years: list[int]) -> Iterator[dict]:
    """All works, with the complete author list where the list page cut it short."""
    full_lists = {
        record["response"]["id"]: record["response"]["authorships"]
        for record in collection.read_part("full_author_lists")
    }
    for year in years:
        for work in works_on_pages(collection, year):
            if work["is_authors_truncated"]:
                work["authorships"] = full_lists[work["id"]]
            yield work


def describe(work: dict) -> dict:
    """The facts about one work that the audit needs. One row per work."""
    authorships = work["authorships"]
    author_ids = [a["author"]["id"] for a in authorships if a["author"]["id"]]
    countries = {country for a in authorships for country in a["countries"]}
    topic = work["primary_topic"] or {}
    venue = (work["primary_location"] or {}).get("source") or {}
    return {
        "id": short_id(work["id"]),
        "doi": work["doi"],
        "title": work["title"],
        "year": work["publication_year"],
        "type": work["type"],
        "language": work["language"] or "unknown",
        "field_id": short_id(topic.get("field", {}).get("id")),
        "subfield_id": int(short_id(topic.get("subfield", {}).get("id")) or 0),
        "topic_score": topic.get("score"),
        "citations": work["cited_by_count"],
        "fwci": work["fwci"],
        "excluded_kind": work["is_retracted"] or work["is_pulled"] or work["is_xpac"],
        "keys": tuple(sorted(work)),
        "authors": len(authorships),
        "authors_without_id": len(authorships) - len(author_ids),
        "repeated_author_ids": len(author_ids) - len(set(author_ids)),
        "authors_without_country": sum(not a["countries"] for a in authorships),
        "countries": countries,
        "countries_announced": work["countries_distinct_count"],
        "was_truncated": work["is_authors_truncated"],
        "has_abstract": bool(work["abstract_inverted_index"]),
        "has_venue": bool(venue.get("id")),
        "has_funder": bool(work["funders"]),
        "has_corresponding_author": bool(work["corresponding_author_ids"]),
    }


# --- Audit --------------------------------------------------------------------


def audit(
    collection: Collection, works: pd.DataFrame, years: list[int], subfield_id: int | None
) -> Audit:
    """Check the collection against itself and against the summaries of script 01."""
    settings, result = collection.settings, Audit()
    population = settings.config["population"]
    total = len(works)

    # Completeness
    announced = {
        year: next(iter(collection.read_part(f"works_{year}")))["response"]["meta"]["count"]
        for year in years
    }
    end = {
        year: record["response"]["meta"]
        for year, record in zip(years, collection.read_part("totals_end"), strict=True)
    }
    result.equal("Works announced by OpenAlex", sum(announced.values()), total)
    result.equal("Distinct work IDs", total, works["id"].nunique())
    result.none(
        "Years whose count changed during the collection",
        [year for year in years if announced[year] != end[year]["count"]],
    )
    result.close(
        "Citations, compared with a recount at the end",
        sum(meta["cited_by_count_sum"] for meta in end.values()),
        int(works["citations"].sum()),
        CITATION_TOLERANCE,
    )

    # Every work belongs to the study population
    def outside(rows: pd.Series) -> list[str]:
        return works.loc[rows, "id"].tolist()

    result.none("Works of another type", outside(~works["type"].isin(population["types"])))
    result.none("Works of another year", outside(~works["year"].isin(years)))
    result.none("Works of another field", outside(works["field_id"] != str(population["field_id"])))
    if subfield_id:
        result.none("Works of another subfield", outside(works["subfield_id"] != subfield_id))
    result.none(
        "Works without an author in the country of study",
        outside(~works["countries"].map(lambda countries: settings.country in countries)),
    )
    result.none("Retracted, withdrawn or expansion works", outside(works["excluded_kind"]))

    # The records are whole and well formed
    result.equal("Different record layouts", 1, works["keys"].nunique())
    result.none("Works without authors", outside(works["authors"] == 0))
    result.none("Works without FWCI", outside(works["fwci"].isna()))
    result.none(
        "Works whose author list is still incomplete",
        outside(works["was_truncated"] & (works["authors"] <= 100)),
    )
    result.none(
        "Works whose authors' countries differ from the announced number",
        outside(works["countries"].map(len) != works["countries_announced"]),
    )

    compare_with_summaries(result, settings, works, years, subfield_id)
    describe_data(result, works)
    return result


def compare_with_summaries(
    result: Audit,
    settings: Settings,
    works: pd.DataFrame,
    years: list[int],
    subfield_id: int | None,
) -> None:
    """Counts made from our records must equal the totals collected by script 01."""
    folder = load_settings().interim_dir / SUMMARIES  # a trial uses the real summaries

    def summary(name: str) -> pd.DataFrame:
        table = pd.read_parquet(folder / f"{name}.parquet")
        return table[table["country_code"] == settings.country]

    def differences(expected: pd.Series, found: pd.Series) -> list:
        both = pd.concat([expected, found], axis=1).fillna(0)
        return both.index[both.iloc[:, 0] != both.iloc[:, 1]].tolist()

    subfields = summary("country_year_subfield")
    subfields = subfields[subfields["publication_year"].isin(years)]
    if subfield_id:
        subfields = subfields[subfields["subfield_id"] == subfield_id]
    result.equal("Works, compared with script 01", int(subfields["publications"].sum()), len(works))
    result.none(
        "Year and subfield counts that differ from script 01",
        differences(
            subfields.set_index(["publication_year", "subfield_id"])["publications"],
            works.groupby(["year", "subfield_id"]).size(),
        ),
    )
    result.close(
        "Citations, compared with script 01",
        int(subfields["citations"].sum()),
        int(works["citations"].sum()),
        CITATION_TOLERANCE,
    )
    if subfield_id:
        return  # the remaining summaries are not split by subfield

    result.none(
        "Year and type counts that differ from script 01",
        differences(
            summary("country_year_type").set_index(["publication_year", "type"])["publications"],
            works.groupby(["year", "type"]).size(),
        ),
    )
    result.none(
        "Language counts that differ from script 01",
        differences(
            summary("country_language").set_index("language_code")["publications"],
            works.groupby("language").size(),
        ),
    )
    result.none(
        "Countries-per-work counts that differ from script 01",
        differences(
            summary("country_countries_per_work").set_index("countries_per_work")["publications"],
            works.groupby(works["countries"].map(len)).size(),
        ),
    )
    fwci = summary("country_year_fwci")
    result.close(
        "Mean FWCI, compared with script 01",
        float((fwci["mean_fwci"] * fwci["publications"]).sum() / fwci["publications"].sum()),
        float(works["fwci"].mean()),
        CITATION_TOLERANCE,
    )


def describe_data(result: Audit, works: pd.DataFrame) -> None:
    """Report the properties that the transform step has to handle explicitly."""
    total, authorships = len(works), int(works["authors"].sum())

    def share(count: int, of: int = total) -> str:
        return f"{int(count):,} ({count / of:.2%})"

    dois = works["doi"].dropna()
    titles = works["title"].fillna("").str.casefold().str.replace(r"\W+", " ", regex=True)
    same_title = pd.DataFrame({"title": titles.str.strip(), "year": works["year"]})
    same_title = same_title[same_title["title"].str.len() > 20]
    international = works["countries"].map(len) > 1

    result.note("Works", total)
    result.note("Works by authors in two or more countries", share(international.sum()))
    result.note("Works without a DOI", share(works["doi"].isna().sum()))
    result.note(
        "Works whose DOI is shared with another work", share(dois.duplicated(keep=False).sum())
    )
    result.note(
        "Works sharing title and year with another work",
        share(same_title.duplicated(keep=False).sum()),
    )
    result.note("Works without a title", share(works["title"].isna().sum()))
    result.note("Works without an abstract", share((~works["has_abstract"]).sum()))
    result.note("Works without a known venue", share((~works["has_venue"]).sum()))
    result.note("Works with an unknown language", share((works["language"] == "unknown").sum()))
    result.note("Works with a funder", share(works["has_funder"].sum()))
    result.note("Works with a corresponding author", share(works["has_corresponding_author"].sum()))
    result.note("Works with no citations", share((works["citations"] == 0).sum()))
    result.note(
        "Works whose topic the classifier gives less than 50% probability",
        share((works["topic_score"] < 0.5).sum()),
    )
    result.note("Works with one author", share((works["authors"] == 1).sum()))
    result.note("Works with more than 100 authors", share(works["was_truncated"].sum()))
    result.note("Largest number of authors in a work", int(works["authors"].max()))
    result.note("Author entries (one per author and work)", authorships)
    result.note(
        "Author entries without an author ID", share(works["authors_without_id"].sum(), authorships)
    )
    result.note("Works with such an entry", share((works["authors_without_id"] > 0).sum()))
    result.note(
        "Author entries without a country",
        share(works["authors_without_country"].sum(), authorships),
    )
    result.note("Works with such an entry", share((works["authors_without_country"] > 0).sum()))
    result.note(
        "Works that look domestic but have an author without a country",
        share((~international & (works["authors_without_country"] > 0)).sum()),
    )
    result.note(
        "Works that list the same author ID twice", share((works["repeated_author_ids"] > 0).sum())
    )


def year_table(works: pd.DataFrame) -> str:
    """Counts by year and type, for the report."""
    counts = Counter(zip(works["year"], works["type"], strict=True))
    types = sorted(works["type"].unique())
    lines = ["## Works by year", "", f"| Year | {' | '.join(types)} | Total |"]
    lines.append("|---|" + "---:|" * (len(types) + 1))
    for year in sorted(works["year"].unique()):
        row = [counts[(year, kind)] for kind in types]
        lines.append(f"| {year} | {' | '.join(f'{n:,}' for n in row)} | {sum(row):,} |")
    return "\n".join(lines)


# --- Command line -------------------------------------------------------------


def run(settings: Settings, years: list[int], subfield_id: int | None, check_only: bool) -> int:
    collection = Collection(settings, NAME, Path(__file__).resolve())
    collection.require_same_population()

    if not (load_settings().manifest_dir / f"{SUMMARIES}.json").exists():
        print("Run 01_collect_country_summaries.py first: its totals are needed as a target.")
        return 1
    if collection.is_complete():
        print(f"Collection {settings.collection_id} is already complete. Checking it again.")
        if changed := collection.changed_files():
            print(f"Raw files changed since they were collected: {changed}")
            return 1
    elif check_only:
        print("Nothing to check: this collection is not complete.")
        return 1
    else:
        api = settings.config["api"]
        client = OpenAlexClient(
            load_api_key(), api["base_url"], api["timeout_seconds"], api["max_attempts"]
        )
        print(f"Collecting {NAME} into {collection.raw_dir}")
        collect(collection, client, years, subfield_id)

    works = pd.DataFrame(describe(work) for work in read_works(collection, years))
    result = audit(collection, works, years, subfield_id)
    only_year = years[0] if len(years) == 1 else None
    result.write_report(
        settings.report_dir / "02_publications.md",
        "Brazilian publications: collection report",
        f"Generated by `src/extract/02_collect_publications.py` for collection "
        f"`{settings.collection_id}`.\n\n"
        f"Population: `{settings.works_filter(settings.country, only_year, subfield_id)}`",
        year_table(works),
    )
    print(f"{len(result.results) - len(result.failures)} of {len(result.results)} checks passed.")
    for failure in result.failures:
        print(
            f"  FAILED: {failure.description}. Expected: {failure.expected}. Found: {failure.found}"
        )
    if result.failures:
        return 1
    if not collection.is_complete():
        collection.write_manifest(result.as_dicts())
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Collect Brazilian publications from OpenAlex.")
    parser.add_argument("--trial", action="store_true", help="one subfield and one year only")
    parser.add_argument(
        "--check-only", action="store_true", help="audit the collected files, send no requests"
    )
    arguments = parser.parse_args()

    settings = load_settings()
    if arguments.trial:
        trial = settings.config["trial"]
        settings = load_settings(f"{settings.collection_id}-trial")
        return run(settings, [trial["year"]], trial["subfield_id"], arguments.check_only)
    return run(settings, settings.years, None, arguments.check_only)


if __name__ == "__main__":
    sys.exit(main())
