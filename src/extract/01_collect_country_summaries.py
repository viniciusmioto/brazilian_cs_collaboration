"""Collect summary counts of computer science publications for every country.

Feeds
    Section "Global Landscape": country ranking table and subfield profile figure.
    RQ1 and language analysis: Brazil's position relative to other countries.

Why summaries
    Comparing countries needs totals, not individual records. OpenAlex returns
    these totals directly, so we do not download millions of foreign papers.

Population
    Defined in config/study.yaml, and identical to 02_collect_publications.py.

How countries are counted
    Full counting: a paper with authors in Brazil and France counts once for
    Brazil and once for France. Country totals therefore add up to more than the
    number of papers in the world.

Output
    data/raw/<collection>/country_summaries/*.jsonl.gz      responses as received
    data/interim/<collection>/country_summaries/*.parquet   one table per question
    data/manifests/<collection>/country_summaries.json      provenance
    docs/collection_reports/<collection>/01_country_summaries.md

Usage
    uv run python src/extract/01_collect_country_summaries.py
    uv run python src/extract/01_collect_country_summaries.py --check-only
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from common.checks import Audit
from common.collection import Collection
from common.openalex import OpenAlexClient, short_id
from common.settings import Settings, load_api_key, load_settings

NAME = "country_summaries"
WORLD = "WORLD"  # stands for "no country filter" in the detailed tables
UNKNOWN = "UNKNOWN"  # OpenAlex's key for works without the grouped value


# --- Collection ---------------------------------------------------------------


def collect(collection: Collection, client: OpenAlexClient) -> None:
    """Run every request. Parts already on disk are kept, so a rerun resumes."""
    settings = collection.settings
    api = settings.config["api"]
    base = {"corpus": settings.config["population"]["corpus"]}

    def group(field: str, country: str | None = None, year: int | None = None, **extra) -> dict:
        return base | {
            "filter": settings.works_filter(country=country, year=year),
            "group_by": field,
            "per_page": api["groups_per_page"],
            **extra,
        }

    def save(part: str, requests: Iterable[dict]) -> None:
        """Send the requests in parallel and store the responses in request order."""
        with ThreadPoolExecutor(api["parallel_requests"]) as pool:
            responses = pool.map(lambda params: client.get("works", params), requests)
            is_new = collection.save_part(part, responses)
        print(f"  {part}: {'saved' if is_new else 'already on disk'}")

    # 1. Publications of every country. This list drives the next steps.
    collection.save_part("countries_start", client.pages("works", group("authorships.countries")))
    countries = list(read_country_counts(collection, "countries_start"))
    detailed = detailed_countries(collection)
    print(f"  countries_start: {len(countries)} countries")

    # 2. Works without any known country, which no country total can include.
    save("country_unknown", [group("authorships.countries:include_unknown")])

    # 3. Publications and citations of each country, asked one by one. This also
    #    confirms the grouped counts of step 1 by a second route.
    save(
        "totals_by_country",
        [
            base
            | {
                "filter": settings.works_filter(country=None if c == WORLD else c),
                "cited_by_count_sum": "true",
                "select": "id",
                "per_page": 1,
            }
            for c in [WORLD, *countries]
        ],
    )

    # The same citations in grouped form, to check them. A response holds 200
    # groups, so asking in both orders covers every country.
    save(
        "citations_grouped",
        [
            group("authorships.countries", sort=f"cited_by_count.sum:{order}")
            for order in ("desc", "asc")
        ],
    )

    # 4. Breakdowns for the largest countries and for the world as a reference.
    scopes = [None if c == WORLD else c for c in detailed]
    save(
        "subfields_by_country_year",
        [
            group("primary_topic.subfield.id", c, year, sort="cited_by_count.sum:desc")
            for c in scopes
            for year in settings.years
        ],
    )
    save("types_by_country", [group("publication_year,type", c) for c in scopes])
    save("languages_by_country", [group("language:include_unknown", c) for c in scopes])
    save("countries_per_work_by_country", [group("countries_distinct_count", c) for c in scopes])
    save(
        "fwci_by_country_year",
        [group("publication_year", c, sort="fwci.mean:desc") for c in scopes],
    )

    # 5. Repeat step 1, to see whether OpenAlex changed while we were collecting.
    collection.save_part("countries_end", client.pages("works", group("authorships.countries")))


# --- Reading the raw responses ------------------------------------------------


def read_country_counts(collection: Collection, part: str) -> dict[str, int]:
    """Country code -> number of publications, from a paged `group_by`."""
    counts = {}
    for page in collection.read_part(part):
        for item in page["response"]["group_by"]:
            counts[short_id(item["key"])] = item["count"]
    return counts


def detailed_countries(collection: Collection) -> list[str]:
    """The world, then the largest countries, always including the one we study."""
    settings = collection.settings
    counts = read_country_counts(collection, "countries_start")
    ranked = sorted(counts, key=lambda code: (-counts[code], code))
    largest = ranked[: settings.config["country_comparison"]["detailed_countries"]]
    if settings.country not in largest:
        largest.append(settings.country)
    return [WORLD, *largest]


def scope_of(record: dict) -> dict:
    """Recover the country and year a stored request asked about."""
    conditions = dict(
        part.split(":", 1) for part in record["request"]["params"]["filter"].split(",")
    )
    return {
        "country_code": conditions.get("authorships.countries", WORLD),
        "publication_year": conditions["publication_year"],
    }


def groups(collection: Collection, part: str) -> Iterator[tuple[dict, dict]]:
    """Yield `(scope, group)` for every group of every response in a part."""
    for record in collection.read_part(part):
        for item in record["response"]["group_by"]:
            yield scope_of(record), item


# --- Tables -------------------------------------------------------------------


def build_tables(collection: Collection) -> dict[str, pd.DataFrame]:
    """Turn the raw responses into tidy tables: one row per observation."""
    names = {
        short_id(item["key"]): item["key_display_name"]
        for page in collection.read_part("countries_start")
        for item in page["response"]["group_by"]
    }
    tables = {}

    tables["country_totals"] = pd.DataFrame(
        {
            "country_code": scope_of(record)["country_code"],
            "country": names.get(scope_of(record)["country_code"], "World"),
            "publications": record["response"]["meta"]["count"],
            "citations": record["response"]["meta"]["cited_by_count_sum"],
        }
        for record in collection.read_part("totals_by_country")
    )
    tables["country_year_subfield"] = pd.DataFrame(
        {
            "country_code": scope["country_code"],
            "publication_year": int(scope["publication_year"]),
            "subfield_id": int(short_id(item["key"])),
            "subfield": item["key_display_name"],
            "publications": item["count"],
            "citations": int(item["sum_cited_by_count"]),
        }
        for scope, item in groups(collection, "subfields_by_country_year")
    )
    tables["country_year_type"] = pd.DataFrame(
        {
            "country_code": scope["country_code"],
            "publication_year": int(item["key"]),
            "type": short_id(inner["key"]),
            "publications": inner["count"],
        }
        for scope, item in groups(collection, "types_by_country")
        for inner in item["groups"]
    )
    tables["country_language"] = pd.DataFrame(
        {
            "country_code": scope["country_code"],
            "language_code": short_id(item["key"]),
            "language": item["key_display_name"],
            "publications": item["count"],
        }
        for scope, item in groups(collection, "languages_by_country")
    )
    # 0 = no known country, 1 = one country, 2 or more = international.
    tables["country_countries_per_work"] = pd.DataFrame(
        {
            "country_code": scope["country_code"],
            "countries_per_work": int(item["key"]),
            "publications": item["count"],
        }
        for scope, item in groups(collection, "countries_per_work_by_country")
    )
    # FWCI compares a paper with others of the same type, year and subfield, so
    # recent and older papers can be compared. Read it against the WORLD rows.
    tables["country_year_fwci"] = pd.DataFrame(
        {
            "country_code": scope["country_code"],
            "publication_year": int(item["key"]),
            "publications": item["count"],
            "mean_fwci": item["mean_fwci"],
        }
        for scope, item in groups(collection, "fwci_by_country_year")
    )
    return tables


# --- Audit --------------------------------------------------------------------


def audit(collection: Collection, tables: dict[str, pd.DataFrame]) -> Audit:
    """Check that the summaries are complete and agree with each other."""
    settings, result = collection.settings, Audit()
    start = read_country_counts(collection, "countries_start")
    end = read_country_counts(collection, "countries_end")
    totals = tables["country_totals"].set_index("country_code")
    detailed = detailed_countries(collection)
    expected = totals["publications"].reindex(detailed)

    # Completeness
    result.equal("Countries with a direct total", len(start), len(totals) - 1)
    result.none(
        "Countries with zero publications", totals.index[totals["publications"] < 1].tolist()
    )
    result.equal(
        "Country-year combinations in the subfield table",
        len(detailed) * len(settings.years),
        len(tables["country_year_subfield"].groupby(["country_code", "publication_year"])),
    )
    result.equal(
        "Subfields found (all belong to Computer Science, 17xx)",
        11,
        tables["country_year_subfield"]["subfield_id"].nunique(),
    )
    result.equal(
        "Publication types found",
        sorted(settings.config["population"]["types"]),
        sorted(tables["country_year_type"]["type"].unique()),
    )
    result.none(
        "Duplicated rows (same keys twice)",
        [
            name
            for name, table in tables.items()
            if table.duplicated(
                [c for c in table if c not in ("publications", "citations", "mean_fwci")]
            ).any()
        ],
    )

    # The same number reached by different routes
    result.none(
        "Countries where the grouped count differs from the direct count",
        [code for code, count in start.items() if totals["publications"].get(code) != count],
    )
    grouped_citations = {
        short_id(item["key"]): int(item["sum_cited_by_count"])
        for _, item in groups(collection, "citations_grouped")
    }
    result.none(
        "Countries where the grouped citations differ from the direct sum",
        [c for c in start if grouped_citations.get(c) != totals["citations"].get(c)],
    )
    for name in tables:
        if name == "country_totals":
            continue
        found = tables[name].groupby("country_code")["publications"].sum()
        result.none(
            f"Countries where {name} does not add up to the total",
            [code for code in detailed if found.get(code) != expected[code]],
        )
    citations = tables["country_year_subfield"].groupby("country_code")["citations"].sum()
    result.none(
        "Countries where citations by subfield do not add up to the total",
        [code for code in detailed if citations.get(code) != totals["citations"].get(code)],
    )

    # Stability of the source during the collection
    result.none(
        "Countries whose count changed between the first and last request",
        sorted(code for code in start.keys() | end.keys() if start.get(code) != end.get(code)),
    )

    # Facts the analysis has to consider
    unknown = next(
        item["count"]
        for _, item in groups(collection, "country_unknown")
        if short_id(item["key"]) == UNKNOWN
    )
    world = int(totals.loc[WORLD, "publications"])
    result.note("Publications in the world", world)
    result.note("Publications without any known country", f"{unknown:,} ({unknown / world:.1%})")
    return result


def summary_table(collection: Collection, tables: dict[str, pd.DataFrame]) -> str:
    """The largest countries at a glance, for the report. Not the paper's table."""
    totals = tables["country_totals"].set_index("country_code")
    works = tables["country_countries_per_work"]
    international = works[works["countries_per_work"] > 1].groupby("country_code")["publications"]
    languages = tables["country_language"]
    english = languages[languages["language_code"] == "en"].set_index("country_code")
    fwci = tables["country_year_fwci"]
    weighted = (fwci["mean_fwci"] * fwci["publications"]).groupby(fwci["country_code"]).sum()

    lines = [
        "## Largest countries",
        "",
        "| Country | Publications | Citations | Citations per paper | Mean FWCI "
        "| International | English |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for code in detailed_countries(collection):
        row = totals.loc[code]
        size = row["publications"]
        lines.append(
            f"| {row['country']} | {size:,} | {row['citations']:,} "
            f"| {row['citations'] / size:.2f} | {weighted[code] / size:.2f} "
            f"| {international.sum()[code] / size:.1%} "
            f"| {english.loc[code, 'publications'] / size:.1%} |"
        )
    lines += [
        "",
        "Citations per paper is not adjusted for publication year. FWCI is adjusted for year, "
        "type and subfield; compare it with the World row, which is not exactly 1. International "
        "means authors in two or more countries; papers without a known country count as not "
        "international.",
    ]
    return "\n".join(lines)


# --- Command line -------------------------------------------------------------


def run(settings: Settings, check_only: bool) -> int:
    collection = Collection(settings, NAME, Path(__file__).resolve())
    collection.require_same_population()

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
        collect(collection, client)

    tables = build_tables(collection)
    result = audit(collection, tables)
    result.write_report(
        settings.report_dir / "01_country_summaries.md",
        "Country summaries: collection report",
        f"Generated by `src/extract/01_collect_country_summaries.py` for collection "
        f"`{settings.collection_id}`.\n\nPopulation: `{settings.works_filter()}`",
        summary_table(collection, tables),
    )
    print(f"{len(result.results) - len(result.failures)} of {len(result.results)} checks passed.")
    for failure in result.failures:
        print(f"  FAILED: {failure.description}. Found: {failure.found}")
    if result.failures:
        return 1

    # Only data that passed every check becomes an official collection.
    folder = settings.interim_dir / NAME
    folder.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_parquet(folder / f"{name}.parquet", index=False)
    if not collection.is_complete():
        collection.write_manifest(result.as_dicts())
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Collect country summaries from OpenAlex.")
    parser.add_argument(
        "--check-only", action="store_true", help="audit the collected files, send no requests"
    )
    arguments = parser.parse_args()
    return run(load_settings(), arguments.check_only)


if __name__ == "__main__":
    sys.exit(main())
