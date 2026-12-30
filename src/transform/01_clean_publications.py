"""Turn the raw records into the clean dataset that every analysis uses.

Feeds
    Study Design: how many records were removed, and why.
    RQ1, RQ2, RQ3 and language: all of them read the tables written here.

Criteria
    docs/data_cleaning.md explains them. config/cleaning.yaml holds the values.
    The main one: missing data, such as a missing DOI, never removes a paper.

Input
    data/raw/<collection>/publications/   (02_collect_publications.py)

Output
    data/processed/<collection>/publications.parquet       one row per paper
    data/processed/<collection>/authorships.parquet        one row per author of a paper
    data/processed/<collection>/affiliations.parquet       one row per author's institution
    data/processed/<collection>/citations_by_year.parquet  one row per paper and citing year
    results/cleaning/<collection>/record_flow.csv          records after each rule
    results/cleaning/<collection>/duplicate_summary.csv    duplicate counts
    results/cleaning/<collection>/removed_records.csv      every removal, with its reason
    docs/cleaning_reports/<collection>/01_clean_publications.md

Usage
    uv run python src/transform/01_clean_publications.py
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml

from common.checks import Audit
from common.collection import Collection
from common.openalex import short_id
from common.settings import ROOT, Settings, load_settings

CRITERIA_FILE = ROOT / "config" / "cleaning.yaml"

SAME_ID = "R1. Same OpenAlex ID"
SAME_DOI = "R2. Same DOI"
SECOND_RECORD = "R3. Second record of the same paper"
NOT_RESEARCH = "R4. Not a research paper"
RULES = [SAME_ID, SAME_DOI, SECOND_RECORD, NOT_RESEARCH]


# --- Reading the raw records --------------------------------------------------


def read_works(collection: Collection, years: list[int]) -> Iterator[dict]:
    """Every collected work, with its complete author list."""
    full_lists = {
        record["response"]["id"]: record["response"]["authorships"]
        for record in collection.read_part("full_author_lists")
    }
    for year in years:
        for page in collection.read_part(f"works_{year}"):
            for work in page["response"]["results"]:
                if work["is_authors_truncated"]:
                    work["authorships"] = full_lists[work["id"]]
                yield work


def plain_text(text: str | None) -> str:
    """Lower case, without accents or punctuation: "Análise: IoT" -> "analise iot"."""
    decomposed = unicodedata.normalize("NFKD", (text or "").casefold())
    letters = "".join(c for c in decomposed if not unicodedata.combining(c))
    return re.sub(r"[\W_]+", " ", letters).strip()


def plain_doi(doi: str | None) -> str | None:
    """DOI in lower case without the web address. A missing DOI stays None."""
    return doi.lower().removeprefix("https://doi.org/") if doi else None


@dataclass(frozen=True)
class Record:
    """What the removal rules need to know about one record."""

    id: str
    doi: str | None
    title: str
    plain_title: str
    year: int
    name_words: frozenset[str]
    venue: str | None
    venue_kind: str  # journal, conference, repository or unknown
    citations: int
    fingerprint: str  # equal only for records identical in every field


def venue_kind(name: str | None, label: str | None, criteria: dict) -> str:
    """Kind of venue. The name decides before OpenAlex's label (see the criteria)."""
    rules = criteria["same_publication"]
    if not name:
        return "unknown"
    if name.startswith(tuple(rules["repositories_that_publish"])):
        return "conference"
    if label == "repository":
        return "repository"
    if re.search(rf"\b({'|'.join(rules['conference_words'])})\b", plain_text(name)):
        return "conference"
    kinds = {"journal": "journal", "conference": "conference", "book series": "conference"}
    return kinds.get(label, "unknown")


def source_of(work: dict) -> dict:
    return (work["primary_location"] or {}).get("source") or {}


def to_record(work: dict, criteria: dict) -> Record:
    source = source_of(work)
    names = [a["raw_author_name"] or a["author"]["display_name"] for a in work["authorships"]]
    return Record(
        id=short_id(work["id"]),
        doi=plain_doi(work["doi"]),
        title=work["title"] or "",
        plain_title=plain_text(work["title"]),
        year=work["publication_year"],
        # Initials and numbers (such as birth years in library records) are ignored.
        name_words=frozenset(
            word
            for name in names
            for word in plain_text(name).split()
            if len(word) > 2 and not word.isdigit()
        ),
        venue=source.get("display_name"),
        venue_kind=venue_kind(source.get("display_name"), source.get("type"), criteria),
        citations=work["cited_by_count"],
        fingerprint=hashlib.sha256(json.dumps(work, sort_keys=True).encode()).hexdigest(),
    )


# --- Removal rules ------------------------------------------------------------


def preference(record: Record) -> tuple:
    """Sorts the record to keep first: published, with DOI, most cited, then by ID."""
    return (
        record.venue_kind == "repository",
        record.doi is None,
        -record.citations,
        record.id,
    )


def shared_names(a: Record, b: Record) -> float:
    """Part of the shorter list of author-name words that the other list has."""
    smaller = min(len(a.name_words), len(b.name_words))
    return len(a.name_words & b.name_words) / smaller if smaller else 0.0


def same_publication(a: Record, b: Record, criteria: dict) -> str | None:
    """Why two records with the same title are one publication, or None (rule R3)."""
    minimum = criteria["same_publication"]["minimum_shared_names"]
    distance = abs(a.year - b.year)
    if distance > 1:
        return None
    if shared_names(a, b) < minimum["one_year_apart" if distance else "same_year"]:
        return None
    if {a.venue_kind, b.venue_kind} == {"journal", "conference"}:
        return None  # conference paper and journal version: two publications
    if a.doi is None or b.doi is None:
        return "one record has no DOI"
    if distance == 0 and a.venue and a.venue == b.venue:
        # Yearly student events repeat titles with other authors, so be strict.
        if shared_names(a, b) >= minimum["one_year_apart"]:
            return "same venue and year"
    if (a.venue_kind == "repository") != (b.venue_kind == "repository"):
        return "copy in a repository"
    return None


def not_research_reason(record: Record, criteria: dict) -> str | None:
    """The kind of non-research record its title reveals, or None (rule R4)."""
    for reason, patterns in criteria["not_research"].items():
        if any(re.search(pattern, record.plain_title) for pattern in patterns):
            return reason
    return None


def find_removals(records: list[Record], criteria: dict) -> list[dict]:
    """Apply the rules in order and return one entry per removed record."""
    removals: list[dict] = []
    current = records

    def remove(record: Record, rule: str, reason: str, kept: Record | None) -> None:
        removals.append(
            {
                "rule": rule,
                "reason": reason,
                "removed_id": record.id,
                "removed_doi": record.doi,
                "removed_venue": record.venue,
                "removed_year": record.year,
                "removed_citations": record.citations,
                "title": record.title,
                "kept_id": kept.id if kept else None,
                "kept_doi": kept.doi if kept else None,
                "kept_venue": kept.venue if kept else None,
                "kept_year": kept.year if kept else None,
                "kept_citations": kept.citations if kept else None,
            }
        )

    # R1 and R2. Records without the value are not compared with each other.
    for rule, attribute in ((SAME_ID, "id"), (SAME_DOI, "doi")):
        first: dict[str, Record] = {}
        remaining = []
        for record in sorted(current, key=preference):
            value = getattr(record, attribute)
            if value is not None and value in first:
                remove(record, rule, f"same {attribute}", first[value])
            else:
                if value is not None:
                    first[value] = record
                remaining.append(record)
        current = remaining

    # R3. Each record is compared with the ones already kept, best first. A copy
    # is tied to one record, so it never joins two that are different works.
    by_title = defaultdict(list)
    for record in current:
        by_title[record.plain_title.replace(" ", "")].append(record)
    remaining = []
    for title, group in by_title.items():
        kept: list[Record] = []
        for record in sorted(group, key=preference):
            match = None
            if title:  # records without a title are not compared
                match = next(
                    ((k, why) for k in kept if (why := same_publication(k, record, criteria))),
                    None,
                )
            if match:
                remove(record, SECOND_RECORD, match[1], match[0])
            else:
                kept.append(record)
        remaining += kept

    # R4. Records that are not papers.
    for record in remaining:
        if reason := not_research_reason(record, criteria):
            remove(record, NOT_RESEARCH, reason, None)
    return removals


# --- Clean tables -------------------------------------------------------------


def merge_repeated_authors(authorships: list[dict]) -> list[dict]:
    """One entry per author ID in a paper, joining countries and institutions."""
    merged: list[dict] = []
    seen: dict[str, dict] = {}
    for entry in authorships:
        author_id = entry["author"]["id"]
        if author_id is None or author_id not in seen:
            entry = entry | {
                "countries": list(entry["countries"]),
                "institutions": list(entry["institutions"]),
            }
            merged.append(entry)
            if author_id:
                seen[author_id] = entry
            continue
        first = seen[author_id]
        first["countries"] += [c for c in entry["countries"] if c not in first["countries"]]
        known = {institution["id"] for institution in first["institutions"]}
        first["institutions"] += [i for i in entry["institutions"] if i["id"] not in known]
        first["is_corresponding"] = first["is_corresponding"] or entry["is_corresponding"]
    return merged


def collaboration_class(authors: list[dict], home: str) -> str:
    """International, domestic, or domestic as far as we know."""
    countries = {country for author in authors for country in author["countries"]}
    if countries - {home}:
        return "international"
    return "domestic" if all(a["countries"] for a in authors) else "domestic_or_unknown"


def clean_rows(work: dict, copies: list[str], home: str, criteria: dict) -> dict[str, list[dict]]:
    """The rows of one kept paper in each output table."""
    work_id = short_id(work["id"])
    authors = merge_repeated_authors(work["authorships"])
    countries = sorted({country for a in authors for country in a["countries"]})
    source, topic = source_of(work), work["primary_topic"]
    percentile = work["citation_normalized_percentile"] or {}

    paper = {
        "publication_id": work_id,
        "doi": plain_doi(work["doi"]),
        "title": work["title"],
        "language": work["language"],
        "publication_year": work["publication_year"],
        "type": work["type"],
        "subfield_id": int(short_id(topic["subfield"]["id"])),
        "subfield": topic["subfield"]["display_name"],
        "topic_id": short_id(topic["id"]),
        "topic": topic["display_name"],
        "topic_score": topic["score"],
        "venue_id": short_id(source.get("id")),
        "venue": source.get("display_name"),
        "venue_kind": venue_kind(source.get("display_name"), source.get("type"), criteria),
        "is_open_access": work["open_access"]["is_oa"],
        "citations": work["cited_by_count"],
        "fwci": work["fwci"],
        "is_top_10_percent": percentile.get("is_in_top_10_percent"),
        "references": work["referenced_works_count"],
        "funders": [funder["display_name"] for funder in work["funders"]],
        "collaboration": collaboration_class(authors, home),
        "countries": countries,
        "countries_count": len(countries),
        "authors_count": len(authors),
        "authors_without_id": sum(a["author"]["id"] is None for a in authors),
        "authors_without_country": sum(not a["countries"] for a in authors),
        "removed_copies": copies,
    }
    return {
        "publications": [paper],
        "authorships": [
            {
                "publication_id": work_id,
                "author_order": order,
                "author_id": short_id(a["author"]["id"]),
                "author_name": a["author"]["display_name"],
                "orcid": short_id(a["author"].get("orcid")),
                "countries": a["countries"],
                "is_corresponding": a["is_corresponding"],
            }
            for order, a in enumerate(authors, start=1)
        ],
        "affiliations": [
            {
                "publication_id": work_id,
                "author_order": order,
                "institution_id": short_id(institution["id"]),
                "institution": institution["display_name"],
                "country_code": institution["country_code"],
                "institution_type": institution["type"],
            }
            for order, a in enumerate(authors, start=1)
            for institution in a["institutions"]
        ],
        "citations_by_year": [
            {"publication_id": work_id, "year": c["year"], "citations": c["cited_by_count"]}
            for c in work["counts_by_year"]
        ],
    }


# --- Summaries ----------------------------------------------------------------


def record_flow(total: int, removals: pd.DataFrame) -> pd.DataFrame:
    """Records before and after each rule: the flow table of the paper."""
    rows, remaining = [], total
    for rule in RULES:
        removed = int((removals["rule"] == rule).sum())
        rows.append(
            {"step": rule, "before": remaining, "removed": removed, "after": remaining - removed}
        )
        remaining -= removed
    return pd.DataFrame(rows)


def duplicate_summary(records: list[Record], removals: pd.DataFrame) -> pd.DataFrame:
    """Duplicate counts of the collected records, before any removal.

    Papers without a DOI are counted on their own line. Comparing them by DOI
    would report all of them as duplicates of each other.
    """
    values: list[tuple[str, int]] = [("Collected records", len(records))]

    def add(label: str, keys: list) -> None:
        repeated = [n for n in Counter(k for k in keys if k is not None).values() if n > 1]
        values.append((f"Records with a repeated {label}", sum(repeated)))
        values.append((f"Distinct values of {label} that repeat", len(repeated)))

    add("complete record (all fields)", [r.fingerprint for r in records])
    add("ID", [r.id for r in records])
    values.append(("Records without a DOI (not compared by DOI)", sum(not r.doi for r in records)))
    add("DOI", [r.doi for r in records])
    add("ID and DOI pair", [(r.id, r.doi) if r.doi else None for r in records])
    add("title", [r.plain_title.replace(" ", "") or None for r in records])

    second = removals[removals["rule"] == SECOND_RECORD]
    values.append(("Second records of the same paper, removed", len(second)))
    for reason, count in second["reason"].value_counts().items():
        values.append((f"- {reason}", int(count)))
    values.append(("- removed records that had no DOI", int(second["removed_doi"].isna().sum())))
    return pd.DataFrame(values, columns=["measure", "count"])


# --- Audit --------------------------------------------------------------------


def audit(
    settings: Settings,
    records: list[Record],
    removals: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
    criteria: dict,
) -> Audit:
    result = Audit()
    papers, authors = tables["publications"], tables["authorships"]
    collected = {r.id: r for r in records}
    kept_ids = set(papers["publication_id"])
    removed_ids = set(removals.loc[removals["rule"] != SAME_ID, "removed_id"])

    manifest = json.loads((settings.manifest_dir / "publications.json").read_text("utf-8"))
    announced = next(
        c["expected"] for c in manifest["checks"] if c["description"].startswith("Works announced")
    )
    result.equal("Records read, compared with the collection", announced, f"{len(records):,}")
    result.equal("Kept and removed records together", len(records), len(papers) + len(removals))
    result.none("Records both kept and removed", sorted(kept_ids & removed_ids))
    result.none("Records neither kept nor removed", sorted(set(collected) - kept_ids - removed_ids))

    duplicates = removals[removals["rule"] != NOT_RESEARCH]
    not_kept = duplicates[~duplicates["kept_id"].isin(kept_ids)]
    not_papers = set(removals.loc[removals["rule"] == NOT_RESEARCH, "removed_id"])
    result.none(
        "Copies whose original is not in the data (unless it is not a research paper)",
        not_kept.loc[~not_kept["kept_id"].isin(not_papers), "removed_id"].tolist(),
    )
    # The mistake of the earlier study: papers lost only because the DOI is missing.
    without_doi = {r.id for r in records if r.doi is None}
    result.equal(
        "Papers without a DOI: kept, a copy, or not a research paper",
        len(without_doi),
        len(without_doi & kept_ids)
        + len(without_doi & set(duplicates["removed_id"]))
        + len(without_doi & not_papers),
    )
    result.none(
        "Removed as same DOI although the DOI is missing",
        removals.loc[
            (removals["rule"] == SAME_DOI) & removals["removed_doi"].isna(), "removed_id"
        ].tolist(),
    )
    remaining = [collected[i] for i in kept_ids]
    result.none(
        "Removals found when the rules run again",
        [r["removed_id"] for r in find_removals(remaining, criteria)],
    )

    result.equal("Distinct paper IDs", len(papers), papers["publication_id"].nunique())
    result.none(
        "Repeated DOIs", papers["doi"].dropna()[papers["doi"].dropna().duplicated()].tolist()
    )
    result.equal(
        "Years covered", settings.years, sorted(int(y) for y in papers["publication_year"].unique())
    )
    result.none(
        "Papers without an author in the country of study",
        papers.loc[
            ~papers["countries"].map(lambda c: settings.country in c), "publication_id"
        ].tolist(),
    )
    identified = authors.dropna(subset="author_id")
    result.none(
        "Author IDs repeated inside a paper",
        identified.loc[
            identified.duplicated(["publication_id", "author_id"]), "publication_id"
        ].tolist(),
    )
    result.equal(
        "Author rows, compared with the author counts of the papers",
        int(papers["authors_count"].sum()),
        len(authors),
    )
    for name in ("authorships", "affiliations", "citations_by_year"):
        result.none(
            f"Rows of {name} without a paper",
            sorted(set(tables[name]["publication_id"]) - kept_ids),
        )
    result.equal(
        "Citations of kept and removed records, compared with the collection",
        sum(r.citations for r in records),
        int(papers["citations"].sum() + removals["removed_citations"].sum()),
    )
    describe_data(result, papers, authors)
    return result


def describe_data(result: Audit, papers: pd.DataFrame, authors: pd.DataFrame) -> None:
    """Facts about the clean data that the analyses and the paper need."""

    def share(count: int, of: int = len(papers)) -> str:
        return f"{int(count):,} ({count / of:.2%})"

    result.note("Papers in the clean dataset", len(papers))
    result.note("Papers without a DOI, kept", share(papers["doi"].isna().sum()))
    for name in ("international", "domestic", "domestic_or_unknown"):
        result.note(f"Papers: {name}", share((papers["collaboration"] == name).sum()))
    for name in ("journal", "conference", "repository", "unknown"):
        result.note(f"Venue: {name}", share((papers["venue_kind"] == name).sum()))
    result.note("Distinct authors with an ID", authors["author_id"].nunique())
    result.note(
        "Author entries without an ID", share(authors["author_id"].isna().sum(), len(authors))
    )
    result.note("Papers with such an entry", share((papers["authors_without_id"] > 0).sum()))
    result.note("Papers with more than 100 authors", share((papers["authors_count"] > 100).sum()))


# --- Output -------------------------------------------------------------------


def markdown_table(table: pd.DataFrame) -> str:
    lines = [f"| {' | '.join(table.columns)} |", "|---|" + "---:|" * (len(table.columns) - 1)]
    for row in table.itertuples(index=False):
        cells = [f"{c:,}" if isinstance(c, int) else str(c) for c in row]
        lines.append(f"| {' | '.join(cells)} |")
    return "\n".join(lines)


def report_sections(flow: pd.DataFrame, summary: pd.DataFrame, removals: pd.DataFrame) -> str:
    reasons = removals.groupby(["rule", "reason"]).size().reset_index(name="records")
    by_year = (
        removals.pivot_table(index="removed_year", columns="rule", aggfunc="size", fill_value=0)
        .reset_index()
        .rename(columns={"removed_year": "year"})
    )
    by_year["year"] = by_year["year"].astype(str)
    venues = (
        removals.loc[removals["rule"] == SECOND_RECORD, "removed_venue"]
        .fillna("(no venue)")
        .value_counts()
        .head(10)
        .reset_index()
        .set_axis(["venue of the removed copy", "records"], axis=1)
    )
    parts = [
        ("Records after each rule", flow),
        ("Duplicate summary", summary),
        ("Removals by reason", reasons),
        ("Removals by year", by_year),
        ("Where most copies come from", venues),
    ]
    return "\n\n".join(f"## {title}\n\n{markdown_table(table)}" for title, table in parts)


def main() -> int:
    settings = load_settings()
    criteria = yaml.safe_load(CRITERIA_FILE.read_text(encoding="utf-8"))
    collection = Collection(settings, "publications", Path(__file__).resolve())
    collection.require_same_population()
    if not collection.is_complete():
        print("Run 02_collect_publications.py first.")
        return 1
    if changed := collection.changed_files():
        print(f"Raw files changed since they were collected: {changed}")
        return 1

    print(f"Reading collection {settings.collection_id}")
    records = [to_record(work, criteria) for work in read_works(collection, settings.years)]
    removals = pd.DataFrame(find_removals(records, criteria))
    flow, summary = record_flow(len(records), removals), duplicate_summary(records, removals)

    print("\n===== RECORDS AFTER EACH RULE =====")
    print(flow.to_string(index=False))
    print("\n===== DUPLICATE SUMMARY =====")
    for measure, count in summary.itertuples(index=False):
        print(f"{measure}: {count:,}")

    copies = removals.dropna(subset="kept_id").groupby("kept_id")["removed_id"].agg(list)
    # A repeated ID (R1) names the kept record too, so it is handled by `written`.
    removed_ids = set(removals.loc[removals["rule"] != SAME_ID, "removed_id"])
    written: set[str] = set()
    rows: dict[str, list[dict]] = defaultdict(list)
    for work in read_works(collection, settings.years):
        work_id = short_id(work["id"])
        if work_id in removed_ids or work_id in written:
            continue
        written.add(work_id)
        for name, new in clean_rows(
            work, copies.get(work_id, []), settings.country, criteria
        ).items():
            rows[name] += new
    tables = {name: pd.DataFrame(content) for name, content in rows.items()}

    result = audit(settings, records, removals, tables, criteria)
    result.write_report(
        ROOT / "docs" / "cleaning_reports" / settings.collection_id / "01_clean_publications.md",
        "Data cleaning: report",
        f"Generated by `src/transform/01_clean_publications.py` for collection "
        f"`{settings.collection_id}`. The rules are explained in "
        f"[data_cleaning.md](../../data_cleaning.md).",
        report_sections(flow, summary, removals),
    )
    print(f"\n{len(result.results) - len(result.failures)} of {len(result.results)} checks passed.")
    for failure in result.failures:
        print(f"  FAILED: {failure.description}. Found: {failure.found}")
    if result.failures:
        return 1

    folder = ROOT / "data" / "processed" / settings.collection_id
    folder.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_parquet(folder / f"{name}.parquet", index=False)
    summaries = ROOT / "results" / "cleaning" / settings.collection_id
    summaries.mkdir(parents=True, exist_ok=True)
    flow.to_csv(summaries / "record_flow.csv", index=False)
    summary.to_csv(summaries / "duplicate_summary.csv", index=False)
    removals.convert_dtypes().to_csv(summaries / "removed_records.csv", index=False)
    print(f"Clean tables saved in {folder.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
