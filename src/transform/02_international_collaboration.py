"""Measure how much Brazilian computer science collaborates internationally.

Feeds
    RQ1. Questions 1a (how much, by subfield), 1b (with whom), 1c (is it changing).

Decisions
    - International: at least one author has an affiliation outside Brazil. A
      stricter version, which requires an author who is *only* abroad, is
      reported as a check.
    - Papers where a country is missing and no foreign one was found stay in
      their own class. The share of international papers is therefore a minimum;
      `share_maximum` is its value if all of those papers were international.
    - A partner country counts once per paper, whatever its number of authors.
    - All years of the study are used.

Input
    data/processed/<collection>/publications.parquet, authorships.parquet

Output
    results/rq1/<collection>/rates_by_subfield.csv
    results/rq1/<collection>/rates_by_year.csv
    results/rq1/<collection>/rates_by_subfield_year.csv
    results/rq1/<collection>/partners.csv
    results/rq1/<collection>/partners_by_subfield.csv
    docs/analysis_reports/<collection>/rq1_international_collaboration.md

Usage
    uv run python src/transform/02_international_collaboration.py
"""

from __future__ import annotations

import sys

import pandas as pd

from common.checks import Audit, markdown_table, save_results
from common.settings import load_settings
from common.statistics import standardized_rate, wilson_interval

CLASSES = ["international", "domestic", "domestic_or_unknown"]
TOTAL = "Total"


def rates(papers: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Papers of each class and share of international papers, for each group."""
    table = (
        papers.groupby([*by, "collaboration"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=CLASSES, fill_value=0)
    )
    table.insert(0, "papers", table.sum(axis=1))
    table["share_international"] = table["international"] / table["papers"]
    intervals = [
        wilson_interval(row.international, row.papers) for row in table.itertuples(index=False)
    ]
    table["low"], table["high"] = zip(*intervals, strict=True)
    table["share_domestic"] = table["domestic"] / table["papers"]
    table["share_unknown"] = table["domestic_or_unknown"] / table["papers"]
    table["share_maximum"] = table["share_international"] + table["share_unknown"]
    # Papers in English are more international, so the language of a group matters.
    language = papers.assign(
        is_international=papers["collaboration"].eq("international"),
        in_english=papers["language"].eq("en"),
    )
    table["share_english"] = language.groupby(by)["in_english"].mean()
    english = language[language["in_english"]]
    table["share_international_in_english"] = english.groupby(by)["is_international"].mean()
    return table.reset_index()


def with_total(papers: pd.DataFrame, by: str) -> pd.DataFrame:
    """Rates of each group, followed by the rates of all papers."""
    total = rates(papers.assign(**{by: TOTAL}), [by])
    return pd.concat([rates(papers, [by]), total], ignore_index=True)


def strictly_international(papers: pd.DataFrame, authors: pd.DataFrame, home: str) -> pd.Series:
    """True when at least one author has affiliations abroad and none at home."""
    abroad = authors["countries"].map(
        lambda countries: len(countries) > 0 and home not in countries
    )
    return papers["publication_id"].isin(authors.loc[abroad, "publication_id"])


def partners(papers: pd.DataFrame, by: list[str], home: str) -> pd.DataFrame:
    """Papers with each foreign country, one count per paper and country."""
    groups = papers.assign(all_papers="all") if not by else papers
    keys = by or ["all_papers"]
    pairs = (
        groups[[*keys, "countries"]].explode("countries").rename(columns={"countries": "country"})
    )
    pairs = pairs[pairs["country"].notna() & (pairs["country"] != home)]
    table = pairs.groupby([*keys, "country"]).size().rename("papers").reset_index()
    international = groups["collaboration"].eq("international").groupby([groups[k] for k in keys])
    sizes = international.agg(group_international="sum", group_papers="size").reset_index()
    table = table.merge(sizes, on=keys)
    table["share_of_international"] = table["papers"] / table.pop("group_international")
    table["share_of_papers"] = table["papers"] / table.pop("group_papers")
    table = table.sort_values(
        [*keys, "papers", "country"], ascending=[True] * len(keys) + [False, True]
    )
    return table.drop(columns=[] if by else ["all_papers"]).reset_index(drop=True)


def yearly_rates(papers: pd.DataFrame) -> pd.DataFrame:
    """Observed yearly rates, and what they would be with a constant mix of papers.

    A change in the rate can come from papers becoming more or less
    international, or from a different mix: more papers in Portuguese, or in
    less international subfields. Fixing the mix separates the two.
    """
    data = papers.assign(
        is_international=papers["collaboration"].eq("international"),
        in_english=papers["language"].eq("en"),
    )
    table = rates(papers, ["publication_year"]).set_index("publication_year")
    for name, mix in {
        "fixed_language": ["in_english"],
        "fixed_subfield": ["subfield"],
        "fixed_both": ["in_english", "subfield"],
    }.items():
        table[name] = standardized_rate(data, "is_international", "publication_year", mix)
    by_language = data.groupby(["publication_year", "in_english"])["is_international"].mean()
    table["rate_english"] = by_language.xs(True, level="in_english")
    table["rate_not_english"] = by_language.xs(False, level="in_english")
    return table.reset_index()


def audit(papers: pd.DataFrame, tables: dict[str, pd.DataFrame], home: str) -> Audit:
    result = Audit()
    subfields = tables["rates_by_subfield"]
    total = subfields[subfields["subfield"] == TOTAL].iloc[0]
    groups = subfields[subfields["subfield"] != TOTAL]
    result.equal("Papers in the total row", len(papers), int(total["papers"]))
    result.none(
        "Papers without a collaboration class",
        papers.index[papers["collaboration"].isna()].tolist(),
    )
    for name, table in (
        ("subfields", groups),
        ("years", tables["rates_by_year"]),
        ("subfields and years", tables["rates_by_subfield_year"]),
    ):
        result.equal(
            f"International papers added over {name}",
            int(total["international"]),
            int(table["international"].sum()),
        )
        result.equal(f"Papers added over {name}", len(papers), int(table["papers"].sum()))
        result.none(
            f"Shares outside their interval, over {name}",
            table[
                (table["share_international"] < table["low"])
                | (table["share_international"] > table["high"])
            ].index.tolist(),
        )
    partner_papers = tables["partners"]
    expected = int((papers["countries_count"] - papers["countries"].map(lambda c: home in c)).sum())
    result.equal(
        "Pairs of paper and partner country", expected, int(partner_papers["papers"].sum())
    )
    result.equal(
        "The same pairs, added over subfields",
        expected,
        int(tables["partners_by_subfield"]["papers"].sum()),
    )
    result.none(
        "Home country listed as a partner",
        partner_papers[partner_papers["country"] == home].index.tolist(),
    )
    return result


def main() -> int:
    settings = load_settings()
    home = settings.country
    papers = pd.read_parquet(settings.processed_dir / "publications.parquet")
    authors = pd.read_parquet(settings.processed_dir / "authorships.parquet")

    tables = {
        "rates_by_subfield": with_total(papers, "subfield"),
        "rates_by_year": yearly_rates(papers),
        "rates_by_subfield_year": rates(papers, ["subfield", "publication_year"]),
        "partners": partners(papers, [], home),
        "partners_by_subfield": partners(papers, ["subfield"], home),
    }
    result = audit(papers, tables, home)

    international = papers["collaboration"].eq("international")
    strict = strictly_international(papers, authors, home)
    first = authors[authors["author_order"] == 1].set_index("publication_id")["countries"]
    first = first.reindex(papers.loc[international, "publication_id"])
    result.none(
        "Strictly international papers outside the main definition",
        papers[strict & ~international].index.tolist(),
    )
    result.note("International papers", f"{international.sum():,} ({international.mean():.2%})")
    result.note(
        "With an author who is only abroad (strict)",
        f"{strict.sum():,} ({strict.mean():.2%} of all; "
        f"{strict.sum() / international.sum():.1%} of international)",
    )
    result.note(
        "International papers with two countries only",
        f"{(papers.loc[international, 'countries_count'] == 2).mean():.1%}",
    )
    result.note(
        "International papers whose first author has an affiliation in Brazil",
        f"{first.map(lambda c: home in c).mean():.1%}",
    )
    result.note("Partner countries", tables["partners"]["country"].nunique())

    # Papers without a DOI are kept. Would requiring one change the results?
    without = papers["doi"].isna()
    result.note("Papers without a DOI", f"{without.sum():,} ({without.mean():.1%})")
    portuguese = papers.loc[without, "language"].eq("pt").mean()
    result.note("Papers without a DOI that are in Portuguese", f"{portuguese:.1%}")
    for group in ("publication_year", "subfield"):
        shares = without.groupby(papers[group]).mean().sort_values()
        result.note(
            f"Share without a DOI, lowest and highest {group.replace('_', ' ')}",
            f"{shares.index[0]}: {shares.iloc[0]:.1%}; {shares.index[-1]}: {shares.iloc[-1]:.1%}",
        )
    result.note(
        "International papers, only among those with a DOI", f"{international[~without].mean():.1%}"
    )

    # "Domestic" is not the same as national collaboration.
    places = pd.read_parquet(settings.processed_dir / "affiliations.parquet")
    institutions = places.groupby("publication_id")["institution_id"].nunique()
    domestic = papers[papers["collaboration"] == "domestic"].set_index("publication_id")
    several = institutions.reindex(domestic.index).fillna(0) > 1
    result.note(
        "Domestic papers with a single author", f"{(domestic['authors_count'] == 1).mean():.1%}"
    )
    result.note("Domestic papers with two or more institutions", f"{several.mean():.1%}")

    percent = [
        c for c in tables["rates_by_subfield"] if c.startswith("share") or c in ("low", "high")
    ]
    subfields = tables["rates_by_subfield"].sort_values("share_international", ascending=False)
    years = tables["rates_by_year"]
    sections = "\n\n".join(
        [
            "## Rates by subfield (%)",
            markdown_table(
                [
                    (r.subfield, r.papers, *(100 * getattr(r, c) for c in percent))
                    for r in subfields.itertuples()
                ],
                ["subfield", "papers", *percent],
            ),
            "## Rates by year (%)",
            markdown_table(
                [
                    (
                        str(r.publication_year),
                        r.papers,
                        100 * r.share_international,
                        100 * r.share_maximum,
                        100 * r.fixed_language,
                        100 * r.fixed_subfield,
                        100 * r.fixed_both,
                        100 * r.share_english,
                        100 * r.rate_english,
                        100 * r.rate_not_english,
                    )
                    for r in years.itertuples()
                ],
                [
                    "year",
                    "papers",
                    "international",
                    "maximum",
                    "fixed language mix",
                    "fixed subfield mix",
                    "both fixed",
                    "papers in English",
                    "international, English",
                    "international, other languages",
                ],
            ),
            "## Main partner countries (%)",
            markdown_table(
                [
                    (r.country, r.papers, 100 * r.share_of_international)
                    for r in tables["partners"].head(15).itertuples()
                ],
                ["country", "papers", "share of international papers"],
            ),
        ]
    )
    result.write_report(
        settings.analysis_report_dir / "rq1_international_collaboration.md",
        "RQ1: international collaboration",
        f"Generated by `src/transform/02_international_collaboration.py` for collection "
        f"`{settings.collection_id}`.",
        sections,
    )
    return save_results(result, tables, settings.results_dir("rq1"))


if __name__ == "__main__":
    sys.exit(main())
