"""Measure how much international collaboration involves people with former ties to Brazil.

Feeds
    RQ1. Question 1e: how many international papers have an author abroad who
    had a Brazilian affiliation in an earlier year.

Why this question
    An earlier version counted how many researchers leave Brazil and return.
    Our data cannot answer that: they only contain papers with an author in
    Brazil, so people who leave and stop publishing with Brazil are invisible.
    Here every paper that matters is in the data, because the population is
    the set of international papers of Brazil.

Decisions
    - Population: papers with at least one author whose affiliations are only
      abroad. Papers that are international only through a double affiliation
      stay out.
    - Former tie: that author has a Brazilian affiliation in a paper of an
      earlier year. Order inside a year is unknown, so the same year does not count.
    - Every paper is searched `former_ties_look_back` years back
      (config/analysis.yaml). The first papers of the study have no such past in
      the data, so results start that many years after the first one.

What the result does not say
    - It is a minimum: ties older than the search, authors without an ID, and
      affiliations missing in OpenAlex are not seen.
    - A former affiliation is not a nationality, and not a move. A foreign
      researcher who once visited Brazil also counts. `former_ties_by_rule`
      repeats the count with stricter rules.

Input
    data/processed/<collection>/publications.parquet, authorships.parquet

Output
    results/rq1/<collection>/former_ties_by_year.csv
    results/rq1/<collection>/former_ties_by_subfield.csv
    results/rq1/<collection>/former_ties_by_country.csv
    results/rq1/<collection>/former_ties_by_rule.csv
    docs/analysis_reports/<collection>/rq1_former_ties.md

Usage
    uv run python src/transform/04_former_ties.py
"""

from __future__ import annotations

import sys

import pandas as pd

from common.checks import Audit, markdown_table, save_results
from common.settings import load_analysis_choices, load_settings
from common.statistics import wilson_interval

KEYS = ["publication_id", "author_id"]


def known_affiliations(papers: pd.DataFrame, authors: pd.DataFrame, home: str) -> pd.DataFrame:
    """Author entries with a country, with the year of the paper and the place."""
    entries = authors[authors["countries"].map(len) > 0]
    entries = entries[["publication_id", "author_id", "orcid", "countries"]].merge(
        papers[["publication_id", "publication_year", "subfield", "authors_count"]],
        on="publication_id",
    )
    entries["at_home"] = entries["countries"].map(lambda c: home in c)
    entries["only_home"] = entries["countries"].map(lambda c: list(c) == [home])
    return entries


def earlier_home_papers(
    abroad: pd.DataFrame, home_entries: pd.DataFrame, look_back: int
) -> pd.Series:
    """For each entry abroad, papers of the same author with a home affiliation
    in the `look_back` years before the paper. The result keeps the index of `abroad`.
    """
    numbered = abroad[["author_id", "publication_year"]].dropna().rename_axis("entry").reset_index()
    past = home_entries[["author_id", "publication_year"]].dropna()
    pairs = numbered.merge(past, on="author_id", suffixes=("", "_past"))
    distance = pairs["publication_year"] - pairs["publication_year_past"]
    pairs = pairs[distance.between(1, look_back)]
    return pairs.groupby("entry").size().reindex(abroad.index, fill_value=0)


def shares(entries: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Papers, and papers with a former tie, for each group. A paper counts once."""
    papers = entries.groupby([*by, "publication_id"])["former_tie"].any()
    table = (
        papers.groupby(level=list(range(len(by)))).agg(["size", "sum"])
        if by
        else pd.DataFrame({"size": [len(papers)], "sum": [papers.sum()]})
    )
    table = table.set_axis(["papers", "with_former_tie"], axis=1).astype(int)
    table["share"] = table["with_former_tie"] / table["papers"]
    table["low"], table["high"] = zip(
        *[wilson_interval(r.with_former_tie, r.papers) for r in table.itertuples()], strict=True
    )
    return table.reset_index() if by else table


def by_rule(abroad: pd.DataFrame, known: pd.DataFrame, look_back: int) -> pd.DataFrame:
    """The same share under other rules."""
    home_entries = known[known["at_home"]]
    papers_before = abroad["earlier_home_papers"]
    only_home = earlier_home_papers(abroad, known[known["only_home"]], look_back)
    all_years = earlier_home_papers(abroad, home_entries, look_back=100)
    # Do a few very active people explain the result? Their ties are ignored here.
    active = abroad[papers_before > 0].groupby("author_id")["publication_id"].nunique()
    most_active = active.sort_index().sort_values(ascending=False, kind="stable").index[:20]
    rules = {
        "Main rule": (abroad, papers_before > 0),
        "All earlier years, not only the last ones": (abroad, all_years > 0),
        "Earlier affiliation only in Brazil": (abroad, only_home > 0),
        "Two or more earlier papers in Brazil": (abroad, papers_before > 1),
        "Authors with an ORCID": (abroad, (papers_before > 0) & abroad["orcid"].notna()),
        "Without the 20 most active authors with a tie": (
            abroad,
            (papers_before > 0) & ~abroad["author_id"].isin(most_active),
        ),
        "Papers with at most 10 authors": (
            abroad[abroad["authors_count"] <= 10],
            papers_before > 0,
        ),
    }
    rows = []
    for name, (entries, tie) in rules.items():
        row = shares(entries.assign(former_tie=tie.reindex(entries.index)), [])
        rows.append(row.assign(rule=name))
    table = pd.concat(rows, ignore_index=True)
    return table[["rule", *[c for c in table if c != "rule"]]]


def main() -> int:
    settings, choices = load_settings(), load_analysis_choices()
    home, look_back = settings.country, choices["former_ties_look_back"]
    papers = pd.read_parquet(settings.processed_dir / "publications.parquet")
    authors = pd.read_parquet(settings.processed_dir / "authorships.parquet")

    known = known_affiliations(papers, authors, home)
    first_year = settings.years[0] + look_back
    recent = known["publication_year"] >= first_year
    abroad = known[~known["at_home"] & recent].copy()
    abroad["earlier_home_papers"] = earlier_home_papers(abroad, known[known["at_home"]], look_back)
    abroad["former_tie"] = abroad["earlier_home_papers"] > 0

    # A paper counts for a country through its authors in that country.
    by_country = shares(abroad.explode("countries"), ["countries"])
    tables = {
        "former_ties_by_year": shares(abroad, ["publication_year"]),
        "former_ties_by_subfield": shares(abroad, ["subfield"]).sort_values("share"),
        "former_ties_by_country": by_country.rename(columns={"countries": "country"}).sort_values(
            ["papers", "country"], ascending=[False, True]
        ),
        "former_ties_by_rule": by_rule(abroad, known, look_back),
    }

    result = Audit()
    total = shares(abroad, []).iloc[0]
    strict = papers["publication_id"].isin(known.loc[~known["at_home"], "publication_id"])
    expected = papers[strict & (papers["publication_year"] >= first_year)]
    result.equal("Papers with an author only abroad", len(expected), int(total["papers"]))
    result.none(
        "Such papers that are not international",
        expected.loc[expected["collaboration"] != "international", "publication_id"].tolist(),
    )
    for name in ("year", "subfield"):
        table = tables[f"former_ties_by_{name}"]
        result.equal(
            f"Papers with a former tie, added over each {name}",
            int(total["with_former_tie"]),
            int(table["with_former_tie"].sum()),
        )
    rules = tables["former_ties_by_rule"].set_index("rule")["with_former_tie"]
    result.none(
        "Stricter rules that find more papers than the main rule",
        [r for r in rules.index[2:] if rules[r] > rules["Main rule"]],
    )
    result.equal(
        "Searching all years finds at least as many papers",
        True,
        bool(rules.iloc[1] >= rules["Main rule"]),
    )

    people = abroad.dropna(subset="author_id").groupby("author_id")
    tied = people["former_tie"].any()
    per_person = people["publication_id"].nunique()
    result.note("Years of the papers", f"{first_year} to {settings.years[-1]}")
    result.note("Years searched before each paper", look_back)
    result.note("Papers with an author only abroad", int(total["papers"]))
    result.note(
        "With a former tie",
        f"{int(total['with_former_tie']):,} ({total['share']:.1%}, "
        f"95% interval {total['low']:.1%} to {total['high']:.1%})",
    )
    result.note("Authors abroad", len(tied))
    result.note("Authors abroad with a former tie", f"{tied.sum():,} ({tied.mean():.1%})")
    result.note("Papers per author with a former tie", f"{per_person[tied].mean():.2f}")
    result.note("Papers per author without a former tie", f"{per_person[~tied].mean():.2f}")
    result.note("Entries abroad without an author ID", f"{abroad['author_id'].isna().mean():.1%}")

    def rows(table: pd.DataFrame, name: str) -> list[tuple]:
        return [
            (str(getattr(r, name)), r.papers, r.with_former_tie)
            + (100 * r.share, 100 * r.low, 100 * r.high)
            for r in table.itertuples()
        ]

    columns = ["papers", "with a former tie", "share (%)", "low", "high"]
    sections = []
    for title, key, name in (
        ("By year", "former_ties_by_year", "publication_year"),
        ("By subfield", "former_ties_by_subfield", "subfield"),
        ("By country of the author abroad (15 largest)", "former_ties_by_country", "country"),
        ("Under other rules", "former_ties_by_rule", "rule"),
    ):
        table = tables[key].head(15)
        sections += [f"## {title}", markdown_table(rows(table, name), [name, *columns])]
    result.write_report(
        settings.analysis_report_dir / "rq1_former_ties.md",
        "RQ1: former ties to Brazil in international collaboration",
        f"Generated by `src/transform/04_former_ties.py` for collection "
        f"`{settings.collection_id}`. The header of the script explains the question, "
        "and what the result does not say.",
        "\n\n".join(sections),
    )
    return save_results(result, tables, settings.results_dir("rq1"))


if __name__ == "__main__":
    sys.exit(main())
