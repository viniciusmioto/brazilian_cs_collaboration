"""Measure how much, and with whom, the subfields collaborate.

Feeds
    RQ2. Rates by subfield, partner subfields, trends, authors who publish in
    more than one subfield, and team size.

Decisions
    - Multi-subfield: at least two authors with different primary subfields.
      Single-subfield: at least two authors with a known primary subfield, all
      equal. Papers with one author, and papers with fewer than two classified
      authors, are classes of their own. See common/subfields.py.
    - The rate is the share of multi-subfield papers among classified papers
      (single plus multi).
    - More classified authors give more chances of finding two subfields, so
      rates are also given with the same number of classified authors.
    - A partner subfield counts once per paper, whatever its number of authors.
      Large subfields appear more often, so partners are also compared with
      their share of the authors.
    - Authors who publish in more than one subfield: only among authors with
      `author_minimum_publications` papers, without ties.
    - All years of the study are used.

Input
    data/processed/<collection>/publications.parquet
    data/processed/<collection>/author_subfields.parquet, authors.parquet  (transform/05)
    data/processed/<collection>/authorships.parquet

Output, in results/rq2/<collection>/
    rates_by_subfield.csv, rates_by_year.csv, rates_by_subfield_year.csv
    rates_by_classified_authors.csv, rates_by_collaboration.csv, rates_by_rule.csv
    partner_subfields.csv, authors_across_subfields.csv, team_size.csv
    docs/analysis_reports/<collection>/rq2_subfield_collaboration.md

Usage
    uv run python src/transform/06_subfield_collaboration.py
"""

from __future__ import annotations

import sys

import pandas as pd

from common.checks import Audit, markdown_table, save_results
from common.settings import load_analysis_choices, load_settings
from common.statistics import standardized_rate, wilson_interval
from common.subfields import (
    ALONE,
    MULTI,
    SINGLE,
    SUBFIELD_CLASSES,
    UNKNOWN,
    alternative_rules,
    classify,
)

TOTAL = "Total"


def classified_only(papers: pd.DataFrame, limit: int) -> pd.DataFrame:
    """Single and multi-subfield papers, ready to calculate rates."""
    data = papers[papers["subfield_class"].isin([SINGLE, MULTI])]
    return data.assign(
        is_multi=data["subfield_class"].eq(MULTI),
        authors_group=data["classified_authors"].clip(upper=limit),
    )


def rates(papers: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Papers of each class, and the multi-subfield rate, for each group."""
    table = (
        papers.groupby([*by, "subfield_class"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=SUBFIELD_CLASSES, fill_value=0)
    )
    table.insert(0, "papers", table.sum(axis=1))
    for name in SUBFIELD_CLASSES:
        table[f"share_{name}"] = table[name] / table["papers"]
    table["classified"] = table[SINGLE] + table[MULTI]
    table["rate"] = table[MULTI] / table["classified"]
    intervals = [
        wilson_interval(m, n) for m, n in zip(table[MULTI], table["classified"], strict=True)
    ]
    table["low"], table["high"] = zip(*intervals, strict=True)
    return table.reset_index()


def rates_by_subfield(papers: pd.DataFrame, limit: int) -> pd.DataFrame:
    """Rates of each subfield and of all papers, also with the same number of authors."""
    table = rates(papers, ["subfield"]).set_index("subfield")
    table["rate_same_authors"] = standardized_rate(
        classified_only(papers, limit), "is_multi", "subfield", ["authors_group"]
    )
    total = rates(papers.assign(subfield=TOTAL), ["subfield"]).set_index("subfield")
    return pd.concat([table, total.assign(rate_same_authors=total["rate"])]).reset_index()


def rates_by_year(papers: pd.DataFrame, limit: int) -> pd.DataFrame:
    """Yearly rates, and what they would be with constant subfields and authors."""
    table = rates(papers, ["publication_year"]).set_index("publication_year")
    table["rate_same_mix"] = standardized_rate(
        classified_only(papers, limit),
        "is_multi",
        "publication_year",
        ["authors_group", "subfield"],
    )
    return table.reset_index()


def rates_by_subfield_year(papers: pd.DataFrame, limit: int) -> pd.DataFrame:
    table = rates(papers, ["subfield", "publication_year"])
    same = [
        standardized_rate(group, "is_multi", "publication_year", ["authors_group"])
        .rename("rate_same_authors")
        .reset_index()
        .assign(subfield=name)
        for name, group in classified_only(papers, limit).groupby("subfield")
    ]
    return table.merge(pd.concat(same), on=["subfield", "publication_year"], how="left")


def rates_by_classified_authors(papers: pd.DataFrame, limit: int) -> pd.DataFrame:
    data = classified_only(papers, limit)
    table = data.groupby("authors_group")["is_multi"].agg(classified="size", rate="mean")
    return table.reset_index()


def rates_by_collaboration(papers: pd.DataFrame, limit: int) -> pd.DataFrame:
    """Link to RQ1: are international papers more often multi-subfield?"""
    table = rates(papers, ["collaboration"]).set_index("collaboration")
    table["rate_same_authors"] = standardized_rate(
        classified_only(papers, limit), "is_multi", "collaboration", ["authors_group"]
    )
    return table.reset_index()


def rates_by_rule(rules: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Rate of each subfield under each rule of classification."""
    parts = []
    for name, papers in rules.items():
        everyone = pd.concat([papers, papers.assign(subfield=TOTAL)])
        table = rates(everyone, ["subfield"])[["subfield", "papers", "classified", "rate"]]
        parts.append(table.assign(rule=name))
    return pd.concat(parts, ignore_index=True)[["rule", "subfield", "papers", "classified", "rate"]]


def partner_subfields(papers: pd.DataFrame, entries: pd.DataFrame) -> pd.DataFrame:
    """For each subfield of the papers, the primary subfields of their authors.

    `share_of_papers`: classified papers with at least one author from the partner.
    `affinity`: among the authors from other subfields, the partner's share
    divided by its share in the whole dataset, both without the authors of the
    paper's own subfield. Above 1, the partner appears more than its size explains.
    """
    chosen = papers.loc[
        papers["subfield_class"].isin([SINGLE, MULTI]), ["publication_id", "subfield"]
    ]
    known = entries.loc[entries["primary_subfield"].notna(), ["publication_id", "primary_subfield"]]
    pairs = chosen.merge(known, on="publication_id").rename(columns={"primary_subfield": "partner"})
    once = pairs.drop_duplicates(["publication_id", "partner"])
    table = once.groupby(["subfield", "partner"]).size().rename("papers").reset_index()
    table["share_of_papers"] = table["papers"] / table["subfield"].map(
        chosen["subfield"].value_counts()
    )

    authors = pairs.groupby(["subfield", "partner"]).size()
    overall = pairs["partner"].value_counts()
    visitors = table["subfield"] != table["partner"]
    affinity = []
    for row in table[visitors].itertuples():
        outside = authors[row.subfield].drop(row.subfield, errors="ignore")
        expected = overall[row.partner] / (overall.sum() - overall.get(row.subfield, 0))
        affinity.append(outside[row.partner] / outside.sum() / expected)
    table.loc[visitors, "affinity"] = affinity
    return table.sort_values(["subfield", "papers"], ascending=[True, False], ignore_index=True)


def authors_across_subfields(
    authors: pd.DataFrame, entries: pd.DataFrame, subfield_of: pd.Series, minimum: int
) -> pd.DataFrame:
    """Authors who publish outside their primary subfield, and where."""
    chosen = authors[(authors["publications"] >= minimum) & authors["primary_subfield"].notna()]
    data = chosen.assign(
        crosses=chosen["subfields"] > 1,
        outside=1 - chosen["publications_in_primary"] / chosen["publications"],
    )
    table = data.groupby("primary_subfield").agg(
        authors=("author_id", "size"),
        crossing=("crosses", "sum"),
        median_publications=("publications", "median"),
        share_outside=("outside", "mean"),
    )
    total = {
        "authors": len(data),
        "crossing": data["crosses"].sum(),
        "median_publications": data["publications"].median(),
        "share_outside": data["outside"].mean(),
    }
    table.loc[TOTAL] = total
    table = table.astype({"authors": int, "crossing": int})
    table.insert(2, "share_crossing", table["crossing"] / table["authors"])

    # In which other subfields do they publish? Each author counts once in each.
    places = entries[["author_id"]].assign(subfield=entries["publication_id"].map(subfield_of))
    places = places.dropna().drop_duplicates()
    places = places.merge(chosen[["author_id", "primary_subfield"]], on="author_id")
    places = places[places["subfield"] != places["primary_subfield"]]
    order = places.groupby("primary_subfield")["subfield"].value_counts()
    for position, name in enumerate(["second", "third"]):
        ranked = {s: order[s].index[position] for s in order.index.get_level_values(0).unique()}
        counts = {s: order[s].iloc[position] for s in ranked}
        table[name] = pd.Series(ranked)
        table[f"share_{name}"] = pd.Series(counts) / table["authors"]
    return table.reset_index()


def team_size(papers: pd.DataFrame, mean_limit: int, large: int) -> pd.DataFrame:
    """Authors per paper. The mean leaves out the few papers above `mean_limit`."""
    everyone = pd.concat([papers, papers.assign(subfield=TOTAL)])
    everyone = everyone.assign(
        usual=everyone["authors_count"].where(everyone["authors_count"] <= mean_limit),
        alone=everyone["authors_count"].eq(1),
        large=everyone["authors_count"].ge(large),
        huge=everyone["authors_count"].gt(mean_limit),
    )
    return (
        everyone.groupby("subfield")
        .agg(
            papers=("authors_count", "size"),
            mean=("usual", "mean"),
            mean_all=("authors_count", "mean"),
            median=("authors_count", "median"),
            share_single_author=("alone", "mean"),
            share_large_team=("large", "mean"),
            papers_above_limit=("huge", "sum"),
            maximum=("authors_count", "max"),
        )
        .reset_index()
    )


def audit(papers: pd.DataFrame, tables: dict[str, pd.DataFrame], choices: dict) -> Audit:
    result = Audit()
    subfields = tables["rates_by_subfield"]
    total = subfields[subfields["subfield"] == TOTAL].iloc[0]
    result.equal("Papers in the total row", len(papers), int(total["papers"]))
    for name, table in {
        "subfields": subfields[subfields["subfield"] != TOTAL],
        "years": tables["rates_by_year"],
        "subfields and years": tables["rates_by_subfield_year"],
        "collaboration classes": tables["rates_by_collaboration"],
    }.items():
        result.equal(f"Papers added over {name}", len(papers), int(table["papers"].sum()))
        result.equal(
            f"Multi-subfield papers added over {name}", int(total[MULTI]), int(table[MULTI].sum())
        )
        added = table[[f"share_{c}" for c in SUBFIELD_CLASSES]].sum(axis=1)
        result.none(f"Classes that do not add up to 100%, over {name}",
                    table.index[(added - 1).abs() > 1e-9].tolist())  # fmt: skip
        inside = table["rate"].between(table["low"], table["high"]) | table["classified"].eq(0)
        result.none(f"Rates outside their interval, over {name}", table.index[~inside].tolist())
    result.equal(
        "Single-author papers", int(papers["authors_count"].eq(1).sum()), int(total[ALONE])
    )
    few = papers["subfield_class"].isin([SINGLE, MULTI]) & (papers["classified_authors"] < 2)
    result.none("Classified papers with fewer than two classified authors", few[few].index.tolist())

    partners = tables["partner_subfields"]
    own = partners[partners["subfield"] == partners["partner"]]
    result.equal("Subfields in the partner table", 11, len(own))
    # Every classified paper has one partner row per distinct subfield, so
    # multi-subfield papers have at least two and single-subfield papers one.
    least = int(total[SINGLE] + 2 * total[MULTI])
    pairs = int(partners["papers"].sum())
    result.none("Fewer partner rows than the classes require", [pairs] if pairs < least else [])

    across = tables["authors_across_subfields"]
    groups = across[across["primary_subfield"] != TOTAL]
    everyone = across[across["primary_subfield"] == TOTAL].iloc[0]
    result.equal(
        "Authors added over subfields", int(everyone["authors"]), int(groups["authors"].sum())
    )
    result.none("Third subfield more frequent than the second",
                groups.index[groups["share_third"] > groups["share_second"]].tolist())  # fmt: skip
    teams = tables["team_size"].set_index("subfield")
    result.equal("Papers in the team size table", len(papers), int(teams.loc[TOTAL, "papers"]))
    result.equal(
        "Papers above the limit of the mean",
        int(papers["authors_count"].gt(choices["team_mean_limit"]).sum()),
        int(teams.drop(index=TOTAL)["papers_above_limit"].sum()),
    )
    return result


def main() -> int:
    settings, choices = load_settings(), load_analysis_choices()
    folder, limit = settings.processed_dir, choices["classified_authors_limit"]
    raw = pd.read_parquet(folder / "publications.parquet")
    entries = pd.read_parquet(folder / "author_subfields.parquet")
    authors = pd.read_parquet(folder / "authors.parquet")
    papers = classify(raw, entries)
    subfield_of = raw.set_index("publication_id")["subfield"]

    rules = {"Main": papers} | alternative_rules(raw, entries)
    tables = {
        "rates_by_subfield": rates_by_subfield(papers, limit),
        "rates_by_year": rates_by_year(papers, limit),
        "rates_by_subfield_year": rates_by_subfield_year(papers, limit),
        "rates_by_classified_authors": rates_by_classified_authors(papers, limit),
        "rates_by_collaboration": rates_by_collaboration(papers, limit),
        "rates_by_rule": rates_by_rule(rules),
        "partner_subfields": partner_subfields(papers, entries),
        "authors_across_subfields": authors_across_subfields(
            authors, entries, subfield_of, choices["author_minimum_publications"]
        ),
        "team_size": team_size(raw, choices["team_mean_limit"], choices["large_team"]),
    }
    result = audit(papers, tables, choices)

    several = papers[papers["authors_count"] > 1]
    unknown = several["subfield_class"].eq(UNKNOWN)
    result.note("Papers with two or more authors", len(several))
    result.note("Of them, unknown", f"{unknown.sum():,} ({unknown.mean():.1%})")
    for name, column in {
        "in English": several["language"].eq("en"),
        "international": several["collaboration"].eq("international"),
    }.items():
        result.note(
            f"Papers {name}, among unknown and among classified",
            f"{column[unknown].mean():.1%}; {column[~unknown].mean():.1%}",
        )
    size = several["authors_count"].clip(upper=choices["team_mean_limit"])
    result.note(
        "Mean authors, unknown and classified",
        f"{size[unknown].mean():.2f}; {size[~unknown].mean():.2f}",
    )
    complete = papers["classified_authors"].eq(papers["authors_count"])
    classified = papers["subfield_class"].isin([SINGLE, MULTI])
    result.note(
        "Classified papers with all authors classified", f"{complete[classified].mean():.1%}"
    )
    by_rule = tables["rates_by_rule"].query("subfield != @TOTAL")
    for rule, group in by_rule.groupby("rule", sort=False):
        names = group.sort_values("rate")["subfield"].tolist()
        result.note(f"Lowest, and three highest: {rule}", f"{names[0]}; {', '.join(names[:-4:-1])}")

    def percent(table: pd.DataFrame, first: list[str], shares: list[str]) -> str:
        rows = [
            (*[str(r[c]) if c.endswith("year") else r[c] for c in first],
             *[100 * r[c] for c in shares])
            for r in table.to_dict("records")
        ]  # fmt: skip
        return markdown_table(rows, [*first, *[f"{c} (%)" for c in shares]])

    classes = [f"share_{c}" for c in SUBFIELD_CLASSES]
    ordered = tables["rates_by_subfield"].sort_values("rate", ascending=False)
    partners = tables["partner_subfields"].pivot(index="subfield", columns="partner")
    wide = 100 * partners["share_of_papers"].fillna(0)
    affinity = partners["affinity"]
    rules_wide = tables["rates_by_rule"].pivot(index="subfield", columns="rule", values="rate")
    rules_wide = 100 * rules_wide[list(rules)]

    def matrix(table: pd.DataFrame) -> str:
        rows = [
            (name, *map(float, values))
            for name, values in zip(table.index, table.to_numpy(), strict=True)
        ]
        return markdown_table(rows, [table.index.name, *table.columns])

    sections = [
        "## Rates by subfield",
        percent(ordered, ["subfield", "papers", "classified"],
                ["rate", "low", "high", "rate_same_authors", *classes]),
        "## Rates by year",
        percent(tables["rates_by_year"], ["publication_year", "papers", "classified"],
                ["rate", "low", "high", "rate_same_mix", *classes]),
        "## Rates by number of classified authors",
        percent(tables["rates_by_classified_authors"], ["authors_group", "classified"], ["rate"]),
        "## Rates by collaboration type (link to RQ1)",
        percent(tables["rates_by_collaboration"], ["collaboration", "papers", "classified"],
                ["rate", "low", "high", "rate_same_authors"]),
        "## Rates under other rules (%)",
        matrix(rules_wide),
        "## Partner subfields: share of the classified papers (%)",
        "Rows: subfield of the paper. Columns: primary subfield of at least one author.",
        matrix(wide),
        "## Partner subfields: affinity",
        "Above 1, the partner appears more than its size explains.",
        matrix(affinity),
        "## Authors who publish in more than one subfield",
        f"Authors with at least {choices['author_minimum_publications']} papers.",
        percent(tables["authors_across_subfields"].sort_values("share_crossing", ascending=False)
                .fillna({"second": "", "third": ""}),
                ["primary_subfield", "authors", "median_publications", "second", "third"],
                ["share_crossing", "share_outside", "share_second", "share_third"]),
        "## Team size",
        percent(tables["team_size"].sort_values("mean", ascending=False),
                ["subfield", "papers", "mean", "mean_all", "median", "maximum",
                 "papers_above_limit"],
                ["share_single_author", "share_large_team"]),
    ]  # fmt: skip
    result.write_report(
        settings.analysis_report_dir / "rq2_subfield_collaboration.md",
        "RQ2: collaboration between subfields",
        f"Generated by `src/transform/06_subfield_collaboration.py` for collection "
        f"`{settings.collection_id}`.",
        "\n\n".join(sections),
    )
    return save_results(result, tables, settings.results_dir("rq2"))


if __name__ == "__main__":
    sys.exit(main())
