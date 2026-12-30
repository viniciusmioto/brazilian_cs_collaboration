"""Find the primary subfield of each author.

Feeds
    RQ2: single and multi-subfield papers, and authors who publish outside
    their primary subfield. RQ3: subfield of each author in the networks.

Decisions
    - The primary subfield is the most frequent one in the author's papers.
    - To classify a paper, the primary subfield of its authors comes from their
      *other* papers. Most authors have a single paper: with that paper
      included, they would always match it, and it would always look like a
      collaboration inside one subfield.
    - An author without other papers, or with a tie, has no primary subfield
      (empty value). Citations never solve a tie, because we compare citations
      later. The version that uses the most recent year is only a check.
    - Authors without an OpenAlex ID cannot be followed: always empty.
    - Only papers of this dataset are used: computer science, 2015-2026, with a
      Brazilian affiliation.

Input
    data/processed/<collection>/publications.parquet, authorships.parquet

Output
    data/processed/<collection>/author_subfields.parquet  one row per author of a paper
    data/processed/<collection>/authors.parquet           one row per author
    results/rq2/<collection>/authors_by_publications.csv
    results/rq2/<collection>/primary_subfield_test.csv
    docs/analysis_reports/<collection>/rq2_author_subfields.md

Usage
    uv run python src/transform/05_author_subfields.py
"""

from __future__ import annotations

import sys
from collections import Counter

import numpy as np
import pandas as pd

from common.checks import Audit, markdown_table, save_results
from common.settings import load_settings


def link(papers: pd.DataFrame, authorships: pd.DataFrame) -> pd.DataFrame:
    """One row per author of a paper, with the subfield and year of the paper."""
    columns = ["publication_id", "author_order", "author_id"]
    return authorships[columns].merge(
        papers[["publication_id", "subfield", "publication_year"]], on="publication_id"
    )


def subfield_counts(entries: pd.DataFrame) -> pd.DataFrame:
    """Papers of each author (rows) in each subfield (columns)."""
    known = entries[entries["author_id"].notna()]
    return known.groupby(["author_id", "subfield"]).size().unstack(fill_value=0)


def most_frequent(counts: np.ndarray, names: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Most frequent subfield of each row, empty when there is none or a tie; and the ties."""
    highest = counts.max(axis=1)
    winners = (counts == highest[:, None]).sum(axis=1)
    tied = (winners > 1) & (highest > 0)
    primary = names[counts.argmax(axis=1)].astype(object)
    primary[(winners > 1) | (highest == 0)] = None
    return primary, tied


def recent_winner(papers: list[tuple[str, int]]) -> str | None:
    """Most frequent subfield of (subfield, year) pairs; the most recent one if tied."""
    counts = Counter(subfield for subfield, _ in papers)
    highest = max(counts.values())
    latest = {
        subfield: max(year for other, year in papers if other == subfield)
        for subfield, count in counts.items()
        if count == highest
    }
    winners = [s for s, year in latest.items() if year == max(latest.values())]
    return winners[0] if len(winners) == 1 else None


def primary_from_others(entries: pd.DataFrame, counts: pd.DataFrame) -> pd.DataFrame:
    """Primary subfield of each author of a paper, without looking at that paper."""
    known = entries["author_id"].notna().to_numpy()
    names = counts.columns.to_numpy()
    rows = counts.index.get_indexer(entries.loc[known, "author_id"])
    others = counts.to_numpy()[rows]
    own = counts.columns.get_indexer(entries.loc[known, "subfield"])
    others[np.arange(len(others)), own] -= 1

    result = entries.copy()
    result["others"] = 0
    result["tied"] = False
    result["primary_subfield"] = None
    result.loc[known, "others"] = others.sum(axis=1)
    primary, tied = most_frequent(others, names)
    result.loc[known, "primary_subfield"] = primary
    result.loc[known, "tied"] = tied

    # Only for a check: ties solved by the most recent year.
    by_year = result["primary_subfield"].copy()
    tied_rows = result[result["tied"]]
    careers = {
        author: list(zip(g["publication_id"], g["subfield"], g["publication_year"], strict=True))
        for author, g in entries[entries["author_id"].isin(tied_rows["author_id"])].groupby(
            "author_id"
        )
    }
    by_year[tied_rows.index] = [
        recent_winner(
            [(s, y) for paper, s, y in careers[row.author_id] if paper != row.publication_id]
        )
        for row in tied_rows.itertuples()
    ]
    return result.assign(primary_subfield_by_year=by_year)


def author_table(counts: pd.DataFrame) -> pd.DataFrame:
    """One row per author, with the primary subfield over all their papers."""
    primary, tied = most_frequent(counts.to_numpy(), counts.columns.to_numpy())
    return pd.DataFrame(
        {
            "author_id": counts.index,
            "publications": counts.sum(axis=1).to_numpy(),
            "subfields": (counts > 0).sum(axis=1).to_numpy(),
            "primary_subfield": primary,
            "publications_in_primary": np.where(tied, 0, counts.max(axis=1)),
            "tied": tied,
        }
    )


def authors_by_publications(authors: pd.DataFrame) -> pd.DataFrame:
    """How many authors have 1, 2, 3, 4 and 5 or more papers, and how many are tied."""
    groups = authors["publications"].clip(upper=5).map(lambda n: f"{n}+" if n == 5 else str(n))
    table = authors.groupby(groups).agg(authors=("author_id", "size"), tied=("tied", "sum"))
    table["share_of_authors"] = table["authors"] / len(authors)
    table["share_tied"] = table["tied"] / table["authors"]
    return table.reset_index()


def prediction_test(entries: pd.DataFrame) -> pd.DataFrame:
    """How often the subfield found in the other papers is the subfield of the paper.

    If primary subfields meant nothing, both would agree only by chance.
    """
    data = entries[entries["primary_subfield"].notna()].copy()
    data["agrees"] = data["primary_subfield"] == data["subfield"]
    groups = data["others"].clip(upper=5).map(lambda n: f"{n}+" if n == 5 else str(n))
    table = data.groupby(groups)["agrees"].agg(entries="size", share_agree="mean").reset_index()
    total = {"others": "Total", "entries": len(data), "share_agree": data["agrees"].mean()}
    table = pd.concat([table, pd.DataFrame([total])], ignore_index=True)
    own = data["subfield"].value_counts(normalize=True)
    found = data["primary_subfield"].value_counts(normalize=True)
    return table.assign(share_by_chance=float((own * found).sum()))


def audit(
    entries: pd.DataFrame, authorships: pd.DataFrame, authors: pd.DataFrame, counts: pd.DataFrame
) -> Audit:
    result = Audit()
    known = entries["author_id"].notna()
    result.equal("Authors of papers", len(authorships), len(entries))
    result.equal("Authors with an ID", entries["author_id"].nunique(), len(authors))
    result.equal("Papers added over authors", int(known.sum()), int(authors["publications"].sum()))
    repeated = entries[known].duplicated(["publication_id", "author_id"])
    result.none("Author listed twice in one paper", repeated[repeated].index.tolist())
    publications = entries["author_id"].map(authors.set_index("author_id")["publications"])
    result.none(
        "Entries whose other papers do not match the author's total",
        entries[known & (entries["others"] != publications - 1)].index.tolist(),
    )
    single = entries["others"].eq(0)
    result.none(
        "Authors without other papers that received a subfield",
        entries[single & entries["primary_subfield"].notna()].index.tolist(),
    )
    empty = known & ~single & entries["primary_subfield"].isna()
    result.equal("Empty for an author with other papers only when tied",
                 int(entries["tied"].sum()), int((empty & entries["tied"]).sum()))  # fmt: skip
    result.equal("Entries empty without a reason", 0, int((empty & ~entries["tied"]).sum()))
    # The subfield must be one where the author really has another paper.
    found = entries[entries["primary_subfield"].notna()]
    rows = counts.index.get_indexer(found["author_id"])
    papers_there = counts.to_numpy()[rows, counts.columns.get_indexer(found["primary_subfield"])]
    papers_there = papers_there - (found["subfield"] == found["primary_subfield"]).to_numpy()
    result.none("Subfields without another paper", found.index[papers_there < 1].tolist())
    return result


def main() -> int:
    settings = load_settings()
    papers = pd.read_parquet(settings.processed_dir / "publications.parquet")
    authorships = pd.read_parquet(settings.processed_dir / "authorships.parquet")

    linked = link(papers, authorships)
    counts = subfield_counts(linked)
    entries = primary_from_others(linked, counts)
    authors = author_table(counts)
    tables = {
        "authors_by_publications": authors_by_publications(authors),
        "primary_subfield_test": prediction_test(entries),
    }
    result = audit(entries, authorships, authors, counts)

    result.note("Authors with an ID", len(authors))
    result.note("Authors with one paper", f"{(authors['publications'] == 1).mean():.1%}")
    result.note("Entries without an author ID", f"{entries['author_id'].isna().mean():.1%}")
    known = entries["author_id"].notna()
    result.note(
        "Entries of authors without other papers", f"{(known & entries['others'].eq(0)).mean():.1%}"
    )
    result.note("Entries with a tie", f"{entries['tied'].mean():.1%}")
    result.note(
        "Entries with a primary subfield", f"{entries['primary_subfield'].notna().mean():.1%}"
    )
    home = authorships.set_index(["publication_id", "author_order"])["countries"]
    where = home.reindex(pd.MultiIndex.from_frame(entries[["publication_id", "author_order"]]))
    for name, chosen in {
        "in Brazil": where.map(lambda c: settings.country in c),
        "only abroad": where.map(lambda c: len(c) > 0 and settings.country not in c),
    }.items():
        share = entries.loc[chosen.to_numpy(), "primary_subfield"].notna().mean()
        result.note(f"Entries with a primary subfield, authors {name}", f"{share:.1%}")

    test = tables["primary_subfield_test"]
    sections = "\n\n".join(
        [
            "## Authors by number of papers",
            markdown_table(
                [
                    (r.publications, r.authors, 100 * r.share_of_authors, 100 * r.share_tied)
                    for r in tables["authors_by_publications"].itertuples()
                ],
                ["papers", "authors", "share of authors (%)", "tied (%)"],
            ),
            "## Does the primary subfield mean something?",
            "How often the subfield found in an author's other papers is the subfield of the "
            "paper that was left out.",
            markdown_table(
                [
                    (r.others, r.entries, 100 * r.share_agree, 100 * r.share_by_chance)
                    for r in test.itertuples()
                ],
                ["other papers", "entries", "agree (%)", "expected by chance (%)"],
            ),
        ]
    )
    result.write_report(
        settings.analysis_report_dir / "rq2_author_subfields.md",
        "RQ2: primary subfield of the authors",
        f"Generated by `src/transform/05_author_subfields.py` for collection "
        f"`{settings.collection_id}`.",
        sections,
    )
    code = save_results(result, tables, settings.results_dir("rq2"))
    if code == 0:
        keep = [
            "publication_id", "author_order", "author_id", "others", "tied",
            "primary_subfield", "primary_subfield_by_year",
        ]  # fmt: skip
        entries[keep].to_parquet(settings.processed_dir / "author_subfields.parquet", index=False)
        authors.to_parquet(settings.processed_dir / "authors.parquet", index=False)
    return code


if __name__ == "__main__":
    sys.exit(main())
