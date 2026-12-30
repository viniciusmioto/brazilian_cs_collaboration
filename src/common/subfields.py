"""Single and multi-subfield papers, from the primary subfields of their authors."""

from __future__ import annotations

import pandas as pd

MULTI, SINGLE = "multi_subfield", "single_subfield"
ALONE, UNKNOWN = "single_author", "unknown"
SUBFIELD_CLASSES = [MULTI, SINGLE, ALONE, UNKNOWN]


def classify(papers: pd.DataFrame, entries: pd.DataFrame, everyone: bool = False) -> pd.DataFrame:
    """Add `subfield_class` and `classified_authors` to the papers.

    `entries` has one row per author of a paper, with the author's
    `primary_subfield` (empty when unknown). Two classified authors are needed:
    with one, there is nobody to compare. With `everyone`, papers that have any
    unknown author are unknown too.
    """
    known = entries[entries["primary_subfield"].notna()]
    groups = known.groupby("publication_id")["primary_subfield"]
    authors = papers["publication_id"].map(groups.size()).fillna(0).astype(int)
    subfields = papers["publication_id"].map(groups.nunique()).fillna(0).astype(int)
    alone = papers["authors_count"] == 1
    enough = (authors >= 2) & ~alone
    if everyone:
        enough &= authors == papers["authors_count"]
    result = pd.Series(UNKNOWN, index=papers.index)
    result[alone] = ALONE
    result[enough & (subfields == 1)] = SINGLE
    result[enough & (subfields >= 2)] = MULTI
    return papers.assign(subfield_class=result, classified_authors=authors)


def alternative_rules(papers: pd.DataFrame, entries: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """The papers classified by other reasonable rules, to test the main one."""
    primary = entries["primary_subfield"]
    vision, ai = "Computer Vision and Pattern Recognition", "Artificial Intelligence"
    return {
        "At least two other publications": classify(
            papers, entries.assign(primary_subfield=primary.where(entries["others"] >= 2))
        ),
        "All authors classified": classify(papers, entries, everyone=True),
        "Ties solved by the most recent year": classify(
            papers, entries.assign(primary_subfield=entries["primary_subfield_by_year"])
        ),
        "AI and Vision as one subfield": classify(
            papers, entries.assign(primary_subfield=primary.replace(vision, ai))
        ),
    }
