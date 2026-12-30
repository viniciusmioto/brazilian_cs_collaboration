"""Write the paper's LaTeX tables from the result files.

Tables are never typed by hand: in the earlier study, 31 cells of one table did
not match its source file.

Feeds
    Study Design: table of records kept after each cleaning rule.
    Global Landscape: table of the 15 countries with most publications.
    RQ1: international papers by subfield; citation indicators.

Input
    data/interim/<collection>/country_summaries/   (extract/01)
    results/cleaning/<collection>/record_flow.csv  (transform/01)
    results/rq1/<collection>/*.csv                 (transform/02 and 03)

Output
    results/tables/<collection>/country_ranking.tex
    results/tables/<collection>/record_flow.tex
    results/tables/<collection>/international_by_subfield.tex
    results/tables/<collection>/citations_by_subfield.tex

Usage
    uv run python src/load/01_make_paper_tables.py
    uv run python src/load/01_make_paper_tables.py --copy-to ../JBCS_Paper/tables
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import pandas as pd

from common.labels import SUBFIELDS
from common.settings import ROOT, load_settings

RULE_NAMES = {
    "R1. Same OpenAlex ID": "Repeated OpenAlex ID",
    "R2. Same DOI": "Repeated DOI",
    "R3. Second record of the same paper": "Second record of a paper",
    "R4. Not a research paper": "Not a research paper",
}


def country_ranking(folder: Path, size: int = 15) -> pd.DataFrame:
    """The largest countries, followed by the world."""
    totals = pd.read_parquet(folder / "country_totals.parquet").set_index("country_code")
    world = totals.loc[["WORLD"]]
    top = totals.drop(index="WORLD").nlargest(size, "publications")
    table = pd.concat([top, world])
    table["ratio"] = table["citations"] / table["publications"]

    # Mean of the yearly FWCI means, weighted by the publications of each year.
    fwci = pd.read_parquet(folder / "country_year_fwci.parquet")
    weighted = (fwci["mean_fwci"] * fwci["publications"]).groupby(fwci["country_code"]).sum()
    table["fwci"] = weighted / fwci.groupby("country_code")["publications"].sum()

    per_work = pd.read_parquet(folder / "country_countries_per_work.parquet")
    foreign = per_work[per_work["countries_per_work"] >= 2]
    table["international"] = (
        100 * foreign.groupby("country_code")["publications"].sum() / table["publications"]
    )
    if table.isna().any().any():
        raise ValueError("A country in the table has a missing value.")
    return table.reset_index()


def ranking_rows(table: pd.DataFrame) -> list[str]:
    rows = []
    for position, row in enumerate(table.itertuples(), start=1):
        numbers = (
            f"{row.publications:,} & {row.international:.1f} & {row.citations:,}"
            f" & {row.ratio:.2f} & {row.fwci:.2f} \\\\"
        )
        if row.country_code == "WORLD":
            rows += [r"\midrule", rf" & \multicolumn{{2}}{{l}}{{World}} & {numbers}"]
            continue
        flag = rf"\countryflag{{{row.country_code}}} {row.country}"
        rows.append(f"{position} & {row.country_code} & {flag} & {numbers}")
    return rows


def flow_rows(flow: pd.DataFrame) -> list[str]:
    rows = [f"Records collected & & {flow['before'].iloc[0]:,} \\\\"]
    for row in flow.itertuples():
        rows.append(f"{RULE_NAMES[row.step]} & {row.removed:,} & {row.after:,} \\\\")
    total = flow["removed"].sum()
    return [
        *rows,
        r"\midrule",
        rf"\textbf{{Clean dataset}} & \textbf{{{total:,}}} & "
        rf"\textbf{{{flow['after'].iloc[-1]:,}}} \\",
    ]


def label(name: str) -> str:
    """Short name of a subfield, ready for LaTeX."""
    return SUBFIELDS.get(name, name).replace("&", r"\&")


def bold(cells: list[str]) -> str:
    return " & ".join(rf"\textbf{{{cell}}}" for cell in cells) + r" \\"


def international_rows(rates: pd.DataFrame) -> list[str]:
    """Subfields from the most to the least international, then the total."""

    def cells(row) -> list[str]:
        return [
            label(row.subfield),
            f"{row.papers:,}",
            f"{100 * row.share_international:.1f}",
            f"{100 * row.low:.1f}--{100 * row.high:.1f}",
            f"{100 * row.share_domestic:.1f}",
            f"{100 * row.share_unknown:.1f}",
        ]

    ordered = rates.sort_values("share_international", ascending=False)
    groups, total = ordered[ordered["subfield"] != "Total"], ordered[ordered["subfield"] == "Total"]
    rows = [" & ".join(cells(row)) + r" \\" for row in groups.itertuples()]
    return [*rows, r"\midrule", bold(cells(next(total.itertuples())))]


def citation_rows(groups: pd.DataFrame) -> list[str]:
    """Domestic and international indicators side by side."""

    def cells(name: str, rows: pd.DataFrame) -> list[str]:
        by_class = rows.set_index("collaboration")
        values = [label(name)]
        for collaboration in ("domestic", "international"):
            row = by_class.loc[collaboration]
            values += [
                f"{row['papers']:,}",
                f"{row['median_fwci']:.2f}",
                f"{row['mean_fwci']:.2f}",
                f"{100 * row['share_top_10']:.1f}",
                f"{100 * row['share_never_cited']:.1f}",
            ]
        higher = by_class.loc["international", "probability_international_higher"]
        return [*values, f"{higher:.2f}"]

    def section(grouping: str, names: list[str]) -> list[str]:
        rows = groups[groups["grouping"] == grouping]
        return [" & ".join(cells(n, rows[rows["group"] == n])) + r" \\" for n in names]

    international = groups[groups["collaboration"] == "international"]
    subfields = international[international["grouping"] == "subfield"]
    subfields = subfields.sort_values("mean_fwci", ascending=False)["group"].tolist()
    return [
        *section("subfield", subfields),
        r"\midrule",
        *section("language_group", ["English", "Portuguese"]),
        r"\midrule",
        bold(cells("Total", groups[groups["grouping"] == "all"])),
    ]


def tabular(columns: str, header: str, rows: list[str], source: str) -> str:
    """A complete tabular. The caption and label stay in the paper."""
    return "\n".join(
        [
            f"% Generated by src/load/01_make_paper_tables.py from {source}. Do not edit.",
            rf"\begin{{tabular}}{{{columns}}}",
            r"\toprule",
            header,
            r"\midrule",
            *rows,
            r"\bottomrule",
            r"\end{tabular}",
            "",
        ]
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--copy-to", type=Path, help="also copy the tables to this folder")
    arguments = parser.parse_args()

    settings = load_settings()
    rq1 = settings.results_dir("rq1")
    source = f"collection {settings.collection_id}"
    ranking = country_ranking(settings.interim_dir / "country_summaries")
    flow = pd.read_csv(ROOT / "results" / "cleaning" / settings.collection_id / "record_flow.csv")
    tables = {
        "country_ranking": tabular(
            "@{}rclrrrrr@{}",
            r"& \textbf{Id.} & \textbf{Country} & \textbf{Pub.} & \textbf{Int. (\%)} & "
            r"\textbf{Citations} & \textbf{Ratio} & \textbf{FWCI} \\",
            ranking_rows(ranking),
            source,
        ),
        "record_flow": tabular(
            "@{}lrr@{}",
            r"\textbf{Step} & \textbf{Removed} & \textbf{Remaining} \\",
            flow_rows(flow),
            source,
        ),
        "international_by_subfield": tabular(
            "@{}lrrcrr@{}",
            r"\textbf{Subfield} & \textbf{Pub.} & \textbf{Int. (\%)} & \textbf{95\% CI} & "
            r"\textbf{Dom. (\%)} & \textbf{Unk. (\%)} \\",
            international_rows(pd.read_csv(rq1 / "rates_by_subfield.csv")),
            source,
        ),
        "citations_by_subfield": tabular(
            "@{}lrrrrrrrrrrr@{}",
            r"& \multicolumn{5}{c}{\textbf{Domestic}} & \multicolumn{5}{c}{\textbf{International}} "
            r"& \textbf{Int.} \\"
            "\n"
            r"\cmidrule(lr){2-6} \cmidrule(lr){7-11}"
            "\n"
            r"\textbf{Group}"
            + r" & \textbf{Pub.} & \textbf{Median} & \textbf{Mean} & \textbf{Top 10\%} & "
            r"\textbf{Uncited}" * 2 + r" & \textbf{higher} \\",
            citation_rows(pd.read_csv(rq1 / "citations_by_group.csv")),
            source,
        ),
    }

    folder = ROOT / "results" / "tables" / settings.collection_id
    folder.mkdir(parents=True, exist_ok=True)
    for name, content in tables.items():
        path = folder / f"{name}.tex"
        path.write_text(content, encoding="utf-8")
        print(f"Saved {path.relative_to(ROOT)}")
        if arguments.copy_to:
            arguments.copy_to.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, arguments.copy_to)
            print(f"  copied to {arguments.copy_to}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
