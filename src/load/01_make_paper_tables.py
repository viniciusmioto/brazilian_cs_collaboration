"""Write the paper's LaTeX tables from the result files.

Tables are never typed by hand: in the earlier study, 31 cells of one table did
not match its source file.

Feeds
    Study Design: table of records kept after each cleaning rule.
    Global Landscape: table of the 15 countries with most publications.
    RQ1: international papers by subfield; citation indicators.
    RQ2: single and multi-subfield papers; citation indicators; authors who
    publish in more than one subfield; team size.

Input
    data/interim/<collection>/country_summaries/   (extract/01)
    results/cleaning/<collection>/record_flow.csv  (transform/01)
    results/rq1/<collection>/*.csv                 (transform/02, 03 and 04)
    results/rq2/<collection>/*.csv                 (transform/06 and 07)

Output
    results/tables/<collection>/country_ranking.tex
    results/tables/<collection>/record_flow.tex
    results/tables/<collection>/international_by_subfield.tex
    results/tables/<collection>/citations_by_subfield.tex
    results/tables/<collection>/subfield_rates.tex
    results/tables/<collection>/subfield_citations.tex
    results/tables/<collection>/authors_across_subfields.tex
    results/tables/<collection>/team_size.tex

Usage
    uv run python src/load/01_make_paper_tables.py
    uv run python src/load/01_make_paper_tables.py --copy-to ../JBCS_Paper/tables
"""

from __future__ import annotations

import argparse
import shutil
import sys
from collections.abc import Callable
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
    languages = pd.read_parquet(folder / "country_language.parquet")
    english = languages[languages["language_code"] == "en"].set_index("country_code")
    table["english"] = 100 * english["publications"] / table["publications"]
    if table.isna().any().any():
        raise ValueError("A country in the table has a missing value.")
    return table.reset_index()


def ranking_rows(table: pd.DataFrame) -> list[str]:
    rows = []
    for position, row in enumerate(table.itertuples(), start=1):
        numbers = (
            f"{row.publications:,} & {row.international:.1f} & {row.english:.1f}"
            f" & {row.citations:,}"
            f" & {row.ratio:.2f} & {row.fwci:.2f} \\\\"
        )
        if row.country_code == "WORLD":
            rows += [r"\midrule", rf" & \multicolumn{{2}}{{l}}{{World}} & {numbers}"]
            continue
        flag = rf"\countryflag{{{row.country_code}}} {row.country}"
        rows.append(f"{position} & {row.country_code} & {flag} & {numbers}")
    return rows


def analysis_rows(used: dict[str, int]) -> list[str]:
    """Records used in each analysis, for the second part of the flow table."""
    uses = {
        "Country comparison (Section~\\ref{sec:global_landscape})": used["collected"],
        "International rates (Sections~\\ref{sec:rq1_rates}--\\ref{sec:rq1_trends})": used["clean"],
        "International citations, until 2024 (Section~\\ref{sec:rq1_citations})": used["rq1"],
        "Former ties, from 2020 (Section~\\ref{sec:rq1_ties})": used["ties"],
        "Multi-subfield rates (Sections~\\ref{sec:rq2_rates}--\\ref{sec:rq2_trends})": used[
            "rates"
        ],
        "Multi-subfield citations, until 2024 (Section~\\ref{sec:rq2_citations})": used["rq2"],
        "Team size (Section~\\ref{sec:rq2_teams})": used["clean"],
    }
    header = r"\textbf{Records used in each analysis} & & \\"
    return [
        r"\midrule",
        header,
        r"\midrule",
        *[f"{name} & & {n:,} \\\\" for name, n in uses.items()],
    ]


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


def international_cells(row) -> list[str]:
    return [
        label(row.subfield),
        f"{row.papers:,}",
        f"{100 * row.share_international:.1f}",
        f"{100 * row.share_domestic:.1f}",
        f"{100 * row.share_unknown:.1f}",
        f"{100 * row.share_english:.1f}",
        f"{100 * row.share_international_in_english:.1f}",
    ]


def citation_rows(groups: pd.DataFrame, column: str, first: str, second: str) -> list[str]:
    """Indicators of two classes side by side, `second` on the left."""

    def cells(name: str, rows: pd.DataFrame) -> list[str]:
        by_class = rows.set_index(column)
        values = [label(name)]
        for collaboration in (second, first):
            row = by_class.loc[collaboration]
            values += [
                f"{row['papers']:,}",
                f"{row['median_fwci']:.2f}",
                f"{row['mean_fwci']:.2f}",
                f"{100 * row['share_top_10']:.1f}",
                f"{100 * row['share_never_cited']:.1f}",
            ]
        higher = by_class.loc[first, f"probability_{first}_higher"]
        return [*values, f"{higher:.2f}"]

    def section(grouping: str, names: list[str]) -> list[str]:
        rows = groups[groups["grouping"] == grouping]
        return [" & ".join(cells(n, rows[rows["group"] == n])) + r" \\" for n in names]

    leading = groups[groups[column] == first]
    subfields = leading[leading["grouping"] == "subfield"]
    subfields = subfields.sort_values("mean_fwci", ascending=False)["group"].tolist()
    return [
        *section("subfield", subfields),
        r"\midrule",
        *section("language_group", ["English", "Portuguese"]),
        r"\midrule",
        bold(cells("Total", groups[groups["grouping"] == "all"])),
    ]


def citation_header(second: str, first: str, last: str) -> str:
    return (
        rf"& \multicolumn{{5}}{{c}}{{\textbf{{{second}}}}} "
        rf"& \multicolumn{{5}}{{c}}{{\textbf{{{first}}}}} & \textbf{{{last}}} \\"
        "\n"
        r"\cmidrule(lr){2-6} \cmidrule(lr){7-11}"
        "\n"
        r"\textbf{Group}"
        + r" & \textbf{Pub.} & \textbf{Med.} & \textbf{Mean} & \textbf{Top 10\%} & "
        r"\textbf{\%(=0)}" * 2 + r" & \textbf{higher} \\"
    )


def ordered_rows(table: pd.DataFrame, by: str, name: str, cells: Callable) -> list[str]:
    """Subfields from the highest to the lowest value of `by`, then the total."""
    ordered = table.sort_values(by, ascending=False)
    groups, total = ordered[ordered[name] != "Total"], ordered[ordered[name] == "Total"]
    rows = [" & ".join(cells(row)) + r" \\" for row in groups.itertuples()]
    return [*rows, r"\midrule", bold(cells(next(total.itertuples())))]


def compared(groups: pd.DataFrame, column: str, classes: list[str]) -> int:
    """Papers that enter a citation comparison."""
    everyone = groups[groups["grouping"] == "all"].set_index(column)["papers"]
    return int(everyone[classes].sum())


def subfield_rate_cells(row) -> list[str]:
    return [
        label(row.subfield),
        f"{row.papers:,}",
        f"{100 * row.share_multi_subfield:.1f}",
        f"{100 * row.share_single_subfield:.1f}",
        f"{100 * row.share_single_author:.1f}",
        f"{100 * row.share_unknown:.1f}",
        f"{100 * row.rate:.1f}",
        f"{100 * row.low:.1f}--{100 * row.high:.1f}",
    ]


def author_cells(row) -> list[str]:
    places = [label(name) if isinstance(name, str) else "--" for name in (row.second, row.third)]
    return [
        label(row.primary_subfield),
        f"{row.authors:,}",
        f"{100 * row.share_crossing:.1f}",
        f"{100 * row.share_outside:.1f}",
        *places,
    ]


def team_cells(row) -> list[str]:
    return [
        label(row.subfield),
        f"{row.mean:.2f}",
        f"{row.median:.0f}",
        f"{100 * row.share_single_author:.1f}",
        f"{100 * row.share_large_team:.1f}",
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
    rq1, rq2 = settings.results_dir("rq1"), settings.results_dir("rq2")
    source = f"collection {settings.collection_id}"
    ranking = country_ranking(settings.interim_dir / "country_summaries")
    flow = pd.read_csv(ROOT / "results" / "cleaning" / settings.collection_id / "record_flow.csv")
    citations = pd.read_csv(rq1 / "citations_by_group.csv")
    subfield_citations = pd.read_csv(rq2 / "citations_by_group.csv")
    subfield_rates = pd.read_csv(rq2 / "rates_by_subfield.csv")
    totals = subfield_rates.set_index("subfield").loc["Total"]
    used = {
        "collected": int(flow["before"].iloc[0]),
        "clean": int(flow["after"].iloc[-1]),
        "rq1": compared(citations, "collaboration", ["domestic", "international"]),
        "ties": int(pd.read_csv(rq1 / "former_ties_by_rule.csv")["papers"].iloc[0]),
        "rates": int(totals["classified"]),
        "rq2": compared(
            subfield_citations, "subfield_class", ["single_subfield", "multi_subfield"]
        ),
    }
    tables = {
        "country_ranking": tabular(
            "@{}rclrrrrrr@{}",
            r"& \textbf{Id.} & \textbf{Country} & \textbf{Pub.} & \textbf{Int. (\%)} & "
            r"\textbf{Eng. (\%)} & \textbf{Citations} & \textbf{Ratio} & \textbf{FWCI} \\",
            ranking_rows(ranking),
            source,
        ),
        "record_flow": tabular(
            "@{}lrr@{}",
            r"\textbf{Step} & \textbf{Removed} & \textbf{Remaining} \\",
            [*flow_rows(flow), *analysis_rows(used)],
            source,
        ),
        "international_by_subfield": tabular(
            "@{}lrrrrrr@{}",
            r"\textbf{Subfield} & \textbf{Pub.} & \textbf{Int.} & \textbf{Dom.} & \textbf{Unk.} & "
            r"\textbf{Eng.} & \textbf{Int. in Eng.} \\",
            ordered_rows(
                pd.read_csv(rq1 / "rates_by_subfield.csv"),
                "share_international",
                "subfield",
                international_cells,
            ),
            source,
        ),
        "citations_by_subfield": tabular(
            "@{}lrrrrrrrrrrr@{}",
            citation_header("Domestic", "International", "Int."),
            citation_rows(citations, "collaboration", "international", "domestic"),
            source,
        ),
        "subfield_rates": tabular(
            "@{}lrrrrrrc@{}",
            r"\textbf{Subfield} & \textbf{Pub.} & \textbf{Multi} & \textbf{Single} & "
            r"\textbf{Alone} & \textbf{Unk.} & \textbf{Rate} & \textbf{95\% CI} \\",
            ordered_rows(subfield_rates, "rate", "subfield", subfield_rate_cells),
            source,
        ),
        "subfield_citations": tabular(
            "@{}lrrrrrrrrrrr@{}",
            citation_header("Single-subfield", "Multi-subfield", "Multi"),
            citation_rows(
                subfield_citations, "subfield_class", "multi_subfield", "single_subfield"
            ),
            source,
        ),
        "authors_across_subfields": tabular(
            "@{}lrrrll@{}",
            r"\textbf{Primary Subfield} & \textbf{Authors} & \textbf{Cross \%} & "
            r"\textbf{Out \%} & \textbf{2nd Subfield} & \textbf{3rd Subfield} \\",
            ordered_rows(
                pd.read_csv(rq2 / "authors_across_subfields.csv"),
                "share_crossing",
                "primary_subfield",
                author_cells,
            ),
            source,
        ),
        "team_size": tabular(
            "@{}lrrrr@{}",
            r"\textbf{Subfield} & \textbf{Mean} & \textbf{Median} & \textbf{\%Single} & "
            r"\textbf{\%Large} \\",
            ordered_rows(pd.read_csv(rq2 / "team_size.csv"), "mean", "subfield", team_cells),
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
