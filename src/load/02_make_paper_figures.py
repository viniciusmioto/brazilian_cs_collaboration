"""Draw the paper's figures from the result files.

Feeds
    Global Landscape: subfield profile of Brazil and three other countries.
    RQ1: trends, partner countries, FWCI distribution, models, former ties.

Decisions
    - Figures have the width of the paper's column or page, so text keeps its size.
    - Two groups are always drawn in the same colours, chosen to be told apart
      by readers with colour blindness. Lines also carry a label or a legend.

Input
    data/interim/<collection>/country_summaries/   (extract/01)
    results/rq1/<collection>/*.csv                 (transform/02, 03 and 04)

Output
    results/figures/<collection>/*.pdf

Usage
    uv run python src/load/02_make_paper_figures.py
    uv run python src/load/02_make_paper_figures.py --copy-to ../JBCS_Paper/img
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("pdf")

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, MaxNLocator

from common.labels import SUBFIELDS
from common.settings import ROOT, load_analysis_choices, load_settings

COLUMN, PAGE = 3.33, 6.92  # inches: widths of the JBCS template
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
INK, SOFT_INK, GRID, SHADE = "#191919", "#666666", "#e4e4e4", "#efefef"
BLUES = LinearSegmentedColormap.from_list("blues", ["#f3f8fe", "#84b9f3", "#257de0", "#0e3d7e"])

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "TeX Gyre Termes", "DejaVu Serif"],
        "font.size": 8,
        "axes.titlesize": 8,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelsize": 8,
        "axes.labelcolor": SOFT_INK,
        "axes.edgecolor": "#b5b5b5",
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "text.color": INK,
        "xtick.color": SOFT_INK,
        "ytick.color": SOFT_INK,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "legend.fontsize": 7,
        "legend.frameon": False,
        "lines.linewidth": 1.5,
        "lines.solid_capstyle": "round",
        "pdf.fonttype": 42,  # keep text as text
        "figure.constrained_layout.use": True,
    }
)


def year_axis(axis) -> None:
    axis.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
    axis.margins(x=0.02)


def percent_axis(axis) -> None:
    axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.0f}%"))


def end_labels(axis, x: float, lines: list[tuple[str, float, str]], gap: float) -> None:
    """Name each line (name, last value, color) at its end, without overlaps."""
    position = None
    for name, value, color in sorted(lines, key=lambda line: line[1]):
        position = value if position is None else max(value, position + gap)
        axis.annotate(
            name, xy=(x, value), xytext=(x + 0.9, position), va="center", fontsize=7,
            annotation_clip=False,
            arrowprops={"arrowstyle": "-", "color": color, "shrinkA": 1, "shrinkB": 1},
        )  # fmt: skip


def subfield_profile(shares: pd.DataFrame, countries: dict[str, str]) -> Figure:
    """One panel per subfield, so that Brazil is compared with the others directly."""
    subfields = shares.loc[shares["country_code"] == "BR"].groupby("subfield")["publications"].sum()
    largest = subfields.nlargest(5).index
    styles = {
        "BR": {"color": BLUE, "linewidth": 2.2, "zorder": 3},
        "CN": {"color": ORANGE, "linestyle": "-"},
        "US": {"color": AQUA, "linestyle": "--"},
        "IN": {"color": "#8a8a8a", "linestyle": ":"},
    }
    figure, axes = plt.subplots(1, 5, figsize=(PAGE, 1.75), sharey=True)
    for axis, subfield in zip(axes, largest, strict=True):
        data = shares[shares["subfield"] == subfield]
        for code, name in countries.items():
            line = data[data["country_code"] == code].sort_values("publication_year")
            axis.plot(line["publication_year"], 100 * line["share"], label=name, **styles[code])
        axis.set_title(SUBFIELDS[subfield])
        year_axis(axis)
        axis.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=3))
    axes[0].set_ylim(0)
    percent_axis(axes[0])
    axes[0].set_ylabel("Share of the country's papers")
    handles, names = axes[0].get_legend_handles_labels()
    figure.legend(handles, names, loc="outside lower center", ncols=4)
    return figure


def trends(years: pd.DataFrame, subfields: pd.DataFrame) -> Figure:
    figure, axes = plt.subplots(1, 3, figsize=(PAGE, 2.2))
    x = years["publication_year"]

    axis = axes[0]
    axis.set_title("(a) All papers")
    axis.fill_between(
        x, 100 * years["share_international"], 100 * years["share_maximum"],
        color=SHADE, linewidth=0, label="Countries partly unknown",
    )  # fmt: skip
    axis.fill_between(x, 100 * years["low"], 100 * years["high"], color=BLUE, alpha=0.18, lw=0)
    axis.plot(x, 100 * years["share_international"], color=BLUE, label="Observed")
    axis.plot(
        x, 100 * years["fixed_both"], color=ORANGE, linestyle="--",
        label="Constant language and subfield mix",
    )  # fmt: skip
    axis.set_ylim(10, 40)
    axis.set_ylabel("International papers")

    axis = axes[1]
    axis.set_title("(b) By language of the paper")
    axis.plot(x, 100 * years["rate_english"], color=BLUE)
    axis.plot(x, 100 * years["rate_not_english"], color=ORANGE)
    axis.set_ylim(0, 40)
    axis.annotate("English", (2016, 34), fontsize=7)
    axis.annotate("Other languages", (2016, 8), fontsize=7)

    axis = axes[2]
    axis.set_title("(c) Five largest subfields")
    largest = subfields.groupby("subfield")["papers"].sum().nlargest(5).index
    ends = []
    for subfield, color in zip(largest, [BLUE, ORANGE, AQUA, YELLOW, MAGENTA], strict=True):
        line = subfields[subfields["subfield"] == subfield].sort_values("publication_year")
        axis.plot(line["publication_year"], 100 * line["share_international"], color=color)
        ends.append((SUBFIELDS[subfield], 100 * line["share_international"].iloc[-1], color))
    axis.set_ylim(0, 40)

    for axis in axes:
        year_axis(axis)
        percent_axis(axis)
    end_labels(axes[2], x.max(), ends, gap=3.2)
    handles, names = axes[0].get_legend_handles_labels()
    figure.legend(handles, names, loc="outside lower center", ncols=3)
    return figure


def partner_heatmap(partners: pd.DataFrame, by_subfield: pd.DataFrame, size: int) -> Figure:
    countries = partners.head(size)["country"].tolist()
    table = by_subfield.pivot_table(
        index="subfield", columns="country", values="share_of_papers", fill_value=0
    )[countries]
    table = 100 * table.loc[table.sum(axis=1).sort_values(ascending=False).index]
    figure, axis = plt.subplots(figsize=(COLUMN, 2.6))
    axis.grid(False)
    limit = table.to_numpy().max()
    image = axis.imshow(table, cmap=BLUES, aspect="auto", vmin=0, vmax=limit)
    for row, values in enumerate(table.to_numpy()):
        for column, value in enumerate(values):
            color = "white" if value > 0.5 * limit else INK
            axis.text(
                column, row, f"{value:.1f}", ha="center", va="center", fontsize=6.5, color=color
            )
    axis.set_xticks(range(len(countries)), countries)
    axis.set_yticks(range(len(table)), [SUBFIELDS[name] for name in table.index])
    axis.spines[:].set_visible(False)
    bar = figure.colorbar(image, ax=axis, shrink=0.9, pad=0.02, aspect=25)
    bar.outline.set_visible(False)
    bar.set_label("% of the subfield's papers", fontsize=7)
    return figure


def fwci_curves(distribution: pd.DataFrame) -> Figure:
    figure, axis = plt.subplots(figsize=(COLUMN, 2.1))
    styles = {"international": (BLUE, "-"), "domestic": (ORANGE, "--")}
    for name, (color, style) in styles.items():
        line = distribution[(distribution["collaboration"] == name) & (distribution["fwci"] > 0)]
        line = line[line["share_at_least"] > 0]
        axis.plot(
            line["fwci"], 100 * line["share_at_least"], color=color, linestyle=style,
            label=name.capitalize(),
        )  # fmt: skip
    axis.axvline(1, color=SOFT_INK, linewidth=1, linestyle=(0, (4, 3)))
    axis.annotate("FWCI = 1", (1, 0.02), xytext=(3, 0), textcoords="offset points", fontsize=7)
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_ylim(0.01, 130)
    axis.minorticks_off()
    axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}%"))
    axis.set_xlabel("FWCI")
    axis.set_ylabel("Papers with at least this FWCI")
    axis.legend(loc="lower left")
    return figure


def model_estimates(models: pd.DataFrame) -> Figure:
    """Difference after each control, and the full model under other choices."""
    models = models.assign(name=models["step"].where(models["sample"] == "Main", models["sample"]))
    names = {
        "1. No controls": "No controls",
        "2. Year and subfield": "+ year and subfield",
        "3. And language": "+ language",
        "4. And team size": "+ team size (full model)",
        "Strict definition of international": "Strict definition",
        "Without the 1% most cited": "Without 1% most cited",
    }
    order = models[models["outcome"] == "citation_ratio"]["name"].tolist()
    positions = {name: -(i + (0.7 if i > 3 else 0)) for i, name in enumerate(order)}
    figure, axes = plt.subplots(1, 2, figsize=(COLUMN, 2.35), sharey=True)
    panels = {
        "top_10_points": ("(a) Top 10%", "Difference (points)", 0),
        "citation_ratio": ("(b) Citations", "Ratio", 1),
    }
    for axis, (outcome, (title, unit, neutral)) in zip(axes, panels.items(), strict=True):
        for row in models[models["outcome"] == outcome].itertuples():
            y, color = positions[row.name], BLUE if row.sample == "Main" else SOFT_INK
            axis.plot([row.low, row.high], [y, y], color=color, linewidth=1.3)
            axis.plot(row.estimate, y, "o", color=color, markersize=4)
        axis.axvline(neutral, color=SOFT_INK, linewidth=1, linestyle=(0, (4, 3)))
        axis.set_title(title)
        axis.set_xlabel(unit)
        axis.grid(axis="y", visible=False)
        axis.set_xlim(left=neutral - (0.8 if neutral == 0 else 0.12))
    axes[0].set_yticks(list(positions.values()), [names.get(n, n) for n in positions])
    return figure


def former_ties(years: pd.DataFrame, by_country: pd.DataFrame, names: dict[str, str]) -> Figure:
    figure, axes = plt.subplots(1, 2, figsize=(COLUMN, 2.1), width_ratios=[1, 1])
    axis = axes[0]
    axis.set_title("(a) By year")
    x = years["publication_year"]
    axis.fill_between(x, 100 * years["low"], 100 * years["high"], color=BLUE, alpha=0.18, lw=0)
    axis.plot(x, 100 * years["share"], color=BLUE)
    axis.set_ylim(0, 45)
    axis.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=3))
    percent_axis(axis)

    axis = axes[1]
    axis.set_title("(b) By country abroad")
    ordered = by_country.sort_values("share")
    for position, row in enumerate(ordered.itertuples()):
        axis.plot([100 * row.low, 100 * row.high], [position] * 2, color=BLUE, linewidth=1.3)
        axis.plot(100 * row.share, position, "o", color=BLUE, markersize=4)
    axis.set_yticks(range(len(ordered)), [names[code] for code in ordered["country"]])
    axis.set_xlim(0, 45)
    axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.0f}%"))
    axis.grid(axis="y", visible=False)
    return figure


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--copy-to", type=Path, help="also copy the figures to this folder")
    arguments = parser.parse_args()

    settings, choices = load_settings(), load_analysis_choices()
    rq1 = settings.results_dir("rq1")
    summaries = settings.interim_dir / "country_summaries"
    names = pd.read_parquet(summaries / "country_totals.parquet").set_index("country_code")[
        "country"
    ]
    countries = {code: names[code] for code in choices["profile_countries"]}
    profile = pd.read_parquet(summaries / "country_year_subfield.parquet")
    profile = profile[profile["country_code"].isin(countries)]
    totals = profile.groupby(["country_code", "publication_year"])["publications"].transform("sum")
    profile = profile.assign(share=profile["publications"] / totals)

    def read(name: str) -> pd.DataFrame:
        # "NA" is Namibia, not a missing value.
        return pd.read_csv(rq1 / f"{name}.csv", keep_default_na=False, na_values=[""])

    figures = {
        "subfield_profile": subfield_profile(profile, countries),
        "international_trends": trends(read("rates_by_year"), read("rates_by_subfield_year")),
        "partner_heatmap": partner_heatmap(
            read("partners"), read("partners_by_subfield"), choices["partners_shown"]
        ),
        "fwci_distribution": fwci_curves(read("fwci_distribution")),
        "citation_models": model_estimates(read("citation_models")),
        "former_ties": former_ties(
            read("former_ties_by_year"),
            read("former_ties_by_country").head(choices["partners_shown"]),
            names.to_dict(),
        ),
    }
    folder = ROOT / "results" / "figures" / settings.collection_id
    folder.mkdir(parents=True, exist_ok=True)
    for name, figure in figures.items():
        path = folder / f"{name}.pdf"
        # Without a date, the same data always give the same file.
        figure.savefig(path, metadata={"CreationDate": None})
        print(f"Saved {path.relative_to(ROOT)}")
        if arguments.copy_to:
            arguments.copy_to.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, arguments.copy_to)
    return 0


if __name__ == "__main__":
    sys.exit(main())
