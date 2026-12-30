"""Compare the citations of international and domestic papers.

Feeds
    RQ1. Question 1d: how international collaboration relates to citations.

Decisions
    - Papers up to `citations_last_year` (config/analysis.yaml): later ones have
      had little time to be cited.
    - Main measures: FWCI, which compares a paper with others of the same year,
      type and subfield, and whether the paper is in the top 10% most cited of
      its year and subfield. Raw citations are context.
    - Papers whose countries are partly unknown are described, but stay out of
      the models. One robustness check counts them as domestic.
    - The models describe an association. Language and team size may be part of
      how collaboration works, not only disturbances, so the difference is
      reported after each control and not only after the last.
    - Papers of one venue resemble each other: errors are grouped by venue.

Input
    data/processed/<collection>/publications.parquet, authorships.parquet

Output
    results/rq1/<collection>/citations_by_group.csv    by subfield, language, team size
    results/rq1/<collection>/fwci_distribution.csv     share of papers above each FWCI
    results/rq1/<collection>/citation_models.csv       difference after each control
    docs/analysis_reports/<collection>/rq1_citation_comparison.md

Usage
    uv run python src/transform/03_citation_comparison.py
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from common.checks import Audit, markdown_table, save_results
from common.settings import load_analysis_choices, load_settings
from common.statistics import bootstrap_interval, probability_higher, wilson_interval

COMPARED = ["domestic", "international"]
CLASSES = [*COMPARED, "domestic_or_unknown"]

# Each step keeps the controls of the previous one.
STEPS = {
    "1. No controls": "",
    "2. Year and subfield": " + C(publication_year) + C(subfield)",
    "3. And language": " + C(publication_year) + C(subfield) + C(language_group)",
    "4. And team size": " + C(publication_year) + C(subfield) + C(language_group) + C(team_size)",
}


def team_size_label(authors: int, limits: list[int]) -> str:
    """The group of a team: '1', '2', '3', '4-5', '6-10' or '11+'."""
    previous = 0
    for limit in limits:
        if authors <= limit:
            return str(limit) if limit == previous + 1 else f"{previous + 1}-{limit}"
        previous = limit
    return f"{previous + 1}+"


def prepare(papers: pd.DataFrame, choices: dict) -> pd.DataFrame:
    """Papers old enough to compare, with the variables of the models."""
    data = papers[papers["publication_year"] <= choices["citations_last_year"]].copy()
    names = {"en": "English", "pt": "Portuguese"}
    data["language_group"] = data["language"].map(names).fillna("Other")
    data["team_size"] = data["authors_count"].map(
        lambda n: team_size_label(n, choices["team_size_limits"])
    )
    data["is_international"] = data["collaboration"].eq("international").astype(int)
    data["top_10"] = data["is_top_10_percent"].astype(int)
    # A paper without a venue is a group of its own.
    data["venue_group"] = data["venue_id"].fillna(data["publication_id"])
    return data


def describe(papers: pd.DataFrame, choices: dict) -> dict:
    """Citation indicators of one group of papers."""
    fwci = papers["fwci"].to_numpy()
    repetitions, seed = choices["bootstrap"]["repetitions"], choices["bootstrap"]["seed"]
    low, high = bootstrap_interval(fwci, np.mean, repetitions, seed)
    top_low, top_high = wilson_interval(papers["top_10"].sum(), len(papers))
    return {
        "papers": len(papers),
        "median_fwci": np.median(fwci),
        "mean_fwci": fwci.mean(),
        "mean_fwci_low": low,
        "mean_fwci_high": high,
        "share_top_10": papers["top_10"].mean(),
        "share_top_10_low": top_low,
        "share_top_10_high": top_high,
        "share_never_cited": papers["citations"].eq(0).mean(),
        "median_citations": papers["citations"].median(),
        "mean_citations": papers["citations"].mean(),
        "max_citations": papers["citations"].max(),
    }


def compare_group(arguments: tuple[str, str, pd.DataFrame, dict]) -> list[dict]:
    """Indicators of each class in one group, and how often international is higher."""
    grouping, group, papers, choices = arguments
    classes = {name: papers[papers["collaboration"] == name] for name in CLASSES}
    higher = probability_higher(
        classes["international"]["fwci"].to_numpy(), classes["domestic"]["fwci"].to_numpy()
    )
    return [
        {"grouping": grouping, "group": group, "collaboration": name}
        | describe(subset, choices)
        | {"probability_international_higher": higher if name == "international" else None}
        for name, subset in classes.items()
        if len(subset)
    ]


def compare_groups(data: pd.DataFrame, choices: dict) -> pd.DataFrame:
    jobs = [("all", "Total", data, choices)]
    for grouping in ("subfield", "language_group", "team_size", "publication_year"):
        jobs += [(grouping, str(name), g, choices) for name, g in data.groupby(grouping)]
    with ProcessPoolExecutor(6) as pool:
        return pd.DataFrame([row for rows in pool.map(compare_group, jobs) for row in rows])


def fwci_distribution(data: pd.DataFrame) -> pd.DataFrame:
    """Share of papers with at least each FWCI. Zeros are kept: they are the first row."""
    points = np.concatenate([[0], np.logspace(-2, 2.5, 91)])
    rows = []
    for name in COMPARED:
        values = np.sort(data.loc[data["collaboration"] == name, "fwci"].to_numpy())
        for point in points:
            above = len(values) - np.searchsorted(values, point, side="left")
            rows.append(
                {"collaboration": name, "fwci": point, "share_at_least": above / len(values)}
            )
    return pd.DataFrame(rows)


# --- Models -------------------------------------------------------------------


def fit(arguments: tuple[str, str, str, pd.DataFrame]) -> list[dict]:
    """Difference between international and domestic papers in one model of each kind."""
    sample, step, controls, data = arguments
    errors = {"cov_type": "cluster", "cov_kwds": {"groups": data["venue_group"].factorize()[0]}}
    base = {"sample": sample, "step": step, "papers": len(data)}

    # Change in the chance of being in the top 10%, averaged over all papers.
    logit = smf.logit(f"top_10 ~ is_international{controls}", data).fit(disp=0, **errors)
    margins = logit.get_margeff(at="overall", dummy=True)
    position = [n for n in logit.model.exog_names if n != "Intercept"].index("is_international")
    low, high = margins.conf_int()[position]
    top = {
        "outcome": "top_10_points",
        "estimate": 100 * margins.margeff[position],
        "low": 100 * low,
        "high": 100 * high,
        "converged": bool(logit.mle_retvals["converged"]),
    }

    # Ratio of expected citations. This model accepts zeros and does not need
    # citations to follow a Poisson distribution, because the errors are robust.
    poisson = smf.poisson(f"citations ~ is_international{controls}", data).fit(
        disp=0, maxiter=200, **errors
    )
    low, high = np.exp(poisson.conf_int().loc["is_international"])
    ratio = {
        "outcome": "citation_ratio",
        "estimate": np.exp(poisson.params["is_international"]),
        "low": low,
        "high": high,
        "converged": bool(poisson.mle_retvals["converged"]),
    }
    return [base | top, base | ratio]


def model_samples(data: pd.DataFrame, strict: pd.Series) -> dict[str, pd.DataFrame]:
    """The main sample, and the changes that test whether the result depends on it."""
    main = data[data["collaboration"].isin(COMPARED)]
    limit = main["citations"].quantile(0.99)
    # The strict version leaves out papers whose only link is a double affiliation.
    keep_strict = strict.loc[main.index] | main["is_international"].eq(0)
    return {
        "Main": main,
        "Unknown counted as domestic": data,
        "Strict definition of international": main[keep_strict],
        "Without the 1% most cited": main[main["citations"] <= limit],
        "Without repositories": main[main["venue_kind"] != "repository"],
        "English only": main[main["language_group"] == "English"],
    }


def run_models(samples: dict[str, pd.DataFrame]) -> pd.DataFrame:
    jobs = [("Main", step, controls, samples["Main"]) for step, controls in STEPS.items()]
    last_step, last_controls = list(STEPS.items())[-1]
    for name, sample in samples.items():
        if name == "Main":
            continue
        # English papers all have the same language, so that control is removed.
        controls = last_controls
        if name == "English only":
            controls = controls.replace(" + C(language_group)", "")
        jobs.append((name, last_step, controls, sample))
    columns = [
        "top_10", "citations", "is_international", "publication_year",
        "subfield", "language_group", "team_size", "venue_group",
    ]  # fmt: skip
    jobs = [(sample, step, controls, data[columns]) for sample, step, controls, data in jobs]
    with ProcessPoolExecutor(5) as pool:
        return pd.DataFrame([row for rows in pool.map(fit, jobs) for row in rows])


def audit(data: pd.DataFrame, tables: dict[str, pd.DataFrame], choices: dict) -> Audit:
    result = Audit()
    groups = tables["citations_by_group"]
    result.none(
        "Papers without FWCI or top-10% indicator",
        data.index[data["fwci"].isna() | data["is_top_10_percent"].isna()].tolist(),
    )
    result.equal(
        "Last year compared", choices["citations_last_year"], int(data["publication_year"].max())
    )
    for grouping, rows in groups.groupby("grouping"):
        result.equal(f"Papers added over {grouping}", len(data), int(rows["papers"].sum()))
    outside = (groups["mean_fwci"] < groups["mean_fwci_low"]) | (
        groups["mean_fwci"] > groups["mean_fwci_high"]
    )
    result.none("Means outside their interval", groups.index[outside].tolist())

    models = tables["citation_models"]
    result.none("Models that did not converge", models.index[~models["converged"]].tolist())
    # Without controls, a model must return the plain difference of the groups.
    total = groups[groups["grouping"] == "all"].set_index("collaboration")
    first = models[(models["sample"] == "Main") & models["step"].str.startswith("1.")]
    first = first.set_index("outcome")["estimate"]
    result.close(
        "Top 10%, model without controls against the plain difference",
        float(100 * (total["share_top_10"]["international"] - total["share_top_10"]["domestic"])),
        float(first["top_10_points"]),
        0.001,
    )
    result.close(
        "Citation ratio, model without controls against the plain ratio",
        float(total["mean_citations"]["international"] / total["mean_citations"]["domestic"]),
        float(first["citation_ratio"]),
        0.001,
    )
    return result


def main() -> int:
    settings, choices = load_settings(), load_analysis_choices()
    papers = pd.read_parquet(settings.processed_dir / "publications.parquet")
    authors = pd.read_parquet(settings.processed_dir / "authorships.parquet")
    data = prepare(papers, choices)
    abroad = authors["countries"].map(lambda c: len(c) > 0 and settings.country not in c)
    strict = data["publication_id"].isin(authors.loc[abroad, "publication_id"])

    tables = {
        "citations_by_group": compare_groups(data, choices),
        "fwci_distribution": fwci_distribution(data),
        "citation_models": run_models(model_samples(data, strict)),
    }
    result = audit(data, tables, choices)
    shares = data[data["collaboration"] == "international"]["citations"].sort_values()
    top = shares.tail(round(len(shares) / 100)).sum() / shares.sum()
    result.note("Papers compared", len(data))
    result.note("Citations held by the 1% most cited international papers", f"{top:.1%}")

    groups, models = tables["citations_by_group"], tables["citation_models"]
    sections = [
        "## Citation indicators",
        markdown_table(
            [
                (
                    f"{r.group}: {r.collaboration}", r.papers, r.median_fwci, r.mean_fwci,
                    100 * r.share_top_10, 100 * r.share_never_cited, r.median_citations,
                    r.mean_citations, "" if pd.isna(r.probability_international_higher)
                    else f"{r.probability_international_higher:.2f}",
                )
                for r in groups.itertuples()
            ],
            ["group", "papers", "median FWCI", "mean FWCI", "top 10% (%)", "never cited (%)",
             "median citations", "mean citations", "chance that international is higher"],
        ),
        "## Models: international compared with domestic",
        "`top_10_points`: percentage points in the chance of being in the top 10%. "
        "`citation_ratio`: ratio of expected citations; 1 means no difference.",
        markdown_table(
            [
                (f"{r.sample}, {r.step}", r.outcome, r.papers, r.estimate, r.low, r.high)
                for r in models.sort_values(["outcome"], kind="stable").itertuples()
            ],
            ["model", "outcome", "papers", "estimate", "low", "high"],
        ),
    ]  # fmt: skip
    result.write_report(
        settings.analysis_report_dir / "rq1_citation_comparison.md",
        "RQ1: citations of international and domestic papers",
        f"Generated by `src/transform/03_citation_comparison.py` for collection "
        f"`{settings.collection_id}`. Papers up to {choices['citations_last_year']}. "
        "The results are associations, not effects of collaboration.",
        "\n\n".join(sections),
    )
    return save_results(result, tables, settings.results_dir("rq1"))


if __name__ == "__main__":
    sys.exit(main())
