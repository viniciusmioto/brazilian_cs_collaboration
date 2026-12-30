"""Citation comparison between two groups of papers, shared by RQ1 and RQ2.

RQ1 compares international with domestic papers, and RQ2 compares multi-subfield
with single-subfield papers. Using the same code, the two differences can be
compared with each other.

Decisions
    - Papers up to `citations_last_year` (config/analysis.yaml): later ones have
      had little time to be cited.
    - Main measures: FWCI, which compares a paper with others of the same year,
      type and subfield, and whether the paper is in the top 10% most cited of
      its year and subfield. Raw citations are context.
    - The models describe an association. Language and team size may be part of
      how collaboration works, not only disturbances, so the difference is
      reported after each control and not only after the last.
    - Papers of one venue resemble each other: errors are grouped by venue.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from common.checks import Audit, markdown_table
from common.statistics import bootstrap_interval, probability_higher, wilson_interval

# Each step keeps the controls of the previous one.
STEPS = {
    "1. No controls": "",
    "2. Year and subfield": " + C(publication_year) + C(subfield)",
    "3. And language": " + C(publication_year) + C(subfield) + C(language_group)",
    "4. And team size": " + C(publication_year) + C(subfield) + C(language_group) + C(team_size)",
}
LANGUAGE = " + C(language_group)"
MODEL_COLUMNS = [
    "top_10", "citations", "in_first_group", "publication_year",
    "subfield", "language_group", "team_size", "venue_group",
]  # fmt: skip


@dataclass(frozen=True)
class Comparison:
    """Two classes of papers, `first` compared with `second`."""

    column: str  # column of the papers table that holds the class
    first: str
    second: str
    others: tuple[str, ...] = ()  # described, but not compared

    @property
    def compared(self) -> list[str]:
        return [self.second, self.first]

    @property
    def probability(self) -> str:
        return f"probability_{self.first}_higher"


def team_size_label(authors: int, limits: list[int]) -> str:
    """The group of a team: '1', '2', '3', '4-5', '6-10' or '11+'."""
    previous = 0
    for limit in limits:
        if authors <= limit:
            return str(limit) if limit == previous + 1 else f"{previous + 1}-{limit}"
        previous = limit
    return f"{previous + 1}+"


def prepare(papers: pd.DataFrame, comparison: Comparison, choices: dict) -> pd.DataFrame:
    """Papers old enough to compare, with the variables of the models."""
    data = papers[papers["publication_year"] <= choices["citations_last_year"]].copy()
    names = {"en": "English", "pt": "Portuguese"}
    data["language_group"] = data["language"].map(names).fillna("Other")
    data["team_size"] = data["authors_count"].map(
        lambda n: team_size_label(n, choices["team_size_limits"])
    )
    data["in_first_group"] = data[comparison.column].eq(comparison.first).astype(int)
    data["top_10"] = data["is_top_10_percent"].astype(int)
    # A paper without a venue is a group of its own.
    data["venue_group"] = data["venue_id"].fillna(data["publication_id"])
    return data


# --- Indicators ---------------------------------------------------------------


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


def compare_group(arguments: tuple[str, str, pd.DataFrame, Comparison, dict]) -> list[dict]:
    """Indicators of each class in one group, and how often the first is higher."""
    grouping, group, papers, comparison, choices = arguments
    column = comparison.column
    classes = {
        name: papers[papers[column] == name] for name in [*comparison.compared, *comparison.others]
    }
    first, second = classes[comparison.first], classes[comparison.second]
    higher = None
    if len(first) and len(second):
        higher = probability_higher(first["fwci"].to_numpy(), second["fwci"].to_numpy())
    return [
        {"grouping": grouping, "group": group, column: name}
        | describe(subset, choices)
        | {comparison.probability: higher if name == comparison.first else None}
        for name, subset in classes.items()
        if len(subset)
    ]


def compare_groups(data: pd.DataFrame, comparison: Comparison, choices: dict) -> pd.DataFrame:
    jobs = [("all", "Total", data, comparison, choices)]
    for grouping in ("subfield", "language_group", "team_size", "publication_year"):
        jobs += [
            (grouping, str(name), group, comparison, choices)
            for name, group in data.groupby(grouping)
        ]
    with ProcessPoolExecutor(6) as pool:
        return pd.DataFrame([row for rows in pool.map(compare_group, jobs) for row in rows])


# --- Models -------------------------------------------------------------------


def fit(arguments: tuple[str, str, str, pd.DataFrame]) -> list[dict]:
    """Difference between the two classes in one model of each kind."""
    sample, step, controls, data = arguments
    errors = {"cov_type": "cluster", "cov_kwds": {"groups": data["venue_group"].factorize()[0]}}
    base = {"sample": sample, "step": step, "papers": len(data)}

    # Change in the chance of being in the top 10%, averaged over all papers.
    logit = smf.logit(f"top_10 ~ in_first_group{controls}", data).fit(disp=0, **errors)
    margins = logit.get_margeff(at="overall", dummy=True)
    position = [n for n in logit.model.exog_names if n != "Intercept"].index("in_first_group")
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
    poisson = smf.poisson(f"citations ~ in_first_group{controls}", data).fit(
        disp=0, maxiter=200, **errors
    )
    low, high = np.exp(poisson.conf_int().loc["in_first_group"])
    ratio = {
        "outcome": "citation_ratio",
        "estimate": np.exp(poisson.params["in_first_group"]),
        "low": low,
        "high": high,
        "converged": bool(poisson.mle_retvals["converged"]),
    }
    return [base | top, base | ratio]


def run_models(
    samples: dict[str, pd.DataFrame], extra_steps: dict[str, str] | None = None
) -> pd.DataFrame:
    """Every step in the main sample, and the last shared step in the others.

    `extra_steps` adds steps to the main sample only: name -> controls that are
    joined to those of the last shared step.
    """
    last_step, last_controls = list(STEPS.items())[-1]
    extra = {name: last_controls + more for name, more in (extra_steps or {}).items()}
    jobs = [("Main", step, controls, samples["Main"]) for step, controls in (STEPS | extra).items()]
    for name, sample in samples.items():
        if name == "Main":
            continue
        # Papers of a single language do not need, or accept, that control.
        one_language = sample["language_group"].nunique() == 1
        controls = last_controls.replace(LANGUAGE, "") if one_language else last_controls
        jobs.append((name, last_step, controls, sample))
    jobs = [
        (sample, step, controls, data[[*MODEL_COLUMNS, *extra_columns(controls, data)]])
        for sample, step, controls, data in jobs
    ]
    with ProcessPoolExecutor(5) as pool:
        return pd.DataFrame([row for rows in pool.map(fit, jobs) for row in rows])


def extra_columns(controls: str, data: pd.DataFrame) -> list[str]:
    """Columns that only some models use."""
    return [c for c in data.columns if f"C({c})" in controls and c not in MODEL_COLUMNS]


# --- Checks and report --------------------------------------------------------


def audit(
    data: pd.DataFrame,
    groups: pd.DataFrame,
    models: pd.DataFrame,
    comparison: Comparison,
    choices: dict,
) -> Audit:
    result = Audit()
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

    result.none("Models that did not converge", models.index[~models["converged"]].tolist())
    # Without controls, a model must return the plain difference of the groups.
    total = groups[groups["grouping"] == "all"].set_index(comparison.column)
    plain = models[(models["sample"] == "Main") & models["step"].str.startswith("1.")]
    plain = plain.set_index("outcome")["estimate"]
    first, second = total.loc[comparison.first], total.loc[comparison.second]
    result.close(
        "Top 10%, model without controls against the plain difference",
        float(100 * (first["share_top_10"] - second["share_top_10"])),
        float(plain["top_10_points"]),
        0.001,
    )
    result.close(
        "Citation ratio, model without controls against the plain ratio",
        float(first["mean_citations"] / second["mean_citations"]),
        float(plain["citation_ratio"]),
        0.001,
    )
    return result


def report_sections(groups: pd.DataFrame, models: pd.DataFrame, comparison: Comparison) -> str:
    """The two result tables, in Markdown."""
    return "\n\n".join(
        [
            "## Citation indicators",
            markdown_table(
                [
                    (
                        f"{r['group']}: {r[comparison.column]}", r["papers"], r["median_fwci"],
                        r["mean_fwci"], 100 * r["share_top_10"], 100 * r["share_never_cited"],
                        r["median_citations"], r["mean_citations"],
                        "" if pd.isna(r[comparison.probability])
                        else f"{r[comparison.probability]:.2f}",
                    )
                    for r in groups.to_dict("records")
                ],
                ["group", "papers", "median FWCI", "mean FWCI", "top 10% (%)", "never cited (%)",
                 "median citations", "mean citations",
                 f"chance that {comparison.first} is higher"],
            ),
            f"## Models: {comparison.first} compared with {comparison.second}",
            "`top_10_points`: percentage points in the chance of being in the top 10%. "
            "`citation_ratio`: ratio of expected citations; 1 means no difference.",
            markdown_table(
                [
                    (f"{r.sample}, {r.step}", r.outcome, r.papers, r.estimate, r.low, r.high)
                    for r in models.sort_values(["outcome"], kind="stable").itertuples()
                ],
                ["model", "outcome", "papers", "estimate", "low", "high"],
            ),
        ]
    )  # fmt: skip
