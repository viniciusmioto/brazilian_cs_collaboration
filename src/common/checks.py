"""Checks on collected data, and the report that shows their results.

Two kinds of result:
- a *check* has an expected value and passes or fails;
- a *note* describes the data (for example, how many authors have no ID). It
  cannot fail, but the analysis has to deal with it.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class Result:
    description: str
    expected: str
    found: str
    passed: bool


@dataclass
class Audit:
    results: list[Result] = field(default_factory=list)
    notes: list[tuple[str, str]] = field(default_factory=list)

    def equal(self, description: str, expected, found) -> None:
        """Pass only when both values are identical."""
        self.results.append(
            Result(description, _show(expected), _show(found), bool(expected == found))
        )

    def close(self, description: str, expected: float, found: float, tolerance: float) -> None:
        """Pass when the relative difference is at most `tolerance`."""
        passed = abs(expected - found) <= tolerance * max(abs(expected), 1)
        self.results.append(
            Result(f"{description} (within {tolerance:.2%})", _show(expected), _show(found), passed)
        )

    def none(self, description: str, problems: list) -> None:
        """Pass when the list of problems is empty."""
        found = "none" if not problems else f"{len(problems):,}, e.g. {problems[:3]}"
        self.results.append(Result(description, "none", found, not problems))

    def note(self, description: str, value) -> None:
        self.notes.append((description, _show(value)))

    @property
    def failures(self) -> list[Result]:
        return [result for result in self.results if not result.passed]

    def as_dicts(self) -> list[dict]:
        return [asdict(result) for result in self.results]

    def write_report(self, path: Path, title: str, introduction: str, sections: str = "") -> None:
        """Write the audit as Markdown, so it can be read on GitHub."""
        passed = len(self.results) - len(self.failures)
        lines = [f"# {title}", "", introduction, "", "## Checks", ""]
        lines += [f"{passed} of {len(self.results)} passed.", ""]
        lines += ["| Check | Expected | Found | Result |", "|---|---:|---:|---|"]
        lines += [
            f"| {r.description} | {r.expected} | {r.found} | {'pass' if r.passed else '**FAIL**'} |"
            for r in self.results
        ]
        if self.notes:
            lines += ["", "## Notes on the data", "", "| Observation | Value |", "|---|---:|"]
            lines += [f"| {description} | {value} |" for description, value in self.notes]
        if sections:
            lines += ["", sections]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def save_results(result: Audit, tables: dict, folder: Path) -> int:
    """Print the checks and save each table as CSV, only when all checks pass.

    Returns the exit code of the script.
    """
    print(f"{len(result.results) - len(result.failures)} of {len(result.results)} checks passed.")
    for failure in result.failures:
        print(f"  FAILED: {failure.description}. Found: {failure.found}")
    if result.failures:
        return 1
    folder.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(folder / f"{name}.csv", index=False)
    print(f"Saved {len(tables)} tables in {folder}")
    return 0


def markdown_table(rows, columns: list[str]) -> str:
    """A Markdown table from an iterable of rows. The first column is text."""
    lines = [f"| {' | '.join(columns)} |", "|---|" + "---:|" * (len(columns) - 1)]
    lines += [f"| {' | '.join(_cell(value) for value in row)} |" for row in rows]
    return "\n".join(lines)


def _cell(value) -> str:
    if isinstance(value, float):
        return f"{value:,.2f}"
    return f"{value:,}" if isinstance(value, int) else str(value)


def _show(value) -> str:
    if isinstance(value, float) and not value.is_integer():
        return f"{value:,.4f}"
    if isinstance(value, int | float) and not isinstance(value, bool):
        return f"{value:,.0f}"
    return str(value)
