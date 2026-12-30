"""Study settings and folder locations, shared by every script."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
CONFIG_FILE = ROOT / "config" / "study.yaml"
ANALYSIS_FILE = ROOT / "config" / "analysis.yaml"


@dataclass(frozen=True)
class Settings:
    """Values from `config/study.yaml`, plus the paths derived from them."""

    config: dict
    collection_id: str

    @property
    def raw_dir(self) -> Path:
        """API responses exactly as received. Never edited, not in git."""
        return ROOT / "data" / "raw" / self.collection_id

    @property
    def interim_dir(self) -> Path:
        """Tables derived from the raw responses. Not in git."""
        return ROOT / "data" / "interim" / self.collection_id

    @property
    def manifest_dir(self) -> Path:
        """Provenance of each collection: queries, counts and file hashes. In git."""
        return ROOT / "data" / "manifests" / self.collection_id

    @property
    def report_dir(self) -> Path:
        """Readable audit reports. In git."""
        return ROOT / "docs" / "collection_reports" / self.collection_id

    @property
    def processed_dir(self) -> Path:
        """Clean tables, read by every analysis. Not in git."""
        return ROOT / "data" / "processed" / self.collection_id

    def results_dir(self, name: str) -> Path:
        """Results of one analysis, such as `rq1`. In git."""
        return ROOT / "results" / name / self.collection_id

    @property
    def analysis_report_dir(self) -> Path:
        """Readable reports of the analyses. In git."""
        return ROOT / "docs" / "analysis_reports" / self.collection_id

    @property
    def years(self) -> list[int]:
        population = self.config["population"]
        return list(range(population["first_year"], population["last_year"] + 1))

    @property
    def country(self) -> str:
        return self.config["country_of_study"]

    def works_filter(
        self,
        country: str | None = None,
        year: int | None = None,
        subfield_id: int | None = None,
    ) -> str:
        """Build the OpenAlex filter for the study population.

        This is the only place where the population is turned into a query.
        The optional arguments narrow it without changing its definition.
        """
        population = self.config["population"]
        years = year or f"{population['first_year']}-{population['last_year']}"
        parts = [
            f"type:{'|'.join(population['types'])}",
            f"primary_topic.field.id:{population['field_id']}",
            f"publication_year:{years}",
        ]
        if country:
            parts.append(f"authorships.countries:{country}")
        if subfield_id:
            parts.append(f"primary_topic.subfield.id:{subfield_id}")
        return ",".join(parts)


def load_settings(collection_id: str | None = None) -> Settings:
    """Read the study configuration. `collection_id` overrides the one in the file."""
    config = yaml.safe_load(CONFIG_FILE.read_text(encoding="utf-8"))
    return Settings(config=config, collection_id=collection_id or config["collection_id"])


def load_analysis_choices() -> dict:
    """Read the choices shared by the analyses."""
    return yaml.safe_load(ANALYSIS_FILE.read_text(encoding="utf-8"))


def load_api_key() -> str:
    """Read the OpenAlex key from the environment or from `.env`."""
    load_dotenv(ROOT / ".env")
    key = os.getenv("OPENALEX_API_KEY", "").strip()
    if not key:
        raise RuntimeError("OPENALEX_API_KEY is missing. Copy .env.example to .env and set it.")
    return key
