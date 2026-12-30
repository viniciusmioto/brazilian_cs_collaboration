"""Raw storage and provenance for one collection run.

Each script saves its responses in "parts" (one `.jsonl.gz` file per step or
year). A part is written to a temporary file and renamed only when complete, so
an interrupted run can be started again and continues with the missing parts.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import platform
import subprocess
from collections.abc import Iterable, Iterator
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

from common.settings import CONFIG_FILE, ROOT, Settings

PACKAGES = ["pandas", "pyarrow", "requests"]


class Collection:
    """The raw files and the manifest of one script in one snapshot."""

    def __init__(self, settings: Settings, name: str, script: Path):
        self.settings = settings
        self.name = name
        self.script = script
        self.raw_dir = settings.raw_dir / name
        self.manifest_file = settings.manifest_dir / f"{name}.json"

    def part_file(self, part: str) -> Path:
        return self.raw_dir / f"{part}.jsonl.gz"

    def require_same_population(self) -> None:
        """Refuse to add to, or check, files collected with another definition.

        Without this, changing the settings and resuming a run would silently
        mix two populations in one collection.
        """
        current = {
            "population": self.settings.config["population"],
            "country_of_study": self.settings.country,
        }
        record = self.raw_dir / "population.json"
        if not record.exists():
            record.parent.mkdir(parents=True, exist_ok=True)
            record.write_text(json.dumps(current, indent=2) + "\n", encoding="utf-8")
        elif json.loads(record.read_text(encoding="utf-8")) != current:
            raise RuntimeError(
                f"{self.raw_dir} was collected with other settings (see population.json). "
                "Choose a new collection_id in config/study.yaml."
            )

    def is_complete(self) -> bool:
        return self.manifest_file.exists()

    def save_part(self, part: str, records: Iterable[dict]) -> bool:
        """Save the responses of one part. Returns False if it was already there."""
        target = self.part_file(part)
        if target.exists():
            return False
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(".tmp")
        with gzip.open(temporary, "wt", encoding="utf-8") as file:
            for record in records:
                file.write(json.dumps(record, ensure_ascii=False) + "\n")
        temporary.rename(target)
        return True

    def read_part(self, part: str) -> Iterator[dict]:
        with gzip.open(self.part_file(part), "rt", encoding="utf-8") as file:
            for line in file:
                yield json.loads(line)

    def write_manifest(self, checks: list[dict]) -> None:
        """Record what was collected, when, with which code, and the file hashes."""
        files, times = {}, []
        for path in sorted(self.raw_dir.glob("*.jsonl.gz")):
            lines = 0
            for record in self.read_part(path.name.removesuffix(".jsonl.gz")):
                times.append(record["retrieved_at"])
                lines += 1
            files[path.name] = {
                "responses": lines,
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
        code = [self.script, CONFIG_FILE, *sorted((ROOT / "src" / "common").glob("*.py"))]
        manifest = {
            "collection_id": self.settings.collection_id,
            "name": self.name,
            "source": self.settings.config["api"]["base_url"],
            "first_response_at": min(times),
            "last_response_at": max(times),
            "manifest_written_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "population_filter": self.settings.works_filter(),
            "settings": self.settings.config,
            "environment": {
                "python": platform.python_version(),
                **{package: version(package) for package in PACKAGES},
            },
            "git": git_state(),
            "code_sha256": {str(path.relative_to(ROOT)): sha256(path) for path in code},
            "raw_files": files,
            "checks": checks,
        }
        self.manifest_file.parent.mkdir(parents=True, exist_ok=True)
        self.manifest_file.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    def changed_files(self) -> list[str]:
        """Raw files that no longer match the hashes in the manifest."""
        manifest = json.loads(self.manifest_file.read_text(encoding="utf-8"))
        return [
            name
            for name, info in manifest["raw_files"].items()
            if not (self.raw_dir / name).exists() or sha256(self.raw_dir / name) != info["sha256"]
        ]


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def git_state() -> dict:
    """Commit of the code, and whether there were changes not yet committed."""

    def git(*arguments: str) -> str:
        return subprocess.run(
            ["git", *arguments], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()

    return {"commit": git("rev-parse", "HEAD"), "uncommitted_changes": bool(git("status", "-s"))}
