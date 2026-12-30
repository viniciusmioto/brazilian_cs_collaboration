# Collaboration networks and citation impact in Brazilian computer science

Code, data provenance and results for a study of how Brazilian computer scientists
collaborate across countries and subfields, using [OpenAlex](https://openalex.org) publications
from 2015 to 2026.

This project extends *Beyond Boundaries: Collaboration Networks and Research Output in Brazilian
Computer Science* (BraSNAM 2025, [doi:10.5753/brasnam.2025.8329](https://doi.org/10.5753/brasnam.2025.8329)).
It uses a new dataset and new code.

## Research questions

- **RQ1.** To what extent do Brazilian computer scientists collaborate internationally?
- **RQ2.** How does collaboration vary among computer science subfields?
- **RQ3.** How does the structure of collaboration networks vary among subfields?

## Structure

```
config/study.yaml        every choice that defines the study population
config/cleaning.yaml     every criterion that removes a record
config/analysis.yaml     choices shared by the analyses
src/common/              shared code: settings, OpenAlex client, storage, checks, statistics,
                         citation models, subfield classes
src/extract/             1. collect data from OpenAlex
src/transform/           2. build tables and analyses (in progress)
src/load/                3. produce the paper's tables and figures (in progress)
tests/                   automated tests
data/raw/                API responses as received (not in git)
data/interim/            tables derived from them (not in git)
data/manifests/          provenance: queries, dates, counts, file hashes
docs/                    methods, collection and cleaning reports
results/                 tables and figures for the paper
```

## Scripts, in order

| Script | Produces | Feeds |
|---|---|---|
| `extract/01_collect_country_summaries.py` | Totals for every country, and breakdowns for the 15 largest | Global Landscape; international context for RQ1 and language |
| `extract/02_collect_publications.py` | Full record of every Brazilian publication | RQ1, RQ2, RQ3, language |
| `transform/01_clean_publications.py` | Clean tables, and the list of removed records | Study Design; every analysis below |
| `transform/02_international_collaboration.py` | Rates, partner countries and trends | RQ1 |
| `transform/03_citation_comparison.py` | Citations of international and domestic papers, with models | RQ1 |
| `transform/04_former_ties.py` | International papers with an author abroad who was in Brazil before | RQ1 |
| `transform/05_author_subfields.py` | Primary subfield of each author, from their other papers | RQ2, RQ3 |
| `transform/06_subfield_collaboration.py` | Multi-subfield rates, partner subfields, trends, team size | RQ2 |
| `transform/07_subfield_citations.py` | Citations of multi and single-subfield papers, with models | RQ2 |
| `load/01_make_paper_tables.py` | LaTeX tables of the paper | Study Design, Global Landscape, RQ1, RQ2 |
| `load/02_make_paper_figures.py` | Figures of the paper | Global Landscape, RQ1, RQ2 |

Each script starts with a description of its population, decisions, outputs and use.

## Reproduce

You need [uv](https://docs.astral.sh/uv/) and a free
[OpenAlex API key](https://openalex.org/settings/api).

```bash
uv sync                      # exact versions from uv.lock
cp .env.example .env         # then add your key
uv run pytest
uv run python src/extract/01_collect_country_summaries.py
uv run python src/extract/02_collect_publications.py
uv run python src/transform/01_clean_publications.py
uv run python src/transform/02_international_collaboration.py
uv run python src/transform/03_citation_comparison.py
uv run python src/transform/04_former_ties.py
uv run python src/transform/05_author_subfields.py
uv run python src/transform/06_subfield_collaboration.py
uv run python src/transform/07_subfield_citations.py
uv run python src/load/01_make_paper_tables.py
uv run python src/load/02_make_paper_figures.py
```

OpenAlex changes every day, so a new collection will not give identical numbers. To collect again,
set a new `collection_id` in `config/study.yaml`. To verify files you already have, add
`--check-only`.

See [docs/data_collection.md](docs/data_collection.md) for the methods and known limits of the data,
and `docs/collection_reports/` for the checks of each collection.
[docs/data_cleaning.md](docs/data_cleaning.md) explains the cleaning criteria, and
`results/cleaning/` holds the record counts and every removed record. `docs/analysis_reports/` has the
results and checks of each analysis.
