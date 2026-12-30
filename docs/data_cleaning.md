# Data cleaning criteria

These rules turn the raw records into the clean dataset. They are applied once, by
[`src/transform/01_clean_publications.py`](../src/transform/01_clean_publications.py), with the values in
[`config/cleaning.yaml`](../config/cleaning.yaml). Every analysis reads the clean dataset and never
filters it again without saying so.

## Principles

1. **Missing data is never a reason to remove a paper.** Not a missing DOI, author ID, country,
   abstract, venue or citation. The gap is recorded in a column, and each analysis states how it
   treats it.
2. **A missing value is not equal to another missing value.** Two papers without a DOI do not have
   "the same DOI". They are excluded from DOI comparisons.
3. **Remove only what is not a distinct research publication:** a second record of the same paper,
   or a record that is not a paper.
4. **When in doubt, keep.** A wrong removal loses information that nobody will notice.
5. **Every removal is listed**, with its rule and, for duplicates, the record that was kept.
6. **Judgements are not cleaning.** Papers in repositories without peer review, very long author
   lists and recent years stay in the data, with a column to select them. Excluding them is a choice
   of the analysis, tested and reported there.

## Removal rules, in order

| Rule | A record is removed when | Why |
|---|---|---|
| **R1. Same ID** | Its OpenAlex ID appears twice | Same record |
| **R2. Same DOI** | Its DOI, ignoring case, appears twice. **Papers without a DOI are not compared** | Same publication |
| **R3. Second record of a paper** | Title and authors match another record, at most one year apart, *and* one of the cases below applies | OpenAlex often holds one record from the publisher and another from a website, library or repository |
| **R4. Not a research paper** | Its title matches a listed pattern: whole proceedings, forewords, editorials, reviews of books, corrections | OpenAlex types them as papers |

### R3 in detail

Titles are compared without accents, case, punctuation or spaces, and must be identical. Similar
titles are not merged: "ALIN results for OAEI 2022" and "... 2023" are different papers.

Two records with the same title and authors are the same publication when:

- **a. one of them has no DOI**, unless one is in a journal and the other at a conference;
- **b. both have a DOI, the same venue and the same year**;
- **c. both have a DOI, and exactly one is a copy in a repository**, such as Zenodo.

Otherwise both stay. In particular, **a conference paper and its journal version are two
publications**, even with the same title.

**Which record is kept:** published over repository copy, then with DOI over without, then the most
cited. Its citations are not changed: adding those of the copy could count a citing paper twice.

## Corrections inside a record

| Problem | Treatment |
|---|---|
| Same author ID twice in one paper | One entry, with the countries and institutions of both |
| Author without an ID | Kept in the author table with an empty ID. Cannot be a network node |
| Author without a country | Kept. The paper gets the class below |
| Author list cut at 100 by the API | Replaced by the complete list during collection |

Each paper has one **collaboration class**, used by all analyses:

| Class | Meaning |
|---|---|
| `international` | At least one author in another country |
| `domestic` | All authors have a country, and it is Brazil |
| `domestic_or_unknown` | No foreign country found, but at least one author has no country |

## How sensitive the result is

The share of author names required by R3 hardly matters. In collection `2026-12-30`, the chosen
values (0.5 in the same year, 0.8 one year apart) remove 1,399 copies. Other values remove:

| Same year | One year apart | Copies removed |
|---:|---:|---:|
| 0.3 | 0.8 | 1,400 |
| 0.7 | 0.8 | 1,380 |
| 0.5 | 0.5 | 1,407 |
| 1.0 | 1.0 | 1,302 |

## Known limits

- The country comparison uses OpenAlex totals, which cannot be cleaned this way for every country.
  Brazil therefore has 86,258 papers there and 84,749 in the clean dataset. Do not mix the two in
  one table.
- Among the 50 pairs with two DOIs in the same venue and year, a few may be two real publications,
  such as a short and a full paper. All are in `removed_records.csv`.
- Copies with a different or translated title are not detected.
- Editorials with an ordinary title are not detected.
- The same person can have more than one author ID in OpenAlex.
