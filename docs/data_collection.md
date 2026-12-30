# Data collection

## Study population

Defined once, in [`config/study.yaml`](../config/study.yaml), and used by every script.

| Choice | Value | Reason |
|---|---|---|
| Source | OpenAlex, core corpus | Open, reproducible, records affiliations and countries |
| Field | Computer Science (field 17) of the **primary topic** | One field per paper, so subfields do not overlap |
| Types | `article`, `conference-paper` | Conferences are central in computer science. OpenAlex now separates the two |
| Years | 2015-2026 | 2025 and 2026 are recent; see the limits below |
| Country | At least one author with an affiliation in the country | Full counting: an international paper counts once for each country |
| Excluded | Retracted, withdrawn and expansion works | Default of OpenAlex's core corpus |

## Steps

1. **`01_collect_country_summaries.py`** asks OpenAlex for totals per country, and detailed
   breakdowns for the 15 largest countries and the world.
2. **`02_collect_publications.py`** downloads the full record of every Brazilian paper. Its result
   must match the totals of step 1.

They run back to back, so that both describe the same state of OpenAlex.

## How the data is protected

- **Failures stop the script.** A failed request is retried and then raises an error. It never
  becomes a zero or a skipped group.
- **Raw responses are kept unchanged**, with the request and time of each one.
- **Interrupted runs resume.** A file gets its final name only when it is complete.
- **Definitions cannot be mixed.** A collection refuses files made with other settings.
- **Every run is documented** in `data/manifests/`: dates, query, settings, code and file hashes.
- **Checks decide.** A collection becomes official only when every check passes. Results are in
  `docs/collection_reports/`.

## Known limits of the data

- **Recent years need care.** The collection ends on 30 December 2026, and papers from the last
  months can still be added. Part of the recent growth comes from Zenodo, a repository without peer
  review: 127 Brazilian papers in 2025 and 613 in 2026.
- **Citations need time.** Raw counts favour older papers. FWCI compares each paper with others of
  the same type, year and subfield, using citations from the publication year and the next three
  years. For papers from 2023 on, that window is not finished yet.
- **Some papers have no known country** and cannot be assigned to any country total. A domestic paper
  may also have a foreign author whose country is not recorded.
- **Some author entries have no author ID.** They cannot become nodes in a network. OpenAlex reports
  that most works added between 4 November and 19 December 2025 have such entries.
- **A few papers have very long author lists.** Twenty papers have more than 100 authors, up to
  2,913. They would produce about 91% of all co-author pairs, so the network analysis needs an
  explicit rule for them.
- **Subfields are predicted** by OpenAlex's classifier from title, abstract and venue. The classifier
  was replaced in October 2026, and 1,001 topics changed subfield in November 2026. Results are
  therefore not directly comparable with studies that used earlier OpenAlex data, including our
  BraSNAM 2025 paper.
- **Language is detected** from the title and abstract, not from the full text.

Sources: OpenAlex documentation on
[topics](https://help.openalex.org/data/topics/),
[citations](https://help.openalex.org/data/works/citations/),
[authorships](https://help.openalex.org/data/authorships/) and the
[core corpus](https://help.openalex.org/data/works/corpus/), read on 30 December 2026.
