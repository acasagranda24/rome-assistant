# Data card — ROME job sheets (domains M and K)

## Source
- **Dataset**: Répertoire Opérationnel des Métiers et des Emplois (ROME 4.0), France Travail,
  published on data.gouv.fr — resource "Toutes les données du ROME" (JSON export).
- **Version**: 62, published 19 October 2026 (`version.txt` in the archive).
- **URL**: https://api.francetravail.fr/api-nomenclatureemploi/v1/open-data/json
- **Licence**: Licence Ouverte / Open Licence (Etalab).

## Selection (why 541 documents)
The full ROME has 1,923 job sheets. The project asks for about 500 documents, so we kept two complete,
coherent "grands domaines":

| Domain | Name | Job sheets |
|---|---|---|
| M | Support à l'entreprise (IT, HR, finance, accounting, marketing, admin) | 222 |
| K | Services à la personne et à la collectivité (social, security, teaching, law, cleaning) | 319 |
| **Total** | 23 professional sub-domains | **541** |

Why: these two domains cover most tertiary careers and many career changes between them
(e.g. administrative assistant → medical secretary). The other domains give natural
out-of-corpus questions (baker, plumber, nurse) to test whether the assistant refuses to answer.

## Content of one document
Each job sheet has: code (e.g. `M1805`) and title; 2,689 alternative job titles in total (≈5 per
job); definition (median 627 characters); access conditions (median 206 characters);
savoir-faire grouped by stakes; savoir-être; savoirs (certifications, tools, knowledge); work
contexts (hours, conditions, employment status, structures); sectors; ordered list of
mobilities (5,101 in total, 76% to jobs inside our corpus).

## Cleaning
- **Encoding**: the files are ISO-8859-15 (latin-9), not UTF-8. A cp1252 decoding looked right but
  turned "œ" into "½" ("mettre en ½uvre", 1,264 occurrences). Detected by reading the data; fixed.
- Whitespace and non-breaking spaces normalised, typographic apostrophes unified.
- Duplicate items in lists removed; empty fields checked (0 empty definitions, 0 empty access texts).
- Mobilities parsed from `"M1802 - Title"` into code + title, flagged `in_corpus` true/false.
- Domain names added from the main ROME tree (`arborescence_principale`).

## Chunking
One chunk per section of a sheet, because user questions target one aspect (diploma, hours, skills,
career change):

| Section | Chunks | Median tokens (e5) |
|---|---|---|
| presentation (titles + definition) | 541 | 219 |
| acces | 541 | 85 |
| savoir_faire (split if > 1,200 chars) | 1,396 | 259 |
| savoirs + savoir-être (split if > 1,200 chars) | 727 | 248 |
| contextes + sectors | 541 | 141 |
| mobilites | 541 | 188 |
| **Total** | **4,287** | |

Each chunk starts with `Métier : <title> (code ROME <code>) — domaine : <domain>` so that it can be
understood on its own. Before splitting, 268 savoir-faire sections exceeded the 512-token limit of
the embedding model. After splitting, none does, except 9 presentation chunks (jobs with very many
alternative titles), which are truncated.

Metadata on every chunk: `chunk_id`, `code`, `title`, `domain` (M/K, used as a search filter), `section`.

## Known limitations
- No salaries, no job-offer statistics, no geography.
- The texts are written by France Travail in a normalised style. They are short and sometimes generic.
- 24% of mobilities lead to jobs outside the corpus.
