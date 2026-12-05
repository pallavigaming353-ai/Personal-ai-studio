# ASTRA Native multilingual corpus plan

**Status: corpus not yet assembled; training is blocked.** This document is a sourcing and review plan, not a statement that any external dataset has been downloaded, approved, or used.

## Non-negotiable rules

1. Keep raw datasets, derived corpora, manifests containing local paths, and checkpoints outside Git. The repository ignores `training_sources/`, `training_prepared/`, and `workspaces/`.
2. Do not use private conversations, support tickets, credentials, personal files, or scraped material without documented training rights.
3. A dataset card's top-level licence is not enough when the collection aggregates third-party sources. Review the exact subset, upstream source terms, attribution requirements, non-commercial restrictions, privacy notes, and redistribution terms.
4. Record the dataset revision, source URL, subset, licence evidence URL, acquisition date, language label, script, and approval decision in the source registry.
5. Keep language labels separate from script counts. Unicode block detection can count writing systems; it cannot reliably identify a language, dialect, transliteration, or text quality.
6. Human review is required for language labels, source rights, PII, quality, and suitability. The automated audit is a screening tool, not legal advice or a guarantee that every sensitive record is detected.
7. Never mark a corpus approved merely to bypass the trainer gate. Rights attestation means the operator has reviewed and has permission for every included source.

## 22 scheduled languages: coverage checklist

The target is all 22 languages, not just the languages that share Devanagari or the 11 languages in older parallel corpora. Multiple scripts and romanized text must be represented as separate, explicitly labelled varieties where applicable.

| Language | ISO 639-3 code | Sangraha verified split | Common script coverage to review |
|---|---|---|---|
| Assamese | asm | asm | Assamese/Bengali |
| Bengali | ben | ben | Bengali |
| Bodo | brx | brx | Devanagari |
| Dogri | doi | doi | Devanagari |
| Gujarati | guj | guj | Gujarati |
| Hindi | hin | hin | Devanagari; Roman transliteration as a separate variety |
| Kannada | kan | kan | Kannada |
| Kashmiri | kas | kas | Perso-Arabic and Devanagari |
| Konkani | gom | gom | Devanagari; Roman and other community varieties require explicit labels |
| Maithili | mai | mai | Devanagari |
| Malayalam | mal | mal | Malayalam |
| Manipuri (Meitei) | mni | mni | Meitei Mayek and Bengali |
| Marathi | mar | mar | Devanagari |
| Nepali | npi | nep | Devanagari |
| Odia | ori | ori | Odia |
| Punjabi | pan | pan | Gurmukhi; Shahmukhi/Arabic-script data as a separate variety |
| Sanskrit | san | san | Devanagari and source-specific traditional scripts |
| Santali | sat | sat | Ol Chiki; other script varieties separately labelled |
| Sindhi | snd | snd | Perso-Arabic and Devanagari |
| Tamil | tam | tam | Tamil |
| Telugu | tel | tel | Telugu |
| Urdu | urd | urd | Perso-Arabic; Roman transliteration as a separate variety |

The Sangraha split identifiers above follow its current dataset card; they should not be assumed interchangeable with two-letter language tags or other catalogues' identifiers. Validate them against the exact pinned revision before extraction.

This table is a coverage checklist, not a claim that the current corpus contains these languages. Ask qualified reviewers to validate language/script metadata and regional varieties.

## Candidate sources for review (not pre-approved)

### 1. AI4Bharat Sangraha

- Dataset: https://huggingface.co/datasets/ai4bharat/sangraha
- Dataset card declares CC BY 4.0 and describes verified, unverified, and synthetic components.
- It is a strong candidate to evaluate for pretraining coverage, but the three components have different provenance. Review the card, paper, component, language subset, and upstream source terms before approving any portion.
- Do not download the full corpus onto the current 8 GB laptop. Start with a small, language-balanced sample only after a source-level review and a streaming/Parquet ingestion path is implemented.
- A CC BY label on the dataset package does not remove obligations or uncertainty around third-party source material. Preserve attribution and provenance.

### 2. AI4Bharat Samanantar

- Project page: https://indicnlp.ai4bharat.org/samanantar/
- Hugging Face dataset: https://huggingface.co/datasets/ai4bharat/samanantar
- Covers 11 Indic languages paired with English, not all 22 scheduled languages.
- Important licence discrepancy: the project page describes the packaging as CC0 while the Hugging Face dataset card currently displays CC-BY-NC-4.0. Do not use it for ASTRA training, especially any commercial use, until the dataset maintainers and exact release terms resolve this discrepancy in writing.

### 3. AI4Bharat IndicCorp

- Project page: https://indicnlp.ai4bharat.org/corpora/
- It was assembled from scraped websites, news, magazines, and books. Public availability alone is not proof that every underlying text grants model-training rights.
- Do not ingest it until the exact release, source-level terms, and permitted uses are reviewed.

### 4. Government / institutional sources

- BHASHINI and AIKosh may expose language resources, but access, licence, and allowed downstream model-training use must be checked per dataset and version. A government portal or public download is not itself a training licence.
- Prefer sources with explicit, compatible licences, provenance, language labels, and privacy documentation.

## Recommended acquisition sequence

1. Review Sangraha's dataset card and paper, starting with the **verified** component and one small subset per language. Do not treat the dataset-level licence as a substitute for provenance review.
2. Build a source registry row for each dataset component and language subset; mark uncertain items `HOLD`, not approved.
3. Use a streaming/Parquet reader to extract only approved text fields into local UTF-8 JSONL. The current ASTRA corpus-preparation script accepts `.txt`, `.md`, and schema-checked `.jsonl`; it does not directly ingest Parquet.
4. Preserve the source dataset ID, revision, row ID, language code, script/variety, source licence, and attribution in a sidecar provenance manifest.
5. Run PII and secret screening, deduplication, language/script quality sampling, and train/validation contamination checks. Manually inspect representative samples for every language and script.
6. Only after all included sources are rights-cleared and the human review is complete, run the existing ASTRA preparation and audit scripts. Keep validation documents held out from tokenizer training and model training.
7. Run a tiny CPU pipeline smoke test first. This validates code paths only; it does not demonstrate useful language-model quality.

## Local folder layout

Create these folders locally (they are intentionally Git-ignored):

```text
training_sources/
  registry.csv
  raw/
    <dataset-id>/
  normalized/
training_prepared/
  train/
  validation/
  prepared_manifest.json
  quality_report.json
workspaces/
  astra-native/
```

Copy `docs/ASTRA_NATIVE_SOURCE_REGISTRY_TEMPLATE.csv` to `training_sources/registry.csv` and fill it in for each exact source/subset. Never commit raw datasets, registry entries containing private local paths, or checkpoints.

## Existing pipeline

From the `backend` directory, once approved UTF-8 sources are in `../training_sources/normalized`:

```bash
python scripts/prepare_astra_corpus.py --input ../training_sources/normalized --output ../training_prepared --validation-ratio 0.1 --seed 42 --min-chars 40
python scripts/audit_astra_corpus.py --corpus ../training_prepared
```

The audit should remain `BLOCKED` until rights are explicitly attested. Only after a human has reviewed every source and confirmed permission should the operator use `--rights-attested`. An `APPROVED` result means the configured automated checks passed; it is not legal certification or model-release approval.

## Compute reality

The current development machine has 8 GB RAM and CPU-only PyTorch. It can run tests, ingestion experiments, and very small pipeline smoke tests. It is not a practical machine for pretraining a competitive multilingual language model. Keep the first run deliberately small and do not advertise it as a trained or capable assistant. The native architecture currently has no verified trained checkpoint.
