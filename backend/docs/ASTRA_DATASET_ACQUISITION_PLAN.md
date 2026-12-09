# ASTRA Native — dataset acquisition and licensing gate

**Review date:** 2026-12-09  
**Scope:** Initial text-only, India-first multilingual pretraining corpus  
**Status:** Research register only. No dataset has been downloaded, imported, or approved for training.

## Decision

Start with a bounded investigation of **AI4Bharat IndicCorp v2**. Its dataset card says that datasets created for the work are released under CC0 and reports 24 languages, but the hosted corpus is listed at 275 GB. Do not download the full corpus. First inspect the current repository revision, language/config layout, source composition, and provenance; then evaluate a small, language-balanced streaming sample. The CC0 statement is useful evidence, not a substitute for source-level privacy and rights review. [Dataset card](https://huggingface.co/datasets/ai4bharat/IndicCorpV2).

Do not use **Samanantar** yet. The Hugging Face dataset metadata declares CC-BY-NC-4.0, while the AI4Bharat project page describes CC0 for the packaging and explicitly says the underlying text is not owned by the project. Treat this as a material rights conflict and hold it until the underlying text rights are clarified. [Hugging Face card](https://huggingface.co/datasets/ai4bharat/samanantar) · [AI4Bharat project page](https://indicnlp.ai4bharat.org/samanantar/).

Keep **IndicVoices** out of the initial text-only corpus. It is an audio/transcript resource under CC BY 4.0, with speaker and demographic fields; any transcript-only use needs a separate privacy and field-selection review. [Dataset card](https://huggingface.co/datasets/ai4bharat/IndicVoices).

Exclude **IndicVoices-R** from this phase: the AIKosh listing describes a speech dataset and declares CC BY-ND 4.0. [AIKosh listing](https://aikosh.indiaai.gov.in/home/datasets/details/indicvoices_r.html).

Defer **FineWeb**: it is an English web corpus with ODC-By 1.0 / Common Crawl terms and a very large footprint, so it does not solve the immediate Indic-language coverage problem. [Dataset card](https://huggingface.co/datasets/HuggingFaceFW/fineweb).

## Non-negotiable intake rules

1. Keep one source record per dataset revision and one provenance record per imported file.
2. Record dataset ID, exact revision/commit, config, split, source URL, declared license, license evidence snapshot, retrieval date, file SHA-256, and any filtering performed.
3. Do not treat a repository-level license badge as proof that every upstream text item is rights-cleared.
4. Never place a held or excluded source into the training directory.
5. Run ASTRA's sensitive-content, corruption, duplicate, and train/validation contamination checks after preparation.
6. Keep evaluation data separate from all training and tokenizer-fitting data.
7. A successful automated audit does not establish legal clearance, language quality, or model capability.

## Next execution sequence

- Inspect IndicCorp v2's current file tree and exact language config names.
- Select a bounded streaming sample compatible with the 8 GB RAM / CPU-only laptop.
- Store raw downloads separately from prepared corpus files.
- Build a source manifest with exact revisions and hashes before preprocessing.
- Audit language balance and data quality; do not infer language identity from Unicode script counts alone.
- Only after the sample passes review, decide whether it is suitable for a first controlled training experiment.

See `backend/config/astra_dataset_sources.json` for machine-readable source dispositions.
