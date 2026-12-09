# ASTRA Native — dataset acquisition and licensing gate

**Review date:** 2026-12-09  
**Scope:** Initial text-only pretraining corpus: Hindi, Hinglish, and English only  
**Status:** Research register only. No dataset has been downloaded, imported, or approved for training.

## Decision

Use **AI4Bharat IndicCorp v2** only for Hindi and English in the initial model corpus. The inspected dataset revision is `2d7285e6ce14fdb3fb2449c9f89427b9f582ac3f`; the README maps Hindi to `data/hi-1.txt`, `data/hi-2.txt`, and `data/hi-3.txt`, and English to `data/en.txt`. These source files are tens of gigabytes each, so do not download them in full. The dataset card states CC0 for datasets created as part of the work, but this is not independent legal clearance. Review source provenance and privacy before any training use. [Dataset card](https://huggingface.co/datasets/ai4bharat/IndicCorpV2) · [Pinned README](https://huggingface.co/datasets/ai4bharat/IndicCorpV2/blob/2d7285e6ce14fdb3fb2449c9f89427b9f582ac3f/README.md).

Do not use **Samanantar** yet. The Hugging Face dataset metadata declares CC-BY-NC-4.0, while the AI4Bharat project page describes CC0 for the packaging and explicitly says the underlying text is not owned by the project. Treat this as a material rights conflict and hold it until the underlying text rights are clarified. [Hugging Face card](https://huggingface.co/datasets/ai4bharat/samanantar) · [AI4Bharat project page](https://indicnlp.ai4bharat.org/samanantar/).

Keep **IndicVoices** out of the initial text-only corpus. It is an audio/transcript resource under CC BY 4.0, with speaker and demographic fields; any transcript-only use needs a separate privacy and field-selection review. [Dataset card](https://huggingface.co/datasets/ai4bharat/IndicVoices).

Exclude **IndicVoices-R** from this phase: the AIKosh listing describes a speech dataset and declares CC BY-ND 4.0. [AIKosh listing](https://aikosh.indiaai.gov.in/home/datasets/details/indicvoices_r.html).

Defer **FineWeb**: it is an English web corpus with ODC-By 1.0 / Common Crawl terms and a very large footprint, so it does not solve the immediate Indic-language coverage problem. [Dataset card](https://huggingface.co/datasets/HuggingFaceFW/fineweb).

## Initial language policy

- **Hindi:** import only bounded samples from the three verified IndicCorp v2 Hindi shards.
- **English:** import only a bounded sample from the verified IndicCorp v2 English file.
- **Hinglish:** IndicCorp v2 does not provide a verified Hinglish subset. Import Hinglish only from a separate locally curated or independently rights-reviewed code-mixed source using `--hinglish-file`. Do not relabel Hindi or English data as Hinglish.
- Do not import other languages into the initial ASTRA Native base-model corpus. This is a deliberate initial product scope, not a statement that ASTRA can never support other languages later.

## Bounded importer

`backend/scripts/import_indiccorp_sample.py` streams only a bounded prefix from each source shard and applies deterministic reservoir sampling. It pins the inspected Hugging Face revision, writes raw samples to a separate directory, hashes the imported files and scanned prefixes, and records errors. The default limits are 50,000 lines scanned per shard and at most 5,000 sampled documents per language. The sample is not a corpus-wide random sample and must be reviewed before use.

From `backend/`:

```powershell
pip install -e .[corpus]
python scripts/import_indiccorp_sample.py --output-dir data/raw/astra-pilot --languages hindi,english
```

To include a separately prepared Hinglish file (one UTF-8 document per line):

```powershell
python scripts/import_indiccorp_sample.py --output-dir data/raw/astra-pilot --languages hindi,hinglish,english --hinglish-file data/sources/hinglish.txt
```

The output directory must be new or empty. Importing does not attest rights, clear personal data, or approve training. Inspect `source_sample_manifest.json` before proceeding. The importer exits non-zero if any requested language/shard fails.

## Non-negotiable intake rules

1. Keep one source record per dataset revision and one provenance record per imported file.
2. Record dataset ID, exact revision/commit, config, split, source URL, declared license, license evidence snapshot, retrieval date, file SHA-256, and any filtering performed.
3. Do not treat a repository-level license badge as proof that every upstream text item is rights-cleared.
4. Never place a held or excluded source into the training directory.
5. Run ASTRA's sensitive-content, corruption, duplicate, and train/validation contamination checks after preparation.
6. Keep evaluation data separate from all training and tokenizer-fitting data.
7. A successful automated audit does not establish legal clearance, language quality, or model capability.

## Next execution sequence

- Run the bounded importer and inspect every per-language/shard result and partial-prefix hash.
- Supply a separately rights-reviewed Hinglish source; do not synthesize a Hinglish dataset label from Hindi or English.
- Store raw samples separately from prepared corpus files.
- Review the source manifest, rights, privacy, language quality, and duplicate findings before preprocessing.
- Audit language balance and data quality; do not infer language identity from Unicode script counts alone.
- Only after the sample passes review, decide whether it is suitable for a first controlled training experiment.

See `backend/config/astra_dataset_sources.json` for machine-readable source dispositions.
