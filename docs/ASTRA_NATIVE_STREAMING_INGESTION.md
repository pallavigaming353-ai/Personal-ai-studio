# ASTRA Native streaming corpus ingestion

## Status

The ingestion adapter is implemented, but no external corpus source is approved or acquired. The Sangraha candidate remains HOLD until a reviewer has examined the exact language/component, underlying source rights, privacy implications, attribution duties, and intended model-training use. A dataset-card licence label is not a substitute for reviewing upstream material.

## Dataset structure verified for Sangraha

The public dataset card declares a verified configuration with language splits such as pan, and a text string feature. Its README documents language-level selection using verified/<language-code>. The adapter maps this to Hugging Face Datasets' explicit name=verified, split=pan selection to avoid requesting a generic train split.

Reference: https://huggingface.co/datasets/ai4bharat/sangraha

## Review gate

Before changing a source registry row to APPROVED, a human reviewer must:
1. Pin an immutable 40-character dataset commit SHA.
2. Review the exact subset and language split, not just the dataset landing page.
3. Trace upstream websites, books, PDFs, transcripts, translations, and other contributors.
4. Record source-level evidence for rights to download, transform, and train a model.
5. Confirm commercial/non-commercial limits, attribution, redistribution, and access restrictions.
6. Review personal-data exposure and document the privacy decision.
7. Review language quality, script, dialect, duplication, and contamination risks.
8. Record reviewer identity and date in training_sources/registry.csv.

Do not mark a source approved if any required review is incomplete or uncertain. The registry is an auditable human decision record; it is not legal advice or automated rights certification.

## Local setup

Install the optional dependency only when a source has passed review:

    python -m pip install -e ".[corpus]"

Copy the template to the ignored local data directory:

    New-Item -ItemType Directory -Force training_sources | Out-Null
    Copy-Item docs/ASTRA_NATIVE_SOURCE_REGISTRY_TEMPLATE.csv training_sources/registry.csv

The training_sources/ directory is git-ignored. Never commit raw datasets, source documents, credentials, or private material.

## Bounded extraction

The command below is a shape example only. It will refuse to run unless the registry contains a matching, fully reviewed APPROVED row and the operator passes the explicit confirmation flag. Replace placeholders only after the human review gate has been completed.

    python backend/scripts/stream_hf_corpus.py --dataset ai4bharat/sangraha --config verified --split pan --revision <40-character-commit-sha> --registry training_sources/registry.csv --source-id <reviewed-source-id> --output training_sources/pan_sample.jsonl --max-documents 100 --max-characters 100000 --confirm-source-reviewed

The script streams a maximum of 100 documents / 100,000 characters in this example. Its hard safety ceiling is 10,000 documents / 5,000,000 characters per invocation. It writes a JSONL file and SHA-256 manifest. The manifest does not certify legal rights, privacy, language quality, or readiness for training.

## After extraction

1. Run the corpus preparation script on only reviewed material.
2. Run the corpus audit and inspect every rejection and warning.
3. Have a human review samples across scripts, dialects, and source types.
4. Keep the source registry, extraction manifest, prepared manifest, and audit output together.
5. Do not start model training until all included sources have documented approval and the resulting corpus passes audit and quality review.

A successful extraction is not a successful audit. A successful audit is not proof of legal rights or model quality. ASTRA training remains blocked until both are independently reviewed.
