# ASTRA Native — Engineering Roadmap and Current Implementation

## Mission

ASTRA Native is an original, locally trainable decoder-only language model. It is not a wrapper around a hosted model and is not frontier-grade absent measured evidence.

## Implemented architecture

- Decoder-only Transformer with RoPE, RMSNorm, SwiGLU, grouped-query attention (GQA), tied token/output embeddings and configurable depth, width and context length.
- ASTRA-owned byte-fallback BPE tokenizer. UTF-8 byte IDs preserve coverage for Hindi, English and mixed Unicode scripts; BPE merges improve token efficiency when learned from the training partition. Legacy byte tokenizer remains available.
- Per-layer KV caching for incremental autoregressive decoding, PyTorch SDPA with an offset-aware causal mask, and a manual attention fallback.
- Optional INT8 KV-cache quantization. It stores quantized K/V tensors and scales but dequantizes for attention; speed or total-memory gains are not assumed without target-hardware benchmarks.
- Local CPU generation, greedy/sampled decoding and checkpoint integrity validation.
- Verified model weights are now cached in-process between inference requests. Cache identity includes checkpoint file metadata; a changed checkpoint file produces a new cache key. The normal loader verifies the manifest and SHA-256 on cache misses. Cache is limited to two model/device/signature entries.

## Training pipeline

The local training pipeline is implemented in `backend/scripts/`:

1. `prepare_astra_corpus.py` reads local UTF-8 TXT/MD/JSONL sources, normalizes and deduplicates documents, and creates conversation-level train/validation splits.
2. `audit_astra_corpus.py` checks source integrity, configured script coverage, heuristic sensitive-data patterns and train/validation near-duplicate contamination. Training requires an APPROVED report and an explicit operator rights attestation.
3. `train_astra_native.py` trains from scratch with AdamW, warmup/cosine learning-rate scheduling, gradient accumulation, gradient clipping, periodic validation, optional script-balanced sampling, optional gradient checkpointing, resume state and atomic checkpoint writes.
4. `evaluate_astra_native.py` evaluates only against the exact held-out corpus bound to the checkpoint provenance and can generate human-review scorecards. Automated substring checks are smoke tests, not capability scores.

Install from `backend/` in a Python 3.12 environment:

```bash
python -m pip install -e ".[local-model,dev]"
python scripts/prepare_astra_corpus.py --input ./source_corpus --output ./prepared_corpus --validation-ratio 0.1
python scripts/audit_astra_corpus.py --corpus ./prepared_corpus --rights-attested
python scripts/train_astra_native.py --corpus ./prepared_corpus --output ../workspaces/astra-native --steps 300 --batch-size 1 --sequence-length 128 --d-model 128 --layers 2 --heads 4 --kv-heads 2 --grad-accumulation 4 --warmup-steps 25 --save-every 100 --tokenizer bpe --tokenizer-vocab-size 1024
```

The corpus must be lawfully usable for model training. Do not include private chat histories, credentials, personal data or unlicensed material. The audit uses heuristics and does not certify legal rights or comprehensively detect PII. Human review remains mandatory.

## Checkpoint format 4

A trained output directory includes `config.json`, `model.pt`, `training_state.pt`, `training_manifest.json`, `checkpoint_manifest.json`, and `astra_bpe.json` when BPE is selected. The checkpoint manifest binds architecture, tokenizer and weights using SHA-256 hashes. Writes use temporary files and atomic replacement; the integrity manifest is published last. Resume requires matching architecture, precision and tokenizer provenance.

The loader rejects missing, incomplete, tampered or incompatible checkpoints. There is no automatic migration of older checkpoint formats.

## Runtime and deployment

ASTRA Native is selected explicitly through `MODEL_PROVIDER=astra_native`. It runs locally and does not silently fall back to Ollama or a hosted API. A valid checkpoint and PyTorch runtime must exist at `NATIVE_MODEL_DIR`; the hosted service does not currently contain trained weights. Do not place large training outputs on ephemeral hosted-service storage or commit model weights to Git.

The inference cache reduces repeated checkpoint deserialization for a running process. It does not make a missing checkpoint available, does not accelerate first load, and does not establish model quality.

## Release gates and limitations

- No trained checkpoint or independently verified capability benchmark is included in this repository.
- Training is next-token learning with assistant-target masking for role-marked conversations. It is not preference optimization or a complete alignment pipeline.
- Script-block coverage is not language identification and does not prove fluency in every Indian language.
- Low validation loss does not prove factuality, reasoning, instruction following or safety.
- Run the regression suite, fixed held-out multilingual and adversarial evaluations, independent human review, and target-hardware latency/RAM benchmarks before any public model-quality claim.

## Current status

Engineering implementation only. The architecture, tokenizer, training pipeline, checkpoint loader and evaluation scaffolding exist. A capable model release still requires an approved corpus, actual training, verified checkpoint, held-out evaluation and safety review.
