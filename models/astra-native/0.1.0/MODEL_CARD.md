# ASTRA Native 0.1.0 — Model Card

## Release status

**Engineering implementation only — not a trained public model.**

This repository contains the ASTRA Native architecture, tokenizer, local training pipeline, inference loader and evaluation scaffolding. It does not contain trained model weights or a verified assistant-quality benchmark. No claim of conversational competence, reasoning quality, factual reliability or safety is made.

## Intended use

- Research and experimentation with a small decoder-only Transformer.
- Local, from-scratch training on a corpus the operator is legally permitted to use.
- Engineering tests of tokenization, causal language modelling, checkpoint integrity and evaluation workflows.

## Not intended for

- Production user-facing assistance without further training and evaluation.
- High-impact decisions.
- Autonomous actions, unsupervised code execution or unsupervised cybersecurity operations.
- Use cases that assume factuality, robust multilingual performance or safety without independent validation.

## Architecture

- PyTorch decoder-only Transformer.
- Rotary position embeddings (RoPE), RMSNorm pre-normalization and SwiGLU feed-forward blocks.
- Grouped-query attention (GQA), with fewer key/value heads than query heads.
- Tied token embeddings and output projection.
- ASTRA-owned byte-fallback BPE tokenizer. UTF-8 byte IDs preserve Unicode coverage; learned merges provide more compact tokenization. A legacy byte tokenizer is retained.
- Incremental per-layer KV cache; SDPA where supported and a manual attention fallback.
- Optional INT8 KV-cache quantization; stored values are dequantized for attention. No speed or end-to-end memory benefit is claimed without measurement.

## Training

The local training pipeline prepares TXT, MD and schema-checked JSONL sources, deduplicates documents and creates conversation-level train/validation splits. Role-marked conversations mask system/user tokens from the loss and train on assistant content plus assistant EOS. Plain-text documents are supported for base-model next-token pretraining.

The trainer includes AdamW, warmup/cosine scheduling, gradient accumulation, clipping, periodic validation, optional script-balanced sampling, optional gradient checkpointing, resumable optimizer/RNG state and atomic checkpoint writes. Training is from scratch; a short run is only a pipeline smoke test, not a capable assistant.

Training requires a corpus audit report with explicit operator rights attestation. The audit uses heuristic checks and does not establish legal rights or comprehensively detect personal data. Human review and a documented legal basis for every training source remain mandatory. Do not include private conversations, credentials, personal data or unlicensed material.

## Checkpoints and inference

Checkpoint format 4 binds architecture, tokenizer assets and model weights using SHA-256 hashes. The loader fails closed for missing, incomplete, tampered or incompatible checkpoints. No automatic migration of older formats is supported.

The local runtime caches verified model weights in-process between requests and invalidates the cache when checkpoint file metadata changes. This reduces repeated deserialization but does not replace a valid checkpoint or improve the model's learned capabilities.

ASTRA Native runs only when explicitly selected and does not silently fall back to an external provider.

## Known limitations

- No trained weights are included.
- No independently verified capability, factuality, safety or multilingual benchmark scores are available.
- Script-block balance is not language identification and does not prove quality in each Indian language.
- Next-token training is not complete instruction tuning or preference optimization.
- Low validation loss is not evidence of reasoning, factual accuracy, instruction following or safe behaviour.
- INT8 KV-cache quantization may trade compute for storage; benchmark on target hardware before enabling it in production.

## Release gates

Before describing a checkpoint as a stable assistant model:

1. Train on a documented, legally cleared corpus and preserve provenance.
2. Keep a separate held-out test set that is never used for training or tuning.
3. Run the automated regression suite on a supported Python/PyTorch environment.
4. Evaluate factuality, instruction following, coding, safety and each target language using fixed test cases and independent human review.
5. Record exact checkpoint hashes, training configuration, validation/test metrics, CPU/RAM, latency and tokens per second.
6. Publish limitations and known failure modes alongside the exact checkpoint.

## Reproducibility

Use Python 3.12 (the project supports Python >=3.11,<3.14). Keep corpora and model checkpoints outside Git. See [ASTRA Native Engineering](../../../docs/ASTRA_NATIVE_ENGINEERING.md) for the current training and evaluation commands.
