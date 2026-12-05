# ASTRA Native 0.1.0 — Model Card

## Release status

**Status: Engineering release candidate — not a trained public model.**

This repository contains the architecture, local training pipeline, inference loader and evaluation scaffolding. It does not contain trained model weights. No claim of conversational competence, reasoning quality, factual reliability or safety is made.

## Intended use

- Research and experimentation with a small decoder-only Transformer.
- Local, from-scratch training on data the operator has permission to use.
- Engineering demonstrations of tokenizer, causal language modelling and assistant-target masking.

## Not intended for

- Production user-facing assistance.
- Medical, legal, financial, emergency or other high-impact decisions.
- Autonomous actions, cybersecurity operations or unsupervised code execution.
- Any use that assumes factuality, robust multilingual ability or safety without independent evaluation.

## Architecture

- PyTorch decoder-only Transformer.
- UTF-8 byte-level tokenizer with 259 IDs (256 byte values plus PAD/BOS/EOS).
- Learned token and position embeddings.
- Pre-norm Transformer encoder blocks with causal attention mask and GELU feed-forward layers.
- Final LayerNorm and tied input/output embeddings.
- Configurable width, depth, attention heads, context length and dropout.

## Training

Role-marked JSONL conversations are converted into conversation-level train/validation splits. Exact duplicates are removed. A basic credential-pattern scan rejects some obvious secrets. During training, loss is computed on assistant content and assistant EOS tokens; system and user prompt tokens are context only. Plain-text documents remain supported for base-model pretraining with all-token loss.

The secret scan is not comprehensive PII detection. Human review and a documented legal basis for every training source remain mandatory. Do not include private chat histories, credentials, personal data or unlicensed copyrighted material.

## Known limitations

- Byte-level tokenization is inefficient compared with a trained subword tokenizer.
- No rotary embeddings, RMSNorm, SwiGLU, grouped-query attention or KV cache.
- No supervised preference optimization.
- No trained weights are included.
- No verified benchmark scores, safety certification or contamination audit are available.
- A validation loss is not evidence of assistant quality.

## Reproducibility

The training manifest records architecture, hyperparameters, data file hashes, split counts and step count. Keep datasets and checkpoints outside Git. Keep a separate held-out test set that is never used for training or tuning.

## Release gates for a trained model

Before calling any checkpoint a stable model release:
1. Train on a documented, legally cleared corpus.
2. Preserve dataset provenance and a held-out test set.
3. Run the automated regression suite on a supported Python/PyTorch environment.
4. Evaluate factuality, instruction following, coding, multilingual behaviour and safety with fixed prompts.
5. Record CPU/RAM, latency, tokens/second, training steps and validation/test metrics.
6. Review generated samples manually and publish limitations alongside the exact checkpoint hash.
