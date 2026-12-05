# ASTRA Native — Engineering Roadmap and Current Implementation

## Mission

ASTRA Native is an original, locally trainable decoder-only language model. It is not a wrapper around a hosted model and is not frontier-grade absent measured evidence.

## Current implementation

- SentencePiece Unigram tokenizer is now the default training tokenizer, with byte-fallback coverage for Unicode and reserved ASTRA IDs: PAD=256, BOS=257, EOS=258, UNK=259. A legacy byte tokenizer remains available with 259 IDs.
- Decoder-only Transformer with rotary position embeddings (RoPE), RMSNorm pre-normalization, SwiGLU feed-forward blocks and tied token/output embeddings.
- Per-layer compact key/value caching for incremental autoregressive decoding. GQA stores fewer KV heads than query heads; KV heads are expanded only for attention computation. The cache is rebuilt from the sliding context when the configured context window is full.
- Role-marked conversation training masks system/user tokens and learns assistant content plus assistant EOS. Plain text remains supported for base-model pretraining.
- Versioned checkpoint manifest (format 4) records architecture, tokenizer type/file/vocabulary, training step and SHA-256 hashes for weights and tokenizer. Model, optimizer/RNG training state and JSON manifests are written through temporary files and atomically replaced; the integrity manifest is published last.
- Loader verifies manifest version, model weights and tokenizer integrity. Checkpoints without a manifest are rejected; automatic migration is not supported.
- Loader also verifies that the architecture stored in the checkpoint manifest exactly matches config.json before constructing the model.
- Gradient-accumulation windows are anchored to the resume step; the final partial window is normalized by its actual number of microbatches.
- Runtime formats role markers in lowercase to match training serialization.
- Local CPU inference and sampled/greedy decoding. Attention uses PyTorch scaled-dot-product attention when available, with a manual correctness fallback and an offset-aware mask for cached decoding. Optional per-token/per-KV-head symmetric INT8 cache quantization stores int8 K/V tensors plus FP32 scales; it dequantizes cached values for attention and is opt-in.

## Training setup

Install from `backend/` in a Python 3.12 environment:

```bash
python -m pip install -e ".[local-model,dev]"
python scripts/prepare_astra_dataset.py --input ./conversations.jsonl --output ./prepared_dataset --validation-ratio 0.1
python scripts/train_astra_native.py --corpus ./prepared_dataset --output ../workspaces/astra-native --steps 1000 --batch-size 1 --sequence-length 128 --d-model 128 --layers 2 --heads 4 --kv-heads 2 --grad-accumulation 4 --warmup-steps 50 --save-every 100 --tokenizer sentencepiece --tokenizer-vocab-size 1024
```

SentencePiece is trained on training partition documents only, never validation data. It uses Unigram segmentation, byte fallback and fixed ASTRA special-token IDs. Use `--tokenizer byte` only for legacy experiments. Do not change tokenizer when resuming a checkpoint; the trainer verifies its hash.

This starter run validates the pipeline; it is not enough to create a capable assistant. Monitor RAM, CPU temperature and elapsed time. Project Python support is >=3.11,<3.14; use Python 3.12 rather than 3.14.

## Dataset and legal requirements

The preparation tool accepts one JSON object per JSONL line with a `messages` array. Each message has `role` (system/user/assistant) and non-empty string `content`. It deduplicates exact conversations and splits whole conversations into train/validation. Its credential scan is basic, not comprehensive PII detection. Human review and a clear legal basis for each training source are mandatory. Exclude private chats, credentials, personal data and unlicensed material. Keep a separate test set outside training and tuning.

## Checkpoint format 4

A trained output directory contains `config.json`, `model.pt`, `training_state.pt`, `training_manifest.json`, `checkpoint_manifest.json`, and (for SentencePiece) `tokenizer.model`.

The checkpoint manifest binds model weights and tokenizer assets using SHA-256. Loader compatibility: format 4 is required for the RoPE/RMSNorm/SwiGLU architecture. Format 2 and older checkpoints require retraining; automatic weight migration is not supported. Unknown manifest versions, mismatched vocabularies or modified assets fail closed.

## Benchmark and release gates

Run regression tests in a supported Python/PyTorch environment before release. Run the CPU benchmark with `python scripts/benchmark_astra_native.py --model-dir ../workspaces/astra-native --new-tokens 64 --warmup 2 --runs 5 --compare-kv-int8`. Add `--compare-int8` to also measure dynamic INT8 Linear layers. The benchmark records per-run latency, tokens/second, parameter count, process peak RSS, and FP32-vs-INT8 latency/throughput ratios. Compare identical prompts and settings on the same hardware/software stack. Peak RSS is process-wide, not model-only memory; compare only on the same hardware/software stack. Run the benchmark suite with fixed prompts/settings and record latency, peak RAM, tokens/second, validation loss, factuality, instruction following, Hindi/English and other language results, and safety review. No test or benchmark result is claimed until actually executed.

## Known limitations

- SentencePiece improves token efficiency but does not itself create language knowledge or assistant competence.
- GQA and SDPA code paths are implemented, but no performance benefit is claimed until measured on target hardware. SDPA backend selection is controlled by PyTorch/device support. Dynamic INT8 Linear quantization and INT8 KV-cache quantization are optional; KV-cache quantization dequantizes for attention and may trade latency for lower cache storage. Neither speedups nor lower process peak RSS are guaranteed.
- Training is basic next-token learning, not complete supervised instruction tuning or preference optimization.
- No trained checkpoint or benchmarked capability is included in this repository.
- Low validation loss does not prove factual accuracy, reasoning, safety or usefulness.
- Do not train large weights on ephemeral hosted service storage or commit weights to Git.

## Next phases

1. Architecture optimization: run reproducible FP32-vs-INT8 Linear and KV-cache benchmarks on target CPUs; evaluate output deviation, latency, cache bytes and process peak RSS before enabling either optimization by default.
2. Training: deterministic loaders, scheduler, periodic validation and atomic checkpoint writes.
3. Assistant tuning: licensed instruction data, multilingual balance and adversarial safety tests.
4. Evaluation: held-out contamination-resistant benchmark, per-language metrics, latency/RAM and regression gates.
5. Packaging: local CLI, model card, reproducible release manifest and downloadable checkpoint.

## 0.1.0 status

Engineering release candidate only. There are no trained weights, curated corpus, verified benchmark scores or executed test results. Do not publish it as a capable pretrained assistant.
