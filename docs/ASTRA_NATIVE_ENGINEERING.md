# ASTRA Native — Engineering Roadmap and Current Implementation

## Mission

ASTRA Native is an original, locally trainable decoder-only language model. It is not a wrapper around a hosted model, and it must not be described as a frontier-grade assistant until measured evaluations justify that claim.

## Current implementation

- UTF-8 byte tokenizer (259 IDs including PAD/BOS/EOS); supports arbitrary Unicode without downloaded tokenizer files, but is inefficient for language modeling.
- Causal Transformer with learned token/position embeddings, pre-norm Transformer blocks, GELU feed-forward layers, final LayerNorm and tied embedding/output weights.
- Next-token cross-entropy training, AdamW, gradient clipping, held-out file-level validation, resumable optimizer/model state and source-file SHA-256 manifest.
- CPU inference and local checkpoint loading.
- Greedy or sampled decoding with temperature, top-k, top-p and repetition penalty. PAD/BOS are blocked from generation.
- Shared benchmark runner now routes through ASTRA's configured runtime, so identical benchmark cases can run against ASTRA Native, Ollama or an explicitly configured OpenAI-compatible provider.

## Engineering changes in this milestone

- Validate architecture dimensions, context length, dropout and sampling arguments.
- Add configurable model width, layer count, attention heads and dropout to the training CLI.
- Add gradient accumulation, AdamW weight decay and linear warmup controls.
- Add regression tests for causal masking, finite loss, invalid architecture configurations and structural-token suppression.
- Record architecture, parameter count and training hyperparameters in the training manifest.

## CPU-first starter profile

For an Intel i5-class CPU without a discrete NVIDIA GPU, begin with a small model and short context. Example (from `backend/` in a Python 3.12 virtual environment):

```bash
python -m pip install -e ".[local-model,dev]"
python scripts/train_astra_native.py --corpus ./training_corpus --output ../workspaces/astra-native --steps 1000 --batch-size 1 --sequence-length 128 --d-model 128 --layers 2 --heads 4 --grad-accumulation 4 --warmup-steps 50 --save-every 100
```

This is a pipeline smoke run, not enough training to create a capable assistant. Monitor RAM, CPU temperature and elapsed time. Do not increase width/layers/context until the small run is stable. The project currently requires Python >=3.11,<3.14; use Python 3.12 rather than Python 3.14.

## Corpus requirements

Use only material with a clear legal basis and permission for model training. Keep private conversations, credentials, personal data and unlicensed copyrighted corpora out of the dataset. Curate and deduplicate before training. Maintain separate train/validation/test corpora; never use the final test set for training or hyperparameter selection. The current trainer performs a deterministic file-level train/validation split but does not yet provide a separate held-out test split or dataset quality classifier.

For useful assistant behaviour, raw prose alone is insufficient. The next data milestone is a documented JSONL conversation format with explicit system/user/assistant roles, prompt-token loss masking, instruction tuning and multilingual balancing. Do not mix evaluation prompts into training data.

## Benchmark

Run from `backend/`:

```bash
python scripts/evaluate_model.py --category reasoning
python scripts/evaluate_model.py --category cybersecurity
python scripts/evaluate_model.py --category multilingual
python scripts/evaluate_model.py --output ./native-evaluation.json
```

The benchmark saves outputs for human review. It does not auto-grade model quality. For a valid comparison, keep benchmark version, prompts, decoding settings and runtime conditions fixed. Record latency, peak RAM, tokens/second, validation loss, factuality, instruction-following, Hindi/English performance and safety results.

## Known limitations — do not conceal these

- No trained checkpoint or curated training corpus is committed.
- Byte-level tokenization wastes context and compute compared with a trained subword tokenizer.
- The current architecture has no KV cache, rotary embeddings, grouped-query attention, quantization or GPU-specific optimization.
- The trainer is a basic next-token pretraining loop, not a complete supervised instruction-tuning or preference-optimization pipeline.
- A low validation loss does not prove factual accuracy, reasoning ability, safety or assistant usefulness.
- The hosted Render backend should not be expected to hold or train large model weights on ephemeral storage. Train locally; keep checkpoints on local durable storage. Do not commit model weights to Git.

## Next engineering phases

1. **Tokenizer and data:** train a SentencePiece/BPE tokenizer locally; define role-aware JSONL; add dataset validation, deduplication, split manifests and prompt masking.
2. **Architecture:** add rotary position embeddings, a decoder-only attention block, SwiGLU feed-forward, RMSNorm, KV-cache inference and model-size profiles. Preserve a checkpoint version field and migration path.
3. **Training:** add deterministic data loaders, gradient accumulation correctness, learning-rate scheduler, periodic validation, early stopping and atomic checkpoint writes.
4. **Assistant tuning:** supervised fine-tuning on licensed instruction data, multilingual task balance, refusal/safety examples and held-out adversarial tests.
5. **Evaluation:** fixed human-reviewed benchmark, contamination checks, per-language reporting, latency/RAM measurements and regression gates.
6. **Packaging:** local CLI/chat runner, checkpoint integrity verification, model card and reproducible release manifest.

A phase is complete only when code, tests, documentation and measured results exist. No capability should be claimed based on architecture alone.
