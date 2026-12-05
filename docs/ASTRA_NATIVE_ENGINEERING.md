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
- Add regression tests for causal masking, finite loss, invalid architecture configurations and structural-token suppression.\n- Add a conversation JSONL preparation tool with role validation, exact deduplication, a basic credential-pattern scan, deterministic conversation-level train/validation splitting and a dataset manifest.\n- Teach the trainer to consume prepared `train/` and `validation/` folders.\n- Mask system/user prompt tokens from the loss for role-marked conversations; train only on assistant content and assistant EOS. Plain-text corpora retain all-token base-model training.\n- Add a 0.1.0 model card that explicitly identifies this as an untrained engineering release candidate.
- Record architecture, parameter count and training hyperparameters in the training manifest.

## CPU-first starter profile

For an Intel i5-class CPU without a discrete NVIDIA GPU, begin with a small model and short context. Example (from `backend/` in a Python 3.12 virtual environment):

```bash
python -m pip install -e ".[local-model,dev]"
python scripts/prepare_astra_dataset.py --input ./conversations.jsonl --output ./prepared_dataset --validation-ratio 0.1\npython scripts/train_astra_native.py --corpus ./prepared_dataset --output ../workspaces/astra-native --steps 1000 --batch-size 1 --sequence-length 128 --d-model 128 --layers 2 --heads 4 --grad-accumulation 4 --warmup-steps 50 --save-every 100
```

This is a pipeline smoke run, not enough training to create a capable assistant. Monitor RAM, CPU temperature and elapsed time. Do not increase width/layers/context until the small run is stable. The project currently requires Python >=3.11,<3.14; use Python 3.12 rather than Python 3.14.

## Corpus requirements

Use only material with a clear legal basis and permission for model training. Keep private conversations, credentials, personal data and unlicensed copyrighted corpora out of the dataset. Curate and deduplicate before training. Maintain separate train/validation/test corpora; never use the final test set for training or hyperparameter selection. The current trainer performs a deterministic file-level train/validation split but does not yet provide a separate held-out test split or dataset quality classifier.

The preparation tool accepts one JSON object per JSONL line with a `messages` array; each message has a `role` (`system`, `user` or `assistant`) and non-empty string `content`. It splits whole conversations before training, so messages from one conversation cannot leak across the train/validation boundary. It removes exact duplicate conversations and rejects a small set of credential-like patterns. This scan is not a substitute for manual review or a comprehensive PII detector. For role-marked data, the trainer now masks system and user tokens with `-100` and computes loss only on assistant content plus assistant EOS. Plain-text `.txt` corpora remain supported as all-token base-model pretraining. Do not mix evaluation prompts into training data.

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

1. **Tokenizer and data:** replace byte tokenization with a versioned SentencePiece/BPE tokenizer and add richer PII/secret review and dataset quality checks.
2. **Architecture:** add rotary position embeddings, a decoder-only attention block, SwiGLU feed-forward, RMSNorm, KV-cache inference and model-size profiles. Preserve a checkpoint version field and migration path.
3. **Training:** add deterministic data loaders, gradient accumulation correctness, learning-rate scheduler, periodic validation, early stopping and atomic checkpoint writes.
4. **Assistant tuning:** supervised fine-tuning on licensed instruction data, multilingual task balance, refusal/safety examples and held-out adversarial tests.
5. **Evaluation:** fixed human-reviewed benchmark, contamination checks, per-language reporting, latency/RAM measurements and regression gates.
6. **Packaging:** local CLI/chat runner, checkpoint integrity verification, model card and reproducible release manifest.

A phase is complete only when code, tests, documentation and measured results exist. No capability should be claimed based on architecture alone.
\n## 0.1.0 release-candidate status\n\nThe model card is at `models/astra-native/0.1.0/MODEL_CARD.md`. This is an engineering release candidate only: no trained weights, curated corpus, verified benchmark scores or executed test results are included. Do not publish it as a capable pretrained assistant. A stable trained-model release requires a documented training run, held-out evaluation, regression tests, safety review and checkpoint hash.\n