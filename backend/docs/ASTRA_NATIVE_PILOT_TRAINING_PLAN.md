# ASTRA Native — controlled first training plan

## Current gate

The sanitized pilot corpus contains 9,999 documents (8,999 train / 1,000 validation).
Its latest automated audit has no content/PII blockers, but remains **BLOCKED** because
source-level training rights have not been attested. Do not bypass that gate, pass
`--rights-attested`, or start corpus-based tokenizer fitting/model training until
the source permissions are reviewed and the audit is legitimately cleared.

## Stage 1 — tokenizer diagnostic (after corpus approval)

From `backend/`:

```powershell
& "$HOME\.venvs\astra312\Scripts\python.exe" scripts\evaluate_astra_tokenizer.py --corpus data\prepared\astra-pilot-sanitized --output data\reports\astra-pilot-tokenizer-evaluation.json --vocab-size 512 --max-train-chars 50000 --max-eval-chars 12000 --max-documents 256
```

This fits ASTRA byte-fallback BPE on a deterministic, bounded sample of the training
split and compares it with byte-level tokenization on a separate bounded validation
sample. It reports token fertility, UTF-8 bytes/token, exact round-trip integrity,
replacement characters, fit time, and dominant Unicode-script breakdowns. Script
groups are not language labels. The report deliberately requires human review.

## Stage 2 — controlled CPU engineering pilot (after approval)

The first run is an engineering smoke pilot, not a quality-training claim. On the
8 GB RAM Intel CPU target, start conservatively with byte tokenization to avoid the
current Python BPE trainer's expensive full-corpus merge fitting:

```powershell
& "$HOME\.venvs\astra312\Scripts\python.exe" scripts\train_astra_native.py --corpus data\prepared\astra-pilot-sanitized --output ..\workspaces\astra-native-pilot --steps 100 --batch-size 1 --sequence-length 128 --d-model 64 --layers 2 --heads 4 --kv-heads 2 --tokenizer byte --grad-accumulation 4 --eval-every 25 --eval-batches 4 --save-every 25 --device cpu --precision fp32 --seed 42
```

Why this configuration:
- CPU + FP32 avoids unsupported CUDA assumptions on Intel Iris Xe.
- 64-wide, 2-layer model limits memory use for an 8 GB machine.
- Batch size 1 and 4-step gradient accumulation keep per-step activation memory low.
- 100 steps validate data loading, optimization, checkpointing, and reloadability only.
- Byte tokenization is the safe baseline; it is not the final tokenizer choice.

Do not increase model size or training steps until measured CPU throughput, RAM use,
checkpoint integrity, and generated-text behavior are reviewed. The existing trainer
will refuse to run unless the prepared manifest and matching quality report are
approved and rights-attested.

## Stage 3 — evidence required

1. Tokenizer diagnostic report with exact round-trip and held-out token-fertility data.
2. Controlled pilot training manifest, checkpoint hashes, throughput and memory.
3. Held-out loss/perplexity and per-script metrics, interpreted only as next-token metrics.
4. Human-reviewed Hindi and English outputs; Hinglish remains a separate corpus and
   must be evaluated separately once acquired and rights-reviewed.
5. Independent safety and factuality review before any release claim.
