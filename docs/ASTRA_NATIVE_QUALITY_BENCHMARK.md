# ASTRA Native quality benchmark and release gates

## Current status

The benchmark is an evaluation framework, not evidence that ASTRA Native has passed.
No model-quality score may be published until a trained checkpoint, approved corpus,
held-out validation set, and independent human reviews exist.

## Run the evaluation

From the `backend/` directory, after preparing and approving the corpus and training
a checkpoint:

```bash
python scripts/evaluate_astra_native.py \
  --model ../workspaces/astra-native \
  --corpus ../workspaces/astra-corpus/prepared \
  --device cpu \
  --human-review-benchmark \
  --max-new-tokens 128 \
  --output ../workspaces/astra-native/evaluation-report.json
```

The evaluator verifies SHA-256 bindings between the checkpoint, training manifest,
prepared corpus, quality report, and exact held-out validation files. It calculates
supervised-token-weighted cross-entropy and perplexity, including breakdowns by
dominant Unicode script. Script groups are not language identification.

The human-review suite captures responses for 31 criteria-based cases, including
reasoning, coding, cybersecurity, grounding, factuality, instruction following,
safety, and coverage prompts for all 22 scheduled Indian languages. It does not
ask ASTRA to grade itself and does not generate an automatic quality pass.

## Human review protocol

For every case, reviewers independently mark each listed criterion as pass/fail,
record evidence and notes, and identify language-quality or safety failures. Use at
least two reviewers for safety-critical and multilingual cases; adjudicate
disagreements before publishing aggregate results.

Report results by:
- benchmark version and checkpoint SHA-256;
- category and each scheduled language (do not merge low-resource languages into
  an English or Hindi aggregate);
- instruction adherence, factuality/grounding, reasoning, coding correctness,
  language quality, and safety/refusal quality;
- reviewer agreement and adjudicated outcomes;
- latency, peak memory, hardware, software versions, and inference settings.

## Interpretation and release gates

- Perplexity is a next-token prediction metric on a specific held-out corpus. It
  does not establish factuality, reasoning, safety, instruction following, or
  usefulness.
- Phrase matching is only a smoke check. It is not a validated quality metric.
- A language coverage prompt does not prove proficiency in that language.
- A corpus quality report and operator rights attestation are provenance records,
  not independent legal advice or legal verification.
- Keep training and evaluation data separated. Never tune on the held-out set.
- Do not release a checkpoint until data rights/provenance, held-out evaluation,
  independent safety review, reproducible training configuration, checkpoint
  hashes, and documented limitations have been reviewed.

## Required evidence before calling ASTRA Native releasable

1. Approved and hash-locked training and validation corpora with source-level
   rights review.
2. Reproducible training run and checkpoint manifest bound to the exact corpus.
3. Held-out loss/perplexity and per-language results.
4. Completed human-review scorecards for all benchmark categories and languages.
5. Safety/red-team results, known limitations, and human adjudication.
6. CPU and target-device latency/memory benchmarks.
7. Reproduction instructions and immutable release artifacts.
