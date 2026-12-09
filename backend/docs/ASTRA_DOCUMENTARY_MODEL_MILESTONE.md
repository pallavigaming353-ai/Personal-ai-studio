# ASTRA — first documentary-production model milestone

## Objective

The first useful ASTRA release should support the Decode Cyber Crime documentary workflow:
- transform a topic and source pack into a structured research brief;
- separate verified facts, attributed claims, unknowns, and hypotheses;
- draft a high-retention documentary script with a clear technical explanation;
- split narration into TTS-ready segments;
- produce a scene/shot plan, on-screen text, motion-graphics cues, and sound-design notes;
- export a structured production package that the Documentary Studio renderer can consume.

ASTRA Native is the model component. It is not itself a video renderer. Rendering requires a separate deterministic pipeline for assets, TTS, motion graphics, compositing, subtitles, and FFmpeg export.

## Current evidence

The synthetic smoke suite has verified tokenizer round trips, checkpoint save/resume, strict state-dict reload, deterministic greedy generation, and KV-cache parity. These are software-path checks only. They do not establish Hindi, English, or Hinglish writing ability.

The model remains an experimental prototype. The current tiny synthetic training run is not a documentary-capable model and must not be presented as one.

## Stage 1 — controlled CPU benchmark

From the repository's `backend/` directory:

```powershell
& "$HOME\.venvs\astra312\Scripts\python.exe" -m pytest tests\test_astra_cpu_benchmark.py tests\test_training.py -q
& "$HOME\.venvs\astra312\Scripts\python.exe" scripts\benchmark_astra_cpu.py --output ..\workspaces\astra-controlled-benchmark --steps 12
```

The benchmark compares:
- tiny baseline: 32-wide, one layer, two attention heads;
- small candidate: 64-wide, two layers, four attention heads.

Both use CPU FP32, byte tokenization, fixed seed, sequence length 32, batch size 1, and a maximum of 12 steps by default. It records loop throughput, wall time, sampled Windows peak working set when available, checkpoint size/hash, and validation-loss history.

Run it only when the laptop is plugged in and other memory-heavy applications are closed. Stop the run if Windows becomes unstable or memory pressure rises sharply. Do not increase steps or model size based on this synthetic benchmark alone.

## Stage 2 — documentary task evaluation

Create a hand-reviewed evaluation set with separate Hindi, English, and Hinglish examples. Each task should include:
- topic and intended audience;
- a small, rights-cleared source pack;
- required facts and prohibited unsupported claims;
- expected script structure and approximate narration duration;
- scene plan and visual evidence requirements;
- reviewer notes for factuality, clarity, retention, and technical accuracy.

Do not collapse these dimensions into a single automated quality score. Human review is required.

## Stage 3 — data and model decision

No external corpus may be used until its source-level training rights, privacy, provenance, and license obligations are verified. The existing IndicCorp rights gate remains closed pending that review.

After the benchmark and data-rights review:
1. decide whether the laptop can support a useful small-model experiment;
2. select a legally usable training or adaptation strategy;
3. train in bounded experiments with held-out evaluation;
4. compare generated documentary tasks against a human-reviewed baseline;
5. retain checkpoints only when evaluation improves without unacceptable regressions.

## Release gate

Do not call ASTRA documentary-capable until it can consistently produce reviewed scripts and production plans from source packs, identify uncertainty, avoid fabricated citations, and pass factuality/safety review.

The first milestone is a useful documentary assistant integrated with a renderer—not a claim that a tiny from-scratch model can independently research, generate footage, narrate, and render a finished film.
