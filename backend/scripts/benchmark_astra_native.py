"""Measure ASTRA Native CPU latency, token throughput and process memory.

Run from backend: python scripts/benchmark_astra_native.py --model-dir ../workspaces/astra-native
"""
from __future__ import annotations
import argparse, json, platform, statistics, sys, time
try:
    import resource
except ImportError:
    resource = None
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    import torch
except ImportError as exc:
    raise SystemExit("Install the local-model extra first: pip install -e '.[local-model]'") from exc
from app.native_model import load_native_model

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir",required=True)
    parser.add_argument("--prompt",default="ASTRA: Explain why strong passwords matter.")
    parser.add_argument("--new-tokens",type=int,default=64)
    parser.add_argument("--warmup",type=int,default=2)
    parser.add_argument("--runs",type=int,default=5)
    parser.add_argument("--output",type=Path,default=Path("astra-native-benchmark.json"))
    args=parser.parse_args()
    if args.new_tokens<1 or args.warmup<0 or args.runs<1: parser.error("new-tokens/runs must be positive and warmup non-negative")
    device="cpu"
    model,tokenizer=load_native_model(args.model_dir,device=device)
    input_ids=torch.tensor([tokenizer.encode(args.prompt)],dtype=torch.long)
    if input_ids.shape[1]+args.new_tokens>model.config.max_seq_len:
        parser.error("Prompt plus requested generation exceeds model context length")
    def run():
        start=time.perf_counter()
        with torch.inference_mode():
            output=model.generate(input_ids.clone(),max_new_tokens=args.new_tokens,temperature=0)
        return time.perf_counter()-start, output.shape[1]-input_ids.shape[1]
    for _ in range(args.warmup): run()
    durations=[]; generated=0
    for _ in range(args.runs):
        elapsed,count=run(); durations.append(elapsed); generated=count
    average=statistics.mean(durations)
    peak_rss_mb=None
    if resource is not None:
        peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # Linux reports KiB; macOS reports bytes.
        peak_rss_mb=peak_rss/1024 if sys.platform.startswith("linux") else peak_rss/(1024*1024)
    else:
        try:
            import psutil
            peak_rss_mb=psutil.Process().memory_info().rss/(1024*1024)
        except ImportError:
            pass
    payload={
      "benchmark":"ASTRA Native CPU inference",
      "created_at_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),
      "platform":platform.platform(),"python":platform.python_version(),"torch":torch.__version__,
      "device":device,"model_dir":str(Path(args.model_dir).resolve()),
      "architecture":model.config.to_dict(),
      "parameter_count":sum(p.numel() for p in model.parameters()),
      "prompt_tokens":int(input_ids.shape[1]),"requested_new_tokens":args.new_tokens,
      "generated_tokens_last_run":generated,"runs":args.runs,"warmup_runs":args.warmup,
      "latency_seconds_each":durations,"mean_latency_seconds":average,
      "tokens_per_second":generated/average if average else None,
      "process_peak_rss_mb":peak_rss_mb,
      "note":"Peak RSS is process-wide high-water mark, not model-only memory. Compare runs on the same machine and software stack."
    }
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(payload,indent=2),encoding="utf-8")
    print(json.dumps(payload,indent=2))
    print(f"Saved benchmark: {args.output}")
if __name__=="__main__": main()
