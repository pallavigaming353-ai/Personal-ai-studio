"""Compare ASTRA Native FP32 and dynamic INT8 CPU inference.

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


def peak_rss_mb():
    if resource is not None:
        value=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return value/1024 if sys.platform.startswith("linux") else value/(1024*1024)
    try:
        import psutil
        return psutil.Process().memory_info().rss/(1024*1024)
    except ImportError:
        return None


def measure(model, input_ids, warmup, runs, new_tokens, quantize_kv_cache=False):
    def run():
        start=time.perf_counter()
        with torch.inference_mode():
            output=model.generate(input_ids.clone(),max_new_tokens=new_tokens,temperature=0,quantize_kv_cache=quantize_kv_cache)
        return time.perf_counter()-start, output.shape[1]-input_ids.shape[1]
    for _ in range(warmup):
        run()
    durations=[]; generated=0
    for _ in range(runs):
        elapsed,generated=run(); durations.append(elapsed)
    average=statistics.mean(durations)
    return {
        "latency_seconds_each":durations,
        "mean_latency_seconds":average,
        "tokens_per_second":generated/average if average else None,
        "generated_tokens":generated,
        "process_peak_rss_mb":peak_rss_mb(),
    }


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir",required=True)
    parser.add_argument("--prompt",default="ASTRA: Explain why strong passwords matter.")
    parser.add_argument("--new-tokens",type=int,default=64)
    parser.add_argument("--warmup",type=int,default=2)
    parser.add_argument("--runs",type=int,default=5)
    parser.add_argument("--compare-int8",action="store_true",help="Also benchmark dynamic INT8 Linear layers on CPU")
    parser.add_argument("--compare-kv-int8",action="store_true",help="Compare FP32 KV cache with optional per-token/per-head INT8 KV cache")
    parser.add_argument("--output",type=Path,default=Path("astra-native-benchmark.json"))
    args=parser.parse_args()
    if args.new_tokens<1 or args.warmup<0 or args.runs<1:
        parser.error("new-tokens/runs must be positive and warmup non-negative")
    model,tokenizer=load_native_model(args.model_dir,device="cpu")
    input_ids=torch.tensor([tokenizer.encode(args.prompt)],dtype=torch.long)
    if input_ids.shape[1]+args.new_tokens>model.config.max_seq_len:
        parser.error("Prompt plus requested generation exceeds model context length")
    results={"fp32":measure(model,input_ids,args.warmup,args.runs,args.new_tokens)}
    if args.compare_kv_int8:
        results["int8_kv_cache"]=measure(model,input_ids,args.warmup,args.runs,args.new_tokens,quantize_kv_cache=True)
        fp=results["fp32"]["tokens_per_second"]; q=results["int8_kv_cache"]["tokens_per_second"]
        results["int8_kv_cache_vs_fp32"]={
            "throughput_ratio":q/fp if fp else None,
            "latency_ratio":results["int8_kv_cache"]["mean_latency_seconds"]/results["fp32"]["mean_latency_seconds"] if results["fp32"]["mean_latency_seconds"] else None,
            "note":"Measured on this run; INT8 cache stores quantized K/V plus FP32 per-token/head scales. Attention dequantizes cache values, so lower cache storage does not guarantee lower peak RSS or faster decoding."
        }
    if args.compare_int8:
        quantize=getattr(torch.ao.quantization,"quantize_dynamic",None)
        if quantize is None:
            parser.error("This PyTorch build does not expose dynamic quantization")
        int8_model=quantize(model,{torch.nn.Linear},dtype=torch.qint8).eval()
        results["dynamic_int8_linear"]=measure(int8_model,input_ids,args.warmup,args.runs,args.new_tokens)
        fp=results["fp32"]["tokens_per_second"]
        q=results["dynamic_int8_linear"]["tokens_per_second"]
        results["int8_vs_fp32"]={
            "throughput_ratio":q/fp if fp else None,
            "latency_ratio":results["dynamic_int8_linear"]["mean_latency_seconds"]/results["fp32"]["mean_latency_seconds"] if results["fp32"]["mean_latency_seconds"] else None,
            "note":"Ratios are measured on this run and machine; >1 throughput ratio means INT8 was faster. Dynamic INT8 covers Linear layers only, not embeddings or KV cache."
        }
    payload={
      "benchmark":"ASTRA Native CPU inference",
      "created_at_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),
      "platform":platform.platform(),"python":platform.python_version(),"torch":torch.__version__,
      "device":"cpu","model_dir":str(Path(args.model_dir).resolve()),
      "architecture":model.config.to_dict(),
      "parameter_count":sum(p.numel() for p in model.parameters()),
      "prompt_tokens":int(input_ids.shape[1]),"requested_new_tokens":args.new_tokens,
      "runs":args.runs,"warmup_runs":args.warmup,"results":results,
      "note":"Peak RSS is process-wide high-water mark where available, not model-only memory. Compare only on the same hardware/software stack. KV cache byte counts are tested separately; process peak RSS includes temporary dequantized tensors. Quantization can reduce storage but may not improve latency on every CPU."
    }
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(payload,indent=2),encoding="utf-8")
    print(json.dumps(payload,indent=2))
    print(f"Saved benchmark: {args.output}")


if __name__=="__main__":
    main()
