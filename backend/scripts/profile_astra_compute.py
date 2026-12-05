"""Estimate ASTRA Native training memory and rank safe model configurations.

This is an analytical planner, not a benchmark. It never allocates model tensors,
downloads weights, or starts training. Estimates are conservative approximations;
measure a short real run before committing to a long training job.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
from pathlib import Path


def parameter_count(vocab_size: int, d_model: int, layers: int, heads: int,
                    kv_heads: int) -> int:
    if vocab_size < 259 or d_model < 32 or layers < 1 or heads < 1:
        raise ValueError("Invalid model dimensions")
    if d_model % heads or heads % kv_heads or kv_heads < 1:
        raise ValueError("d_model must divide by heads and heads by kv_heads")
    if (d_model // heads) % 2:
        raise ValueError("Head dimension must be even for rotary embeddings")
    head_dim = d_model // heads
    kv_width = kv_heads * head_dim
    hidden = int(math.ceil((8 * d_model / 3) / 64) * 64)
    embedding = vocab_size * d_model
    attention_per_layer = 2 * d_model * d_model + 2 * d_model * kv_width
    mlp_per_layer = 3 * d_model * hidden
    norms_per_layer = 2 * d_model
    return embedding + layers * (attention_per_layer + mlp_per_layer + norms_per_layer) + d_model


def estimate_training_memory(vocab_size: int, d_model: int, layers: int,
                             heads: int, kv_heads: int, sequence_length: int,
                             batch_size: int, dtype: str = "fp32",
                             activation_factor: float = 12.0) -> dict:
    if sequence_length < 1 or batch_size < 1 or activation_factor <= 0:
        raise ValueError("Sequence length, batch size and activation factor must be positive")
    if dtype not in {"fp32", "fp16", "bf16"}:
        raise ValueError("dtype must be fp32, fp16 or bf16")
    params = parameter_count(vocab_size, d_model, layers, heads, kv_heads)
    bytes_per_param = 4 if dtype == "fp32" else 2
    # FP32 model parameters, gradients and two FP32 AdamW optimizer moments.
    parameter_bytes = params * 4
    # Autocast keeps model parameters and their gradients in FP32 in this trainer.
    gradient_bytes = params * 4
    optimizer_bytes = params * 8
    # Approximation for retained activations; attention workspaces can add more.
    activation_bytes = int(batch_size * sequence_length * d_model * layers *
                           activation_factor * bytes_per_param)
    logits_bytes = batch_size * sequence_length * vocab_size * bytes_per_param
    subtotal = parameter_bytes + gradient_bytes + optimizer_bytes + activation_bytes + logits_bytes
    safety_bytes = math.ceil(subtotal * 0.30)
    total = subtotal + safety_bytes
    return {
        "parameter_count": params,
        "dtype": dtype,
        "memory_bytes": {
            "parameters": parameter_bytes,
            "gradients": gradient_bytes,
            "adamw_moments": optimizer_bytes,
            "activations_estimate": activation_bytes,
            "logits_estimate": logits_bytes,
            "safety_margin_30_percent": safety_bytes,
            "estimated_total": total,
        },
        "estimated_total_gib": round(total / (1024 ** 3), 3),
        "assumptions": [
            "FP32 AdamW weights and optimizer moments; gradient storage follows selected dtype.",
            "Activation memory is a configurable approximation, not an exact peak measurement.",
            "CUDA/CPU allocator overhead, data cache, Python, OS and fragmentation are not fully modeled.",
            "Estimate is for one process and does not include distributed-training communication buffers.",
        ],
    }


def detect_hardware() -> dict:
    info = {"platform": platform.platform(), "python": platform.python_version(),
            "cpu_count": os.cpu_count(), "system_memory_gib": None,
            "system_available_memory_gib": None, "torch_available": False,
            "cuda_available": False, "cuda_devices": [], "mps_available": False}
    try:
        import psutil
        vm = psutil.virtual_memory()
        info["system_memory_gib"] = round(vm.total / (1024 ** 3), 2)
        info["system_available_memory_gib"] = round(vm.available / (1024 ** 3), 2)
    except ImportError:
        if hasattr(os, "sysconf"):
            try:
                page_size = os.sysconf("SC_PAGE_SIZE")
                info["system_memory_gib"] = round(page_size * os.sysconf("SC_PHYS_PAGES") / (1024 ** 3), 2)
                if "SC_AVPHYS_PAGES" in os.sysconf_names:
                    info["system_available_memory_gib"] = round(page_size * os.sysconf("SC_AVPHYS_PAGES") / (1024 ** 3), 2)
            except (ValueError, OSError):
                pass
        elif os.name == "nt":
            try:
                import ctypes
                class MemoryStatus(ctypes.Structure):
                    _fields_ = [("length", ctypes.c_ulong), ("memory_load", ctypes.c_ulong),
                                ("total_phys", ctypes.c_ulonglong), ("avail_phys", ctypes.c_ulonglong),
                                ("total_page", ctypes.c_ulonglong), ("avail_page", ctypes.c_ulonglong),
                                ("total_virtual", ctypes.c_ulonglong), ("avail_virtual", ctypes.c_ulonglong),
                                ("avail_extended", ctypes.c_ulonglong)]
                status = MemoryStatus()
                status.length = ctypes.sizeof(status)
                if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                    info["system_memory_gib"] = round(status.total_phys / (1024 ** 3), 2)
                    info["system_available_memory_gib"] = round(status.avail_phys / (1024 ** 3), 2)
            except (AttributeError, OSError):
                pass
    try:
        import torch
        info["torch_available"] = True
        info["torch_version"] = torch.__version__
        info["cuda_available"] = torch.cuda.is_available()
        if info["cuda_available"]:
            for index in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(index)
                free_bytes, _total_bytes = torch.cuda.mem_get_info(index)
                info["cuda_devices"].append({
                    "index": index, "name": props.name,
                    "total_memory_gib": round(props.total_memory / (1024 ** 3), 2),
                    "free_memory_gib": round(free_bytes / (1024 ** 3), 2),
                    "compute_capability": f"{props.major}.{props.minor}",
                })
        info["mps_available"] = bool(
            hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        )
    except ImportError:
        info["torch_note"] = "PyTorch is not installed; accelerator detection unavailable."
    return info


def build_plan(args) -> dict:
    hardware = detect_hardware()
    estimate = estimate_training_memory(
        args.vocab_size, args.d_model, args.layers, args.heads, args.kv_heads,
        args.sequence_length, args.batch_size, args.dtype, args.activation_factor,
    )
    resolved_device = args.device
    if resolved_device == "auto":
        resolved_device = "cuda" if hardware["cuda_available"] else (
            "mps" if hardware["mps_available"] else "cpu"
        )
    detected_gib = None
    if resolved_device == "cuda" and hardware["cuda_devices"]:
        detected_gib = hardware["cuda_devices"][0]["free_memory_gib"]
    elif resolved_device in {"cpu", "mps"}:
        detected_gib = hardware["system_available_memory_gib"]
    budget = args.memory_budget_gib if args.memory_budget_gib is not None else (
        detected_gib * 0.75 if detected_gib is not None else None
    )
    required = estimate["estimated_total_gib"]
    batch_candidates = []
    recommended_batch = None
    if budget is not None:
        for candidate in range(1, args.max_recommended_batch_size + 1):
            candidate_estimate = estimate_training_memory(
                args.vocab_size, args.d_model, args.layers, args.heads, args.kv_heads,
                args.sequence_length, candidate, args.dtype, args.activation_factor,
            )
            fits = candidate_estimate["estimated_total_gib"] <= budget
            batch_candidates.append({
                "micro_batch_size": candidate,
                "estimated_total_gib": candidate_estimate["estimated_total_gib"],
                "fits_memory_budget": fits,
            })
            if fits:
                recommended_batch = candidate
    return {
        "format": "astra-compute-plan-v1",
        "hardware": hardware,
        "requested_configuration": {
            "device_requested": args.device, "device_resolved": resolved_device, "vocab_size": args.vocab_size,
            "d_model": args.d_model, "layers": args.layers,
            "heads": args.heads, "kv_heads": args.kv_heads,
            "sequence_length": args.sequence_length, "batch_size": args.batch_size,
            "dtype": args.dtype, "gradient_accumulation": args.grad_accumulation,
        },
        "estimate": estimate,
        "available_memory_budget_gib": round(budget, 3) if budget is not None else None,
        "estimated_fit": (required <= budget) if budget is not None else None,
        "micro_batch_candidates": batch_candidates,
        "recommended_micro_batch_size": recommended_batch,
        "recommendation": (
            "Estimated to fit with the selected safety budget; run a short measured smoke test first."
            if budget is not None and required <= budget else
            "Estimated to exceed the selected safety budget; reduce batch size, sequence length, width or layers."
            if budget is not None else
            "No reliable device memory budget detected. Supply --memory-budget-gib; do not infer fit from this estimate."
        ),
        "limitations": [
            "Analytical estimate only; not a throughput benchmark or guarantee of successful allocation.",
            "Gradient accumulation changes effective batch size but not per-step activation memory; reported batch size is micro-batch size.",
            "The trainer defaults to FP32; CUDA FP16 and CUDA/CPU BF16 autocast are opt-in, with FP32 model parameters and gradients.",
            "CPU training can be much slower than accelerator training; this tool does not predict tokens per second.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--vocab-size", type=int, default=1024)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--kv-heads", type=int, default=2)
    parser.add_argument("--sequence-length", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=1, help="Per-device micro-batch size")
    parser.add_argument("--grad-accumulation", type=int, default=1)
    parser.add_argument("--dtype", choices=("fp32", "fp16", "bf16"), default="fp32")
    parser.add_argument("--activation-factor", type=float, default=12.0)
    parser.add_argument("--max-recommended-batch-size", type=int, default=16)
    parser.add_argument("--memory-budget-gib", type=float)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.grad_accumulation < 1 or args.max_recommended_batch_size < 1:
        parser.error("--grad-accumulation and --max-recommended-batch-size must be positive")
    if args.memory_budget_gib is not None and args.memory_budget_gib <= 0:
        parser.error("--memory-budget-gib must be positive")
    hardware = detect_hardware()
    if args.device == "cuda" and not hardware["cuda_available"]:
        parser.error("CUDA was requested but is not available in this environment")
    if args.device == "mps" and not hardware["mps_available"]:
        parser.error("MPS was requested but is not available in this environment")
    report = build_plan(args)
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
