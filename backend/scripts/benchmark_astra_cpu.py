"""Run a bounded, repeatable ASTRA CPU benchmark on runner-authored synthetic text.

This is an engineering benchmark only. It does not read external/user corpora and
does not establish language capability, assistant quality, or release readiness.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from scripts.audit_astra_corpus import audit
from scripts.prepare_astra_corpus import prepare
from scripts.run_astra_synthetic_smoke import write_synthetic_sources
from scripts.train_astra_native import sha256_file


def peak_working_set_bytes(pid: int, poll_seconds: float = 0.1) -> int | None:
    """Sample a child process peak working set on Windows; return None elsewhere."""
    if sys.platform != "win32":
        return None
    import ctypes
    from ctypes import wintypes

    class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    open_process = kernel32.OpenProcess
    open_process.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    open_process.restype = wintypes.HANDLE
    close_handle = kernel32.CloseHandle
    close_handle.argtypes = [wintypes.HANDLE]
    get_info = psapi.GetProcessMemoryInfo
    get_info.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), wintypes.DWORD]
    get_info.restype = wintypes.BOOL

    handle = open_process(0x0400 | 0x0010, False, pid)  # QUERY_INFORMATION | VM_READ
    if not handle:
        return None
    peak = 0
    try:
        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(counters)
        while True:
            if get_info(handle, ctypes.byref(counters), counters.cb):
                peak = max(peak, int(counters.PeakWorkingSetSize))
            # The caller invokes this while the child is alive; stop after it exits.
            import time as _time
            _time.sleep(poll_seconds)
            # Open process handle remains queryable after exit; caller closes by process poll.
            if _process_has_exited(pid):
                if get_info(handle, ctypes.byref(counters), counters.cb):
                    peak = max(peak, int(counters.PeakWorkingSetSize))
                break
    finally:
        close_handle(handle)
    return peak or None


def _process_has_exited(pid: int) -> bool:
    import ctypes
    from ctypes import wintypes
    handle = ctypes.WinDLL("kernel32", use_last_error=True).OpenProcess(0x1000, False, pid)
    if not handle:
        return True
    code = wintypes.DWORD()
    ctypes.WinDLL("kernel32", use_last_error=True).GetExitCodeProcess(handle, ctypes.byref(code))
    ctypes.WinDLL("kernel32", use_last_error=True).CloseHandle(handle)
    return code.value != 259  # STILL_ACTIVE


def run_child(command: list[str], cwd: Path) -> tuple[str, float, int | None]:
    started = time.perf_counter()
    process = subprocess.Popen(
        command, cwd=cwd, text=True, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, encoding="utf-8", errors="replace",
    )
    peak_memory = None
    if sys.platform == "win32":
        # Monitor process memory without blocking on its captured stdout pipe.
        import ctypes
        from ctypes import wintypes
        class Counters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
            ]
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        handle = kernel32.OpenProcess(0x0400 | 0x0010, False, process.pid)
        if handle:
            counters = Counters()
            counters.cb = ctypes.sizeof(counters)
            try:
                while process.poll() is None:
                    if psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
                        peak_memory = max(peak_memory or 0, int(counters.PeakWorkingSetSize))
                    time.sleep(0.1)
                if psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
                    peak_memory = max(peak_memory or 0, int(counters.PeakWorkingSetSize))
            finally:
                kernel32.CloseHandle(handle)
    output, _ = process.communicate()
    elapsed = time.perf_counter() - started
    if process.returncode:
        raise RuntimeError(f"Benchmark training process failed ({process.returncode}):\n{output}")
    return output, elapsed, peak_memory


def parse_training_log(output: str) -> dict:
    train_steps = []
    validations = []
    for line in output.splitlines():
        match = re.search(r"step=(\d+)/(\d+) train_loss=([0-9.eE+-]+) tokens_per_second=([0-9.eE+-]+)", line)
        if match:
            train_steps.append({
                "step": int(match.group(1)),
                "train_loss": float(match.group(3)),
                "reported_tokens_per_second": float(match.group(4)),
            })
        match = re.search(r"evaluation step=(\d+) validation_loss=([0-9.eE+-]+)", line)
        if match:
            validations.append({"step": int(match.group(1)), "validation_loss": float(match.group(2))})
    return {"logged_training_points": train_steps, "validation_history": validations}


def run(args) -> dict:
    output_dir = args.output.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    corpus_dir = output_dir / "_synthetic_prepared_corpus"
    if corpus_dir.exists():
        import shutil
        shutil.rmtree(corpus_dir)
    with tempfile.TemporaryDirectory(prefix="astra-benchmark-source-") as temporary:
        source_dir = Path(temporary) / "sources"
        write_synthetic_sources(source_dir)
        prepared = prepare(source_dir, corpus_dir, validation_ratio=0.25, seed=42, min_chars=40)
    quality = audit(corpus_dir, rights_attested=True, min_documents=2, min_characters=1)
    (corpus_dir / "quality_report.json").write_text(
        json.dumps(quality, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if quality["status"] != "APPROVED":
        raise RuntimeError(f"Authored synthetic benchmark fixture failed audit: {quality['blockers']}")

    configurations = [
        {"name": "tiny_baseline", "d_model": 32, "layers": 1, "heads": 2, "kv_heads": 1},
        {"name": "small_candidate", "d_model": 64, "layers": 2, "heads": 4, "kv_heads": 2},
    ]
    results = []
    backend_dir = Path(__file__).resolve().parents[1]
    trainer = Path(__file__).with_name("train_astra_native.py")
    for config in configurations:
        run_dir = output_dir / config["name"]
        if run_dir.exists():
            import shutil
            shutil.rmtree(run_dir)
        command = [
            sys.executable, str(trainer), "--corpus", str(corpus_dir),
            "--output", str(run_dir), "--steps", str(args.steps),
            "--batch-size", "1", "--sequence-length", "32",
            "--d-model", str(config["d_model"]), "--layers", str(config["layers"]),
            "--heads", str(config["heads"]), "--kv-heads", str(config["kv_heads"]),
            "--tokenizer", "byte", "--grad-accumulation", "1",
            "--learning-rate", str(args.learning_rate), "--warmup-steps", "2",
            "--dropout", "0.1", "--eval-every", "1", "--eval-batches", "2",
            "--save-every", str(args.steps), "--device", "cpu", "--precision", "fp32",
            "--seed", "42",
        ]
        log, wall_seconds, peak_memory = run_child(command, backend_dir)
        manifest = json.loads((run_dir / "training_manifest.json").read_text(encoding="utf-8"))
        checkpoint = run_dir / "model.pt"
        parsed = parse_training_log(log)
        results.append({
            **config,
            "parameters": manifest["parameter_count"],
            "steps": manifest["steps_this_run"],
            "training_loop_seconds_including_evaluation": manifest["elapsed_training_seconds"],
            "process_wall_seconds_including_startup": round(wall_seconds, 3),
            "tokens_processed": manifest["tokens_processed_this_run"],
            "loop_tokens_per_second": manifest["average_training_tokens_per_second"],
            "peak_working_set_bytes": peak_memory,
            "checkpoint_bytes": checkpoint.stat().st_size,
            "checkpoint_sha256": sha256_file(checkpoint),
            "selected_checkpoint_step": manifest["selected_checkpoint_step"],
            "selected_validation_loss": manifest["selected_checkpoint_validation_loss"],
            "training_and_validation_log": parsed,
        })

    report = {
        "format": "astra-controlled-cpu-benchmark-v1",
        "purpose": "Bounded software/performance comparison on runner-authored synthetic data only.",
        "corpus_origin": "Synthetic documents authored in run_astra_synthetic_smoke.py; no external or user corpus read.",
        "prepared_documents": prepared["document_count"],
        "train_documents": prepared["train_document_count"],
        "validation_documents": prepared["validation_document_count"],
        "quality_status": quality["status"],
        "device": "cpu",
        "precision": "fp32",
        "seed": 42,
        "steps_per_configuration": args.steps,
        "learning_rate": args.learning_rate,
        "sequence_length": 32,
        "batch_size": 1,
        "evaluation_batches_per_step": 2,
        "configurations": results,
        "limitations": [
            "Synthetic benchmark results do not establish Hindi, English, or Hinglish capability.",
            "Validation loss on this tiny fixture is not a model-quality or safety metric.",
            "Peak working set is sampled on Windows; null means unavailable on this platform or process.",
            "This benchmark does not train on IndicCorp or any external/user corpus.",
        ],
    }
    report_path = output_dir / "benchmark-report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Saved benchmark report: {report_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("../workspaces/astra-controlled-benchmark"))
    parser.add_argument("--steps", type=int, default=12, help="Training steps per configuration (1..40)")
    parser.add_argument("--learning-rate", type=float, default=0.0001)
    args = parser.parse_args()
    if not 1 <= args.steps <= 40:
        parser.error("--steps must be between 1 and 40 for this bounded benchmark")
    if not 0 < args.learning_rate <= 0.001:
        parser.error("--learning-rate must be greater than 0 and at most 0.001")
    run(args)


if __name__ == "__main__":
    main()
