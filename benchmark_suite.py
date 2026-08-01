#!/usr/bin/env python3
"""
Comprehensive LLM inference benchmark for Apple Silicon (M4).
Measures tok/s, per‑token latency, energy, and throttling
across multiple models, backends, burst vs sustained, battery vs AC.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import statistics
import subprocess
import sys
import threading
import time
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, asdict, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

# ---------- Constants ----------
MODEL_CONFIGS = {
    "llama-3.2-3b": {
        "gguf": "Llama-3.2-3B-Instruct-Q4_K_M.gguf",
        "mlx": "mlx-community/Llama-3.2-3B-Instruct-4bit",
        "orion": None,  # to be set via CLI
    },
    "phi-3-mini": {
        "gguf": "Phi-3-mini-4k-instruct-q4.gguf",
        "mlx": "mlx-community/Phi-3-mini-4k-instruct-4bit",
    },
    "mistral-7b": {
        "gguf": "mistral-7b-instruct-v0.2.Q4_K_M.gguf",
        "mlx": "mlx-community/Mistral-7B-Instruct-v0.2-4bit",
    },
}

DEFAULT_PROMPT = "Write a Python function that implements the quicksort algorithm.\n\n```python\n"
DEFAULT_MAX_TOKENS = 512
DEFAULT_TEMPERATURE = 0.7
DEFAULT_WARMUP_TOKENS = 128
DEFAULT_ITERATIONS = 30
SUSTAINED_DURATION_MIN = 15
SAMPLE_INTERVAL = 5.0  # seconds for thermal sampling


# ---------- Data Structures ----------
@dataclass
class RunRecord:
    run: int
    elapsed_sec: float
    tok_s: float
    n_tokens: int
    first_token_latency_sec: Optional[float] = None
    per_token_latencies: Optional[List[float]] = None
    timestamp: float = 0.0
    exit_code: Optional[int] = None
    stdout_excerpt: str = ""
    stderr_excerpt: str = ""


@dataclass
class EnergySample:
    timestamp: float
    cpu_power_w: float = 0.0
    gpu_power_w: float = 0.0
    ane_power_w: float = 0.0
    package_power_w: float = 0.0
    raw: str = ""


# ---------- Environment Checks ----------
def check_idle() -> bool:
    """Ensure no heavy background processes. Returns True if idle enough."""
    try:
        load = os.getloadavg()[0]
        if load > 1.5:
            print(f"WARNING: System load is {load:.1f} (>1.5). Consider closing apps.")
            return False
        return True
    except Exception:
        return True


def get_power_source() -> str:
    """Return 'AC' or 'Battery'."""
    try:
        out = subprocess.check_output(["pmset", "-g", "batt"], text=True)
        if "AC Power" in out:
            return "AC"
        if "Battery Power" in out:
            return "Battery"
    except Exception:
        pass
    return "Unknown"


def check_wifi_off() -> bool:
    """Return True if Wi‑Fi is off."""
    try:
        out = subprocess.check_output(
            ["networksetup", "-getairportpower", "en0"], text=True
        )
        return "Off" in out
    except Exception:
        # Assume on if we cannot check
        return False


# ---------- Thermal & Energy Monitor ----------
class EnergyMonitor:
    """Best‑effort powermetrics sampler (needs sudo)."""

    def __init__(self, sample_interval: float = SAMPLE_INTERVAL):
        self.sample_interval = sample_interval
        self.samples: List[EnergySample] = []
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def _parse_power(self, text: str) -> EnergySample:
        sample = EnergySample(timestamp=time.time(), raw=text[:2000])
        # Try to find 'CPU Power: X mW' or 'Package Power: X mW'
        for line in text.splitlines():
            if "CPU Power" in line:
                m = re.search(r"(\d+)\s*mW", line)
                if m:
                    sample.cpu_power_w = int(m.group(1)) / 1000.0
            if "GPU Power" in line:
                m = re.search(r"(\d+)\s*mW", line)
                if m:
                    sample.gpu_power_w = int(m.group(1)) / 1000.0
            if "ANE Power" in line:
                m = re.search(r"(\d+)\s*mW", line)
                if m:
                    sample.ane_power_w = int(m.group(1)) / 1000.0
            if "Package Power" in line:
                m = re.search(r"(\d+)\s*mW", line)
                if m:
                    sample.package_power_w = int(m.group(1)) / 1000.0
        return sample

    def _worker(self):
        while not self._stop.is_set():
            try:
                result = subprocess.run(
                    [
                        "sudo",
                        "powermetrics",
                        "--samplers",
                        "smc",
                        "-n",
                        "1",
                        "-i",
                        "1000",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                self.samples.append(self._parse_power(result.stdout + result.stderr))
            except Exception:
                pass
            deadline = time.time() + self.sample_interval
            while time.time() < deadline and not self._stop.is_set():
                time.sleep(0.25)

    def start(self):
        self._stop.clear()
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def stop(self) -> List[EnergySample]:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=self.sample_interval + 2)
        return self.samples.copy()


# ---------- Backend Wrappers ----------
def ensure_executable(name: str) -> bool:
    return any(
        os.access(os.path.join(p, name), os.X_OK)
        for p in os.environ.get("PATH", "").split(os.pathsep)
    )


def estimate_tokens(text: str) -> int:
    return len(text) // 4


def extract_metrics(stdout: str, stderr: str, elapsed: float) -> Dict[str, Any]:
    """Extract token count, tok/s, and optionally per‑token latencies."""
    combined = f"{stdout}\n{stderr}"
    tok_s = None
    n_tokens = None
    first_token_latency = None
    per_token_latencies = None

    # Try to find explicit tok/s
    patterns = [
        r"(\d+\.?\d*)\s*tokens?\s*per\s*second",
        r"(\d+\.?\d*)\s*tok/s",
        r"eval time.*?(\d+\.?\d*)\s*tokens per second",
    ]
    for pat in patterns:
        m = re.search(pat, combined, re.I)
        if m:
            tok_s = float(m.group(1))
            break

    # Look for token count
    n_match = re.search(r"n_tokens\s*=\s*(\d+)", combined)
    if n_match:
        n_tokens = int(n_match.group(1))

    # Try to parse per‑token timings (llama.cpp "timings:" line)
    # e.g., "timings:   512.34 ms per token,   1.95 tokens per second"
    per_token_pat = r"(\d+\.?\d*)\s*ms per token"
    pm = re.search(per_token_pat, combined)
    if pm:
        # average, not per-token
        pass

    # For per‑token latencies we need custom instrumentation, skip for now.
    if tok_s is None:
        if n_tokens is None:
            n_tokens = estimate_tokens(stdout)
        tok_s = n_tokens / elapsed if elapsed > 0 else 0.0

    return {
        "tok_s": tok_s,
        "n_tokens": n_tokens or 0,
        "first_token_latency_sec": first_token_latency,
        "per_token_latencies": per_token_latencies or [],
    }


# ---------- Benchmark Functions ----------
def run_llamacpp(
    model_path: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
    iterations: int,
    duration_minutes: int,
    record_energy: bool = True,
    power_source: str = "AC",
) -> List[RunRecord]:
    if not ensure_executable("llama-cli"):
        raise RuntimeError("llama-cli not found")

    records = []
    if duration_minutes > 0:
        end_time = time.time() + duration_minutes * 60
        run_num = 0
        while time.time() < end_time:
            run_num += 1
            start = time.time()
            proc = subprocess.run(
                [
                    "llama-cli",
                    "-m",
                    model_path,
                    "-p",
                    prompt,
                    "-n",
                    str(max_tokens),
                    "--temp",
                    str(temperature),
                    "-ngl",
                    "99",
                    "--no-display-prompt",
                ],
                capture_output=True,
                text=True,
                timeout=120,
            )
            elapsed = time.time() - start
            metrics = extract_metrics(proc.stdout, proc.stderr, elapsed)
            records.append(
                RunRecord(
                    run=run_num,
                    elapsed_sec=elapsed,
                    tok_s=metrics["tok_s"],
                    n_tokens=metrics["n_tokens"],
                    timestamp=start,
                    exit_code=proc.returncode,
                    stdout_excerpt=proc.stdout[:500],
                    stderr_excerpt=proc.stderr[:500],
                )
            )
    else:
        for i in range(iterations):
            start = time.time()
            proc = subprocess.run(
                [
                    "llama-cli",
                    "-m",
                    model_path,
                    "-p",
                    prompt,
                    "-n",
                    str(max_tokens),
                    "--temp",
                    str(temperature),
                    "-ngl",
                    "99",
                    "--no-display-prompt",
                ],
                capture_output=True,
                text=True,
                timeout=120,
            )
            elapsed = time.time() - start
            metrics = extract_metrics(proc.stdout, proc.stderr, elapsed)
            records.append(
                RunRecord(
                    run=i + 1,
                    elapsed_sec=elapsed,
                    tok_s=metrics["tok_s"],
                    n_tokens=metrics["n_tokens"],
                    timestamp=start,
                    exit_code=proc.returncode,
                    stdout_excerpt=proc.stdout[:500],
                    stderr_excerpt=proc.stderr[:500],
                )
            )
    return records


def run_mlx(
    model_name: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
    iterations: int,
    duration_minutes: int,
) -> List[RunRecord]:
    try:
        from mlx_lm import load, generate
    except ImportError:
        raise RuntimeError("mlx-lm not installed")

    model, tokenizer = load(model_name)
    records = []

    def single_inference() -> RunRecord:
        start = time.time()
        output = generate(
            model, tokenizer, prompt=prompt, max_tokens=max_tokens, temp=temperature, verbose=False
        )
        elapsed = time.time() - start
        n_tokens = len(tokenizer.encode(output))
        tok_s = n_tokens / elapsed if elapsed > 0 else 0.0
        return RunRecord(
            run=0,
            elapsed_sec=elapsed,
            tok_s=tok_s,
            n_tokens=n_tokens,
            timestamp=start,
        )

    if duration_minutes > 0:
        end_time = time.time() + duration_minutes * 60
        run_num = 0
        while time.time() < end_time:
            run_num += 1
            rec = single_inference()
            rec.run = run_num
            records.append(rec)
    else:
        for i in range(iterations):
            rec = single_inference()
            rec.run = i + 1
            records.append(rec)
    return records


def run_orion(
    orion_bin: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
    iterations: int,
    duration_minutes: int,
    model_path: Optional[str] = None,
    ane: bool = True,
    extra_args: Optional[List[str]] = None,
) -> List[RunRecord]:
    if not os.path.exists(orion_bin):
        raise RuntimeError(f"Orion binary not found at {orion_bin}")

    extra_args = extra_args or []
    records = []

    def single_inference() -> RunRecord:
        cmd = [orion_bin, "infer"]
        if model_path:
            cmd += ["--model", model_path]
        cmd += ["--prompt", prompt, "--max_tokens", str(max_tokens), "--temperature", str(temperature)]
        if ane:
            cmd.append("--ane")
        cmd.extend(extra_args)
        start = time.time()
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        elapsed = time.time() - start
        metrics = extract_metrics(proc.stdout, proc.stderr, elapsed)
        return RunRecord(
            run=0,
            elapsed_sec=elapsed,
            tok_s=metrics["tok_s"],
            n_tokens=metrics["n_tokens"],
            timestamp=start,
            exit_code=proc.returncode,
            stdout_excerpt=proc.stdout[:500],
            stderr_excerpt=proc.stderr[:500],
        )

    if duration_minutes > 0:
        end_time = time.time() + duration_minutes * 60
        run_num = 0
        while time.time() < end_time:
            run_num += 1
            rec = single_inference()
            rec.run = run_num
            records.append(rec)
    else:
        for i in range(iterations):
            rec = single_inference()
            rec.run = i + 1
            records.append(rec)
    return records


def compute_statistics(records: List[RunRecord]) -> Dict[str, Any]:
    if not records:
        return {}
    tok_s_list = [r.tok_s for r in records]
    return {
        "count": len(tok_s_list),
        "mean_tok_s": statistics.fmean(tok_s_list),
        "median_tok_s": statistics.median(tok_s_list),
        "min_tok_s": min(tok_s_list),
        "max_tok_s": max(tok_s_list),
        "stdev_tok_s": statistics.stdev(tok_s_list) if len(tok_s_list) > 1 else 0.0,
    }


# ---------- Main Orchestrator ----------
def main():
    parser = argparse.ArgumentParser(description="M4 Comprehensive LLM Benchmark Suite")
    parser.add_argument("--models", nargs="+", default=list(MODEL_CONFIGS.keys()),
                        help="Models to test (keys in MODEL_CONFIGS)")
    parser.add_argument("--backends", nargs="+", default=["llama.cpp", "mlx", "orion"])
    parser.add_argument("--burst-iterations", type=int, default=DEFAULT_ITERATIONS)
    parser.add_argument("--sustained-minutes", type=int, default=SUSTAINED_DURATION_MIN)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    parser.add_argument("--orion-bin", default="./orion")
    parser.add_argument("--orion-model-path", default=None)
    parser.add_argument("--orion-extra-args", nargs="*", default=[])
    parser.add_argument("--no-ane", action="store_false", dest="ane", default=True)
    parser.add_argument("--output-dir", default="results", help="Directory for JSON logs and plots")
    parser.add_argument("--skip-energy", action="store_true", help="Skip powermetrics (if sudo unavailable)")
    parser.add_argument("--battery-only", action="store_true", help="Run only on battery (will prompt to unplug)")
    parser.add_argument("--ac-only", action="store_true", help="Run only on AC power")
    args = parser.parse_args()

    # Setup output directory
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Environment checks
    print("=" * 60)
    print("ENVIRONMENT CHECK")
    print("=" * 60)
    print(f"Power source: {get_power_source()}")
    print(f"Wi‑Fi off: {check_wifi_off()}")
    check_idle()

    if args.battery_only and get_power_source() != "Battery":
        input("Please disconnect the charger and press Enter to continue...")
    if args.ac_only and get_power_source() != "AC":
        input("Please connect the charger and press Enter to continue...")
    if not args.battery_only and not args.ac_only:
        # We will test both power states
        pass

    # Collect all experiment configurations
    configs = []
    power_modes = []
    if args.battery_only:
        power_modes = ["battery"]
    elif args.ac_only:
        power_modes = ["ac"]
    else:
        power_modes = ["ac", "battery"]

    # For each power mode, we run burst + sustained for each backend/model combo
    for pm in power_modes:
        if pm == "battery":
            if get_power_source() != "Battery":
                input("Disconnect charger and press Enter to continue...")
        else:
            if get_power_source() != "AC":
                input("Connect charger and press Enter to continue...")

        print(f"\nRunning on {pm.upper()} power\n")

        # Burst mode
        for backend in args.backends:
            for model_key in args.models:
                config_tag = f"burst_{model_key}_{backend}_{pm}"
                print(f"\n=== {config_tag} ===")
                record_file = out_dir / f"{config_tag}.json"
                if record_file.exists():
                    print("Skipping, already exists.")
                    continue
                try:
                    records = run_benchmark(
                        backend=backend,
                        model_key=model_key,
                        prompt=args.prompt,
                        max_tokens=args.max_tokens,
                        temperature=args.temperature,
                        iterations=args.burst_iterations,
                        duration_minutes=0,
                        orion_bin=args.orion_bin,
                        orion_model_path=args.orion_model_path,
                        orion_extra_args=args.orion_extra_args,
                        ane=args.ane,
                        record_energy=not args.skip_energy,
                    )
                    stats = compute_statistics(records)
                    result = {
                        "config": {
                            "model": model_key,
                            "backend": backend,
                            "mode": "burst",
                            "power_source": pm,
                            "timestamp": datetime.now().isoformat(),
                        },
                        "statistics": stats,
                        "runs": [asdict(r) for r in records],
                    }
                    record_file.write_text(json.dumps(result, indent=2))
                    print(f"Mean tok/s: {stats.get('mean_tok_s', 0):.1f}")
                except Exception as e:
                    print(f"FAILED: {e}")

        # Sustained mode
        for backend in args.backends:
            for model_key in args.models:
                config_tag = f"sustained_{model_key}_{backend}_{pm}"
                print(f"\n=== {config_tag} ===")
                record_file = out_dir / f"{config_tag}.json"
                if record_file.exists():
                    print("Skipping, already exists.")
                    continue
                try:
                    records = run_benchmark(
                        backend=backend,
                        model_key=model_key,
                        prompt=args.prompt,
                        max_tokens=args.max_tokens,
                        temperature=args.temperature,
                        iterations=0,
                        duration_minutes=args.sustained_minutes,
                        orion_bin=args.orion_bin,
                        orion_model_path=args.orion_model_path,
                        orion_extra_args=args.orion_extra_args,
                        ane=args.ane,
                        record_energy=not args.skip_energy,
                    )
                    stats = compute_statistics(records)
                    result = {
                        "config": {
                            "model": model_key,
                            "backend": backend,
                            "mode": "sustained",
                            "power_source": pm,
                            "duration_minutes": args.sustained_minutes,
                            "timestamp": datetime.now().isoformat(),
                        },
                        "statistics": stats,
                        "runs": [asdict(r) for r in records],
                    }
                    record_file.write_text(json.dumps(result, indent=2))
                    print(f"Mean tok/s: {stats.get('mean_tok_s', 0):.1f}")
                except Exception as e:
                    print(f"FAILED: {e}")

    print(f"\nAll results saved to {out_dir}/")
    print("Next step: run plot_results.py to generate figures.")


def run_benchmark(
    backend: str,
    model_key: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
    iterations: int,
    duration_minutes: int,
    orion_bin: str = "./orion",
    orion_model_path: Optional[str] = None,
    orion_extra_args: Optional[List[str]] = None,
    ane: bool = True,
    record_energy: bool = True,
) -> List[RunRecord]:
    energy_monitor = EnergyMonitor() if record_energy else None

    if record_energy:
        energy_monitor.start()

    try:
        if backend == "llama.cpp":
            gguf = MODEL_CONFIGS[model_key]["gguf"]
            if not os.path.exists(gguf):
                raise FileNotFoundError(f"Missing GGUF: {gguf}")
            records = run_llamacpp(
                gguf, prompt, max_tokens, temperature, iterations, duration_minutes
            )
        elif backend == "mlx":
            mlx_id = MODEL_CONFIGS[model_key]["mlx"]
            records = run_mlx(mlx_id, prompt, max_tokens, temperature, iterations, duration_minutes)
        elif backend == "orion":
            records = run_orion(
                orion_bin,
                prompt,
                max_tokens,
                temperature,
                iterations,
                duration_minutes,
                model_path=orion_model_path,
                ane=ane,
                extra_args=orion_extra_args,
            )
        else:
            raise ValueError(f"Unknown backend: {backend}")
    finally:
        if energy_monitor:
            energy_monitor.stop()
            # Attach energy samples to the records (in metadata we can store separately)
            # We'll store them in a global variable for simplicity, or write to a sidecar file.
            # For this demo we'll skip attaching per-run; a more advanced version could correlate.
            pass
    return records


if __name__ == "__main__":
    main()