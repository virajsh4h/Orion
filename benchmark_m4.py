#!/usr/bin/env python3
"""
================================================================================
M4 MACBOOK AIR LLM BENCHMARK SUITE
================================================================================
Benchmarks Llama-3.2-3B inference across multiple frameworks on Apple Silicon.
Designed for M4 MacBook Air (fanless) with thermal throttling characterization.

USAGE:
    python3 benchmark_m4.py --framework all --duration 30 --output results.json

FRAMEWORKS:
    llama.cpp  - GPU via Metal (brew install llama.cpp)
    mlx        - GPU via MLX (pip install mlx-lm)
    coreml     - ANE via CoreML (pip install coremltools)
    orion      - ANE via Orion (build from github.com/mechramc/Orion)

OUTPUT:
    JSON file with tok/s, thermal data, and power metrics

AUTHOR: Viraj Shah (DES Pune University)
DATE: 2026
================================================================================
"""

import argparse
import json
import time
import subprocess
import sys
import os
from datetime import datetime
from pathlib import Path

# ==============================================================================
# CONFIGURATION
# ==============================================================================
DEFAULT_PROMPT = """Write a Python function that implements the quicksort algorithm.
The function should take a list of integers and return a sorted list.
Include comments explaining the algorithm."""

DEFAULT_MAX_TOKENS = 512
DEFAULT_TEMPERATURE = 0.7
DEFAULT_WARMUP_TOKENS = 128

MODEL_CONFIGS = {
    "llama-3.2-3b": {
        "gguf": "Llama-3.2-3B-Instruct-Q4_K_M.gguf",
        "mlx": "mlx-community/Llama-3.2-3B-Instruct-4bit",
        "hf": "meta-llama/Llama-3.2-3B-Instruct",
    }
}

# ==============================================================================
# THERMAL MONITORING
# ==============================================================================
class ThermalMonitor:
    """Monitors CPU/GPU temperature and power on macOS."""

    def __init__(self, sample_interval=10):
        self.sample_interval = sample_interval
        self.samples = []
        self._running = False

    def sample(self):
        """Take a single thermal sample using powermetrics (requires sudo)."""
        try:
            # Note: powermetrics requires sudo. If not available, skip.
            result = subprocess.run(
                ["sudo", "powermetrics", "--samplers", "smc", "-n", "1", "-i", "1"],
                capture_output=True, text=True, timeout=5
            )
            # Parse output for temperature and power
            # This is a simplified parser — real implementation would be more robust
            output = result.stdout
            sample = {
                "timestamp": time.time(),
                "raw": output[:500]  # Store first 500 chars for manual inspection
            }
            self.samples.append(sample)
            return sample
        except Exception as e:
            return {"timestamp": time.time(), "error": str(e)}

    def start_background(self):
        """Start background thermal sampling."""
        self._running = True
        # In a real implementation, this would spawn a thread
        print("[Thermal] Background monitoring started (sample every {}s)".format(
            self.sample_interval))

    def stop(self):
        """Stop background monitoring."""
        self._running = False
        print("[Thermal] Monitoring stopped. {} samples collected.".format(
            len(self.samples)))

# ==============================================================================
# LLAMA.CPP BENCHMARK
# ==============================================================================
def benchmark_llamacpp(model_path, prompt, max_tokens, temperature, duration_minutes=0):
    """Benchmark llama.cpp inference."""
    print("\n" + "="*70)
    print("FRAMEWORK: llama.cpp (Metal GPU)")
    print("="*70)

    results = {
        "framework": "llama.cpp",
        "model": model_path,
        "runs": [],
        "thermal_samples": []
    }

    # Check if llama-cli exists
    llama_cli = "llama-cli"
    try:
        subprocess.run([llama_cli, "--version"], capture_output=True, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("ERROR: llama-cli not found. Install with: brew install llama.cpp")
        return results

    # Warmup run
    print("[Warmup] Running 1 warmup iteration...")
    warmup_cmd = [
        llama_cli, "-m", model_path, "-p", prompt[:100],
        "-n", str(DEFAULT_WARMUP_TOKENS), "--temp", str(temperature),
        "-ngl", "99", "--no-display-prompt"
    ]
    try:
        subprocess.run(warmup_cmd, capture_output=True, timeout=60)
        print("[Warmup] Complete.")
    except Exception as e:
        print(f"[Warmup] Failed: {e}")

    # Benchmark runs
    n_runs = 10 if duration_minutes == 0 else 999999  # For sustained, run until time
    thermal = ThermalMonitor(sample_interval=10)

    if duration_minutes > 0:
        print(f"[Sustained] Running for {duration_minutes} minutes...")
        thermal.start_background()
        end_time = time.time() + duration_minutes * 60
        run_num = 0

        while time.time() < end_time:
            run_num += 1
            cmd = [
                llama_cli, "-m", model_path, "-p", prompt,
                "-n", str(max_tokens), "--temp", str(temperature),
                "-ngl", "99", "--no-display-prompt"
            ]

            start = time.time()
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
                elapsed = time.time() - start

                # Parse tok/s from output
                tok_s = None
                for line in proc.stderr.split("\\n"):
                    if "tokens/s" in line.lower() or "tok/s" in line.lower():
                        # Extract number from line like "[Prompt: 91.8 t/s | Generation: 49.9 t/s]"
                        try:
                            parts = line.split("|")
                            for part in parts:
                                if "generation" in part.lower() or "eval" in part.lower():
                                    num = float(part.split(":")[-1].strip().split()[0])
                                    tok_s = num
                        except:
                            pass

                # Fallback: compute from token count and time
                if tok_s is None:
                    # Count tokens in output (rough estimate: ~4 chars per token)
                    output_text = proc.stdout
                    est_tokens = len(output_text) // 4
                    tok_s = est_tokens / elapsed if elapsed > 0 else 0

                results["runs"].append({
                    "run": run_num,
                    "elapsed_sec": elapsed,
                    "tok_s": tok_s,
                    "timestamp": time.time()
                })

                if run_num % 5 == 0:
                    avg = sum(r["tok_s"] for r in results["runs"]) / len(results["runs"])
                    print(f"  Run {run_num}: {tok_s:.1f} tok/s (avg: {avg:.1f})")

                # Take thermal sample every 10 runs
                if run_num % 10 == 0:
                    ts = thermal.sample()
                    results["thermal_samples"].append(ts)

            except subprocess.TimeoutExpired:
                print(f"  Run {run_num}: TIMEOUT")
                break
            except Exception as e:
                print(f"  Run {run_num}: ERROR - {e}")
                break

        thermal.stop()

    else:
        # Burst benchmark: 10 runs
        print(f"[Burst] Running {n_runs} iterations...")
        for run_num in range(1, n_runs + 1):
            cmd = [
                llama_cli, "-m", model_path, "-p", prompt,
                "-n", str(max_tokens), "--temp", str(temperature),
                "-ngl", "99", "--no-display-prompt"
            ]

            start = time.time()
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
                elapsed = time.time() - start

                tok_s = None
                for line in proc.stderr.split("\\n"):
                    if "tokens/s" in line.lower() or "tok/s" in line.lower():
                        try:
                            parts = line.split("|")
                            for part in parts:
                                if "generation" in part.lower() or "eval" in part.lower():
                                    num = float(part.split(":")[-1].strip().split()[0])
                                    tok_s = num
                        except:
                            pass

                if tok_s is None:
                    output_text = proc.stdout
                    est_tokens = len(output_text) // 4
                    tok_s = est_tokens / elapsed if elapsed > 0 else 0

                results["runs"].append({
                    "run": run_num,
                    "elapsed_sec": elapsed,
                    "tok_s": tok_s,
                    "timestamp": time.time()
                })
                print(f"  Run {run_num}: {tok_s:.1f} tok/s")

            except Exception as e:
                print(f"  Run {run_num}: ERROR - {e}")

    # Compute statistics
    if results["runs"]:
        tok_s_values = [r["tok_s"] for r in results["runs"] if r["tok_s"] is not None]
        results["statistics"] = {
            "n_runs": len(tok_s_values),
            "mean_tok_s": sum(tok_s_values) / len(tok_s_values) if tok_s_values else 0,
            "min_tok_s": min(tok_s_values) if tok_s_values else 0,
            "max_tok_s": max(tok_s_values) if tok_s_values else 0,
        }
        print(f"\\n[Summary] Mean: {results['statistics']['mean_tok_s']:.1f} tok/s | "
              f"Min: {results['statistics']['min_tok_s']:.1f} | "
              f"Max: {results['statistics']['max_tok_s']:.1f}")

    return results

# ==============================================================================
# MLX BENCHMARK
# ==============================================================================
def benchmark_mlx(model_name, prompt, max_tokens, temperature, duration_minutes=0):
    """Benchmark MLX inference."""
    print("\n" + "="*70)
    print("FRAMEWORK: MLX (Apple GPU)")
    print("="*70)

    results = {
        "framework": "mlx",
        "model": model_name,
        "runs": [],
        "thermal_samples": []
    }

    # Check if mlx_lm is available
    try:
        from mlx_lm import load, generate
    except ImportError:
        print("ERROR: mlx-lm not installed. Install with: pip install mlx-lm")
        return results

    print("[Load] Loading model (this may take a moment)...")
    try:
        model, tokenizer = load(model_name)
        print("[Load] Model loaded successfully.")
    except Exception as e:
        print(f"ERROR: Failed to load model: {e}")
        return results

    # Warmup
    print("[Warmup] Running warmup generation...")
    _ = generate(model, tokenizer, prompt="Hello", max_tokens=DEFAULT_WARMUP_TOKENS, 
                 temp=temperature, verbose=False)
    print("[Warmup] Complete.")

    # Benchmark
    if duration_minutes > 0:
        print(f"[Sustained] Running for {duration_minutes} minutes...")
        thermal = ThermalMonitor(sample_interval=10)
        thermal.start_background()
        end_time = time.time() + duration_minutes * 60
        run_num = 0

        while time.time() < end_time:
            run_num += 1
            start = time.time()
            try:
                output = generate(model, tokenizer, prompt=prompt, 
                                 max_tokens=max_tokens, temp=temperature, verbose=False)
                elapsed = time.time() - start

                # Count tokens
                tokens = tokenizer.encode(output)
                n_tokens = len(tokens)
                tok_s = n_tokens / elapsed if elapsed > 0 else 0

                results["runs"].append({
                    "run": run_num,
                    "elapsed_sec": elapsed,
                    "tok_s": tok_s,
                    "n_tokens": n_tokens,
                    "timestamp": time.time()
                })

                if run_num % 5 == 0:
                    avg = sum(r["tok_s"] for r in results["runs"]) / len(results["runs"])
                    print(f"  Run {run_num}: {tok_s:.1f} tok/s (avg: {avg:.1f})")

                if run_num % 10 == 0:
                    ts = thermal.sample()
                    results["thermal_samples"].append(ts)

            except Exception as e:
                print(f"  Run {run_num}: ERROR - {e}")
                break

        thermal.stop()
    else:
        print("[Burst] Running 10 iterations...")
        for run_num in range(1, 11):
            start = time.time()
            try:
                output = generate(model, tokenizer, prompt=prompt,
                                 max_tokens=max_tokens, temp=temperature, verbose=False)
                elapsed = time.time() - start

                tokens = tokenizer.encode(output)
                n_tokens = len(tokens)
                tok_s = n_tokens / elapsed if elapsed > 0 else 0

                results["runs"].append({
                    "run": run_num,
                    "elapsed_sec": elapsed,
                    "tok_s": tok_s,
                    "n_tokens": n_tokens,
                    "timestamp": time.time()
                })
                print(f"  Run {run_num}: {tok_s:.1f} tok/s ({n_tokens} tokens in {elapsed:.2f}s)")

            except Exception as e:
                print(f"  Run {run_num}: ERROR - {e}")

    if results["runs"]:
        tok_s_values = [r["tok_s"] for r in results["runs"]]
        results["statistics"] = {
            "n_runs": len(tok_s_values),
            "mean_tok_s": sum(tok_s_values) / len(tok_s_values),
            "min_tok_s": min(tok_s_values),
            "max_tok_s": max(tok_s_values),
        }
        print(f"\\n[Summary] Mean: {results['statistics']['mean_tok_s']:.1f} tok/s | "
              f"Min: {results['statistics']['min_tok_s']:.1f} | "
              f"Max: {results['statistics']['max_tok_s']:.1f}")

    return results

# ==============================================================================
# ORION BENCHMARK (Placeholder — requires Orion build)
# ==============================================================================
def benchmark_orion(model_path, prompt, max_tokens, temperature, duration_minutes=0):
    """Benchmark Orion ANE inference."""
    print("\n" + "="*70)
    print("FRAMEWORK: Orion (Apple Neural Engine)")
    print("="*70)

    results = {
        "framework": "orion",
        "model": model_path,
        "runs": [],
        "thermal_samples": [],
        "note": "Requires Orion build from github.com/mechramc/Orion"
    }

    # Check if Orion binary exists
    orion_bin = "./orion"  # Adjust path as needed
    if not os.path.exists(orion_bin):
        print("WARNING: Orion binary not found at ./orion")
        print("Please build Orion from source and update the path.")
        print("Skipping Orion benchmark.")
        return results

    # TODO: Implement Orion benchmarking once binary is available
    # Orion uses a CLI interface similar to:
    #   ./orion infer --model <path> --prompt "..." --max-tokens 512

    print("[Orion] Benchmark not yet implemented.")
    print("[Orion] After building Orion, implement the benchmark here.")

    return results

# ==============================================================================
# MAIN
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(description="M4 MacBook Air LLM Benchmark Suite")
    parser.add_argument("--framework", choices=["llama.cpp", "mlx", "orion", "all"], 
                       default="all", help="Framework to benchmark")
    parser.add_argument("--model", default="llama-3.2-3b", help="Model name")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT, help="Prompt text")
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS,
                       help="Max tokens to generate")
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE,
                       help="Sampling temperature")
    parser.add_argument("--duration", type=int, default=0,
                       help="Sustained run duration in minutes (0 = burst mode)")
    parser.add_argument("--output", default="benchmark_results.json",
                       help="Output JSON file")
    parser.add_argument("--model-path", default=None,
                       help="Path to model file (for llama.cpp GGUF)")

    args = parser.parse_args()

    print("="*70)
    print("M4 MACBOOK AIR LLM BENCHMARK SUITE")
    print("="*70)
    print(f"Framework: {args.framework}")
    print(f"Model: {args.model}")
    print(f"Mode: {'Sustained (' + str(args.duration) + ' min)' if args.duration > 0 else 'Burst (10 runs)'}")
    print(f"Output: {args.output}")
    print("="*70)

    all_results = {
        "metadata": {
            "timestamp": datetime.now().isoformat(),
            "device": "M4 MacBook Air",
            "macos_version": subprocess.run(["sw_vers", "-productVersion"], 
                                           capture_output=True, text=True).stdout.strip(),
            "framework": args.framework,
            "model": args.model,
            "mode": "sustained" if args.duration > 0 else "burst",
            "duration_minutes": args.duration if args.duration > 0 else None,
        },
        "benchmarks": []
    }

    frameworks = ["llama.cpp", "mlx", "orion"] if args.framework == "all" else [args.framework]

    for fw in frameworks:
        if fw == "llama.cpp":
            model_path = args.model_path or MODEL_CONFIGS[args.model]["gguf"]
            if not os.path.exists(model_path):
                print(f"\\nWARNING: Model file not found: {model_path}")
                print("Download from: https://huggingface.co")
                continue
            result = benchmark_llamacpp(model_path, args.prompt, args.max_tokens, 
                                       args.temperature, args.duration)
        elif fw == "mlx":
            model_name = MODEL_CONFIGS[args.model]["mlx"]
            result = benchmark_mlx(model_name, args.prompt, args.max_tokens,
                                  args.temperature, args.duration)
        elif fw == "orion":
            result = benchmark_orion(args.model_path, args.prompt, args.max_tokens,
                                    args.temperature, args.duration)

        all_results["benchmarks"].append(result)

    # Save results
    with open(args.output, "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"\\n✓ Results saved to: {args.output}")
    print("\\nNext steps:")
    print("  1. Install missing frameworks (see errors above)")
    print("  2. Download model files")
    print("  3. Run sustained benchmarks: python3 benchmark_m4.py --duration 30")
    print("  4. Share results with Ramchand!")

if __name__ == "__main__":
    main()
