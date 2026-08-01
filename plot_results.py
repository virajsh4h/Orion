#!/usr/bin/env python3
"""
Generate comparative plots from the benchmark JSON files.
"""

import json
import sys
from pathlib import Path
from typing import Dict, List
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

RESULTS_DIR = Path("results")

def load_results(directory: Path) -> List[Dict]:
    data = []
    for f in directory.glob("*.json"):
        with open(f) as fp:
            data.append(json.load(fp))
    return data

def main():
    if not RESULTS_DIR.exists():
        print(f"No results directory found at {RESULTS_DIR}. Run benchmark_suite.py first.")
        sys.exit(1)

    results = load_results(RESULTS_DIR)
    if not results:
        print("No result files found.")
        sys.exit(1)

    # Group by (model, backend, mode) averaging over power sources if needed.
    # For a thorough plot, we'll just pick one power source or average.
    # Here we'll plot burst tok/s comparison across models and backends.
    # We'll separate AC and Battery.
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)

    for ax, power in zip(axes, ["ac", "battery"]):
        burst_data = []
        labels = []
        for r in results:
            cfg = r.get("config", {})
            if cfg.get("mode") != "burst" or cfg.get("power_source") != power:
                continue
            stats = r.get("statistics", {})
            mean_tok = stats.get("mean_tok_s", 0)
            model = cfg.get("model", "?")
            backend = cfg.get("backend", "?")
            labels.append(f"{model}\n{backend}")
            burst_data.append(mean_tok)

        if burst_data:
            x = np.arange(len(burst_data))
            bars = ax.bar(x, burst_data, color=['#1f77b4', '#ff7f0e', '#2ca02c'] * (len(burst_data)//3 + 1))
            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=8)
            ax.set_ylabel("Tokens per second")
            ax.set_title(f"Burst throughput ({power.upper()})")
            ax.grid(axis='y', linestyle='--', alpha=0.7)

    plt.suptitle("M4 MacBook Air LLM Inference Performance", fontweight='bold')
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "throughput_comparison.png", dpi=300)
    plt.close()
    print(f"Plot saved to {RESULTS_DIR / 'throughput_comparison.png'}")

    # Energy efficiency plot (tokens per joule) – placeholder
    # You can extend with actual energy data from powermetrics logs.

if __name__ == "__main__":
    main()