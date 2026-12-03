# Orion ANE Benchmarks — M4 MacBook Air

Benchmark suite comparing LLM inference frameworks on Apple Silicon M4 MacBook Air, with emphasis on thermal throttling characterization under sustained load.

## Background

[Orion](https://github.com/mechramc/Orion) (Kumaresan, 2026) is the first open-source system for direct Apple Neural Engine (ANE) programming. The original paper benchmarks on M4 Max (desktop, active cooling, 546 GB/s bandwidth). This project extends those benchmarks to the M4 MacBook Air (fanless, thermal-constrained, ~120 GB/s bandwidth).

## What This Measures

| Framework | Backend | What It Tests |
|-----------|---------|---------------|
| **Orion** | ANE (direct) | Direct NPU programming, lowest power |
| **MLX** | GPU (Metal) | Apple's optimized GPU framework |
| **llama.cpp** | GPU (Metal) | Community standard, broad compatibility |
| **CoreML** | ANE (via API) | Apple's public ML framework |

## Key Questions

1. How does ANE performance degrade on fanless hardware under sustained load?
2. Does ANE show better thermal stability than GPU-based inference?
3. What's the practical throughput for edge deployment (Llama-3.2-3B)?
4. How do burst vs sustained performance differ across frameworks?

## Quick Start

```bash
# Install dependencies
pip3 install mlx-lm
brew install llama.cpp

python3 benchmark_v2.py --backends orion,mlx --burst-iter 10 --sustained-min 5
```

## Results

Measured on M4 MacBook Air 16GB, macOS 26.5.2. Each burst run = 10 iterations; sustained = 5-minute thermal soak.

### Metric Definitions

Because Orion and MLX report throughput differently, both quantities are separated below rather than treated as equivalent:
- **Steady-State Decode (`1000 / mean_p50_ms`)**: Per-token decode throughput once prompt prefill finishes. Orion (`orion bench inference`) reports `Decode p50` directly; for MLX, it is derived from `statistics.mean_p50_ms` recorded in each JSON file.
- **End-to-End Loop (`mean_tok_s`)**: Full generation loop throughput including prompt prefill (`n_tokens / elapsed`), as reported by MLX. Orion's `orion bench inference` wraps warmup + prefill + decode in one CLI invocation and reports steady-state decode only (`—` for end-to-end).

> **Note on model sizes & historical logs:** `gpt2-124m` (124M parameters, `fp16` on ANE) and `llama-3.2-3b` / `phi-3-mini` (3B / 3.8B parameters, 4-bit on Metal GPU) differ by ~25× in parameter count and use different precisions, so they are shown in separate tables below without a cross-model speed ratio. The focus is within-backend thermal degradation (Burst → Sustained) and AC-to-Battery scaling. Also, the committed August 2026 Orion JSONs recorded `n_tokens: 19` (prompt length) due to a regex bug fixed in `benchmark_v2.py` (`Generated: N tokens`), so `mean_energy_per_token_j` is omitted here while per-run `mean_energy_j` and latency/thermal metrics remain unaffected.

### On AC Power — Orion (ANE, GPT-2 124M `fp16`)

| Model | Backend | Burst Decode (tok/s) | Burst E2E (tok/s) | Sustained Decode (tok/s) | Sustained E2E (tok/s) | Sustained Thermal |
|-------|---------|:--------------------:|:-----------------:|:------------------------:|:---------------------:|:-----------------:|
| gpt2-124m | Orion (ANE) | 110.1 | — | 110.2 | — | Moderate |

### On AC Power — MLX (Metal GPU, 3B / 3.8B 4-bit)

| Model | Backend | Burst Decode (tok/s) | Burst E2E (tok/s) | Sustained Decode (tok/s) | Sustained E2E (tok/s) | Sustained Thermal |
|-------|---------|:--------------------:|:-----------------:|:------------------------:|:---------------------:|:-----------------:|
| llama-3.2-3b | MLX | 53.7 | 52.6 | 51.5 | 48.9 | **Heavy** |
| phi-3-mini | MLX | 46.1 | 45.0 | 40.2 | 38.2 | **Heavy** |

### On Battery — Orion (ANE, GPT-2 124M `fp16`)

| Model | Backend | Burst Decode (tok/s) | Burst E2E (tok/s) | Sustained Decode (tok/s) | Sustained E2E (tok/s) | Sustained Thermal |
|-------|---------|:--------------------:|:-----------------:|:------------------------:|:---------------------:|:-----------------:|
| gpt2-124m | Orion (ANE) | 75.8 | — | 75.9 | — | Nominal |

### On Battery — MLX (Metal GPU, 3B / 3.8B 4-bit)

| Model | Backend | Burst Decode (tok/s) | Burst E2E (tok/s) | Sustained Decode (tok/s) | Sustained E2E (tok/s) | Sustained Thermal |
|-------|---------|:--------------------:|:-----------------:|:------------------------:|:---------------------:|:-----------------:|
| llama-3.2-3b | MLX | 27.2 | 26.2 | 27.1 | 25.3 | Nominal |
| phi-3-mini | MLX | 23.0 | 22.4 | 23.5 | 21.6 | Nominal |

### Key Findings

- **MLX throttles under sustained AC load** — on fanless M4 Air, `llama-3.2-3b` drops 52.6→48.9 tok/s E2E (53.7→51.5 steady decode) and `phi-3-mini` drops 45.0→38.2 tok/s E2E (46.1→40.2 steady decode), both reaching **Heavy** thermal pressure.
- **Orion (ANE) stays flat under sustained AC load** — `gpt2-124m` holds 110.1→110.2 tok/s steady decode while reaching only **Moderate** thermal pressure on AC and **Nominal** on battery.
- **Battery power scaling** — unplugging reduces MLX E2E throughput by ~50% (`llama-3.2-3b`: 52.6→26.2 tok/s E2E; `phi-3-mini`: 45.0→22.4 tok/s E2E) and Orion ANE steady decode by ~31% (`gpt2-124m`: 110.1→75.8 tok/s).

### Visualizations

#### Power Efficiency
![Power Efficiency](results/power_efficiency.png)

#### Thermal Degradation
![Thermal Degradation](results/thermal_degradation.png)

## Contributing

This is a collaborative project with the Orion team. Benchmark scripts and raw data will be contributed back to the Orion repository via pull request.

## Citation

If you use these benchmarks, please cite:

```bibtex
@article{kumaresan2026orion,
  title={Orion: Characterizing and Programming Apple's Neural Engine for LLM Training and Inference},
  author={Kumaresan, Ramchand},
  journal={arXiv preprint arXiv:2603.06728},
  year={2026}
}
```

## Author

Viraj Shah — DES Pune University (B.Tech CSE, Third Year)
