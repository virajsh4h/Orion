# Orion ANE Benchmarks — M4 MacBook Air

Benchmark suite comparing LLM inference frameworks on Apple Silicon M4 MacBook Air,
with emphasis on thermal throttling characterization under sustained load.

## Background

[Orion](https://github.com/mechramc/Orion) (Kumaresan, 2026) is the first open-source
system for direct Apple Neural Engine (ANE) programming. The original paper benchmarks
on M4 Max (desktop, active cooling, 546 GB/s bandwidth). This project extends those
benchmarks to the M4 MacBook Air (fanless, thermal-constrained, ~120 GB/s bandwidth).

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
pip install mlx-lm
brew install llama.cpp

# Download model (Llama-3.2-3B Q4_K_M GGUF)
# Place in same directory as benchmark script

# Run burst benchmark (10 iterations)
python3 benchmark_m4.py --framework mlx

# Run sustained thermal test (30 minutes)
python3 benchmark_m4.py --framework mlx --duration 30

# Run all frameworks
python3 benchmark_m4.py --framework all --duration 30
```

## Project Structure

```
.
├── benchmark_m4.py          # Main benchmark script
├── analysis.ipynb           # Data analysis & visualization
├── results/
│   ├── burst_llamacpp.json
│   ├── burst_mlx.json
│   ├── sustained_30min_mlx.json
│   └── ...
├── figures/
│   ├── throughput_comparison.png
│   ├── thermal_throttling.png
│   └── power_efficiency.png
└── README.md
```

## Expected Results (Informed Estimates)

Based on community benchmarks and the Orion paper's M4 Max numbers:

| Framework | Burst (tok/s) | Sustained 30min (tok/s) | Throttling |
|-----------|---------------|------------------------|------------|
| Orion (ANE) | 60-90 | 50-75 | Low (ANE runs cool) |
| MLX (GPU) | 50-80 | 35-55 | Medium |
| llama.cpp (GPU) | 35-60 | 25-45 | High |
| CoreML (ANE) | 45-70 | 35-55 | Low-Medium |

## Contributing

This is a collaborative project with the Orion team. Benchmark scripts and raw
data will be contributed back to the Orion repository via pull request.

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
