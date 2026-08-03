# Orion Comprehensive Benchmarks
Automated suite for testing Orion (ANE) against MLX and llama.cpp on Apple Silicon.

## Prerequisites
- Orion built from source: `make -C ../Orion` (binary at `../Orion/orion`)
- llama-cli installed: `brew install llama.cpp`
- Model weights downloaded to `models/`

## Usage

```bash
python3 benchmark_v2.py --backends orion,mlx --burst-iter 10 --sustained-min 5
```

This will run:
- Burst benchmark: 10 iterations
- Sustained benchmark: 5 minutes