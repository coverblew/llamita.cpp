# Benchmarks: Jetson Nano 4GB Developer Kit

## Test Environment

| Component | Detail |
|-----------|--------|
| Board | NVIDIA Jetson Nano Developer Kit (B01) |
| SoC | Tegra X1 |
| CPU | ARM Cortex-A57, 4 cores @ 1.48 GHz |
| GPU | Maxwell, 128 CUDA cores, SM 5.3 |
| RAM | 4 GB LPDDR4 (shared CPU/GPU) |
| Storage | 64 GB microSD (models on USB 3.0 SanDisk 16 GB, ext4) |
| OS | Ubuntu 18.04.6 LTS |
| JetPack | 4.6.1 (L4T R32.7.1) |
| CUDA | 10.2.300 |
| GCC | 8.4.0 |
| CMake | 3.28.6 |
| Swap | 1.9 GB zram + 4 GB swap file = 5.9 GB total |
| Kernel tuning | `vm.min_free_kbytes=131072` (128 MB reserved) |

## Model Benchmarks

All models loaded with `-ngl 99` (all layers on GPU). Context size as noted.

### Bonsai-8B (Q1_0_g128, 1-bit)

| Metric | Value |
|--------|-------|
| Model file | `Bonsai-8B.gguf` |
| Size on disk | 1.1 GB |
| Parameters | 8B |
| Quantization | Q1_0_g128 (1.125 bits/weight) |
| llama.cpp fork | llamita.cpp (PrismML + CUDA 10.2 patches) |
| Context | 4096 tokens |
| GPU layers | All (65/65) |
| RAM (model loaded) | ~2.5 GB |
| RAM (idle, model unloaded) | ~800 MB |
| KV cache (4096 ctx) | 576 MB |
| Compute buffer | 304 MB |
| Prompt eval | 2.1 tokens/s |
| Generation | 1.1 tokens/s |
| Cold start (model load) | ~45-60 seconds |
| Quality | Coherent, follows instructions, multilingual |

### Bonsai-4B (Q1_0_g128, 1-bit)

| Metric | Value |
|--------|-------|
| Size on disk | 546 MB |
| Parameters | 4B |
| Context | 512 tokens |
| Prompt eval | 3.6 tokens/s |
| Generation | 1.6 tokens/s |

### Phi-2 (Q4_K_M) — baseline comparison

Tested with original llama.cpp b2573 (also patched for CUDA 10.2).

| Metric | Value |
|--------|-------|
| Size on disk | 1.7 GB |
| Parameters | 2.7B |
| Context | 512 tokens |
| GPU layers | All (33/33) |
| RAM (loaded) | ~2.8 GB |
| Prompt eval | ~2.8 tokens/s |
| Generation | ~1.3 tokens/s |

### Gemma 2B (Q4_0) — baseline comparison

| Metric | Value |
|--------|-------|
| Size on disk | 1.6 GB |
| Parameters | 2.5B |
| Context | 512 tokens |
| GPU layers | All (19/19) |
| Prompt eval | 2.84 tokens/s |
| Generation | 1.88 tokens/s |

## CPU vs GPU Comparison (Gemma 2B)

Tested with llama.cpp b2573 to isolate GPU impact.

| Mode | Prompt tok/s | Generation tok/s | CPU free during inference |
|------|-------------|-----------------|-------------------------|
| CPU only (`-ngl 0`) | 2.59 | 1.59 | No (100% busy) |
| GPU (`-ngl 99`) | 2.84 | 1.88 | Yes |

GPU is ~18% faster and leaves CPU free for system tasks.

## Memory Breakdown: Bonsai-8B with Context 4096

```
CUDA0 (Tegra X1): 3963 MB total
  Model:    1015 MB
  Context:   576 MB (KV cache)
  Compute:   304 MB
  Free:      983 MB
  Other:    1085 MB (system, drivers, display)

Host (CPU):
  Model:      83 MB
  Compute:    24 MB
```

## Storage I/O Benchmarks

Model loading benefits from separate USB storage (reduces I/O contention with system swap on microSD).

| Device | Sequential Read | Sequential Write | Random 4K Read | Random 4K Write |
|--------|----------------|-----------------|---------------|----------------|
| microSD (system) | 91.5 MB/s | 41.1 MB/s | 13.7 MB/s | 5.8 MB/s |
| USB 3.0 SanDisk 16 GB (models) | 110 MB/s | 18.5 MB/s | 16.8 MB/s | 3.2 MB/s |

## Sample Output

**Prompt:** "What is Linux? Answer in 2 sentences."

**Bonsai-8B response:**
> Linux is an open-source operating system kernel developed by Linus Torvalds in 1991. It forms the foundation for various Linux-based operating systems, including Ubuntu, CentOS, and Fedora, and is widely used in servers, embedded systems.

**Prompt:** "Hola, quien eres?"

**Bonsai-8B response:**
> Soy un modelo de lenguaje de 1-bit optimizado para latencia y uso de memoria. Soy Bonsai, un modelo de...

## Notes

- All benchmarks with `sudo jetson_clocks` NOT applied (default thermal management)
- Swap was configured but not actively used during inference (all fits in RAM)
- Flash attention is disabled; standard attention is used
- BF16 operations fall through to FP32 via stubs
- Generation speed is consistent regardless of prompt length (GPU-bound, not memory-bound)
