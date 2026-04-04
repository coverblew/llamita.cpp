# llamita.cpp

> Run an 8-billion-parameter 1-bit LLM in 1.1 GB on a $99 Jetson Nano — or a $35 Raspberry Pi.

**llamita.cpp** is a patched fork of [PrismML's llama.cpp](https://github.com/PrismML-Eng/llama.cpp) that enables [Bonsai](https://huggingface.co/collections/prism-ml/bonsai) 1-bit models (Q1\_0\_g128) to compile and run with **CUDA 10.2** on the **NVIDIA Jetson Nano** (SM 5.3 Maxwell, 4 GB RAM).

The upstream PrismML fork adds Q1\_0\_g128 support to llama.cpp but requires C++17 and CUDA 11+. The Jetson Nano is permanently stuck on JetPack 4.6 with CUDA 10.2 and GCC 8. This fork bridges that gap with **~3,200 lines of targeted patches across 27 files**.

Bonsai models also run on **Raspberry Pi 4** (CPU-only, no patches needed) — see [BUILD-RASPBERRY-PI.md](BUILD-RASPBERRY-PI.md).

## Results

| Model | Size on disk | RAM used | Prompt | Generation | Board |
|-------|-------------|----------|--------|------------|-------|
| Bonsai-8B | 1.1 GB | 2.5 GB | 2.1 tok/s | 1.1 tok/s | Jetson Nano 4GB (GPU) |
| Bonsai-8B | 1.1 GB | 1.4 GB | 0.8 tok/s | 0.6 tok/s | Raspberry Pi 4 (CPU) |
| Bonsai-4B | 546 MB | ~1.5 GB | 3.6 tok/s | 1.6 tok/s | Jetson Nano 4GB (GPU) |
| Bonsai-1.7B | 237 MB | 591 MB | 3.1 tok/s | 2.0 tok/s | Raspberry Pi 4 (CPU) |

An 8-billion-parameter model running on a board with 128 CUDA cores and 4 GB of shared RAM.

## Quick Start (Jetson Nano)

### Prerequisites

- JetPack 4.6 / 4.6.1 (Ubuntu 18.04, CUDA 10.2, GCC 8)
- CMake 3.18+ (see [BUILD-JETSON.md](BUILD-JETSON.md) for install instructions)
- At least 4 GB swap configured

### Build

```bash
git clone https://github.com/your-org/llamita.cpp.git
cd llamita.cpp
cmake -B build \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=53 \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j2
```

> Build takes 30-60 minutes on the Jetson Nano. Use `-j2` to avoid running out of RAM.

### Download a Bonsai model

```bash
wget -O Bonsai-8B.gguf \
  https://huggingface.co/prism-ml/Bonsai-8B-gguf/resolve/main/Bonsai-8B.gguf
```

### Run

```bash
./build/bin/llama-cli \
  -m Bonsai-8B.gguf \
  -ngl 99 -c 2048 \
  -p "Explain quantum computing in simple terms:"
```

Or start the web UI:

```bash
./build/bin/llama-server \
  -m Bonsai-8B.gguf \
  -ngl 99 -c 2048 \
  --host 0.0.0.0 --port 8080
```

Then open `http://<jetson-ip>:8080` in your browser.

## What Was Changed

27 files modified across 7 categories of patches. See [PATCHES.md](PATCHES.md) for full technical details.

| # | Category | Files | Scope | Description |
|---|----------|-------|-------|-------------|
| 1 | C++17 to C++14 | ~15 | CUDA 10.2 / GCC 8 | `if constexpr`, `std::is_same_v`, structured bindings, fold expressions, `inline constexpr`, attributes |
| 2 | CUDA 10.2 API stubs | 4-5 | CUDA 10.2 | `nv_bfloat16` type stub, `cooperative_groups/reduce.h` stub, `CUDA_R_16BF`, `cudaHostRegisterReadOnly` |
| 3 | SM 5.3 Maxwell | 4-5 | SM 5.3 only | Warp size macros, MMQ parameter hardcoding, flash attention disabled with stubs |
| 4 | ARM NEON GCC 8 | 1-2 | ARM + GCC 8 | Custom struct types for broken `vld1q_*_x*` multi-load intrinsics |
| 5 | Linker | 2-3 | GCC 8 | `-lstdc++fs` for `std::filesystem` |
| 6 | Correctness fix | 1 | All platforms | `binbcast.cu` fold expression was silently computing nothing |
| 7 | Build system | 1-2 | CUDA 10.2 | Force `CUDA_STANDARD 14`, exclude flash attention templates |

### The critical correctness fix

During the C++14 port, a fold expression in `binbcast.cu` was replaced with `(void)0` to make it compile. This silently broke **all binary operations** (add, multiply, subtract, divide) across the entire CUDA backend. The model loaded correctly, allocated memory, and generated tokens — but every residual connection, every normalization multiply, every bias addition was computing nothing. The output was complete garbage.

The fix was replacing `(void)0` with the actual binary operation. One line.

## What Is Disabled

| Feature | Why | Impact |
|---------|-----|--------|
| Flash Attention | Requires SM 7.0+ tensor cores | Uses standard attention. Slower for long contexts but functionally correct |
| Native BF16 ops | Maxwell has no BF16 hardware | Stub provides type compatibility. BF16 models will convert through FP32 |
| Cooperative Groups reduce | Requires CUDA 11+ | Softmax parallelization disabled. No correctness impact |

## Compatibility

| Patch category | Jetson Nano (SM 5.3, CUDA 10.2) | Other CUDA 10.2 (SM 6.x) | CUDA 11+ |
|---------------|--------------------------------|--------------------------|----------|
| C++17 to C++14 | Required | Required | Not needed |
| CUDA 10.2 API stubs | Required | Required | Not needed |
| SM 5.3 specifics | Required | Needs adjustment (different MMQ values) | Not needed |
| ARM NEON GCC 8 | Required | Not needed (x86) | Not needed |
| Linker (stdc++fs) | Required | May be needed | Not needed |
| binbcast.cu fix | Required | Required | Required |
| Build system | Required | Required | Not needed |

> **Note:** The MMQ parameters (warp count, tile sizes) are hardcoded for SM 5.3 Maxwell. If you're targeting a different CUDA 10.2 GPU (e.g., Pascal SM 6.x), you may need to adjust the values in `mmq.cuh`. See [PATCHES.md](PATCHES.md) for details.

## Credits

This project builds on the work of:

- [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) — The original llama.cpp project (MIT License)
- [PrismML-Eng/llama.cpp](https://github.com/PrismML-Eng/llama.cpp) — Q1\_0\_g128 1-bit quantization support (MIT License)
- [PrismML Bonsai models](https://huggingface.co/collections/prism-ml/bonsai) — 1-bit natively trained LLMs (Apache 2.0)

## License

MIT — same as upstream llama.cpp. See [LICENSE](LICENSE).

The Bonsai model weights are licensed separately under Apache 2.0 by PrismML.
