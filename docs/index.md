# An 8-Billion-Parameter Model on a $99 Board: Running 1-Bit LLMs on the Jetson Nano

We got Bonsai-8B running on a Jetson Nano.

Eight billion parameters. 1.1 GB on disk. 2.5 GB of RAM at inference. 1.1 tokens per second. On a $99 development board with 128 CUDA cores and 4 GB of shared memory.

Let that sink in. At FP16, this model needs 16 GB just for the weights. At Q4_K_M, you are looking at 4-5 GB plus VRAM overhead — already beyond what the Jetson Nano can address. But at 1-bit quantization (Q1_0_g128), the entire 8-billion-parameter model compresses to 1.15 GB. That changes the math entirely.

There was a catch. PrismML's llama.cpp fork — the only inference engine that supports Q1_0_g128 CUDA kernels — requires CUDA 11+ and C++17. The Jetson Nano ships with CUDA 10.2. NVIDIA froze the software stack years ago. JetPack 4.6 is the last release it will ever get. No upgrade path. No workaround. You either port the code or you don't run the model.

We ported the code.

It took 27 patched files, 20+ compatibility fixes, and one bug that produced perfect-looking garbage for three days before we found it. This is the story of how we did it, what broke, and why it matters.

---

## The Setup

### The Board

The NVIDIA Jetson Nano is a single-board computer built around the Tegra X1 SoC: a quad-core ARM Cortex-A57 CPU and a Maxwell GPU with 128 CUDA cores (SM 5.3). It has 4 GB of LPDDR4 memory shared between the CPU and GPU. It ships with JetPack 4.6 — Ubuntu 18.04, CUDA 10.2, GCC 7/8, and Python 3.6.

It launched in 2019 at $99 and quickly became the default board for robotics, edge AI, and computer vision projects. Millions have been deployed. Many are still in production. NVIDIA moved on to the Orin and later platforms, but the Nano refuses to die — it is cheap, well-documented, and good enough for a surprising range of workloads.

Its limitation is the frozen software stack. CUDA 10.2 is the ceiling. No tensor cores. No BF16 hardware. No cooperative groups reduction. The Maxwell architecture is two generations behind what most modern CUDA code targets.

### The Model

Bonsai is a family of 1-bit large language models from PrismML. Unlike post-training quantization (where you take a trained FP16 model and crush it down to INT4 or INT8), Bonsai models are natively trained at 1-bit precision. Each weight is literally a single bit — 0 or 1 — paired with an FP16 scale factor shared across groups of 128 weights.

The result: an 8-billion-parameter model that fits in 1.15 GB. PrismML's benchmarks show it competitive with full-precision 8B models on standard evals. It is Apache 2.0 licensed and available on HuggingFace.

### The Gap

PrismML maintains a fork of llama.cpp with the Q1_0_g128 quantization kernels needed to run Bonsai on GPU. These kernels are well-written and efficient — but they are written in modern C++17, targeting CUDA 11+. Specifically:

- `if constexpr` everywhere (C++17)
- `std::is_same_v<T,U>` type traits (C++17)
- Structured bindings: `auto & [key, val]` (C++17)
- Fold expressions: `(expr || ...)` (C++17)
- Headers like `cuda_bf16.h` and `cooperative_groups/reduce.h` (CUDA 11+)

CUDA 10.2's `nvcc` maxes out at C++14. None of this compiles. Not a single translation unit.

---

## The Porting Journey

We broke the work into four phases. Each one was a different flavor of pain.

### Phase 1: C++17 to C++14 — The Mechanical Grind

This was the largest phase by line count and the least interesting intellectually. C++17 introduced syntactic conveniences that C++14 simply does not have. Every occurrence had to be rewritten by hand.

Roughly 50 occurrences of `constexpr` on `__device__` functions had to be removed — CUDA 10.2's nvcc does not support `constexpr` in device code on SM 5.3. The fix was mechanical:

```cpp
// Before (C++17 / CUDA 11)
constexpr __device__ float warp_reduce_sum(float val) { ... }

// After (C++14 / CUDA 10.2)
__device__ float warp_reduce_sum(float val) { ... }
```

Type traits using `std::is_same_v<T,U>` (a C++17 variable template) became the verbose `std::is_same<T,U>::value`. Structured bindings like `auto & [key, val] = *it` became explicit member access: `auto & p = *it; auto & key = p.first; auto & val = p.second;`. Fold expressions — the most elegant C++17 feature and the most dangerous to downgrade, as we would later discover — became recursive template expansions or manual unrolling.

None of this was intellectually hard. But it touched 15+ files across the codebase, and every change was a potential silent regression. The compiler would tell you about syntax errors. It would not tell you about semantic drift.

### Phase 2: Missing APIs — Stubbing the Unstubbable

CUDA 10.2 is missing entire headers and APIs that modern llama.cpp takes for granted.

`cuda_bf16.h` does not exist. Maxwell has no BF16 hardware — the data type was introduced with Ampere. But the code references `__nv_bfloat16` in type dispatch paths. Our solution was a 15-line stub header:

```cpp
// compat/cuda_bf16.h — stub for CUDA 10.2
struct __nv_bfloat16 {
    unsigned short x;
    __host__ __device__ __nv_bfloat16() : x(0) {}
    __host__ __device__ explicit __nv_bfloat16(float f) {
        // Truncated conversion — sufficient for type dispatch
        unsigned int bits;
        memcpy(&bits, &f, sizeof(bits));
        x = (unsigned short)(bits >> 16);
    }
    __host__ __device__ explicit operator float() const {
        unsigned int bits = ((unsigned int)x) << 16;
        float f;
        memcpy(&f, &bits, sizeof(f));
        return f;
    }
};
```

This is not a correct BF16 implementation. It does not need to be. The Bonsai inference path never actually creates a BF16 tensor on Maxwell — the stub just satisfies the compiler's type checker in template instantiations that are never called at runtime.

`cooperative_groups/reduce.h`? Empty stub — the reduction functions are only used in SM 7.0+ code paths gated by `#if __CUDA_ARCH__` checks. `cudaHostRegisterReadOnly`? A flag introduced in CUDA 11.1, irrelevant for correctness — we deleted the flag from the call. `CUDA_R_16BF`? A `#define` mapping it to an unused enum value.

### Phase 3: Maxwell Quirks

SM 5.3 has its own set of constraints beyond the C++ standard version.

The warp size is 32 on every NVIDIA GPU ever shipped, but some code paths use it as a `constexpr` in device functions. CUDA 10.2's nvcc on Maxwell cannot handle that — so we defined it as a preprocessor macro: `#define WARP_SIZE 32`.

Flash attention requires tensor cores (SM 7.0+). On Maxwell, we disabled it entirely with stub functions that redirect to the standard scaled dot-product path. This costs performance but not correctness.

The MMQ (matrix-multiply quantized) kernels have tunable parameters — warp counts per block, tile sizes, unrolling factors — that are architecture-dependent. The defaults target Turing/Ampere. For Maxwell, we hardcoded conservative values: fewer warps per block, smaller tiles, no assumptions about shared memory bank conflict resolution that changed between architectures.

### Phase 4: ARM NEON on aarch64

This one was unexpected. The Jetson Nano is an ARM board, so the CPU-side SIMD code uses NEON intrinsics. GCC 7 and 8 on aarch64 have a known bug where multi-vector load intrinsics like `vld1q_s8_x4` return a type that does not match what the code expects. The header defines the return type correctly, but the compiler's internal type resolution disagrees.

The fix was to replace the `#define` aliases with custom struct types and manual inline assembly loads:

```cpp
// Replace broken intrinsic with manual implementation
typedef struct { int8x16_t val[4]; } compat_int8x16x4_t;
static inline compat_int8x16x4_t compat_vld1q_s8_x4(const int8_t * ptr) {
    compat_int8x16x4_t result;
    result.val[0] = vld1q_s8(ptr);
    result.val[1] = vld1q_s8(ptr + 16);
    result.val[2] = vld1q_s8(ptr + 32);
    result.val[3] = vld1q_s8(ptr + 48);
    return result;
}
```

Not elegant. Correct.

---

## The Bug That Broke Everything

After all four phases, the code compiled cleanly. We loaded Bonsai-8B on the Jetson Nano and watched the logs scroll by:

```
llm_load_tensors: CUDA0 buffer size = 1015.62 MiB
llm_load_tensors: offloaded 65/65 layers to GPU
```

Every layer offloaded. Memory usage nominal. We typed a prompt and hit enter.

Tokens started coming out.

```
> Tell me about yourself.
OW ge EE OW ET EE ET EE AAC ge OCR OW ge EE OW ET EE
```

We tried the 4B model:

```
> What is 2+2?
992292729899222292782803724029
```

The model was running. It was producing tokens at the expected speed. The logits were not NaN — the softmax was selecting real tokens from the vocabulary. But the output was complete nonsense.

We checked the model file with `sha256sum`. Matched the HuggingFace hash. We checked layer offloading — all 65 layers on GPU, no CPU fallback. We checked memory pressure — 2.5 GB used, 1.5 GB free, no OOM. We ran the same GGUF file on an x86 machine with CUDA 12 and it produced perfect output.

The model was fine. The loading was fine. The memory was fine. Something in the compute path was silently wrong.

We launched a systematic investigation. We categorized every patch we had made — 27 files, over 200 individual edits — and audited them against the original code. The C++17-to-C++14 syntactic changes? Verified. The stub headers? Verified. The Maxwell parameter tuning? Verified.

Then we got to `ggml/src/ggml-cuda/binbcast.cu`.

This file implements the CUDA kernels for binary element-wise broadcast operations: add, multiply, subtract, divide. Every `GGML_OP_ADD` and `GGML_OP_MUL` in the entire transformer goes through this file. Every residual connection. Every bias addition. Every norm multiplication.

The original C++17 code used a fold expression inside an `if constexpr` to handle variadic source tensors:

```cpp
template <typename ...src1_ptrs_t>
__device__ void apply_binary_op(/* params */, src1_ptrs_t... src1_ptrs) {
    float result = (float)src0[i];
    if constexpr (sizeof...(src1_ptrs) > 0) {
        // Fold expression: apply bin_op sequentially across all src1 tensors
        result = (..., (result = bin_op(result, (float)src1_ptrs[idx])));
    }
    dst[i] = result;
}
```

During our C++14 port, `if constexpr` became a runtime `if`. That was fine — `sizeof...` is a compile-time expression even in C++14, so the branch would be optimized away. But the fold expression inside the body could not compile in C++14. There is no equivalent syntax. And in the rush of porting 200+ edits, this happened:

```cpp
if (sizeof...(src1_ptrs) > 0) {
    (void)0; // fold expression removed for CUDA 10.2 compat
}
```

It compiled. It ran. It computed absolutely nothing.

Every `GGML_OP_ADD` in the forward pass — every residual connection, every bias, every element-wise operation — silently returned the input unchanged. The transformer was running attention (sort of), running the FFN (sort of), but never adding residuals, never applying layer norm scales, never accumulating bias terms. The result was a model that went through all the motions of inference and produced random logits.

The fix was one line:

```cpp
// Unrolled replacement for fold expression — single src1 case
// (which is what every binary op in the model actually uses)
if (sizeof...(src1_ptrs) > 0) {
    result = bin_op(result, (float)src1[i_src1 + i10 * s10]);
}
```

We recompiled. Reloaded the model. Typed the same prompt.

```
> Tell me about yourself.
Soy un modelo de lenguaje de 1-bit optimizado para latencia y
uso de memoria. Soy Bonsai.
```

One line. Three days of debugging. The model had been running correctly the entire time — we had just silently deleted the operation that connects every layer to the next.

The lesson is simple and brutal: when you downgrade language features to make code compile on older toolchains, never replace an expression with a no-op. Especially in a GPU kernel. There is no `printf` in device code on CUDA 10.2 Maxwell. There is no sanitizer. There is no debugger that will tell you "this branch does nothing." The compiler will not warn you. The runtime will not crash. Your model will quietly produce perfect-looking garbage, and you will spend three days questioning your understanding of quantization theory before you think to `grep` for `(void)0`.

---

## Benchmarks

All measurements taken on a Jetson Nano 4GB (JetPack 4.6, max clock: `sudo jetson_clocks`), single run, 256-token prompt, 128-token generation, temperature 0.

| Model | Quant | Disk Size | Peak RAM | Prompt (tok/s) | Generation (tok/s) |
|---|---|---|---|---|---|
| Bonsai-8B | Q1_0_g128 | 1.1 GB | 2.5 GB | 2.1 | 1.1 |
| Bonsai-4B | Q1_0_g128 | 546 MB | ~1.5 GB | 3.6 | 1.6 |
| Phi-2 (2.7B) | Q4_K_M | 1.7 GB | 2.8 GB | 2.8 | 1.3 |

**Memory breakdown for Bonsai-8B at 4096 context:**
- Model weights: 1015 MB
- KV cache: 576 MB
- Compute buffers: 304 MB
- System/overhead: ~200 MB
- **Total: ~2.5 GB of 4 GB available**

That leaves about 1.5 GB for the OS, other processes, and headroom. Tight, but stable. We ran a 30-minute stress test without OOM.

Let us be honest: 1.1 tokens per second is not fast. A Raspberry Pi 5 can run a 1-billion-parameter model faster than this. If your use case is interactive chat, the Jetson Nano is not your target hardware.

But this is an 8-billion-parameter model. The qualitative difference between 1B and 8B is enormous — instruction following, reasoning depth, multilingual capability, contextual understanding. For embedded systems that need comprehension rather than speed, capability per watt matters more than tokens per second.

Think robotics decision-making: the robot observes a scene, sends a prompt, waits one or two minutes for a reasoned plan. Think offline assistants in areas without connectivity. Think edge analytics pipelines where an LLM classifies or summarizes sensor data in batch, not real-time. At 1.1 tok/s, a 200-token response takes three minutes. That is acceptable for a lot of real-world edge workloads.

And the comparison with Phi-2 Q4_K_M is telling. Phi-2 is a 2.7B model occupying 1.7 GB on disk and 2.8 GB in RAM — more resources than Bonsai-8B for a model with one-third the parameters. 1-bit quantization does not just make big models small. It makes them smaller than conventionally quantized models that are much less capable.

---

## What This Means

There are millions of Jetson Nanos deployed in the field. Add Jetson TX1 boards, older GeForce cards stuck on legacy drivers, and embedded NVIDIA hardware in industrial systems — there is a vast installed base of CUDA-capable devices frozen at CUDA 10.2 or similar. Until now, none of them could run modern LLMs of meaningful size.

1-bit quantization fundamentally changes the hardware floor for LLM inference. When 8 billion parameters fit in 1.1 GB, the minimum viable hardware drops from a $500 GPU to a $99 board. That is not an incremental improvement. It is a category shift.

The patches we wrote are mechanical. There is no algorithmic innovation here — we did not invent a new kernel or discover a better quantization scheme. We took existing code and made it compile on an older toolchain. But the engineering effort of making it work end-to-end, tracing silent CUDA failures through a 65-layer transformer, and verifying correctness on hardware with no modern debugging tools — that was non-trivial. We do not think anyone should have to repeat it.

We are open-sourcing everything: the full patch set, build instructions for JetPack 4.6, the binbcast bug analysis, and pre-built binaries for aarch64 + SM 5.3. If you have legacy CUDA hardware, you should be able to go from zero to running Bonsai in under an hour.

---

## Try It Yourself

- **GitHub:** [link to patched llama.cpp fork — coming soon]
- **Models:** [PrismML Bonsai collection on HuggingFace](https://huggingface.co/collections/PrismML)
- **Build instructions:** See the repo README for JetPack 4.6-specific steps
- **Pre-built binaries:** Available in GitHub Releases for aarch64 SM 5.3

If you have a Jetson Nano, TX1, or any Maxwell/Pascal board gathering dust, give it a shot. We are particularly interested in hearing from people running other SM architectures — SM 6.x Pascal would need different MMQ tile sizes and might benefit from FP16 fast-math paths that Maxwell cannot use. PRs are welcome.

If you find bugs, especially silent-compute bugs like the binbcast issue, please open a detailed issue. These are the hardest to catch and the most important to document.

**Credits:** PrismML for Bonsai and the Q1_0_g128 kernels. ggml-org and the llama.cpp community for building the inference engine that makes all of this possible. NVIDIA, for making a $99 board that shipped in 2019 and still refuses to die.

---

*If you found this useful, share it with someone who has a Jetson Nano in a drawer. It might have a new job.*
