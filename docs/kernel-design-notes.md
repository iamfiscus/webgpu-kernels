# Kernel design notes

## Choosing what to build

The research ([research-landscape.md](research-landscape.md)) pointed one way: on WebGPU, **dispatch count limits you more than per-op speed**. So both kernels are fusions that a stock ONNX graph would run as several dispatches.

## local.SwiGLU: `y = silu(gate) * up`

- Replaces Sigmoid, Mul and Mul (**three dispatches → one**). Used in the feed-forward block of LLaMA, Qwen and Mistral.
- **Variants:** `same_shape_vec4` (priority 20; equal shapes and an element count divisible by 4) and `same_shape` (scalar fallback). This mirrors the variant structure of HF's `ai.onnx.Add`.
- **Numerics:** `g / (1 + exp(-g)) * u`, computed in f32. At g = -100, `exp(100)` overflows to inf, and `g / inf` gives -0 instead of NaN. A test (`large_magnitude_no_nan`) covers ±80 and ±100.
- **Why it's a good first kernel:** it's elementwise with no reductions, so it isolates the format mechanics (manifest, bindings, variants, dispatch fold) from the algorithm.

## local.SkipRMSNorm: `sum = x + skip; y = sum * rsqrt(mean(sum²) + ε) * weight`

- This is the pre-norm step of every transformer block. It writes **both** `y` (fed to attention or the FFN) and `sum` (the next residual stream). Fusing the residual add into the norm saves one dispatch per norm, and there are two norms per layer per token.
- **It already exists officially** as `com.microsoft.SkipSimplifiedLayerNormalization`, with 28 variants (bias / no bias, f16 / f32, vec4 / scalar, with or without stats outputs). We built ours anyway so we'd have an official kernel to benchmark against.
- **Structure:** one workgroup per row, `wg = min(256, pow2ceil(H/4))` lanes. Each lane loops over its slice and accumulates `dot(v, v)` in f32, followed by a workgroup tree reduction and `inverseSqrt`, then a normalize-and-write loop.
- **Variants:**
  - `row_vec4_cached` (priority 20). It requires `H % 4 == 0` and at most 16 vec4s per lane (H ≤ 16384 at 256 lanes). It keeps the lane's slice of `x + skip` in a private array, so each input is **read once**.
  - `row_scalar` (fallback, any H). It writes `sum` in the first loop and re-reads its *own* writes in the second. A lane only reads elements it wrote itself, so no storage barrier is needed.
- **The ε guard:** an all-zero row gives `rsqrt(0 + ε)`, which is finite, so `y = 0`. A test covers it.

### Negative result: the register cache didn't help

The idea was that HF's kernel reads `x + skip` from global memory twice (once for the reduction, once to write), so caching the row in registers should cut traffic from about 6 to 4 row-sized transfers and speed up a memory-bound op. **It made no measurable difference on the M5 Max.** Both versions (cached, and re-read like HF) land within noise of each other and of HF's official kernel. The likely reason is that the same workgroup reads a 16 KB row (4096 × f32) microseconds earlier, so the second read comes from cache and costs almost no DRAM traffic. It might help on GPUs with small caches or on very wide rows, but **we haven't tested that**, and the kernel card doesn't claim it.

## Patterns worth copying from HF's WGSL

From `norm-skip-row-vec4.wgsl.jinja` and the Add templates:
- **Two reduction tiers.** With `subgroups` available they use `subgroupAdd(value)`, write one partial per subgroup to workgroup memory, and sum those. Otherwise they use a barrier tree reduction over `var<workgroup> partials: array<f32, WG>` (WG must be a power of two, hence `pow2ceil`).
- **Gate resources with derive expressions**, e.g. `skipWg * 8 <= device.limits.maxComputeWorkgroupStorageSize`, so a variant can't be selected on a device that can't run it.
- **Several vec4s per thread for large elementwise ops** (`vec4PerThread = 4 if bytes <= 16 MB else 1`). Each lane walks groups `span` apart, so consecutive lanes still access consecutive words while each lane keeps several loads in flight.
- **Integer wrap semantics:** int8/uint8 live in 32-bit storage, so the template truncates with shifts or masks to emulate narrow overflow.
- **`skipGpu` for honest gaps.** Some test fixtures (f32 subnormals on Metal) can't be reproduced on GPU, so they're skipped with a written reason instead of having their tolerance loosened.

## Ideas not yet built

- A **subgroup reduction tier** for SkipRMSNorm. We need a runtime that exposes `subgroups` to test it; Deno 2.9.5 on Metal doesn't.
- **Quantized matmul** (int4 weights → f32), the op with the most room to improve (HF only gets 1.14x vs ORT).
- An **autotuning sweep** over `tunableSpace`. It's blocked until the loader exposes tunables per call.
- **RoPE fused with the QKV split**, and **softmax with scale and mask**.
