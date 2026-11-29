# Testing and benchmarking kernels

How `scripts/run.ts` works, and what we learned about benchmarking the hard way.

## Why Deno

- **Deno has built-in WebGPU** (wgpu → Metal on macOS, Vulkan on Linux) behind `--unstable-webgpu`. Node 22 has none, so Deno gives headless GPU tests without a browser.
- On an Apple M5 Max, Deno 2.9.5 exposes `shader-f16` and `timestamp-query` but **not `subgroups`**, so subgroup code paths can't be tested here.
- `Float16Array` is available, so f16 tests work end to end.
- `npm:@huggingface/kernels@0.0.1-preview.3` loads directly with no `node_modules` (`"nodeModulesDir": "none"`).

## How a run works

1. Start a static file server on `127.0.0.1:<random port>` over the repo.
2. Call `getKernel("http://127.0.0.1:<port>/kernels/<op>", { version: 1, expectedOpId, trustRemoteCode: true })`. That's **the same fetch-and-verify path a Hub kernel takes**, so digests, manifest validation and template rendering are all exercised for real.
3. **Test mode:** generate inputs from `test.json` specs, run the kernel, and compare against the float64 reference in `scripts/reference.ts`.
4. **Bench mode:** see the methodology below.

Deno permissions are kept tight: `test` gets `--allow-net=127.0.0.1` only. `bench` also needs `huggingface.co`, `cas-bridge.xethub.hf.co` and `cdn-lfs.hf.co`, because it loads the official Identity kernel and the comparison kernel.

## Correctness rules we use

- **Error metric:** `|got - want| / max(1, |want|)`. That's relative for large values and absolute near zero. The comparison `!(err <= worst)` also catches NaN, since a plain `err > worst` is false for NaN.
- **`tolerance: 0`** means "exact in the output dtype". Storage rounding is still allowed (1.2e-7 for f32, 1e-3 for f16), because the reference is float64.
- **f16:** compute in f32 inside the shader. Measured error was about 4.9e-4 on a 2048-wide row.
- **Cover every variant on purpose.** Write at least one case that each `when` rule routes to: an odd length forces the scalar fallback, a too-wide row forces the uncached path, and more than 65,535 workgroups or rows forces the 2D dispatch fold. The loader won't tell you which variant ran, so the test design has to guarantee it.
- **Inject a fault to prove the tests can fail.** Break the math in one template, regenerate metadata, and confirm the tests fail. When we did this, the vec4 cases failed and the scalar-routed cases kept passing, which **independently confirmed variant routing**. If you skip `meta` after editing, the loader rejects the file at load time with a digest mismatch, which is a second safety net.

## Benchmark methodology (what we ended up with)

- **Upload inputs once** as GPU-resident tensors via `ai.onnx.Identity` with `output: "gpu"`, so the timing doesn't include host uploads.
- Time **100 calls** with `output: "gpu"`, destroying each output as you go. Then one `output: "cpu"` call forces everything queued to finish. Subtract the time of one standalone CPU call (`sync`) and divide by 100.
- **Report the median of 5 trials.** Single runs varied about ±25% on the largest case.
- `--vs` runs the official kernel on **the same resident tensors**, renaming inputs and outputs via `BASELINES` in `scripts/reference.ts`.
- This is **wall-clock per call including JS dispatch overhead, not GPU timestamps**. That's deliberate: overhead is what an app actually pays.

## Benchmarking mistakes we made (and fixed)

1. **Chaining a kernel's output back in as every input.** This was the first SwiGLU approach. It breaks as soon as inputs have different shapes (RMSNorm's `weight` is `[H]`, while `x` is `[rows, H]`). Replaced with the Identity upload.
2. **An unfair comparison against the baseline.** The first `--vs` run showed ours **2x slower** than HF. The cause: HF's `residualT` (the sum) is an *optional* output, and we never requested it, so their kernel skipped one of its two writes. After requesting every output we write, the result was parity. **Always make the baseline do the same work.**
3. **Trusting one run.** One run showed our cached kernel at **12.5 ms vs 1.13 ms** (11x slower) on 2048×4096. We started building an explanation (register spill) before repeated runs showed about 2.0 ms, at parity. **Repeat any result that seems surprising before explaining it.** That's why the harness now reports a median.

## Numbers (Apple M5 Max, Deno 2.9.5, f32, median of 5)

| Case | Ours | HF official | Notes |
| --- | --- | --- | --- |
| SwiGLU 1×11008 | 0.131 ms | none | ~132 KB moved, so this is all dispatch overhead |
| SwiGLU 512×11008 | 0.72 ms | none | ~94 GB/s effective |
| SkipRMSNorm 1×4096 | 0.166 ms | 0.171 ms | dispatch-bound |
| SkipRMSNorm 512×4096 | 0.526 ms | 0.515 ms | |
| SkipRMSNorm 2048×4096 | 1.92 ms | 1.92 ms | ~70 GB/s effective |

**Dispatch overhead is about 0.13-0.17 ms per call** no matter how much data moves. That matches the ~95-99 µs per op reported in [arXiv 2604.02344](https://arxiv.org/html/2604.02344), plus JS overhead. Below roughly 1 MB, saving a dispatch is worth far more than optimizing the kernel.
