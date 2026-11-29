# WebGPU kernels: the landscape (Oct 26 - Nov 24, 2026)

From a `/last30days` scan of Reddit, X, YouTube, HN, GitHub, arXiv, dev.to, TikTok and Instagram, plus web supplements and a read of the Hugging Face launch post. The raw engine output is saved at `~/Documents/Last30Days/webgpu-kernels-raw-v3.md`.

## The center of gravity: `@huggingface/kernels`

- Launched **Sep 1, 2026** ([HF blog](https://huggingface.co/blog/webgpu-kernels), by Nico Martin and Joshua / Xenova). It shipped **207 Apache-2.0 WGSL kernels**, each in its own Hub repo under the `webgpu-kernels` org (175 standard ONNX ops + 32 Microsoft contrib ops). The npm loader is `@huggingface/kernels@preview`.
- By the **Nov 23** Chrome for Developers talk, "[Agentic kernel optimization at the scale of the web](https://www.youtube.com/watch?v=8He__p7r0PE)", it had grown to "over **3,000 kernels across 221 ops**". The count is large because each op needs many variants: "a simple matrix … multiplication needs over 50 different kernel variants to run correctly and efficiently everywhere."
- **Fleet** ([webgpu-kernels-fleet.hf.space](https://webgpu-kernels-fleet.hf.space/)) is an in-browser benchmark that collects correctness and timing results from many devices, with consent. Some commentators ([RohitAI](https://rohitai.com/blog/hugging-face-webgpu-kernels-browser-local-ai)) see it as the more important launch. Its data retention and aggregation policy isn't documented.

## The headline benchmark, and why to discount it

HF reports a **2.57x geomean / 1.90x median** speedup vs ORT WebGPU (`onnxruntime-web 1.30.0-dev`), with these caveats:
- One device only (Apple M4).
- Only **809 of 1,756** cases were kept. The other 947 aren't explained, and readers asked about this in the blog comments.
- GPU execution time only. It excludes kernel loading, shader compilation, uploads and readback.
- **MatMul, the op that matters most for LLMs, is only 1.14x faster.** The large wins come from Add (3.5x), Softmax (2.1x) and LayerNorm (2.2x), plus outliers like Einsum (over 10,000x) and CumSum (301x), which HF itself calls unusual cases.
- The numbers are per op, not per model. HF's own words: "a useful comparison rather than a promise for every application."

## What practitioners are doing

- **Model-specific kernels beat generic ones by a wide margin.** An [r/webgpu thread](https://www.reddit.com/r/webgpu/comments/1xmcymu/qwen352b_at_620_toks_inside_chrome_modelspecific/) reports Qwen3.5-2B at 620 tok/s in Chrome, which it puts at 6.6x WebLLM. The poster couldn't get LiteRT-LM's web runtime to run the same model, so there's no same-model comparison against it yet.
- **Porting native kernels instead of rewriting them.** [@_pi0_](https://x.com/_pi0_/status/2125372656702595472) translates Vulkan compute shaders to WebGPU on the fly to run Ollama / llama.cpp models in the browser. ggml added new WebGPU kernels in a release this month. "LlamaWeb" ([arXiv 2605.20706](https://arxiv.org/pdf/2605.20706)) is a WebGPU backend for llama.cpp.
- **LLMs can now write usable WGSL.** [@ramith__](https://x.com/ramith__/status/2124569858717384958) resumed an AlphaFold2-to-WebGPU port after earlier models were "not super good writing WebGPU kernels."

## The hard limits (from papers)

- **Dispatch overhead is about 95-99 µs per op** ([arXiv 2604.02344](https://arxiv.org/html/2604.02344)), measured across 4 GPU vendors, 3 backends and 3 browsers. A naive WGSL matmul reaches only **1-2% of FP32 peak**.
- **"GPU Goldmines"** ([arXiv 2610.17321](https://arxiv.org/pdf/2610.17321)) provides 7 tunable matmul kernel families, including ports of ONNX Runtime Web and llama.cpp. Its subgroup-matrix variants support **fp16 inputs only** for now.
- Our own measurements confirm the dispatch-overhead number: a single-token decode call costs about **0.13-0.17 ms** wall-clock whether it moves 32 KB or 132 KB (see [testing-and-benchmarking.md](testing-and-benchmarking.md)).

## Takeaways that shaped this repo

1. On today's browsers, **each dispatch you remove is worth more than optimizing a single op**, so build fused kernels (SwiGLU, SkipRMSNorm).
2. Benchmark against the official kernel on the same inputs, and be suspicious of per-op speedups that don't account for dispatch counts.
3. Performance varies a lot across devices. Anything measured only on Apple silicon is one data point.

## Gaps in the scan

Reddit's direct search was blocked from this network (HTTP 403). Reddit coverage came from a fallback that only reached r/webgpu, and the broad subs (r/LocalLLaMA, r/GraphicsProgramming) were effectively unsearched. Techmeme, Digg and Polymarket had nothing on this topic.
