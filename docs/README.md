# Docs

What we learned building this repo (Nov 24-25, 2026), written down as we went. Each file stands alone.

| File | Read it when |
| --- | --- |
| [research-landscape.md](research-landscape.md) | You want the state of WebGPU kernels as of Nov 2026: who's building what, which numbers to trust |
| [hf-kernel-format.md](hf-kernel-format.md) | You're writing a kernel: the `@huggingface/kernels` repo layout, manifest schema and loader API, reverse-engineered from published artifacts |
| [testing-and-benchmarking.md](testing-and-benchmarking.md) | You're running or extending `scripts/run.ts`, or you're about to believe a benchmark number |
| [kernel-design-notes.md](kernel-design-notes.md) | You want the reasoning behind SwiGLU and SkipRMSNorm, HF's WGSL patterns, and the negative result on register caching |
| [cloudflare-sandbox.md](cloudflare-sandbox.md) | You're running tests in Cloudflare Sandbox, or touching `sandbox/` |
| [media/](media/) | The demo video: `render.sh` re-records it from the `tapes/*.tape` scripts (vhs captures the frames, ffmpeg encodes them) |
| [gotchas.md](gotchas.md) | Something broke. Every error we hit, with the cause and the fix |

Format details come from `@huggingface/kernels@0.0.1-preview.3` and the `v1` branch of `webgpu-kernels/*` repos. That's a preview, so check the dates before trusting the specifics.
