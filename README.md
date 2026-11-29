# webgpu-kernels

WebGPU compute kernels in the [`@huggingface/kernels`](https://huggingface.co/blog/webgpu-kernels) repository format, with a local test/bench harness that loads them through the real npm loader.

![Demo: local tests, fault injection, benchmark vs HF, Cloudflare Sandbox](docs/media/webgpu-kernels-demo.gif)

Full-resolution video: [docs/media/webgpu-kernels-demo.mp4](docs/media/webgpu-kernels-demo.mp4) (77 s). Segments: local tests on Metal, fault injection, benchmark vs the official HF kernel (3x speed), and the suite in a Cloudflare Sandbox container on software WebGPU (2x speed). Re-record with `docs/media/render.sh`.

Start with [docs/](docs/README.md) for what we learned: the reverse-engineered HF format, benchmarking pitfalls, kernel design notes, Cloudflare Sandbox setup, and every error we hit.

## Layout

```
kernels/<domain>.<Op>/
  README.md                      kernel card (Hub README)
  build/webgpu/
    manifest.json                op contract: inputs, outputs, dtypes, variants, dispatch, bindings
    *.wgsl.jinja                 WGSL templates, one or more per variant
    test.json                    correctness cases (compared against scripts/reference.ts)
    bench.json                   benchmark cases + tunable space
    metadata.json                GENERATED: sha256 digests + variant -> template map
scripts/
  build-metadata.ts              regenerate metadata.json (loader rejects stale digests)
  run.ts                         serve repo on 127.0.0.1, getKernel(), run tests or benches
  reference.ts                   CPU reference per op id
```

## Workflow (needs Deno 2.x; uses Deno's built-in WebGPU)

```sh
deno task meta  kernels/local.SwiGLU   # after ANY edit under build/webgpu
deno task test  kernels/local.SwiGLU
deno task bench kernels/local.SwiGLU
```

## Adding a kernel

1. Copy `kernels/local.SwiGLU` to `kernels/<domain>.<Op>`; domain matches `^[a-z][a-z0-9]*(\.[A-Za-z][A-Za-z0-9_]*)*$`.
2. Edit `manifest.json` and the templates. Templates get `env.wgsl.resourceDeclarations` (bindings declared for you), `tunables.*`, `DISPATCH_FOLD_WIDTH`, and every `derive` value. Manifest expressions can use `numel`, `ceilDiv`, `sameShape`, `broadcastShape`, `dtypeBytes`, `f16Ok`, `min`, `max`, and `shapes.* / ranks.* / dtypes.*`.
3. Add a reference in `scripts/reference.ts`, then `meta` + `test`.

## Kernels

| Op | What | vs. official HF kernel (M5 Max, f32) |
| --- | --- | --- |
| `local.SwiGLU` | `silu(gate) * up`, one dispatch instead of three | no official equivalent |
| `local.SkipRMSNorm` | `sum = x + skip; y = rmsnorm(sum) * weight` | parity with `com.microsoft.SkipSimplifiedLayerNormalization` (0.98-1.03x) |

`deno task bench <kernel> --vs` times the official kernel on the same GPU-resident inputs (needs network to huggingface.co).

## Cloud tests (Cloudflare Sandbox, CPU-only)

Cloudflare Containers have no GPU, so `sandbox/Dockerfile` runs WebGPU on Mesa lavapipe (software Vulkan). Use it for **correctness** in CI; its timings are meaningless for GPUs. The image bakes in Deno, Mesa and the dep cache; each request uploads your working copy of `kernels/` and `scripts/*.ts`, so kernel edits don't need a rebuild. The container runs with internet disabled.

```sh
cd sandbox && npm install
echo "RUN_TOKEN=$(openssl rand -base64 24)" > .dev.vars   # local dev secret
npx wrangler dev                                          # builds the amd64 image via Docker
# in another shell, from the repo root:
set -a; . sandbox/.dev.vars; set +a
SANDBOX_URL=http://localhost:8787 deno task cloud-test     # all kernels, or name some

# deploy (needs a Workers Paid plan for Containers)
cd sandbox && npx wrangler secret put RUN_TOKEN && npx wrangler deploy
SANDBOX_URL=https://webgpu-kernels-sandbox.<subdomain>.workers.dev RUN_TOKEN=... deno task cloud-test
```

Instance type is `standard-1` (`INSTANCE` in `sandbox/src/index.ts`); the suite peaks under 1 GiB. Change `deno.json`/`deno.lock` → rebuild the image (deps are cached at build time, no network at run time). Files deleted locally stay in a warm sandbox until it sleeps (5 min) or `?sandbox=<new-name>` is used.

## Notes

- Format reverse-engineered from the published `webgpu-kernels/ai.onnx.Add` (v1 branch, `manifestSpec` 2.1) and `@huggingface/kernels@0.0.1-preview.3`. It is a preview; expect drift.
- `test.json`'s `fillFloat32` / `normal` generators are this harness's own; HF's internal harness isn't published, so expected values here come from `scripts/reference.ts`, not from fixtures.
- Bench numbers are wall-clock per chained GPU-resident call, so small cases mostly measure dispatch overhead (~0.1 ms), which is the point: fusion wins by removing dispatches.
