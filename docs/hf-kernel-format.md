# The `@huggingface/kernels` format, reverse-engineered

The launch blog describes the files but not their schemas. Everything here comes from reading **published artifacts**: `webgpu-kernels/ai.onnx.Add`, `ai.onnx.Identity` and `com.microsoft.SkipSimplifiedLayerNormalization` (all on the `v1` branch), plus the minified `@huggingface/kernels@0.0.1-preview.3` loader and its `index.d.ts`. `manifestSpec` is `"2.1"`. **It's a preview, so expect changes.**

## Where the files are on the Hub

- Kernels are a separate **repo type**, not models. `GET /api/models/webgpu-kernels/ai.onnx.Add` returns 401 ("Invalid username or password"), which looks like an auth problem but isn't. Use:
  - `https://huggingface.co/api/kernels/webgpu-kernels/<op>` for repo info
  - `https://huggingface.co/api/kernels/webgpu-kernels/<op>/refs` for branches
  - `https://huggingface.co/kernels/webgpu-kernels/<op>/resolve/<ref>/<path>` for raw files
- `main` contains only `README.md` and `.gitattributes`. **The artifacts are on the `vN` branch** under `build/webgpu/`.
- `version: 1` in the loader follows the `v1` branch, which moves as fixes land. Pass a 40-character `revision` instead to pin exact bytes.

## Repo layout

```
README.md                   kernel card; front matter: library_name: kernels, license, tags [kernel, webgpu, wgsl]
build/webgpu/
  manifest.json             op contract: the source of truth
  metadata.json             id, sha256 digests, variant -> template map, provenance
  test.json                 correctness cases
  bench.json                benchmark cases
  *.wgsl.jinja              WGSL templates (Jinja syntax)
```

## metadata.json

```json
{
  "name": "ai.onnx.Add",
  "id": "_ai_onnx_add_webgpu_9aa2771",
  "version": 1,
  "license": "Apache-2.0",
  "backend": { "type": "webgpu" },
  "digest": { "algorithm": "sha256", "files": { "manifest.json": "<base64 sha256>", "...": "..." } },
  "provenance": { "kernel": { "sha": "<40 hex>", "dirty": false } },
  "webgpu": { "manifestSpec": "2.1", "variants": { "<variant id>": ["<template>.wgsl.jinja"] } }
}
```

- Digests are **base64** sha256 of the raw bytes for every file in `build/webgpu/` except `metadata.json`.
- The loader verifies every fetched file against these digests by default (`verifyHashes: true`). **Any edit without regenerating metadata fails** with `X does not match metadata.digest.files`. That's what `deno task meta` is for.
- `digest.algorithm` must be exactly `"sha256"`.

## manifest.json

Allowed top-level keys (anything else is rejected): `$schema, domain, name, description, conformance, sinceVersion, inputs, outputs, args, attributes, attributeConstraints, typeConstraints, tunables, derive, when, requires, bindings, variants, onnx`.

- **`domain`** must match `^[a-z][a-z0-9]*(\.[A-Za-z][A-Za-z0-9_]*)*$` and defaults to `ai.onnx`. Custom domains such as `local` work. The op id is `domain.name`.
- **`inputs` / `outputs`**: `{ "<name>": { "dtype": "T", "onnx": "<upstream name>", "rank": <n or expr>, "shape": "<expr>", "optional": true } }`. Outputs need `shape` (and `rank`) expressions so the loader can allocate them. **`optional: true` outputs are only written if the caller asks** (see the loader section below).
- **`attributes`**: `{ "epsilon": { "default": 1e-5 } }`, available in expressions as `attrs.epsilon`.
- **`typeConstraints`**: `{ "T": ["float32", "float16", ...] }`.
- **`tunables`**: `{ "WORKGROUP_SIZE": { "default": 256 } }`, available as `tunables.X`.
- **`derive`** (top level, or per variant, or per pass): named expressions. A later derive can reference an earlier one. Values starting with `$` in bindings reference derives (`"elementType": "$vectorScalar"`).
- **`when`** (top level and per variant): a list of boolean expressions. Every one must be true. The variant with the highest **`priority`** among the passing ones wins. A variant with no priority defaults to 0, which makes it the natural fallback.
- **`requires`**: `{ "features": ["shader-f16"] }`.
- **`variants[]`**: `{ id, priority, when, derive, passes: [{ id, name, shader, derive, bindings: [<binding keys>], dispatch: { x, y, z } }] }`.
- **`bindings`**: a map of binding key to `{ "arg": "<input/output name>", "name": "<WGSL var name>", "elementType": "...", "length": "..." }`, or `{ "struct": [{ "name", "type", "value": "<expr>" }] }` for a uniform. Binding keys are arbitrary, so give each variant its own (`gate_vec4`, `gate_scalar`).

### Expression language

Seen in the official manifests and the loader:
- **Shapes and types:** `shapes.<arg>`, `ranks.<arg>`, `dtypes.T` (the WGSL type name: `f32`, `f16`, `i32`, ...), `tensorDtypes.<arg>` (the logical name: `float32`), `present.<arg>`.
- **Device info:** `device.limits.*`, `device.features.has("...")`, `device.wgslLanguageFeatures.has("...")`.
- **Functions:** `numel`, `dim(shape, -1)`, `prefix(shape, n)`, `sameShape`, `broadcastShape`, `dtypeBytes`, `f16Ok`, `ceilDiv`, `pow2ceil`, `log2ceil`, `min`, `max`, `pow`, `ceil`, `floor`.
- **Operators:** `and`, `or`, `not`, a Python-style conditional `a if cond else b`, string concatenation with `~`, list concatenation with `+`.

### Dispatch convention (large sizes)

WebGPU caps each dispatch dimension at 65,535 workgroups. HF spreads the overflow onto `y`, and the template rebuilds a flat index:

```json
"dispatch": { "x": "min(ceilDiv(N, WG), 65535)", "y": "ceilDiv(ceilDiv(N, WG), 65535)", "z": 1 }
```
```wgsl
let i = gid.x + gid.y * {{ DISPATCH_FOLD_WIDTH }}u * {{ tunables.WORKGROUP_SIZE }}u;
if (i >= params.count) { return; }
```
Row kernels (one workgroup per row) use `rowStride = min(rows, 65535)` and compute `row = wg_id.x + wg_id.y * params.rowStride`.

## Templates (`*.wgsl.jinja`)

- Start with `{{ env.wgsl.resourceDeclarations }}`. **The loader declares all bindings for you** from the manifest. Don't write `@group/@binding` yourself.
- The template context includes `tunables.*`, `DISPATCH_FOLD_WIDTH`, and every `derive` value in scope (`scalar`, `vectorScalar`, `hidden`, ...).
- Standard Jinja applies: `{% if %}`, `{% macro %}`, `{% set %}`.
- Even for f16 storage, official kernels do the math in f32 (`vec4<f32>(x)`) and convert back at the store.

## test.json and bench.json

```json
{ "fixtureArrays": { ... },
  "cases": [{ "name": "...", "attrs": { ... },
    "inputs":  { "a": { "dtype": "float32", "shape": [19], "data": { "kind": "fillFloat32", "sinStep": 0.13, "cosStep": 0.29 } } },
    "outputs": { "c": { "dtype": "float32", "shape": [19], "tolerance": 1e-6, "data": { "kind": "values", "values": [...] } } },
    "skipGpu": { "category": "permanent", "reason": "..." },
    "provenance": { "source": "...", "test": "...", "notes": "..." } }] }
```
- Data kinds we saw: `values`, `fillFloat32` (sin/cos steps). Expected outputs usually have no `data`, so HF's harness computes them from a reference that **isn't published**. Our generators and references in `scripts/` are our own.
- `skipGpu` documents behavior the GPU legitimately can't match. Example: Metal flushes f32 subnormals to zero.

```json
{ "tunableSpace": { "WORKGROUP_SIZE": [64, 128, 256] },
  "cases": [{ "name": "...", "preset": "smoke|model|stress", "vars": { ... }, "attrs": { ... },
    "inputs": { "a": { "shape": [...], "dtype": "float32", "dist": "normal|uniform", "seed": 102, "scale": 2, "offset": 1 } },
    "outputs": { ... },
    "bench": { "primary": true, "metrics": [{ "type": "bandwidth", "value": "args.count * dtypeBytes(args.dtype) * 3" }] } }] }
```
`tunableSpace` is optional; SkipSimplifiedLayerNormalization's bench.json has none.

## Loader API (`@huggingface/kernels@0.0.1-preview.3`)

```ts
getKernel(repoIdOrLocation, { version | revision, token?, verifyHashes?, expectedOpId?, trustRemoteCode? }): Promise<Kernel>
kernel(inputs, { attrs?, args?, outputs?, output?: "cpu" | "gpu" }): Promise<Record<name, tensor>>
disposeSharedKernelRuntime(): Promise<void>
```

- **Locations:** `owner/repo` goes to the Hub. An `http(s)://` URL, or a path starting with `/` or `.`, is treated as a base location, and the loader fetches `<location>/build/webgpu/<file>`.
- **Trust:** only the `webgpu-kernels` org loads by default. Any other location needs **`trustRemoteCode: true`**, and a URL also needs **`expectedOpId`**. Without it the loader errors, because otherwise "the artifact could register any op id it likes".
- **Inputs** are `{ data: TypedArray, shape }`. Narrow types are widened to 32-bit storage. `Float64Array` is refused. A bare `Uint16Array` is treated as raw f16. Use `Float16Array` where the runtime has it (Deno 2.9 does).
- **`output: "gpu"`** returns GPU-resident tensors that you own and must `destroy()`. They can be passed straight into another kernel. **You can't build a resident tensor yourself**; the loader refuses hand-built objects. To upload once, run the official Identity kernel (`webgpu-kernels/ai.onnx.Identity`, input `x`, output `y`) with `output: "gpu"`.
- **`outputs: { name: { shape } }`** requests an output the kernel can't infer, *or an optional one*. If you leave it out, optional outputs aren't computed at all.
- The loader doesn't report which variant ran, and preview.3 has no public way to set tunables per call.
