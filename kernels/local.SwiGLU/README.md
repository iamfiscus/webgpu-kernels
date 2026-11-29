---
library_name: kernels
license: apache-2.0
tags:
- kernel
- webgpu
- wgsl
---
# local.SwiGLU

`local`  ·  fused custom op  ·  since version 1

## Description

Fused SwiGLU gate used in LLaMA / Qwen / Mistral feed-forward blocks: `y = silu(gate) * up`, where `silu(x) = x * sigmoid(x)`. One dispatch instead of the Sigmoid + Mul + Mul chain an ONNX graph would otherwise run. Math is done in f32 even for float16 storage.

## Inputs

| Name | Logical dtype | Shape | Description |
| --- | --- | --- | --- |
| `gate` | `T` | any | Gate projection output. |
| `up` | `T` | same as `gate` | Up projection output. |

## Outputs

| Name | Logical dtype | Shape | Description |
| --- | --- | --- | --- |
| `y` | `T` | same as `gate` | `silu(gate) * up` |

## Type constraints

| Variable | Allowed dtypes |
| --- | --- |
| `T` | `float32`, `float16` |

## Variants

| Id | When | Shader |
| --- | --- | --- |
| `same_shape_vec4` | equal shapes, element count divisible by 4 | `swiglu-vec4.wgsl.jinja` |
| `same_shape` | equal shapes (fallback) | `swiglu.wgsl.jinja` |

## Files

- [`metadata.json`](build/webgpu/metadata.json) — id, sha256 digests, variant → template map (generated: `deno task meta`)
- [`manifest.json`](build/webgpu/manifest.json) — the op contract (source of truth)
- [`test.json`](build/webgpu/test.json) — correctness cases
- [`bench.json`](build/webgpu/bench.json) — benchmark cases

## Use with `@huggingface/kernels`

Kernels outside the `webgpu-kernels` org need `trustRemoteCode`, and a URL location needs `expectedOpId`:

```js
import { getKernel } from "@huggingface/kernels";

const swiglu = await getKernel("https://your-host/kernels/local.SwiGLU", {
  version: 1,
  expectedOpId: "local.SwiGLU",
  trustRemoteCode: true,
});
const { y } = await swiglu({ gate: { data: gateData, shape: [1, 11008] }, up: { data: upData, shape: [1, 11008] } });
```
