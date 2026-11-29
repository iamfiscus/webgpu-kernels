---
library_name: kernels
license: apache-2.0
tags:
- kernel
- webgpu
- wgsl
---
# local.SkipRMSNorm

`local`  ·  fused custom op  ·  since version 1

## Description

Fused residual add + RMSNorm, the pre-norm step in every LLaMA / Qwen / Mistral block:

```
sum = x + skip
y   = sum * rsqrt(mean(sum^2) + epsilon) * weight
```

Writes both `y` (feeds attention/FFN) and `sum` (the next residual stream). One workgroup per row; the sum of squares is a workgroup tree reduction in f32, including for float16 storage.

Equivalent to `com.microsoft.SkipSimplifiedLayerNormalization` with `input_skip_bias_sum` requested and no bias.

## Inputs

| Name | Logical dtype | Shape | Description |
| --- | --- | --- | --- |
| `x` | `T` | `[..., H]` | Block output (attention or FFN). |
| `skip` | `T` | same as `x` | Residual stream. |
| `weight` | `T` | `[H]` | RMSNorm gain. |

## Outputs

| Name | Logical dtype | Shape | Description |
| --- | --- | --- | --- |
| `y` | `T` | same as `x` | Normalized output. |
| `sum` | `T` | same as `x` | `x + skip`, the updated residual stream. |

## Attributes

| Name | Default | Description |
| --- | --- | --- |
| `epsilon` | `1e-6` | Added to the mean square before `rsqrt`. Must be `>= 0`. |

## Type constraints

| Variable | Allowed dtypes |
| --- | --- |
| `T` | `float32`, `float16` |

## Variants

| Id | When | Shader |
| --- | --- | --- |
| `row_vec4_cached` | `H % 4 == 0` and each lane holds at most 16 vec4s (H ≤ 16384 at 256 lanes) | `skip-rmsnorm-vec4.wgsl.jinja`: row kept in registers, read once |
| `row_scalar` | any `H` | `skip-rmsnorm.wgsl.jinja`: writes `sum`, re-reads it to normalize |

## Performance (Apple M5 Max, Deno WebGPU, f32, median of 5)

| Case | This kernel | `com.microsoft.SkipSimplifiedLayerNormalization` |
| --- | --- | --- |
| decode 1×4096 | 0.166 ms | 0.171 ms |
| prefill 512×4096 | 0.526 ms | 0.515 ms |
| prefill 2048×4096 | 1.92 ms | 1.92 ms |

Parity. Keeping the row in registers instead of re-reading it bought nothing measurable on this GPU, because the re-read of a 16 KB row hits cache. It may matter on GPUs with smaller caches; untested. Decode is dispatch-bound (~0.17 ms for 32 KB of traffic).

## Use with `@huggingface/kernels`

```js
import { getKernel } from "@huggingface/kernels";

const norm = await getKernel("https://your-host/kernels/local.SkipRMSNorm", {
  version: 1,
  expectedOpId: "local.SkipRMSNorm",
  trustRemoteCode: true,
});
const { y, sum } = await norm(
  { x: { data: xData, shape: [1, 4096] }, skip: { data: skipData, shape: [1, 4096] }, weight: { data: wData, shape: [4096] } },
  { attrs: { epsilon: 1e-6 } },
);
```
