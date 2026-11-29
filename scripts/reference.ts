// CPU reference implementations (float64 math), keyed by op id. Add one per new kernel.
export type HostTensor = { data: Float32Array | Float16Array; shape: number[] };
type Reference = (inputs: Record<string, HostTensor>, attrs: Record<string, number>) => Record<string, Float64Array>;

export const REFERENCES: Record<string, Reference> = {
  "local.SwiGLU": ({ gate, up }) => {
    const y = new Float64Array(gate.data.length);
    for (let i = 0; i < y.length; i++) {
      const g = gate.data[i];
      y[i] = (g / (1 + Math.exp(-g))) * up.data[i];
    }
    return { y };
  },

  "local.SkipRMSNorm": ({ x, skip, weight }, attrs) => {
    const eps = attrs.epsilon ?? 1e-6;
    const hidden = weight.data.length;
    const sum = new Float64Array(x.data.length);
    const y = new Float64Array(x.data.length);
    for (let base = 0; base < sum.length; base += hidden) {
      let sq = 0;
      for (let i = 0; i < hidden; i++) {
        const v = x.data[base + i] + skip.data[base + i];
        sum[base + i] = v;
        sq += v * v;
      }
      const inv = 1 / Math.sqrt(sq / hidden + eps);
      for (let i = 0; i < hidden; i++) y[base + i] = sum[base + i] * inv * weight.data[i];
    }
    return { y, sum };
  },
};

// Official kernels to benchmark against with `--vs`: how to rename our inputs,
// attrs and outputs into theirs.
export const BASELINES: Record<string, {
  repo: string;
  inputs: Record<string, string>;
  outputs: Record<string, string>;
}> = {
  "local.SkipRMSNorm": {
    repo: "webgpu-kernels/com.microsoft.SkipSimplifiedLayerNormalization",
    inputs: { x: "inputT", skip: "skipT", weight: "gammaT" },
    outputs: { y: "outputT", sum: "residualT" },
  },
};
