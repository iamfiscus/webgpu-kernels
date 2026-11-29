// Loads a local kernel through @huggingface/kernels (served over localhost, the
// same path a Hub kernel takes), checks test.json against a JS reference, then
// times bench.json cases.
//   deno task test  kernels/local.SkipRMSNorm
//   deno task bench kernels/local.SkipRMSNorm [--vs]   (--vs also times the official HF kernel)
import { disposeSharedKernelRuntime, getKernel, type Kernel } from "npm:@huggingface/kernels@0.0.1-preview.3";
import { serveDir } from "jsr:@std/http@1/file-server";
import { BASELINES, type HostTensor, REFERENCES } from "./reference.ts";

const [mode, kernelDir, ...flags] = Deno.args;
if (!["test", "bench"].includes(mode) || !kernelDir) throw new Error("usage: run.ts test|bench <kernel dir> [--vs]");
if (!("gpu" in navigator)) throw new Error("No WebGPU in this runtime");
const adapter = await navigator.gpu.requestAdapter();
const info = adapter?.info;
console.log(`adapter: ${info?.vendor || "?"} ${info?.architecture || ""} ${info?.description || ""}`.trim());

const buildDir = `${kernelDir}/build/webgpu`;
const manifest = JSON.parse(await Deno.readTextFile(`${buildDir}/manifest.json`));
const opId = `${manifest.domain}.${manifest.name}`;
const reference = REFERENCES[opId];
if (!reference) throw new Error(`no JS reference for ${opId} in scripts/reference.ts`);

// --- data generators (this harness's own; HF's harness is not published) ---
function mulberry32(seed: number) {
  return () => {
    seed |= 0; seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
// deno-lint-ignore no-explicit-any
function makeTensor(spec: any): HostTensor {
  const gen = spec.data ?? spec; // test.json nests under data; bench.json is flat
  const n = spec.shape.reduce((a: number, b: number) => a * b, 1);
  const out = spec.dtype === "float16" ? new Float16Array(n) : new Float32Array(n);
  const kind = gen.kind ?? gen.dist;
  const rand = mulberry32(gen.seed ?? 0);
  const scale = gen.scale ?? 1, offset = gen.offset ?? 0;
  for (let i = 0; i < n; i++) {
    if (kind === "values") out[i] = gen.values[i];
    else if (kind === "fillFloat32") out[i] = Math.sin(i * gen.sinStep) + Math.cos(i * gen.cosStep);
    else if (kind === "normal") out[i] = Math.sqrt(-2 * Math.log(rand() || 1e-12)) * Math.cos(2 * Math.PI * rand()) * scale + offset;
    else if (kind === "uniform") out[i] = (rand() * 2 - 1) * scale + offset;
    else throw new Error(`unknown data kind ${JSON.stringify(gen)}`);
  }
  return { data: out, shape: spec.shape };
}
// deno-lint-ignore no-explicit-any
const makeInputs = (specs: any) =>
  Object.fromEntries(Object.entries(specs).map(([k, v]) => [k, makeTensor(v)])) as Record<string, HostTensor>;

// --- serve the repo so the loader fetches <kernel>/build/webgpu/* over http ---
const server = Deno.serve({ port: 0, hostname: "127.0.0.1", onListen() {} }, (req) => serveDir(req, { quiet: true }));
const base = `http://127.0.0.1:${server.addr.port}/${kernelDir.replace(/^\.?\//, "")}`;
const kernel = await getKernel(base, { version: 1, expectedOpId: opId, trustRemoteCode: true });

let failures = 0;
try {
  if (mode === "test") {
    const { cases } = JSON.parse(await Deno.readTextFile(`${buildDir}/test.json`));
    for (const c of cases) {
      if (c.skipGpu) { console.log(`SKIP ${c.name}: ${c.skipGpu.reason}`); continue; }
      const inputs = makeInputs(c.inputs);
      const got = await kernel(inputs, { attrs: c.attrs });
      const want = reference(inputs, c.attrs ?? {});
      for (const [name, spec] of Object.entries<{ tolerance?: number }>(c.outputs)) {
        const g = got[name].data as Float32Array, w = want[name];
        let worst = 0, worstAt = -1;
        for (let i = 0; i < w.length; i++) {
          const err = Math.abs(g[i] - w[i]) / Math.max(1, Math.abs(w[i]));
          if (!(err <= worst)) { worst = err; worstAt = i; } // also catches NaN
        }
        // tolerance 0 means "exact in the output dtype": allow storage rounding only.
        const tol = spec.tolerance || (got[name].dtype === "float16" ? 1e-3 : 1.2e-7);
        const ok = g.length === w.length && worst <= tol;
        if (!ok) failures++;
        console.log(`${ok ? "PASS" : "FAIL"} ${c.name}.${name} n=${w.length} maxRelErr=${worst.toExponential(2)}` +
          (ok ? "" : ` at [${worstAt}] got=${g[worstAt]} want=${w[worstAt]}`));
      }
    }
  } else {
    // Upload each input once as a GPU-resident tensor via the official Identity
    // kernel, so timing covers only our kernel + dispatch, not host uploads.
    const identity = await getKernel("webgpu-kernels/ai.onnx.Identity", { version: 1 });
    const toGpu = async (t: HostTensor) => (await identity({ x: t }, { output: "gpu" })).y;

    const baseline = flags.includes("--vs") ? BASELINES[opId] : undefined;
    const theirs = baseline ? await getKernel(baseline.repo, { version: 1 }) : undefined;

    const { cases } = JSON.parse(await Deno.readTextFile(`${buildDir}/bench.json`));
    const ITERS = 100, TRIALS = 5;
    // deno-lint-ignore no-explicit-any
    const timeIt = async (k: Kernel, inputs: any, attrs: any, outputs?: any) => {
      const run = async (output: "gpu" | "cpu") => {
        const r = await k(inputs, { attrs, output, outputs });
        if (output === "gpu") for (const t of Object.values(r)) (t as { destroy(): void }).destroy();
      };
      await run("cpu"); await run("cpu"); // warm pipelines
      // Median of TRIALS: single runs vary ~25% on large cases (caches, clocks).
      const samples: number[] = [];
      for (let trial = 0; trial < TRIALS; trial++) {
        const t1 = performance.now(); await run("cpu"); const sync = performance.now() - t1;
        const t0 = performance.now();
        for (let i = 0; i < ITERS; i++) await run("gpu");
        await run("cpu"); // forces completion of everything queued
        samples.push((performance.now() - t0 - sync) / ITERS);
      }
      return samples.sort((a, b) => a - b)[TRIALS >> 1];
    };
    for (const c of cases) {
      const host = makeInputs(c.inputs);
      const gpu = Object.fromEntries(await Promise.all(Object.entries(host).map(async ([k, t]) => [k, await toGpu(t)])));
      const bytes = Object.values(c.outputs).reduce((a: number, o: any) => a + o.shape.reduce((x: number, y: number) => x * y, 4), 0) +
        Object.values(host).reduce((a, t) => a + t.data.byteLength, 0);
      const ours = await timeIt(kernel, gpu, c.attrs);
      let line = `${c.name.padEnd(38)} ours ${ours.toFixed(4)} ms (~${(bytes / ours / 1e6).toFixed(0)} GB/s)`;
      if (theirs && baseline) {
        const mapped = Object.fromEntries(Object.entries(gpu).map(([k, t]) => [baseline.inputs[k] ?? k, t]));
        // Request every output ours writes, including ones optional in theirs,
        // or the baseline does less work than we do.
        const outs = Object.fromEntries(Object.entries<any>(c.outputs).map(([k, o]) => [baseline.outputs[k] ?? k, { shape: o.shape }]));
        const hf = await timeIt(theirs, mapped, c.attrs, outs);
        line += `  |  HF ${hf.toFixed(4)} ms  |  ${(hf / ours).toFixed(2)}x`;
      }
      console.log(line);
      for (const t of Object.values(gpu)) (t as { destroy(): void }).destroy();
    }
    console.log(`(median of ${TRIALS} trials x ${ITERS} GPU-resident calls, wall-clock incl. JS dispatch overhead. GB/s counts each tensor touched once.)`);
  }
} finally {
  await disposeSharedKernelRuntime();
  await server.shutdown();
}
if (failures) Deno.exit(1);
