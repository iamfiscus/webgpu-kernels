// Sends your working copy of kernels/ and scripts/ to the sandbox Worker and
// runs the test suite there (CPU-only, software WebGPU).
//   SANDBOX_URL=https://webgpu-kernels-sandbox.<you>.workers.dev RUN_TOKEN=... \
//     deno task cloud-test local.SwiGLU local.SkipRMSNorm
// With no kernel names, tests every kernels/* directory.
const url = Deno.env.get("SANDBOX_URL") ?? "http://localhost:8787";
const token = Deno.env.get("RUN_TOKEN");
if (!token) throw new Error("set RUN_TOKEN (the Worker secret)");

const files: Record<string, string> = {};
async function collect(dir: string, keep: (p: string) => boolean) {
  for await (const e of Deno.readDir(dir)) {
    const p = `${dir}/${e.name}`;
    if (e.isDirectory) await collect(p, keep);
    else if (e.isFile && keep(p)) files[p] = await Deno.readTextFile(p);
  }
}
await collect("kernels", () => true);
await collect("scripts", (p) => p.endsWith(".ts") && !p.includes("cloud-test"));

const kernels = Deno.args.length ? Deno.args : [...Deno.readDirSync("kernels")].filter((e) => e.isDirectory).map((e) => e.name).sort();
const res = await fetch(`${url}/test`, {
  method: "POST",
  headers: { authorization: `Bearer ${token}`, "content-type": "application/json" },
  body: JSON.stringify({ kernels, files }),
});
if (res.status !== 200 && res.status !== 422) throw new Error(`${res.status}: ${await res.text()}`);
const { ok, results } = await res.json();
for (const r of results) console.log(`\n== ${r.kernel} (exit ${r.exitCode})\n${r.output.trimEnd()}`);
Deno.exit(ok ? 0 : 1);
