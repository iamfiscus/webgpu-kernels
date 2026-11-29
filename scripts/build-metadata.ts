// Regenerates build/webgpu/metadata.json for a kernel: per-file sha256 digests
// (which @huggingface/kernels verifies on load) and the variant -> template map.
// Run after any edit to manifest, tests, benches or templates:
//   deno task meta kernels/local.SwiGLU
import { encodeBase64 } from "jsr:@std/encoding@1/base64";

const kernelDir = Deno.args[0];
if (!kernelDir) throw new Error("usage: build-metadata.ts <kernel dir>");
const buildDir = `${kernelDir}/build/webgpu`;

const sha256 = async (bytes: Uint8Array) =>
  new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));

const manifestBytes = await Deno.readFile(`${buildDir}/manifest.json`);
const manifest = JSON.parse(new TextDecoder().decode(manifestBytes));
const opId = `${manifest.domain}.${manifest.name}`;

const files: Record<string, string> = {};
for (const entry of [...Deno.readDirSync(buildDir)].sort((a, b) => a.name.localeCompare(b.name))) {
  if (!entry.isFile || entry.name === "metadata.json") continue;
  files[entry.name] = encodeBase64(await sha256(await Deno.readFile(`${buildDir}/${entry.name}`)));
}

const variants: Record<string, string[]> = {};
for (const v of manifest.variants) {
  variants[v.id] = [...new Set<string>(v.passes.map((p: { shader: string }) => p.shader))];
}

const shortHash = [...(await sha256(manifestBytes)).slice(0, 4)]
  .map((b) => b.toString(16).padStart(2, "0")).join("").slice(0, 7);

const metadata = {
  name: opId,
  id: `_${opId.toLowerCase().replaceAll(".", "_")}_webgpu_${shortHash}`,
  version: 1,
  license: "Apache-2.0",
  backend: { type: "webgpu" },
  digest: { algorithm: "sha256", files },
  provenance: { kernel: { sha: "0".repeat(40), dirty: true } },
  webgpu: { manifestSpec: "2.1", variants },
};

await Deno.writeTextFile(`${buildDir}/metadata.json`, JSON.stringify(metadata, null, 2) + "\n");
console.log(`wrote ${buildDir}/metadata.json (${Object.keys(files).length} files, ${Object.keys(variants).length} variants)`);
