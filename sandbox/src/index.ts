// Runs the kernel test suite in a Cloudflare Sandbox (CPU-only, software WebGPU
// via Mesa lavapipe). Correctness only: lavapipe timings say nothing about GPUs.
//
// POST /test  Authorization: Bearer <RUN_TOKEN>
//   { "kernels": ["local.SwiGLU"], "files": { "kernels/local.SwiGLU/build/webgpu/...": "<utf8>" } }
// `files` overlays your working copy onto the image's baked-in repo, so kernel
// edits don't need an image rebuild. Only kernels/** and scripts/*.ts are writable.
import { Files } from "@cloudflare/sandbox";
import { DurableObject } from "cloudflare:workers";

const REPO = "/workspace/webgpu-kernels";
const INSTANCE = "standard-1"; // suite fits in 1 GiB; more vCPU = faster lavapipe
const INACTIVITY_TIMEOUT_MS = 5 * 60 * 1_000;
const KERNEL_NAME = /^[a-z][a-z0-9]*(\.[A-Za-z][A-Za-z0-9_]*)+$/;
const WRITABLE_PATH = /^(kernels\/[A-Za-z0-9._-]+(\/[A-Za-z0-9._-]+)*|scripts\/[A-Za-z0-9_-]+\.ts)$/;
const MAX_UPLOAD_BYTES = 4 * 1024 * 1024;

interface Env {
  SANDBOX: DurableObjectNamespace<Sandbox>;
  RUN_TOKEN: string;
}

interface KernelResult {
  kernel: string;
  exitCode: number;
  output: string;
}

export class Sandbox extends DurableObject<Env> {
  async runTests(kernels: string[], files: Record<string, string>): Promise<KernelResult[]> {
    const container = await this.ensureRunning();
    const fs = new Files(container);

    for (const [rel, content] of Object.entries(files)) {
      const abs = `${REPO}/${rel}`;
      await fs.mkdir(abs.slice(0, abs.lastIndexOf("/")), { recursive: true });
      await fs.writeFile(abs, content);
    }

    const results: KernelResult[] = [];
    for (const kernel of kernels) {
      const proc = await container.exec(["deno", "task", "test", `kernels/${kernel}`], { cwd: REPO });
      const out = await proc.output();
      const text = new TextDecoder().decode(out.stdout) + new TextDecoder().decode(out.stderr);
      results.push({ kernel, exitCode: out.exitCode, output: text });
    }
    return results;
  }

  async destroy(): Promise<void> {
    const container = this.ctx.container;
    if (container?.running) await container.destroy();
  }

  private async ensureRunning(): Promise<Container> {
    const container = this.ctx.container;
    if (!container) throw new Error("The container binding is not configured");
    if (!container.running) {
      container.start({ image: container.images.sandbox, instance: INSTANCE, enableInternet: false });
      await container.setInactivityTimeout(INACTIVITY_TIMEOUT_MS);
    }
    return container;
  }
}

function authorized(request: Request, env: Env): boolean {
  const got = request.headers.get("authorization") ?? "";
  const want = `Bearer ${env.RUN_TOKEN ?? ""}`;
  if (!env.RUN_TOKEN || got.length !== want.length) return false;
  let diff = 0;
  for (let i = 0; i < want.length; i++) diff |= got.charCodeAt(i) ^ want.charCodeAt(i);
  return diff === 0;
}

export default {
  async fetch(request, env): Promise<Response> {
    const url = new URL(request.url);
    if (url.pathname !== "/test" || request.method !== "POST") return new Response("POST /test", { status: 404 });
    if (!authorized(request, env)) return new Response("unauthorized", { status: 401 });

    const raw = await request.text();
    if (raw.length > MAX_UPLOAD_BYTES) return new Response("payload too large", { status: 413 });
    let body: { kernels?: unknown; files?: unknown };
    try {
      body = JSON.parse(raw);
    } catch {
      return new Response("body must be JSON", { status: 400 });
    }

    const kernels = body.kernels;
    if (!Array.isArray(kernels) || kernels.length === 0 || !kernels.every((k) => typeof k === "string" && KERNEL_NAME.test(k))) {
      return new Response("kernels must be a non-empty list of op ids like local.SwiGLU", { status: 400 });
    }
    const files = (body.files ?? {}) as Record<string, unknown>;
    for (const [path, content] of Object.entries(files)) {
      if (!WRITABLE_PATH.test(path) || path.split("/").includes("..") || typeof content !== "string") {
        return new Response(`refusing to write ${JSON.stringify(path)}`, { status: 400 });
      }
    }

    // One sandbox per caller-chosen name, so parallel CI jobs don't share a container.
    const name = url.searchParams.get("sandbox") ?? "default";
    if (!/^[a-z0-9][a-z0-9-]{0,62}$/.test(name)) return new Response("bad sandbox name", { status: 400 });

    const results = await env.SANDBOX.getByName(name).runTests(kernels as string[], files as Record<string, string>);
    const ok = results.every((r) => r.exitCode === 0);
    return Response.json({ ok, results }, { status: ok ? 200 : 422 });
  },
} satisfies ExportedHandler<Env>;
