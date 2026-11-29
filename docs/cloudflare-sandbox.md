# Running kernel tests in Cloudflare Sandbox

## The short answer

**Yes for correctness, no for performance.** Cloudflare Containers and Sandboxes have **no GPUs**; every instance type is CPU, memory and disk only (checked Nov 2026). WebGPU still runs there through **Mesa lavapipe**, a software Vulkan driver (`llvmpipe (LLVM 19.1.7, 256 bits)`, Vulkan 1.4.305), with Deno's wgpu running on top of it. That makes it good for CI correctness checks. Timing numbers from it say nothing about real GPUs.

Lavapipe exposes `shader-f16`, so **f16 tests run too**. All 19 checks pass on it, with the same error levels as on Metal.

## Sandbox SDK 1.x is not 0.x

Older docs, examples and AI skill notes describe 0.x (`getSandbox()`, `sandbox.exec()`, `runCode()`, a base image with Python and Node). **1.0 changed the model:**

| | 0.x | 1.x |
| --- | --- | --- |
| Who owns the container | the SDK's `Sandbox` class | **your own Durable Object**, via `this.ctx.container` |
| Run a command | `sandbox.exec("cmd")` | `container.exec(["argv"], { cwd })` then `.output()` → `{ exitCode, stdout: Uint8Array, stderr }` |
| What the package provides | everything | only `Files`, `S3Mount` and `DirectoryBackup` |
| Base image | `cloudflare/sandbox:0.x` (Ubuntu with tools) | **any linux/amd64 image** plus `COPY --from=docker.io/cloudflare/sandbox:<ver> /usr/local/bin/sandbox-shim /usr/local/bin/sandbox-shim` |
| Starting the container | automatic | `container.start({ image: container.images.<name>, instance: "standard-1", enableInternet: false })` |

- **`cloudflare/sandbox:1.0.3` is not a usable base image.** It has no `/bin/sh` (`exec: "/bin/sh": stat /bin/sh: no such file or directory`), because it exists only to ship the shim. Copy the shim out of it into your own base image.
- The donor image is **amd64-only**. Build with `--platform linux/amd64`; Apple silicon runs it under emulation (slower, but the results are representative).
- **Keep the shim tag equal to the installed `@cloudflare/sandbox` version.**
- The Worker needs the **`nodejs_compat`** flag (`Files` resolves errno names through `node:os`).
- The `Files` API: `writeFile(path, string | ArrayBuffer | ArrayBufferView | Blob | ReadableStream)`, `readFile` → `Response`, `mkdir(path, { recursive })`, `stat`, `readDirectory`, `remove(path, { recursive, force })`. Paths must be absolute or come with an absolute `cwd`.

### wrangler.jsonc shape (wrangler 4.168)

```jsonc
"compatibility_flags": ["nodejs_compat"],
"durable_objects": { "bindings": [{ "name": "SANDBOX", "class_name": "Sandbox" }] },
"containers": [{
  "class_name": "Sandbox",
  "scheduling_policy": "durable_object",
  "images": { "sandbox": { "dockerfile": "./Dockerfile", "build_context": ".." } }
}],
"exports": { "Sandbox": { "type": "durable-object", "storage": "sqlite" } }
```
`build_context` is relative to the wrangler config and defaults to the Dockerfile's directory. We set it to `..` so the image can bake in the repo's `scripts/` and `kernels/`. The schema also accepts `build_vars`, or a digest-pinned `image` instead of `dockerfile`. Instance types are `lite`, `basic`, and `standard-1` through `standard-4`.

## Our design

- **Image** (`sandbox/Dockerfile`): `debian:trixie-slim` (for a recent Mesa) + the shim + `mesa-vulkan-drivers libvulkan1` + Deno 2.9.5. It sets `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json` to force the software driver, plus `NO_COLOR=1`. It runs **`deno cache` at build time**, so the container needs no network at run time.
- **Worker** (`sandbox/src/index.ts`): `POST /test` with `{ kernels: [...], files: { path: content } }`. The `files` map overlays your working copy onto the baked-in repo, so **kernel edits need no image rebuild**. One Durable Object (and container) per `?sandbox=<name>`, so parallel CI jobs don't share state.
- **Client** (`deno task cloud-test [ops...]`) uploads `kernels/**` and `scripts/*.ts` and prints each kernel's output. The exit code is non-zero on any failure.

### Security choices (this endpoint executes code)

- Bearer token (`RUN_TOKEN` secret), compared in constant time.
- Writes are allowed only under `kernels/**` and `scripts/*.ts` (regex allow-list, `..` rejected), with a 4 MB upload cap.
- Kernel names are validated as op ids before they reach `argv`, and `argv` is an array, not a shell string.
- `enableInternet: false` on the container.

## Measured facts

- **Memory:** the full suite passes at `--memory=1g`, so the `basic` instance has enough RAM. We default to `standard-1` because lavapipe speed scales with vCPU.
- **Speed:** about 10 s for all 19 checks in local Docker under amd64 emulation on 6 cores, including a 16.7M-element case and a 70,000-row case.
- **Verified end to end with `wrangler dev`:** all 19 pass, an unauthorized request gets 401, path traversal gets 400, and a bug added only to the uploaded files makes the cloud run fail (so the overlay really is what executes).

## Limitations

- A file you delete locally stays in a running sandbox until it sleeps (5 minutes of inactivity) or you use a new `?sandbox=` name.
- Changing `deno.json` or `deno.lock` needs an image rebuild, since dependencies are cached at build time.
- Deploying needs a Workers Paid plan (Containers). **We haven't deployed it yet**; only `wrangler dev` has been verified.
- Lavapipe doesn't expose `subgroups` either, so subgroup variants can't be tested in this sandbox.
