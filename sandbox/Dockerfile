# Cloudflare Sandbox (SDK 1.x) image for running the kernel harness.
# Cloudflare Containers have no GPU, so WebGPU runs on Mesa lavapipe (a
# software Vulkan driver on the CPU). Good for correctness tests; NOT benchmarks.
FROM debian:trixie-slim

# SDK 1.x: any linux/amd64 image works once it has the shim. Keep this tag
# equal to the installed @cloudflare/sandbox version.
COPY --from=docker.io/cloudflare/sandbox:1.0.3 /usr/local/bin/sandbox-shim /usr/local/bin/sandbox-shim

ARG DENO_VERSION=2.9.5

RUN apt-get update \
 && apt-get install -y --no-install-recommends mesa-vulkan-drivers libvulkan1 vulkan-tools unzip ca-certificates curl \
 && rm -rf /var/lib/apt/lists/*

RUN curl -fsSL "https://github.com/denoland/deno/releases/download/v${DENO_VERSION}/deno-x86_64-unknown-linux-gnu.zip" -o /tmp/deno.zip \
 && unzip -q /tmp/deno.zip -d /usr/local/bin && rm /tmp/deno.zip && deno --version

# Force the software ICD so wgpu never probes for a GPU that isn't there.
ENV VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json \
    DENO_DIR=/opt/deno-cache \
    NO_COLOR=1

WORKDIR /workspace/webgpu-kernels
COPY deno.json deno.lock ./
COPY scripts ./scripts
COPY kernels ./kernels
# Pre-fetch npm/jsr deps into the image so test runs need no network.
RUN deno cache scripts/run.ts scripts/build-metadata.ts

CMD ["sleep", "infinity"]
