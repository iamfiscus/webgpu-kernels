# Gotchas: every error we hit, with the cause and the fix

In the order we hit them.

### `{"error":"Invalid username or password."}` fetching an HF kernel
- **Cause:** we used the *models* API (`/api/models/webgpu-kernels/...`). Kernels are a separate repo type, and the 401 is misleading.
- **Fix:** use `/api/kernels/...` and `/kernels/<owner>/<op>/resolve/<ref>/<path>`.

### `Entry not found` for `manifest.json` on `main`
- **Cause:** `main` has only the README. Artifacts live on the **`v1` branch** under **`build/webgpu/`**.
- **Fix:** `.../resolve/v1/build/webgpu/manifest.json`. List branches with `/api/kernels/<owner>/<op>/refs`.

### `<file> does not match metadata.digest.files (got …)`
- **Cause:** you edited a file under `build/webgpu/` without regenerating the digests.
- **Fix:** `deno task meta kernels/<op>`. This is intentional: the loader verifies every file.

### `a concrete URL requires expectedOpId`, or `is not from a trusted publisher`
- **Cause:** loading a kernel from anywhere other than `webgpu-kernels/*`.
- **Fix:** pass `{ expectedOpId: "<domain>.<name>", trustRemoteCode: true }`.

### `NotCapable: Requires net access to "huggingface.co:443"`
- **Cause:** Deno's permission sandbox. `test` is limited to `127.0.0.1`, and `bench` loads official kernels from the Hub.
- **Fix:** the `bench` task allows `huggingface.co`, `cas-bridge.xethub.hf.co` and `cdn-lfs.hf.co`. Add hosts narrowly rather than using a bare `--allow-net`.

### `ai.onnx.Identity: "input" is not a tensor arg of this op`
- **Cause:** we guessed the input name from the ONNX spec (`input`). The kernel's own input names are `x` → `y`, while `"onnx": "input"` is only the upstream alias.
- **Fix:** always read the manifest's `inputs` keys. Call with `{ x: tensor }` and read `.y`.

### A `sed` edit silently didn't match
- **Cause:** the target text had already changed (or used different quoting), so `sed` made no replacement and printed no error, and the next run failed the same way.
- **Fix:** for code edits, use an exact-match edit tool that errors when nothing matches. Check with `grep -n` after any `sed`.

### Our kernel looked 2x slower than HF's official one
- **Cause:** an unfair benchmark. HF's sum output (`residualT`) is optional and wasn't requested, so their kernel did one fewer write.
- **Fix:** request every output via `outputs: { residualT: { shape } }`. Result: parity. See [testing-and-benchmarking.md](testing-and-benchmarking.md).

### A single run showed 11x slower (12.5 ms vs 1.13 ms)
- **Cause:** run-to-run noise, about ±25% on large cases, plus at least one outlier. Repeated runs gave about 2.0 ms.
- **Fix:** the harness reports the median of 5 trials. Rerun before explaining anything surprising.

### `exec: "/bin/sh": stat /bin/sh: no such file or directory` building the sandbox image
- **Cause:** `cloudflare/sandbox:1.0.3` is a donor image with only `sandbox-shim` and no shell. The 0.x docs and skill notes describe a full Ubuntu base.
- **Fix:** use your own base (`debian:trixie-slim`) and `COPY --from=docker.io/cloudflare/sandbox:1.0.3 /usr/local/bin/sandbox-shim /usr/local/bin/sandbox-shim`.

### `cloudflare/sandbox` tags are amd64-only
- **Cause:** Cloudflare Containers run amd64.
- **Fix:** `docker build --platform linux/amd64`. On Apple silicon it runs under emulation, slower but fine for tests.

### The lavapipe ICD file path differs by distro and Mesa version
- **Cause:** Ubuntu or older Mesa ship `lvp_icd.x86_64.json`, while Debian trixie ships `lvp_icd.json`.
- **Fix:** `ls /usr/share/vulkan/icd.d/` in the built image and set `VK_ICD_FILENAMES` to match. Check with `vulkaninfo --summary` (`deviceName = llvmpipe`).

### `echo $?` after a pipe reports the wrong command's status
- **Cause:** in `cmd | head; echo $?`, `$?` is `head`'s exit status. We nearly accepted a "clean" `tsc` result this way.
- **Fix:** run the command on its own (`npx tsc --noEmit; echo $?`), or use `set -o pipefail`. In zsh, `PIPESTATUS` is `pipestatus` (lowercase).

### Reddit search returned HTTP 403 during research
- **Cause:** Reddit blocks site search from some networks.
- **Effect:** Reddit coverage fell back to r/webgpu only. Read the research with that gap in mind.

## Recording the demo video (vhs)

### vhs prints `Creating x.mp4...` and writes nothing
- **Cause:** with vhs 0.12.0 and Homebrew ffmpeg 9.0.1, vhs never invokes ffmpeg; a logging wrapper on `PATH` saw zero calls. Frame capture itself (ttyd + headless Chromium) works.
- **Fix:** make the tape output raw frames (`Output <dir>/`), then composite and encode them yourself. `docs/media/render.sh` overlays `frame-text-*.png` (rgba) on the theme background, overlays `frame-cursor-*.png` on top, pads, sets speed, and encodes x264.

### `Output a/b/c/` writes no frames
- **Cause:** vhs creates only the **last** directory of the output path. When more than one level is missing, it fails silently. It looked at first like the `.frames` dot-dir was the problem, but a top-level `.framesz/` works fine.
- **Fix:** `mkdir -p` the parent before running vhs.

### The typed command vanishes from the recording
- **Cause:** `Type "clear; cmd"` puts the command on screen, then `clear` runs first and wipes it.
- **Fix:** `Type "clear"`, `Enter`, then `Type "cmd"`.

### Nested double quotes in a `Type` line
- **Fix:** use backtick-quoted strings: ``Type `grep -q 'Ready on' log` ``.
