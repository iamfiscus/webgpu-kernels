Output docs/media/.frames/2-fault-injection/
Source docs/media/tapes/_settings.tape

Type "# 2/4  Do the tests catch bugs? Break SwiGLU's vec4 shader: exp(-g) -> exp(g)"
Enter
Sleep 1s
Type "sed -i '' 's/exp(-g))/exp(g))/' kernels/local.SwiGLU/build/webgpu/swiglu-vec4.wgsl.jinja"
Enter
Sleep 1s

Type "# Without regenerating digests, the loader itself refuses the edited file:"
Enter
Type "deno task test kernels/local.SwiGLU 2>&1 | grep -o 'swiglu-vec4.*does not match metadata.digest.files'"
Enter
Wait+Screen@120s /does not match metadata/
Wait@30s />\s*$/
Sleep 2.5s

Type "clear"
Enter
Type "deno task meta kernels/local.SwiGLU && deno task test kernels/local.SwiGLU"
Enter
Wait+Screen@120s /fold_past_65535_workgroups/
Wait@30s />\s*$/
Sleep 1s
Type "# vec4 cases FAIL; odd-length cases still PASS, so variant routing is confirmed too"
Enter
Sleep 3.5s

Type "clear"
Enter
Type "sed -i '' 's/exp(g))/exp(-g))/' kernels/local.SwiGLU/build/webgpu/swiglu-vec4.wgsl.jinja"
Enter
Type "deno task meta kernels/local.SwiGLU && deno task test kernels/local.SwiGLU"
Enter
Wait+Screen@120s /fold_past_65535_workgroups/
Wait@30s />\s*$/
Sleep 3s
