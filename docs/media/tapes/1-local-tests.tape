Output docs/media/.frames/1-local-tests/
Source docs/media/tapes/_settings.tape

Type "# 1/4  Local tests: Deno WebGPU on Apple M5 Max (Metal), loaded via @huggingface/kernels"
Enter
Sleep 1s
Type "deno task test kernels/local.SwiGLU"
Enter
Wait+Screen@180s /fold_past_65535_workgroups/
Wait@30s />\s*$/
Sleep 2.5s

Type "clear"
Enter
Type "deno task test kernels/local.SkipRMSNorm"
Enter
Wait+Screen@180s /float16_decode_1x2048\.sum/
Wait@30s />\s*$/
Sleep 3.5s
