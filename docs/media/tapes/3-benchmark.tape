Output docs/media/.frames/3-benchmark/
Source docs/media/tapes/_settings.tape
# The bench takes ~1 min of real time; the clip plays it back faster.
# speed is applied at encode time by render.sh

Type "# 3/4  Benchmark vs Hugging Face's official kernel, same GPU-resident inputs (clip sped up 3x)"
Enter
Sleep 1s
Type "deno task bench kernels/local.SkipRMSNorm --vs"
Enter
Wait+Screen@600s /median of 5 trials/
Wait@30s />\s*$/
Sleep 1s
Type "# ratio = HF time / ours: parity with com.microsoft.SkipSimplifiedLayerNormalization"
Enter
Sleep 9s
