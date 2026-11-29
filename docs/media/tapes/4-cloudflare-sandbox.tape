Output docs/media/.frames/4-cloudflare-sandbox/
Source docs/media/tapes/_settings.tape
# Container cold start + software rendering are slow; play back faster.
# speed is applied at encode time by render.sh

# Off camera: start the Worker + container locally and load the dev token
# without echoing it.
Hide
Type `mkdir -p sandbox/.wrangler; : > sandbox/.wrangler/demo.log; (cd sandbox && npx wrangler dev --port 18437 > .wrangler/demo.log 2>&1 &) ; until grep -qE 'Ready on|ERROR' sandbox/.wrangler/demo.log; do sleep 1; done; set -a; . sandbox/.dev.vars; set +a; export SANDBOX_URL=http://localhost:18437; clear`
Enter
Wait@600s />\s*$/
Show

Type "# 4/4  Cloudflare Sandbox (wrangler dev): no GPU, so WebGPU runs on Mesa lavapipe (clip sped up 2x)"
Enter
Sleep 1s
Type "curl -s -o /dev/null -w 'no token -> HTTP %{http_code}\n' -X POST $SANDBOX_URL/test -d '{}'"
Enter
Wait+Screen@30s /HTTP 401/
Sleep 1.5s
Type "deno task cloud-test   # uploads kernels/ + scripts/, runs both suites in the container"
Enter
Wait+Screen@600s /== local\.SwiGLU \(exit/
Wait+Screen@120s /fold_past_65535_workgroups/
Wait@60s />\s*$/
Sleep 6s

Hide
Type "pkill -f 'wrangler dev --port 18437'; clear"
Enter
Sleep 2s
