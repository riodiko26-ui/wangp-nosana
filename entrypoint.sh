#!/usr/bin/env bash
# WanGP server entrypoint for Nosana jobs.
# - Prints GPU info
# - Optionally pre-downloads TI2V-5B model files (WANGP_PREFETCH=1, default on)
#   so the first generate does not stall on downloads
# - Starts WanGP Gradio server on 0.0.0.0:7860 with --share and prints
#   WANGP_PUBLIC_URL:<url> to the logs once the tunnel is up, plus
#   WANGP_LOCAL_READY when the local port answers.
set -uo pipefail

cd "${WANGP_DIR:-/opt/wangp/WanGP}"

echo "[wangp] commit: $(cat /opt/wangp/wangp-commit.txt 2>/dev/null || echo unknown)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || echo "[wangp] nvidia-smi unavailable"
python -c "import torch; print('[wangp] torch', torch.__version__, 'cuda', torch.cuda.is_available())" || true

if [ "${WANGP_PREFETCH:-1}" = "1" ]; then
  echo "[wangp] prefetching TI2V-5B model files (set WANGP_PREFETCH=0 to skip)..."
  python /opt/wangp/prefetch_models.py || echo "[wangp] prefetch failed (non-fatal; WanGP will download on demand)"
fi

LOG=/tmp/wangp-server.log
python -u wgp.py --share --server-port 7860 --server-name 0.0.0.0 >"$LOG" 2>&1 &
SERVER_PID=$!
echo "[wangp] server pid $SERVER_PID"

# Watcher: surface readiness + public URL in container logs (Nosana job logs)
(
  for _ in $(seq 1 240); do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      echo "[wangp] server process exited early; log tail:"
      tail -50 "$LOG" || true
      exit 1
    fi
    URL=$(grep -oE 'https://[a-z0-9]+\.gradio\.live' "$LOG" | tail -1 || true)
    CODE=$(curl -s -o /dev/null -w '%{http_code}' --max-time 5 http://127.0.0.1:7860/ || true)
    if [ "$CODE" = "200" ]; then echo "[wangp] WANGP_LOCAL_READY http 200"; fi
    if [ -n "${URL:-}" ]; then echo "[wangp] WANGP_PUBLIC_URL:$URL"; break; fi
    sleep 10
  done
) &

# Stream server log to container stdout so Nosana logs show progress
tail -f "$LOG" &
wait "$SERVER_PID"
echo "[wangp] server exited with code $?"
exit $?
