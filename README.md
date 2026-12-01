# WanGP for Nosana

Docker image running the [WanGP (Wan2GP)](https://github.com/deepbeepmeep/WanGP)
Gradio server on Nosana GPU jobs. Built by GitHub Actions and published to
`ghcr.io/riodiko26-ui/wangp-nosana:latest`.

## What is inside
- Python 3.11 + PyTorch 2.7.1 (CUDA 12.6)
- WanGP pinned to a specific commit (`WANGP_COMMIT` build arg)
- WanGP `requirements.txt` (core-subset fallback)
- Entrypoint: optional TI2V-5B model prefetch, then
  `wgp.py --share --server-port 7860 --server-name 0.0.0.0`
- Logs print `WANGP_LOCAL_READY` and `WANGP_PUBLIC_URL:<gradio.live url>`

## Run on Nosana
Job definition: `wangp-job.json` (in the Nosana tools folder).
Submit with the Nosana CLI:

```bash
nosana job post --api <API_KEY> --file wangp-job.json --market nvidia-4090 -t 120
```

The service is exposed on port 7860 at `https://<job>.node.k8s.prd.nos.ci`,
and the Gradio share URL appears in the job logs.

## Env vars
- `WANGP_PREFETCH=1` (default): pre-download TI2V-5B weights at startup.
  Set to `0` to let WanGP download on first generate instead.
