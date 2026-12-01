#!/usr/bin/env python3
"""Pre-download WanGP TI2V-5B (Wan 2.2 TextImage2video 5B) model files.

Mirrors WanGP's own download definitions (defaults/ti2v_2_2.json +
models/wan/wan_handler.py query_model_files for ti2v_2_2) so the first
generate does not stall on downloads. Files land in <WanGP>/ckpts exactly
where WanGP expects them. Failures are non-fatal: WanGP downloads on demand.
"""
import os
import sys

WANGP_DIR = os.environ.get("WANGP_DIR", "/opt/wangp/WanGP")
CKPTS = os.path.join(WANGP_DIR, "ckpts")

FILES = [
    # (repo_id, filename in repo)
    ("DeepBeepMeep/Wan2.2", "wan2.2_text2video_5B_mbf16.safetensors"),
    ("DeepBeepMeep/Wan2.2", "wan2.2_text2video_5B_quanto_mbf16_int8.safetensors"),
    ("DeepBeepMeep/Wan2.2", "Wan2.2_VAE.safetensors"),
    ("DeepBeepMeep/Wan2.1", "umt5-xxl/models_t5_umt5-xxl-enc-bf16.safetensors"),
    ("DeepBeepMeep/Wan2.1", "umt5-xxl/special_tokens_map.json"),
    ("DeepBeepMeep/Wan2.1", "umt5-xxl/spiece.model"),
    ("DeepBeepMeep/Wan2.1", "umt5-xxl/tokenizer.json"),
    ("DeepBeepMeep/Wan2.1", "umt5-xxl/tokenizer_config.json"),
]


def main() -> int:
    from huggingface_hub import hf_hub_download

    os.makedirs(CKPTS, exist_ok=True)
    failed = 0
    for repo_id, filename in FILES:
        dest = os.path.join(CKPTS, filename)
        if os.path.exists(dest) and os.path.getsize(dest) > 0:
            print(f"[prefetch] exists: {filename}", flush=True)
            continue
        try:
            print(f"[prefetch] downloading {repo_id}/{filename} ...", flush=True)
            hf_hub_download(repo_id=repo_id, filename=filename, local_dir=CKPTS)
            print(f"[prefetch] done: {filename}", flush=True)
        except Exception as e:  # noqa: BLE001 - non-fatal by design
            failed += 1
            print(f"[prefetch] FAILED {filename}: {e}", flush=True)
    print(f"[prefetch] finished, failures={failed}", flush=True)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
