# WanGP (Wan2GP) server image for Nosana GPU jobs.
# Recipe mirrors the proven Kaggle/Colab setup: torch 2.7.1 cu126 + WanGP requirements.
FROM python:3.11-slim-bookworm

ARG WANGP_REPO=https://github.com/deepbeepmeep/WanGP.git
ARG WANGP_COMMIT=4f8d5edd93eca2d4f0474d9c21fa913c8ced3fa4

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    GRADIO_ANALYTICS_ENABLED=0 \
    HF_HOME=/opt/wangp/hf-cache \
    WANGP_DIR=/opt/wangp/WanGP

RUN apt-get update && apt-get install -y --no-install-recommends \
      git curl ca-certificates ffmpeg libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# PyTorch with CUDA 12.6 (same versions as the Kaggle kernel)
RUN pip install --upgrade pip && pip install \
      torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 \
      --index-url https://download.pytorch.org/whl/cu126

# WanGP source (pinned commit for reproducibility)
RUN mkdir -p /opt/wangp && git clone "$WANGP_REPO" "$WANGP_DIR" \
    && cd "$WANGP_DIR" && git checkout "$WANGP_COMMIT" && git rev-parse HEAD > /opt/wangp/wangp-commit.txt

# WanGP dependencies: full requirements, with the proven core-subset fallback
RUN cd "$WANGP_DIR" && (pip install -r requirements.txt || pip install \
      gradio==5.29.0 diffusers==0.36.0 transformers==4.54.0 \
      "accelerate>=1.1.1" safetensors "tokenizers>=0.20.3" \
      sentencepiece tiktoken einops imageio imageio-ffmpeg \
      moviepy==1.0.3 av opencv-python scipy timm "huggingface_hub[hf_xet]" \
      loguru orjson==3.11.6 pydantic==2.11.10 omegaconf hydra-core easydict \
      numpy==2.1.2 psutil filelock optimum-quanto==0.2.7 matplotlib \
      ftfy piexif nvidia-ml-py pillow)

COPY entrypoint.sh /opt/wangp/entrypoint.sh
COPY prefetch_models.py /opt/wangp/prefetch_models.py
RUN chmod +x /opt/wangp/entrypoint.sh && mkdir -p /opt/wangp/hf-cache

EXPOSE 7860
WORKDIR /opt/wangp/WanGP
ENTRYPOINT ["/opt/wangp/entrypoint.sh"]
