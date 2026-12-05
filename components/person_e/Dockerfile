ARG CUDA_VERSION=12.4.1
ARG FLASH_ATTENTION_COMMIT=060c9188beec3a8b62b33a3bfa6d5d2d44975fab

FROM nvidia/cuda:${CUDA_VERSION}-cudnn-devel-ubuntu22.04 AS fa3-builder

ARG FLASH_ATTENTION_COMMIT
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
       build-essential git ninja-build python3 python3-dev python3-pip \
    && rm -rf /var/lib/apt/lists/*
RUN python3 -m pip install --no-cache-dir --disable-pip-version-check \
      packaging setuptools wheel einops ninja \
    && python3 -m pip install --no-cache-dir --disable-pip-version-check \
      torch==2.6.0+cu124 --index-url https://download.pytorch.org/whl/cu124 \
      --extra-index-url https://pypi.org/simple
# CLEE is inference-only BF16 prefill with varlen, local attention, and GQA.
RUN git clone --filter=blob:none https://github.com/Dao-AILab/flash-attention.git \
      /tmp/flash-attention \
    && git -C /tmp/flash-attention checkout "$FLASH_ATTENTION_COMMIT" \
    && cd /tmp/flash-attention/hopper \
    && FLASH_ATTENTION_FORCE_BUILD=TRUE \
       FLASH_ATTENTION_DISABLE_BACKWARD=TRUE \
       FLASH_ATTENTION_DISABLE_SM80=TRUE \
       FLASH_ATTENTION_DISABLE_PAGEDKV=TRUE \
       FLASH_ATTENTION_DISABLE_SPLIT=TRUE \
       FLASH_ATTENTION_DISABLE_APPENDKV=TRUE \
       FLASH_ATTENTION_DISABLE_SOFTCAP=TRUE \
       FLASH_ATTENTION_DISABLE_FP16=TRUE \
       FLASH_ATTENTION_DISABLE_FP8=TRUE \
       MAX_JOBS=4 \
       python3 setup.py bdist_wheel --dist-dir /tmp/fa3-wheel

FROM nvidia/cuda:${CUDA_VERSION}-cudnn-runtime-ubuntu22.04

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
       libopenslide0 python3 python3-pip python-is-python3 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY components/person_e/requirements.txt /tmp/requirements.txt
RUN python3 -m pip install --no-cache-dir --disable-pip-version-check \
      torch==2.6.0+cu124 --index-url https://download.pytorch.org/whl/cu124 \
      --extra-index-url https://pypi.org/simple \
    && python3 -m pip install --no-cache-dir --disable-pip-version-check \
      -r /tmp/requirements.txt
COPY --from=fa3-builder /tmp/fa3-wheel/*.whl /tmp/fa3-wheel/
RUN python3 -m pip install --no-cache-dir --disable-pip-version-check \
      /tmp/fa3-wheel/*.whl \
    && python3 -c "import importlib.metadata, flash_attn_interface; assert importlib.metadata.version('flash-attn-3')" \
    && rm -rf /tmp/fa3-wheel
COPY contracts /app/contracts
COPY components/person_e /app/components/person_e
RUN touch /app/components/__init__.py
ENV PYTHONPATH=/app
ENTRYPOINT ["python3", "-m", "components.person_e.clee"]
