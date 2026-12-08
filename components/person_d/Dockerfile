FROM nvidia/cuda:12.8.1-cudnn-runtime-ubuntu22.04 AS runtime

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
       git libopenslide0=3.4.1+dfsg-5build1 python3 python3-pip python-is-python3 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
RUN python3 -m pip install --no-cache-dir --disable-pip-version-check pip==25.2
RUN python3 -m pip install --no-cache-dir --disable-pip-version-check \
      torch==2.11.0+cu128 torchvision==0.26.0+cu128 \
      --index-url https://download.pytorch.org/whl/cu128
COPY components/person_d/requirements.txt /tmp/requirements.txt
RUN python3 -m pip install --no-cache-dir --disable-pip-version-check \
      -r /tmp/requirements.txt
COPY contracts /app/contracts
COPY components/person_d/*.py components/person_d/component.yaml \
     components/person_d/external-assets.yaml /app/components/person_d/
COPY components/person_d/configs /app/components/person_d/configs
COPY pipeline/run_Dpipeline.py /app/pipeline/
RUN touch /app/components/__init__.py
ENV PYTHONPATH=/app \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    TORCHINDUCTOR_CACHE_DIR=/run/cache/person_d/torchinductor
ENTRYPOINT ["python3", "-m", "components.person_d.visual_attribute_extraction"]

FROM runtime AS test
COPY components/person_d/tests /app/components/person_d/tests

FROM runtime
