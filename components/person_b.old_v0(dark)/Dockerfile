FROM python:3.12-slim
WORKDIR /app
COPY components/person_b/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir --disable-pip-version-check --root-user-action=ignore \
    --index-url https://download.pytorch.org/whl/cpu torch==2.6.0
RUN pip install --no-cache-dir --disable-pip-version-check --root-user-action=ignore -r /tmp/requirements.txt
RUN python -c "import faiss, numpy, sentence_transformers, torch, transformers"
COPY contracts /app/contracts
COPY components/person_b /app/components/person_b
RUN touch /app/components/__init__.py
ENV PYTHONPATH=/app \
    HOME=/tmp/person-b \
    USER=person-b \
    TORCHINDUCTOR_CACHE_DIR=/tmp/person-b/torchinductor \
    HF_HOME=/tmp/person-b/huggingface \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1
ENTRYPOINT ["python", "-m", "components.person_b.knowledge_retrieval"]
