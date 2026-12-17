# CPU-only image for a Hugging Face Docker Space (cpu-basic) and for local checks.
# Build from the repository root:
#   docker build -f deploy/hf-space/Dockerfile -t article-sentiment-cpu .
FROM python:3.11-slim-bookworm

RUN useradd -m -u 1000 user
WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --chown=user deploy/hf-space/requirements-cpu.txt /tmp/requirements-cpu.txt
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r /tmp/requirements-cpu.txt

COPY --chown=user app ./app
COPY --chown=user src ./src
COPY --chown=user licenses ./licenses
COPY --chown=user reports ./reports
COPY --chown=user deploy/hf-space/fetch_weights.py ./deploy/hf-space/fetch_weights.py

RUN mkdir -p /app/models && chown -R user:user /app

ENV HF_HUB_DISABLE_TELEMETRY=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860

USER user
EXPOSE 7860
CMD ["python", "deploy/hf-space/fetch_weights.py"]
