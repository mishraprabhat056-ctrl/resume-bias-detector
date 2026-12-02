FROM python:3.11-slim

# Build with:  docker build --build-arg WITH_ML=1 -t rbd:ml .   to include BERT/RoBERTa support
ARG WITH_ML=0

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HOME=/models
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src

RUN pip install --no-cache-dir ".[pdf]" && \
    if [ "$WITH_ML" = "1" ]; then \
      pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && \
      pip install --no-cache-dir ".[ml]"; \
    fi

RUN useradd -m rbd && mkdir -p /data /models && chown -R rbd /data /models
USER rbd
WORKDIR /data
ENTRYPOINT ["rbd"]
CMD ["--help"]
