# CPU-friendly training/inference container for 369AI.
# For GPU training, use a CUDA base image and install torch with the
# appropriate CUDA index instead (see docs/TRAINING.md).
FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY scripts ./scripts
COPY configs ./configs
COPY data ./data
COPY tokenizer ./tokenizer
COPY web ./web

RUN pip install --no-cache-dir -e ".[train]" \
        --index-url https://download.pytorch.org/whl/cpu \
        --extra-index-url https://pypi.org/simple

EXPOSE 8000
CMD ["python3", "-m", "http.server", "8000", "--bind", "0.0.0.0"]
