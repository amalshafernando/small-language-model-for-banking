FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu

# Copy application code
COPY app/ app/

# Create models directory (expects model to be mounted or downloaded)
RUN mkdir -p /app/models

# Expose ports for FastAPI (8000) and Gradio (7860)
EXPOSE 8000 7860

# Default environment variables
ENV BANK_SLM_API_HOST=0.0.0.0
ENV BANK_SLM_UI_HOST=0.0.0.0

# Entrypoint: wait for the API to be healthy, then start the UI alongside it
COPY <<'EOF' /app/entrypoint.sh
#!/bin/bash
set -e
python -m app.api &
API_PID=$!

cleanup() {
  kill $API_PID 2>/dev/null
}
trap cleanup EXIT

until curl -sf http://127.0.0.1:${BANK_SLM_API_PORT:-8000}/health > /dev/null; do
  if ! kill -0 $API_PID 2>/dev/null; then
    echo "API process exited before becoming healthy" >&2
    exit 1
  fi
  sleep 2
done

python -m app.ui &
UI_PID=$!

trap 'kill $API_PID $UI_PID 2>/dev/null' EXIT
wait -n $API_PID $UI_PID
exit $?
EOF

RUN chmod +x /app/entrypoint.sh

CMD ["/app/entrypoint.sh"]
