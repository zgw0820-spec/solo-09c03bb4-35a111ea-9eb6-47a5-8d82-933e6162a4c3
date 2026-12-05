FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Install dependencies first for better layer caching.
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# Application code (core protocol + API + worker service + demo assets).
COPY app /app/app
COPY scripts /app/scripts
COPY examples /app/examples
COPY static /app/static

# Default command runs the aggregator/API. The Compose worker services override
# the command with app.worker_main:app and set WORKER_SIDE.
ENV WORKER_MODE=http \
    WORKER_A_URL=http://worker-a:8001 \
    WORKER_B_URL=http://worker-b:8001

EXPOSE 8000

CMD ["uvicorn", "app.api_main:app", "--host", "0.0.0.0", "--port", "8000"]
