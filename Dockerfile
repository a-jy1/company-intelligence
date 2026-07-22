FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    INPUT_DIR=/app/input \
    OUTPUT_DIR=/app/output \
    MODELS_DIR=/app/models \
    DATA_DIR=/app/data \
    LOGS_DIR=/app/logs

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY . .

EXPOSE 8000

# Default: serve the API (train/predict via docker-compose override or exec)
CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
