# File: Dockerfile
# Why: minimal image; no R/rpy2; model only needs numpy+boto3+flask stack.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# System deps kept tiny; add curl if you want healthchecks in-container.
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates tzdata \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# App files
COPY mm_final_aging_model.py .
COPY aging_adapter.py .
COPY requirements.txt .

# Python deps
RUN pip install --no-cache-dir -r requirements.txt

# Optional: if you later need Energy+.idd inside the image, copy or fetch it here.
# COPY Energy+.idd /app/idd/Energy+.idd
# ENV ENERGYPLUS_IDD_PATH=/app/idd/Energy+.idd  # passed through to the model (not used by current code)

EXPOSE 8000
CMD ["gunicorn", "--bind", "0.0.0.0:8000", "aging_adapter:app"]

