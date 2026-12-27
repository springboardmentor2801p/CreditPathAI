# Stage 1: build the React UI
FROM node:22-alpine AS ui
WORKDIR /ui
COPY creditpath-ui/package.json creditpath-ui/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY creditpath-ui/ ./
RUN npm run build

# Stage 2: FastAPI serving the model and the built UI
FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

# LightGBM needs the OpenMP runtime
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-api.txt ./
RUN pip install --no-cache-dir -r requirements-api.txt

COPY app.py recommendation_engine.py ./
COPY models/model_pipeline.pkl models/
COPY --from=ui /ui/dist static/

RUN useradd --system --no-create-home appuser
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
