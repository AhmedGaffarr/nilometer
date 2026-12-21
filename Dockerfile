FROM python:3.11-slim AS base

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY static/ ./static/
COPY data/ ./data/

RUN mkdir -p /app/chroma_db

EXPOSE 8000

WORKDIR /app/src

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]

FROM base AS production

RUN --mount=type=secret,id=openai_api_key,required=true \
    OPENAI_API_KEY="$(cat /run/secrets/openai_api_key)" python ingest.py