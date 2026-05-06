FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt ./
RUN python -m pip install --upgrade pip \
    && python -m pip install -r requirements.txt

COPY scripts ./scripts
COPY photography_knowledge_main.jsonl photography_knowledge_auxiliary.jsonl ./

RUN mkdir -p /app/data/uploaded_images

ENV PYTHONPATH=/app:/app/scripts

EXPOSE 8000 8501

CMD ["python", "-m", "uvicorn", "scripts.backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
