FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_DISABLE_SYMLINKS_WARNING=1

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY dashboard.py ./dashboard.py
COPY .streamlit ./.streamlit

RUN mkdir -p /app/models /app/data

EXPOSE 8000 8501

CMD ["fastapi", "run", "app/main.py", "--host", "0.0.0.0", "--port", "8000"]
