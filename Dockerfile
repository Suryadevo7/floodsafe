FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src FLOODSAFE_ROOT=/app

# LightGBM needs the OpenMP runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY pyproject.toml ./
COPY src ./src
COPY dashboard ./dashboard

# Deterministic synthetic data + trained model baked into the image (~3 min)
RUN python -m floodsafe.generate && python -m floodsafe.train \
    && python -m floodsafe.evaluate && python -m floodsafe.routing_eval && python -m floodsafe.monitoring \
    && rm -f reports/*.npy

RUN useradd --create-home floodsafe && mkdir -p /app/logs && chown -R floodsafe /app/logs
USER floodsafe

EXPOSE 8000 8501
CMD ["python", "-m", "uvicorn", "floodsafe.api:app", "--host", "0.0.0.0", "--port", "8000"]
