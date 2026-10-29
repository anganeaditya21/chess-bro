FROM python:3.11-slim

RUN apt-get update && apt-get install -y stockfish && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY config.py .
COPY backend ./backend
COPY frontend ./frontend
COPY engine ./engine
COPY modeling ./modeling
COPY fuzzy ./fuzzy

ENV STOCKFISH_PATH=/usr/games/stockfish

CMD python -m uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-8000}
