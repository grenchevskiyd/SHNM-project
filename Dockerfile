FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

COPY . .

# За замовчуванням шукаємо модель у корені проєкту
ENV MODEL_PATH=/app/mnist_cnn.h5
ENV PORT=8080

EXPOSE 8080

# Cloud Run задає змінну середовища PORT, тому слухаємо саме її
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT}"]
