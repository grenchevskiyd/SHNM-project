import sys
from pathlib import Path

import numpy as np
import pytest
from httpx import AsyncClient

# Додаємо корінь проєкту в sys.path, щоб імпорт працював при запуску pytest
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.main import get_app  # noqa: E402
from app.model_loader import preprocess_image  # noqa: E402


@pytest.mark.asyncio
async def test_health_endpoint():
    app = get_app()
    async with AsyncClient(app=app, base_url="http://test") as client:
        response = await client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data


@pytest.mark.asyncio
async def test_predict_endpoint_shape_error():
    app = get_app()
    async with AsyncClient(app=app, base_url="http://test") as client:
        # Невірна форма зображення
        payload = {"image": [[0.0] * 10 for _ in range(10)]}
        response = await client.post("/predict", json=payload)
    assert response.status_code == 400


@pytest.mark.asyncio
async def test_preprocess_image():
    # Переконаємось, що preprocess_image поводиться як очікується
    img = np.zeros((28, 28), dtype=np.float32)
    tensor = preprocess_image(img)
    assert tensor.shape == (1, 28, 28, 1)
