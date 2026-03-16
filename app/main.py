import os
from typing import Dict

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from .model_loader import load_model, preprocess_image, get_model_path
from .schemas import PredictRequest, PredictResponse


app = FastAPI(
    title="MNIST Digit Classifier API",
    description=(
        "REST API для класифікації рукописних цифр (MNIST), "
        "побудований на основі попередньо натренованої моделі Keras."
    ),
    version="1.0.0",
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def _load_model_on_startup() -> None:
    """
    Попередньо завантажує модель при старті сервісу.
    """
    # Виклик функції завантаження ініціалізує кеш.
    load_model()


@app.get("/health", tags=["service"])
def health() -> Dict[str, str]:
    """
    Перевірка стану сервісу.
    """
    model_path = get_model_path()
    status = "ok"
    details = f"model loaded from {model_path}"
    try:
        load_model()
    except FileNotFoundError:
        status = "error"
        details = f"model file not found at {model_path}"
    except Exception as exc:  # noqa: BLE001
        status = "error"
        details = f"model load error: {exc}"

    return {"status": status, "details": details}


@app.post("/predict", response_model=PredictResponse, tags=["prediction"])
def predict(payload: PredictRequest) -> PredictResponse:
    """
    Повертає передбачений клас цифри та ймовірності по класах.

    Очікується JSON:

    {
      "image": [[... 28 значень ...], ... 28 рядків ...]
    }
    """
    try:
        input_tensor = preprocess_image(payload.image)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    model = load_model()
    preds = model.predict(input_tensor, verbose=0)
    if preds.shape != (1, 10):
        raise HTTPException(
            status_code=500,
            detail=f"Неочікувана форма виходу моделі: {preds.shape}, очікується (1, 10).",
        )

    probabilities = preds[0].astype(float)
    predicted_class = int(np.argmax(probabilities))

    return PredictResponse(
        predicted_class=predicted_class,
        probabilities=probabilities.tolist(),
    )


def get_app() -> FastAPI:
    """
    Допоміжна функція для тестів.
    """
    return app


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8080"))
    uvicorn.run("app.main:app", host="0.0.0.0", port=port, reload=False)
