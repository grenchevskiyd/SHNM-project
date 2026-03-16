from typing import List

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    """
    Вхідні дані для передбачення.

    Очікується зображення цифри 28x28 у вигляді
    матриці чисел яскравості у діапазоні 0–255.
    """

    image: List[List[float]] = Field(
        ...,
        description="Матриця 28x28 значень яскравості (0–255) для пікселів зображення.",
    )


class PredictResponse(BaseModel):
    predicted_class: int = Field(..., description="Передбачений клас цифри (0–9).")
    probabilities: List[float] = Field(
        ..., description="Ймовірності для кожного з 10 класів."
    )
