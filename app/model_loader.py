import os
from functools import lru_cache
from typing import Optional

import numpy as np
from tensorflow import keras
from tensorflow.keras import Model


MODEL_ENV_VAR = "MODEL_PATH"
DEFAULT_MODEL_PATH = "mnist_cnn.h5"


def get_model_path() -> str:
    """
    Повертає шлях до файлу моделі.
    Може бути заданий через змінну середовища MODEL_PATH.
    """
    return os.getenv(MODEL_ENV_VAR, DEFAULT_MODEL_PATH)


@lru_cache(maxsize=1)
def load_model() -> Model:
    """
    Завантажує та кешує модель Keras з диска.
    """
    model_path = get_model_path()
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Файл моделі не знайдено: {model_path}. "
            f"Переконайтесь, що ви зберегли модель (наприклад, cnn_model.save('{DEFAULT_MODEL_PATH}')) "
            f"і що шлях MODEL_PATH налаштований коректно."
        )

    model = keras.models.load_model(model_path)
    return model


def preprocess_image(image_2d) -> np.ndarray:
    """
    Перетворює 2D-матрицю 28x28 у тензор формату (1, 28, 28, 1)
    з нормалізацією до діапазону [0, 1].
    """
    arr = np.array(image_2d, dtype="float32")
    if arr.shape != (28, 28):
        raise ValueError(f"Очікується форма (28, 28), отримано {arr.shape}")

    # Нормалізація, якщо значення у діапазоні 0–255
    if arr.max() > 1.0:
        arr = arr / 255.0

    arr = np.expand_dims(arr, axis=-1)  # (28, 28, 1)
    arr = np.expand_dims(arr, axis=0)   # (1, 28, 28, 1)
    return arr
