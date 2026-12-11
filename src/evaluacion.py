"""
Métricas de clasificación y resumen de la posterior, sin sklearn (S5).
"""

import numpy as np
import pandas as pd


def matriz_confusion(y_real: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """
    Matriz de confusión binaria [[TN, FP], [FN, TP]].

    :param y_real: etiquetas reales (N,).
    :param y_pred: etiquetas predichas (N,).
    :return: matriz 2×2.
    """
    # TODO (Sección 5)
    raise NotImplementedError


def metricas_clasificacion(y_real: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Accuracy, precisión, recall y F1.

    :param y_real: etiquetas reales (N,).
    :param y_pred: etiquetas predichas (N,).
    :return: dict con las cuatro métricas.
    """
    # TODO (Sección 5)
    raise NotImplementedError


def resumen_posterior(muestras: np.ndarray, nombres: list[str],
                      nivel: float = 0.95) -> pd.DataFrame:
    """
    Media, std e intervalo creíble de cada w_j (influye si el IC no contiene el 0).

    :param muestras: muestras de w (M×(D+1)).
    :param nombres: nombre de cada parámetro.
    :param nivel: nivel del intervalo (p. ej. 0.95).
    :return: DataFrame con media, std, ic_inf, ic_sup, contiene_cero.
    """
    # TODO (Sección 5)
    raise NotImplementedError
