"""
Métricas de clasificación y resumen de la posterior (Sección 5).

Todo implementado a mano: no se permite sklearn.
"""

import numpy as np
import pandas as pd


def matriz_confusion(y_real: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """
    Matriz de confusión binaria.

    Parámetros
    ----------
    y_real : np.ndarray, forma (N,)
        Etiquetas verdaderas 0/1.
    y_pred : np.ndarray, forma (N,)
        Etiquetas predichas 0/1.

    Devuelve
    --------
    np.ndarray, forma (2, 2)
        [[TN, FP],
         [FN, TP]]
    """
    # TODO (Sección 5)
    raise NotImplementedError


def metricas_clasificacion(y_real: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Accuracy, precisión, recall (sensibilidad) y F1 a partir de la
    matriz de confusión.

    Parámetros
    ----------
    y_real : np.ndarray, forma (N,)
        Etiquetas verdaderas.
    y_pred : np.ndarray, forma (N,)
        Etiquetas predichas.

    Devuelve
    --------
    dict
        {"accuracy": ..., "precision": ..., "recall": ..., "f1": ...}
    """
    # TODO (Sección 5)
    raise NotImplementedError


def resumen_posterior(muestras: np.ndarray, nombres: list[str],
                      nivel: float = 0.95) -> pd.DataFrame:
    """
    Influencia e incertidumbre de cada parámetro w_j.

    Una característica influye de forma clara en el riesgo si su
    intervalo creíble NO contiene el 0; el signo indica si lo aumenta (+)
    o lo reduce (-).

    Parámetros
    ----------
    muestras : np.ndarray, forma (M, D + 1)
        Muestras de w.
    nombres : list[str]
        Nombres de los D + 1 parámetros (el primero es el sesgo).
    nivel : float
        Nivel del intervalo creíble (0.95 -> percentiles 2.5 y 97.5).

    Devuelve
    --------
    pd.DataFrame
        Columnas: media, std, ic_inf, ic_sup, contiene_cero.
    """
    # TODO (Sección 5)
    raise NotImplementedError
