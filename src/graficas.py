"""
Gráficas de diagnóstico y resultados; cada función guarda un .png (S4-S5).
"""

import numpy as np
import matplotlib.pyplot as plt


def graficar_trazas(cadena: np.ndarray, nombres: list[str], burn_in: int,
                    ruta) -> None:
    """
    Traza de cada w_j por iteración, con el burn-in marcado.

    :param cadena: cadena completa (T×(D+1)).
    :param nombres: nombre de cada parámetro.
    :param burn_in: fin del burn-in.
    :param ruta: .png de salida.
    """
    # TODO (Sección 4)
    raise NotImplementedError


def graficar_autocorrelacion(muestras: np.ndarray, nombres: list[str],
                             max_lag: int, ruta) -> None:
    """
    Autocorrelación de cada w_j frente al desfase.

    :param muestras: muestras tras burn-in (M×(D+1)).
    :param nombres: nombre de cada parámetro.
    :param max_lag: desfase máximo.
    :param ruta: .png de salida.
    """
    # TODO (Sección 4)
    raise NotImplementedError


def graficar_posteriores(muestras: np.ndarray, nombres: list[str],
                         ruta) -> None:
    """
    Histograma de la posterior de cada w_j, con el 0 marcado.

    :param muestras: muestras de w (M×(D+1)).
    :param nombres: nombre de cada parámetro.
    :param ruta: .png de salida.
    """
    # TODO (Sección 5)
    raise NotImplementedError


def graficar_incertidumbre_prediccion(p_k: np.ndarray, indices: list[int],
                                      umbral: float, ruta) -> None:
    """
    Histograma de p_k de algunos pacientes (ancho = más incertidumbre).

    :param p_k: probabilidades por muestra (M×N).
    :param indices: pacientes a dibujar.
    :param umbral: umbral de decisión.
    :param ruta: .png de salida.
    """
    # TODO (Sección 5)
    raise NotImplementedError
