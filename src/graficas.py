"""
Figuras de diagnóstico y resultados (Secciones 4 y 5).

Cada función guarda la figura en disco y la cierra, para que los
scripts puedan ejecutarse sin ventana gráfica.
"""

import numpy as np
import matplotlib.pyplot as plt


def graficar_trazas(cadena: np.ndarray, nombres: list[str], burn_in: int,
                    ruta) -> None:
    """
    Traza de cada w_j a lo largo de las iteraciones, con el burn-in marcado.

    Sirve para comprobar visualmente que la cadena converge y mezcla bien.

    Parámetros
    ----------
    cadena : np.ndarray, forma (T, D + 1)
        Cadena completa (incluido burn-in).
    nombres : list[str]
        Nombre de cada parámetro.
    burn_in : int
        Iteración donde termina el burn-in (línea vertical).
    ruta : str | Path
        Fichero de salida (.png).
    """
    # TODO (Sección 4)
    raise NotImplementedError


def graficar_autocorrelacion(muestras: np.ndarray, nombres: list[str],
                             max_lag: int, ruta) -> None:
    """
    Autocorrelación de cada w_j frente al desfase (lag).

    Parámetros
    ----------
    muestras : np.ndarray, forma (M, D + 1)
        Muestras tras burn-in.
    nombres : list[str]
        Nombre de cada parámetro.
    max_lag : int
        Desfase máximo representado.
    ruta : str | Path
        Fichero de salida (.png).
    """
    # TODO (Sección 4)
    raise NotImplementedError


def graficar_posteriores(muestras: np.ndarray, nombres: list[str],
                         ruta) -> None:
    """
    Histograma de la distribución a posteriori de cada w_j, con el 0 marcado.

    Parámetros
    ----------
    muestras : np.ndarray, forma (M, D + 1)
        Muestras de w.
    nombres : list[str]
        Nombre de cada parámetro.
    ruta : str | Path
        Fichero de salida (.png).
    """
    # TODO (Sección 5)
    raise NotImplementedError


def graficar_incertidumbre_prediccion(p_k: np.ndarray, indices: list[int],
                                      umbral: float, ruta) -> None:
    """
    Histograma de p_k para algunos pacientes: estrecho = modelo seguro,
    ancho = mucha incertidumbre (T.3.5).

    Parámetros
    ----------
    p_k : np.ndarray, forma (M, N)
        Probabilidades por muestra (salida de probabilidades_por_muestra).
    indices : list[int]
        Columnas (pacientes) a representar.
    umbral : float
        Umbral de decisión (línea vertical).
    ruta : str | Path
        Fichero de salida (.png).
    """
    # TODO (Sección 5)
    raise NotImplementedError
