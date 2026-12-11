"""
Priors p(w) sobre los pesos (S2). Cualquier clase con log_pdf(w) sirve como prior.
"""

import numpy as np
from scipy.stats import norm


class PriorNormal:
    """
    Prior normal N(0, σ²I).

    :param sigma: desviación típica de cada w_j.
    """

    def __init__(self, sigma: float):
        self.sigma = sigma

    def log_pdf(self, w: np.ndarray) -> float:
        """
        Log-densidad del prior: Σ log N(w_j; 0, σ²).

        :param w: vector de pesos (D+1,).
        :return: log p(w).
        """
        # w_j independientes: producto de normales -> suma de logs
        return float(np.sum(norm.logpdf(w, loc=0.0, scale=self.sigma)))


class PriorUniforme:
    """
    Prior uniforme en [-limite, limite]^D.

    :param limite: semiancho del intervalo.
    """

    def __init__(self, limite: float):
        self.limite = limite

    def log_pdf(self, w: np.ndarray) -> float:
        """
        Log-densidad del prior uniforme.

        :param w: vector de pesos (D+1,).
        :return: 0.0 dentro del soporte, -inf fuera.
        """
        # Dentro: constante (se cancela en MH) -> 0. Fuera: log(0) = -inf
        if np.all(np.abs(w) <= self.limite):
            return 0.0
        return -np.inf


def crear_prior(tipo: str, sigma: float, limite: float):
    """
    Crea el prior indicado en config.py.

    :param tipo: "normal" o "uniforme".
    :param sigma: σ del prior normal.
    :param limite: límite del prior uniforme.
    :return: PriorNormal o PriorUniforme.
    """
    if tipo == "normal":
        return PriorNormal(sigma)
    if tipo == "uniforme":
        return PriorUniforme(limite)
    raise ValueError(f"Prior desconocido: {tipo}")