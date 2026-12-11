"""
Regresión logística bayesiana (S2: aprendizaje, S5: inferencia).
"""

import numpy as np
from scipy.special import expit


class RegresionLogisticaBayesiana:
    """
    Regresión logística con incertidumbre sobre los pesos w.

    :param prior: objeto con método log_pdf(w) (ver priors.py).
    """

    def __init__(self, prior):
        self.prior = prior

    # -------------------------------------------------------------- básicos
    @staticmethod
    def sigmoide(z: np.ndarray) -> np.ndarray:
        """
        Función logística 1 / (1 + e^(-z)).

        :param z: valores wᵀx.
        :return: probabilidades en (0, 1).
        """
        # expit = 1 / (1 + exp(-z)) sin warnings de overflow
        return expit(z)

    # ------------------------------------------------------- aprendizaje
    def log_verosimilitud(self, w: np.ndarray, X: np.ndarray,
                          y: np.ndarray) -> float:
        """
        Log-verosimilitud: Σ [y·wᵀx - log(1 + e^(wᵀx))] (T.3.5).

        :param w: pesos (D+1,).
        :param X: matriz de diseño (N×(D+1)).
        :param y: etiquetas 0/1 (N,).
        :return: log p(X, y | w).
        """
        z = X @ w   # w^T x de todos los pacientes

        # y*z - log(1 + e^z) (T.3.5); logaddexp evita el overflow de exp
        return float(np.sum(y * z - np.logaddexp(0.0, z)))

    def log_posterior(self, w: np.ndarray, X: np.ndarray,
                      y: np.ndarray) -> float:
        """
        Log-posterior sin normalizar: log prior + log verosimilitud (sin Z).

        :param w: pesos (D+1,).
        :param X: matriz de diseño (N×(D+1)).
        :param y: etiquetas 0/1 (N,).
        :return: log p~(w | X, y), función objetivo de MH.
        """
        log_prior = self.prior.log_pdf(w)

        # w imposible según el prior -> no hace falta la verosimilitud
        if not np.isfinite(log_prior):
            return -np.inf

        # Bayes en log: prior + verosimilitud (sin Z, se cancela en MH)
        return log_prior + self.log_verosimilitud(w, X, y)

    # -------------------------------------------------------- inferencia
    def probabilidades_por_muestra(self, X: np.ndarray,
                                   muestras: np.ndarray) -> np.ndarray:
        """
        Calcula p_k = sigmoide(w_kᵀx) para cada muestra y ejemplo.

        :param X: ejemplos (N×(D+1)).
        :param muestras: muestras de w (M×(D+1)).
        :return: matriz p_k (M×N).
        """
        # TODO (Sección 5)
        raise NotImplementedError

    def predecir_proba(self, X: np.ndarray, muestras: np.ndarray) -> np.ndarray:
        """
        Probabilidad predictiva: p(y=1 | x') ≈ (1/M) Σ p_k.

        :param X: ejemplos (N×(D+1)).
        :param muestras: muestras de w (M×(D+1)).
        :return: probabilidad de clase 1 por ejemplo (N,).
        """
        # TODO (Sección 5)
        raise NotImplementedError

    def predecir(self, X: np.ndarray, muestras: np.ndarray,
                 umbral: float = 0.5) -> np.ndarray:
        """
        Etiqueta: 1 si p(y=1 | x') > umbral.

        :param X: ejemplos (N×(D+1)).
        :param muestras: muestras de w (M×(D+1)).
        :param umbral: umbral de decisión.
        :return: etiquetas 0/1 (N,).
        """
        # TODO (Sección 5)
        raise NotImplementedError
