"""
Modelo de regresión logística bayesiana (Sección 2).

Contenido:
    - PriorNormal, PriorUniforme : distribuciones a priori p(w)
    - RegresionLogisticaBayesiana : verosimilitud, posterior y predicción

Para añadir un prior nuevo (p. ej. Laplace) basta con crear otra clase
con un método `log_pdf(w)` y pasarla al modelo.
"""

import numpy as np
from scipy.stats import norm


# ===========================================================================
# Distribuciones a priori p(w)
# ===========================================================================
class PriorNormal:
    """
    Prior Normal multivariada isótropa: p(w) = N(0, sigma^2 I).

    Parámetros
    ----------
    sigma : float
        Desviación típica de cada w_j. Valores grandes = prior poco informativo.
    """

    def __init__(self, sigma: float):
        self.sigma = sigma

    def log_pdf(self, w: np.ndarray) -> float:
        """
        Logaritmo de la densidad a priori: sum_j log N(w_j; 0, sigma^2).

        Parámetros
        ----------
        w : np.ndarray, forma (D + 1,)
            Vector de parámetros.

        Devuelve
        --------
        float
            log p(w).
        """
        # TODO (Sección 2) -> np.sum(norm.logpdf(...))
        raise NotImplementedError


class PriorUniforme:
    """
    Prior Uniforme en el hipercubo [-limite, limite]^D.

    Parámetros
    ----------
    limite : float
        Semiancho del intervalo de cada w_j.
    """

    def __init__(self, limite: float):
        self.limite = limite

    def log_pdf(self, w: np.ndarray) -> float:
        """
        Logaritmo de la densidad a priori (constante dentro, -inf fuera).

        La constante se puede omitir porque se cancela en el ratio de MH.

        Parámetros
        ----------
        w : np.ndarray, forma (D + 1,)
            Vector de parámetros.

        Devuelve
        --------
        float
            0.0 si w está dentro del soporte, -np.inf si no.
        """
        # TODO (Sección 2)
        raise NotImplementedError


# ===========================================================================
# Modelo
# ===========================================================================
class RegresionLogisticaBayesiana:
    """
    Regresión logística con incertidumbre sobre los parámetros w.

        log p(w | X, y) = log p(w) + log p(X, y | w) - log Z

    Z no se calcula: Metropolis-Hastings solo necesita la posterior
    sin normalizar (T.3.5, ec. 4).

    Parámetros
    ----------
    prior : PriorNormal | PriorUniforme
        Objeto con un método `log_pdf(w)`.
    """

    def __init__(self, prior):
        self.prior = prior

    # -------------------------------------------------------------- básicos
    @staticmethod
    def sigmoide(z: np.ndarray) -> np.ndarray:
        """
        Función logística 1 / (1 + exp(-z)).

        Parámetros
        ----------
        z : np.ndarray
            Valores w^T x.

        Devuelve
        --------
        np.ndarray
            Probabilidades en (0, 1), misma forma que z.
        """
        # TODO (Sección 2)
        raise NotImplementedError

    # ------------------------------------------------------- aprendizaje
    def log_verosimilitud(self, w: np.ndarray, X: np.ndarray,
                          y: np.ndarray) -> float:
        """
        log p(X, y | w) = sum_i [ y_i * w^T x_i - log(1 + exp(w^T x_i)) ].

        Se usa np.logaddexp(0, z) en lugar de np.log(1 + np.exp(z)) para
        evitar desbordamiento cuando z es grande.

        Parámetros
        ----------
        w : np.ndarray, forma (D + 1,)
            Vector de parámetros.
        X : np.ndarray, forma (N, D + 1)
            Matriz de diseño (con columna de sesgo).
        y : np.ndarray, forma (N,)
            Etiquetas 0/1.

        Devuelve
        --------
        float
            Log-verosimilitud.
        """
        # TODO (Sección 2)
        raise NotImplementedError

    def log_posterior(self, w: np.ndarray, X: np.ndarray,
                      y: np.ndarray) -> float:
        """
        Log-posterior SIN normalizar: log p(w) + log p(X, y | w).

        Es la función objetivo que recibe MetropolisHastings.

        Parámetros
        ----------
        w : np.ndarray, forma (D + 1,)
            Vector de parámetros.
        X : np.ndarray, forma (N, D + 1)
            Matriz de diseño.
        y : np.ndarray, forma (N,)
            Etiquetas 0/1.

        Devuelve
        --------
        float
            log p~(w | X, y).
        """
        # TODO (Sección 2)
        raise NotImplementedError

    # -------------------------------------------------------- inferencia
    def probabilidades_por_muestra(self, X: np.ndarray,
                                   muestras: np.ndarray) -> np.ndarray:
        """
        Calcula p_k = sigmoide(w_k^T x) para cada muestra w_k y cada ejemplo.

        Sirve para medir la incertidumbre de cada predicción (histograma
        de p_k, T.3.5 "Nuevos resultados").

        Parámetros
        ----------
        X : np.ndarray, forma (N, D + 1)
            Ejemplos a predecir.
        muestras : np.ndarray, forma (M, D + 1)
            Muestras de w obtenidas con MCMC.

        Devuelve
        --------
        np.ndarray, forma (M, N)
            p_k para cada muestra (filas) y cada ejemplo (columnas).
        """
        # TODO (Sección 5)
        raise NotImplementedError

    def predecir_proba(self, X: np.ndarray, muestras: np.ndarray) -> np.ndarray:
        """
        Predictiva a posteriori: p(y=1 | x', X, y) ≈ (1/M) sum_k p_k.

        Parámetros
        ----------
        X : np.ndarray, forma (N, D + 1)
            Ejemplos a predecir.
        muestras : np.ndarray, forma (M, D + 1)
            Muestras de w.

        Devuelve
        --------
        np.ndarray, forma (N,)
            Probabilidad de la clase positiva para cada ejemplo.
        """
        # TODO (Sección 5)
        raise NotImplementedError

    def predecir(self, X: np.ndarray, muestras: np.ndarray,
                 umbral: float = 0.5) -> np.ndarray:
        """
        Etiqueta estimada: 1 si p(y=1 | x') > umbral, 0 en otro caso.

        Parámetros
        ----------
        X : np.ndarray, forma (N, D + 1)
            Ejemplos a predecir.
        muestras : np.ndarray, forma (M, D + 1)
            Muestras de w.
        umbral : float
            Umbral de decisión.

        Devuelve
        --------
        np.ndarray de int, forma (N,)
            Etiquetas 0/1.
        """
        # TODO (Sección 5)
        raise NotImplementedError


def crear_prior(tipo: str, sigma: float, limite: float):
    """
    Fábrica de priors a partir del nombre indicado en config.py.

    Parámetros
    ----------
    tipo : str
        "normal" o "uniforme".
    sigma : float
        Desviación típica (solo prior normal).
    limite : float
        Semiancho del soporte (solo prior uniforme).

    Devuelve
    --------
    PriorNormal | PriorUniforme
        Objeto con método `log_pdf(w)`.
    """
    if tipo == "normal":
        return PriorNormal(sigma)
    if tipo == "uniforme":
        return PriorUniforme(limite)
    raise ValueError(f"Prior desconocido: {tipo}")
