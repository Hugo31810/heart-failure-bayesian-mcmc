"""
Metropolis-Hastings continuo y genérico (S3): recibe cualquier log-objetivo.
"""

from collections.abc import Callable

import numpy as np


class MetropolisHastings:
    """
    Metropolis-Hastings con propuesta normal simétrica (T.3.4).

    :param log_objetivo: función w -> log p~(w).
    :param ancho_propuesta: σ del salto propuesto.
    :param n_iteraciones: iteraciones totales.
    :param burn_in: iteraciones iniciales descartadas.
    :param thinning: guarda 1 de cada k muestras.
    :param semilla: semilla aleatoria.
    :ivar cadena_completa_: todos los estados, con burn-in.
    :ivar tasa_aceptacion_: fracción de propuestas aceptadas.
    """

    def __init__(self, log_objetivo: Callable[[np.ndarray], float],
                 ancho_propuesta: float, n_iteraciones: int, burn_in: int,
                 thinning: int = 1, semilla: int | None = None):
        self.log_objetivo = log_objetivo
        self.ancho_propuesta = ancho_propuesta
        self.n_iteraciones = n_iteraciones
        self.burn_in = burn_in
        self.thinning = thinning
        self.rng = np.random.default_rng(semilla)
        self.cadena_completa_ = None
        self.tasa_aceptacion_ = None

    def _proponer(self, w_actual: np.ndarray) -> np.ndarray:
        """
        Propone w' ~ N(w, σ²I).

        :param w_actual: estado actual (D,).
        :return: estado propuesto (D,).
        """
        # w' = w + ruido N(0, σ²I): un pequeño salto en todas las direcciones
        return w_actual + self.rng.normal(0.0, self.ancho_propuesta, size=w_actual.shape)

    def _aceptar(self, log_p_actual: float, log_p_propuesto: float) -> bool:
        """
        Acepta si log u < log p~(w') - log p~(w).

        :param log_p_actual: log p~(w_t).
        :param log_p_propuesto: log p~(w').
        :return: True si se acepta.
        """
        # log α = log p~(w') - log p~(w): q es simétrica y Z se cancelan (T.3.4 pág. 9)
        log_alpha = log_p_propuesto - log_p_actual

        # u <= α  <=>  log u <= log α. El min(1, α) va implícito: si log α >= 0
        # se acepta siempre porque log u nunca es positivo
        return bool(np.log(self.rng.uniform()) < log_alpha)

    def muestrear(self, w_inicial: np.ndarray) -> np.ndarray:
        """
        Ejecuta la cadena (si se rechaza, se repite el estado actual).

        :param w_inicial: estado inicial (D,).
        :return: muestras tras burn-in y thinning (M×D).
        """
        if self.burn_in >= self.n_iteraciones:
            raise ValueError("burn_in debe ser menor que n_iteraciones")

        w = np.asarray(w_inicial, dtype=float).copy()
        log_p = self.log_objetivo(w)   # guardo la nota del estado actual para no recalcularla

        cadena = np.empty((self.n_iteraciones + 1, w.size))
        cadena[0] = w
        n_aceptadas = 0

        for t in range(1, self.n_iteraciones + 1):
            w_prop = self._proponer(w)
            log_p_prop = self.log_objetivo(w_prop)

            if self._aceptar(log_p, log_p_prop):
                w, log_p = w_prop, log_p_prop
                n_aceptadas += 1

            cadena[t] = w   # si se rechaza se guarda otra vez el mismo w

        self.cadena_completa_ = cadena
        self.tasa_aceptacion_ = n_aceptadas / self.n_iteraciones

        # Quito el estado inicial y el burn-in, y me quedo con 1 de cada `thinning`
        return cadena[self.burn_in + 1::self.thinning]
