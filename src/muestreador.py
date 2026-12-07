"""
Algoritmo Metropolis-Hastings para espacio de estados continuo (Sección 3).

El muestreador NO sabe nada de regresión logística: recibe cualquier
función log-objetivo. Así se puede reutilizar o sustituir (p. ej. por IS)
sin tocar el modelo.
"""

from collections.abc import Callable

import numpy as np


class MetropolisHastings:
    """
    Metropolis-Hastings con propuesta Normal simétrica (T.3.4, diap. 8-9).

        1. w' ~ q(w' | w_t) = N(w_t, ancho_propuesta^2 I)
        2. log alpha = log p~(w') - log p~(w_t)   (q simétrica -> se cancela)
        3. u ~ U(0, 1); si log u < log alpha -> w_{t+1} = w', si no w_{t+1} = w_t
        4. Descartar burn-in y aplicar thinning.

    Parámetros
    ----------
    log_objetivo : Callable[[np.ndarray], float]
        Función que devuelve log p~(w) (sin normalizar).
    ancho_propuesta : float
        Desviación típica del salto propuesto.
    n_iteraciones : int
        Número total de iteraciones de la cadena.
    burn_in : int
        Iteraciones iniciales que se descartan.
    thinning : int
        Se guarda 1 de cada `thinning` muestras tras el burn-in.
    semilla : int | None
        Semilla del generador aleatorio.

    Atributos (disponibles tras `muestrear`)
    ----------------------------------------
    cadena_completa_ : np.ndarray, forma (n_iteraciones + 1, D)
        Todos los estados, incluido el burn-in (para las gráficas de traza).
    tasa_aceptacion_ : float
        Fracción de propuestas aceptadas.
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
        Genera un estado candidato w' ~ N(w_actual, ancho_propuesta^2 I).

        Parámetros
        ----------
        w_actual : np.ndarray, forma (D,)
            Estado actual de la cadena.

        Devuelve
        --------
        np.ndarray, forma (D,)
            Estado propuesto.
        """
        # TODO (Sección 3)
        raise NotImplementedError

    def _aceptar(self, log_p_actual: float, log_p_propuesto: float) -> bool:
        """
        Decide si se acepta la propuesta con el ratio de aceptación en log.

        Parámetros
        ----------
        log_p_actual : float
            log p~(w_t).
        log_p_propuesto : float
            log p~(w').

        Devuelve
        --------
        bool
            True si se acepta w'.
        """
        # TODO (Sección 3)
        raise NotImplementedError

    def muestrear(self, w_inicial: np.ndarray) -> np.ndarray:
        """
        Ejecuta la cadena de Markov completa.

        OJO: si se rechaza la propuesta, se vuelve a guardar el estado
        actual (no se descarta la iteración).

        Parámetros
        ----------
        w_inicial : np.ndarray, forma (D,)
            Estado inicial x0 (p. ej. un vector de ceros).

        Devuelve
        --------
        np.ndarray, forma (M, D)
            Muestras tras burn-in y thinning.
        """
        # TODO (Sección 3)
        raise NotImplementedError
