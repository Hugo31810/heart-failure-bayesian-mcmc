"""
CÓDIGO DE APRENDIZAJE.

Uso:
    python entrenar.py

Pasos:
    1. Cargar y dividir los datos (train / validación).
    2. Ajustar el preprocesador SOLO con train y transformar.
    3. Construir el modelo (prior + verosimilitud).
    4. Muestrear la posterior de w con Metropolis-Hastings.
    5. Guardar muestras, preprocesador e índices de validación.
    6. Generar figuras de diagnóstico (trazas, autocorrelación).
"""

import numpy as np

import config
from src.datos import Preprocesador
from src.modelo import RegresionLogisticaBayesiana, crear_prior
from src.muestreador import MetropolisHastings
from src import graficas


def main() -> None:
    """Ejecuta el entrenamiento completo con los parámetros de config.py."""
    config.DIR_FIGURAS.mkdir(parents=True, exist_ok=True)

    # 1. Datos ---------------------------------------------------------------
    prep = Preprocesador(config.INDICE_ETIQUETA, config.INDICE_TIEMPO,
                         config.EXCLUIR_TIEMPO)
    X, y = prep.cargar(config.RUTA_DATOS)
    idx_train, idx_val = prep.dividir(X, y, config.PROPORCION_VALIDACION,
                                      config.SEMILLA)

    # 2. Preprocesado (ajustar solo con train) -------------------------------
    prep.ajustar(X.iloc[idx_train])
    X_train = prep.transformar(X.iloc[idx_train])
    y_train = y[idx_train]

    # 3. Modelo --------------------------------------------------------------
    prior = crear_prior(config.TIPO_PRIOR, config.SIGMA_PRIOR,
                        config.LIMITE_PRIOR_UNIFORME)
    modelo = RegresionLogisticaBayesiana(prior)

    # 4. MCMC ----------------------------------------------------------------
    mh = MetropolisHastings(
        log_objetivo=lambda w: modelo.log_posterior(w, X_train, y_train),
        ancho_propuesta=config.ANCHO_PROPUESTA,
        n_iteraciones=config.N_ITERACIONES,
        burn_in=config.BURN_IN,
        thinning=config.THINNING,
        semilla=config.SEMILLA,
    )
    w_inicial = np.zeros(X_train.shape[1])
    muestras = mh.muestrear(w_inicial)
    print(f"Muestras obtenidas: {muestras.shape}")
    print(f"Tasa de aceptación: {mh.tasa_aceptacion_:.2%}")

    # 5. Guardar -------------------------------------------------------------
    np.save(config.RUTA_MUESTRAS, muestras)
    np.save(config.RUTA_INDICES_VAL, idx_val)
    prep.guardar(config.RUTA_PREPROCESADOR)

    # 6. Diagnóstico ---------------------------------------------------------
    nombres = ["sesgo"] + prep.nombres_columnas_
    graficas.graficar_trazas(mh.cadena_completa_, nombres, config.BURN_IN,
                             config.DIR_FIGURAS / "trazas.png")
    graficas.graficar_autocorrelacion(muestras, nombres, max_lag=100,
                                      ruta=config.DIR_FIGURAS / "autocorrelacion.png")


if __name__ == "__main__":
    main()
