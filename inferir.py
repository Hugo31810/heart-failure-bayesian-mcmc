"""
CÓDIGO DE INFERENCIA.

Uso (requiere haber ejecutado antes entrenar.py):
    python inferir.py

Pasos:
    1. Cargar las muestras de w y el preprocesador guardados.
    2. Preparar el conjunto de validación con la MISMA transformación.
    3. Predecir: p(y=1|x') ≈ (1/M) sum_k sigmoide(w_k^T x').
    4. Evaluar (matriz de confusión, accuracy, precisión, recall, F1).
    5. Influencia de cada característica (media e intervalo creíble de w_j).
    6. Incertidumbre: histogramas de la posterior y de p_k.
"""

import numpy as np

import config
from src.datos import Preprocesador
from src.modelo import RegresionLogisticaBayesiana, crear_prior
from src import evaluacion, graficas


def main() -> None:
    """Ejecuta la inferencia y evaluación con los artefactos de entrenar.py."""
    config.DIR_FIGURAS.mkdir(parents=True, exist_ok=True)

    # 1. Cargar artefactos ---------------------------------------------------
    muestras = np.load(config.RUTA_MUESTRAS)
    idx_val = np.load(config.RUTA_INDICES_VAL)
    prep = Preprocesador.desde_fichero(config.RUTA_PREPROCESADOR,
                                       config.INDICE_ETIQUETA,
                                       config.INDICE_TIEMPO,
                                       config.EXCLUIR_TIEMPO)

    # 2. Datos de validación -------------------------------------------------
    X, y = prep.cargar(config.RUTA_DATOS)
    X_val = prep.transformar(X.iloc[idx_val])
    y_val = y[idx_val]

    # 3. Predicción ----------------------------------------------------------
    prior = crear_prior(config.TIPO_PRIOR, config.SIGMA_PRIOR,
                        config.LIMITE_PRIOR_UNIFORME)
    modelo = RegresionLogisticaBayesiana(prior)
    y_pred = modelo.predecir(X_val, muestras, config.UMBRAL_DECISION)

    # 4. Métricas ------------------------------------------------------------
    print("Matriz de confusión [[TN, FP], [FN, TP]]:")
    print(evaluacion.matriz_confusion(y_val, y_pred))
    for nombre, valor in evaluacion.metricas_clasificacion(y_val, y_pred).items():
        print(f"  {nombre:<10}: {valor:.3f}")

    # 5. Influencia de cada característica -----------------------------------
    nombres = ["sesgo"] + prep.nombres_columnas_
    resumen = evaluacion.resumen_posterior(muestras, nombres,
                                           config.NIVEL_CREDIBLE)
    print("\nResumen de la posterior de w:")
    print(resumen.round(3))

    # 6. Incertidumbre -------------------------------------------------------
    graficas.graficar_posteriores(muestras, nombres,
                                  config.DIR_FIGURAS / "posteriores.png")
    p_k = modelo.probabilidades_por_muestra(X_val, muestras)
    graficas.graficar_incertidumbre_prediccion(
        p_k, indices=[0, 1, 2, 3], umbral=config.UMBRAL_DECISION,
        ruta=config.DIR_FIGURAS / "incertidumbre_predicciones.png")


if __name__ == "__main__":
    main()
