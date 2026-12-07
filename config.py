"""
Configuración central de la práctica.

TODOS los hiperparámetros y rutas están aquí. Si en la modificación del
examen piden cambiar un valor (sigma del prior, ancho de la propuesta,
umbral, nº de iteraciones...), normalmente basta con tocar este fichero.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Rutas
# ---------------------------------------------------------------------------
RAIZ = Path(__file__).resolve().parent
RUTA_DATOS = RAIZ / "data" / "fallo_cardiaco.csv"
DIR_RESULTADOS = RAIZ / "resultados"
DIR_FIGURAS = DIR_RESULTADOS / "figuras"

RUTA_MUESTRAS = DIR_RESULTADOS / "muestras_w.npy"            # muestras MCMC de w
RUTA_PREPROCESADOR = DIR_RESULTADOS / "preprocesador.npz"    # medias, std, columnas
RUTA_INDICES_VAL = DIR_RESULTADOS / "indices_validacion.npy" # ejemplos de validación

# ---------------------------------------------------------------------------
# Datos
# ---------------------------------------------------------------------------
INDICE_ETIQUETA = 12          # columna 13 del CSV (base 0) -> fallece / no fallece
INDICE_TIEMPO = 11            # columna 12 del CSV (base 0) -> "Tiempo" de seguimiento
EXCLUIR_TIEMPO = False        # True = quitar "Tiempo" (posible fuga de información)
PROPORCION_VALIDACION = 0.2   # fracción de ejemplos reservados para validar
SEMILLA = 42                  # reproducibilidad (split y MCMC)

# ---------------------------------------------------------------------------
# Prior sobre los parámetros w
# ---------------------------------------------------------------------------
TIPO_PRIOR = "normal"         # "normal" | "uniforme"
SIGMA_PRIOR = 5.0             # desviación típica del prior Normal(0, sigma^2 I)
LIMITE_PRIOR_UNIFORME = 10.0  # soporte [-L, L]^D del prior Uniforme

# ---------------------------------------------------------------------------
# Metropolis-Hastings
# ---------------------------------------------------------------------------
N_ITERACIONES = 20_000        # iteraciones totales de la cadena
BURN_IN = 5_000               # iteraciones iniciales descartadas
THINNING = 1                  # quedarse con 1 de cada k muestras (1 = todas)
ANCHO_PROPUESTA = 0.05        # sigma de la propuesta q(w'|w) = N(w, sigma^2 I)

# ---------------------------------------------------------------------------
# Inferencia
# ---------------------------------------------------------------------------
UMBRAL_DECISION = 0.5         # y' = 1 si p(y=1|x') > umbral
NIVEL_CREDIBLE = 0.95         # intervalos creíbles de cada w_j
