# Regresión logística bayesiana con MCMC

Clasificador binario que estima si un paciente con fallo cardíaco fallecerá
durante el seguimiento, la influencia de cada característica en el riesgo y
la incertidumbre de los parámetros aprendidos, usando Metropolis-Hastings.

Python 3.12 · NumPy · SciPy · Pandas · Matplotlib (sin sklearn).

## Estructura

```
├── config.py            # TODOS los hiperparámetros y rutas
├── entrenar.py          # código de APRENDIZAJE (genera las muestras de w)
├── inferir.py           # código de INFERENCIA (predicción, métricas, incertidumbre)
├── src/
│   ├── datos.py         # Preprocesador: carga, split estratificado, estandarización
│   ├── modelo.py        # PriorNormal, PriorUniforme, RegresionLogisticaBayesiana
│   ├── muestreador.py   # MetropolisHastings (genérico, recibe cualquier log-objetivo)
│   ├── evaluacion.py    # métricas a mano y resumen de la posterior
│   └── graficas.py      # trazas, autocorrelación, posteriores, incertidumbre
├── data/                # fallo_cardiaco.csv (aula virtual)
├── resultados/          # muestras .npy, preprocesador .npz, figuras/
└── memoria/             # PDF de la entrega
```

## Flujo

```
fallo_cardiaco.csv ─▶ Preprocesador ─▶ RegresionLogisticaBayesiana.log_posterior
                                                     │
                                                     ▼
                       muestras_w.npy ◀── MetropolisHastings.muestrear
                             │
                             ▼
                 inferir.py: predecir · métricas · resumen_posterior · gráficas
```

## Uso

```bash
pip install -r requirements.txt
python entrenar.py
python inferir.py
```

## Dónde tocar según la modificación

| Si piden...                         | Fichero / sitio                                  |
|-------------------------------------|--------------------------------------------------|
| Cambiar sigma, ancho, umbral, iters | `config.py`                                      |
| Otro prior (p. ej. Laplace)         | nueva clase en `src/modelo.py` + `crear_prior`   |
| Otra propuesta / variante de MH     | `MetropolisHastings._proponer` / `_aceptar`      |
| Quitar o añadir una característica  | `config.py` + `Preprocesador.cargar`             |
| Otra métrica                        | `src/evaluacion.py`                              |
