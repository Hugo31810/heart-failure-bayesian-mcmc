"""
Carga y preprocesado de los datos (Sección 1).

Clase principal: Preprocesador
    cargar -> dividir -> ajustar (solo con TRAIN) -> transformar

La idea es que entrenar.py e inferir.py usen exactamente la misma
transformación, por eso el preprocesador se puede guardar y cargar.
"""

import numpy as np
import pandas as pd


class Preprocesador:
    """
    Prepara fallo_cardiaco.csv para la regresión logística bayesiana.

    Estandariza cada característica con la media y desviación típica de
    ENTRENAMIENTO y añade una columna de unos para el sesgo w0, tal que
    x = [1, x1, ..., xD] (diapositiva 2, T.3.5).

    Parámetros
    ----------
    indice_etiqueta : int
        Índice (base 0) de la columna con la etiqueta.
    indice_tiempo : int
        Índice (base 0) de la columna "Tiempo" de seguimiento.
    excluir_tiempo : bool
        Si es True, se elimina la columna "Tiempo" de las características.

    Atributos (disponibles tras `ajustar`)
    --------------------------------------
    medias_ : np.ndarray, forma (D,)
        Media de cada característica en entrenamiento.
    desviaciones_ : np.ndarray, forma (D,)
        Desviación típica de cada característica en entrenamiento.
    nombres_columnas_ : list[str]
        Nombres de las características usadas, en orden.
    """

    def __init__(self, indice_etiqueta: int, indice_tiempo: int,
                 excluir_tiempo: bool = False):
        self.indice_etiqueta = indice_etiqueta
        self.indice_tiempo = indice_tiempo
        self.excluir_tiempo = excluir_tiempo

        # Estos atributos se rellenan en ajustar(). Los dejo a None para
        # poder detectar si alguien intenta transformar sin haber ajustado.
        self.medias_ = None
        self.desviaciones_ = None
        self.nombres_columnas_ = None

    def cargar(self, ruta) -> tuple[pd.DataFrame, np.ndarray]:
        """
        Lee el CSV y separa características y etiqueta.

        Parámetros
        ----------
        ruta : str | Path
            Ruta a fallo_cardiaco.csv.

        Devuelve
        --------
        X : pd.DataFrame, forma (N, D)
            Características (sin "Tiempo" si excluir_tiempo=True).
        y : np.ndarray de int, forma (N,)
            Etiquetas: 1 = fallece, 0 = no fallece.
        """
        df = pd.read_csv(ruta)

        # La etiqueta es la última columna (la 13). La paso a int por si
        # viene como float o bool, para que la verosimilitud trabaje con 0/1.
        y = df.iloc[:, self.indice_etiqueta].to_numpy().astype(int)

        # Me quedo con todas las columnas menos la etiqueta y, si así lo
        # indica config.py, también quito "Tiempo" (experimento de fuga).
        columnas = [
            col for i, col in enumerate(df.columns)
            if i != self.indice_etiqueta
            and not (self.excluir_tiempo and i == self.indice_tiempo)
        ]
        return df[columnas], y

    @staticmethod
    def dividir(X: pd.DataFrame, y: np.ndarray, proporcion_val: float,
                semilla: int) -> tuple[np.ndarray, np.ndarray]:
        """
        Separación train/validación ESTRATIFICADA hecha a mano (sin sklearn).

        Se baraja cada clase por separado para que train y validación
        mantengan la misma proporción de fallecidos.

        Parámetros
        ----------
        X : pd.DataFrame, forma (N, D)
            Características (no se usan para dividir, solo se mantiene
            la firma clásica X, y).
        y : np.ndarray, forma (N,)
            Etiquetas.
        proporcion_val : float
            Fracción de ejemplos de cada clase que va a validación (0-1).
        semilla : int
            Semilla del generador aleatorio.

        Devuelve
        --------
        idx_train : np.ndarray de int
            Índices (posiciones) de las filas de entrenamiento.
        idx_val : np.ndarray de int
            Índices (posiciones) de las filas de validación.
        """
        rng = np.random.default_rng(semilla)
        idx_train, idx_val = [], []

        # Si barajase todo junto podría caer, por casualidad, una proporción
        # de fallecidos muy distinta en validación. Haciéndolo clase a clase
        # me aseguro de que ambos conjuntos tienen el mismo balance.
        for clase in np.unique(y):
            idx = np.flatnonzero(y == clase)   # posiciones de esta clase
            rng.shuffle(idx)
            n_val = int(round(len(idx) * proporcion_val))
            idx_val.extend(idx[:n_val])
            idx_train.extend(idx[n_val:])

        # Ordeno los índices solo para que sea más fácil revisarlos a mano.
        return np.sort(idx_train), np.sort(idx_val)

    def ajustar(self, X_train: pd.DataFrame) -> "Preprocesador":
        """
        Calcula media y desviación típica de cada característica.

        IMPORTANTE: solo con entrenamiento, para no filtrar información
        de validación.

        Parámetros
        ----------
        X_train : pd.DataFrame, forma (N_train, D)
            Características de entrenamiento.

        Devuelve
        --------
        self : Preprocesador
            El propio objeto, para poder encadenar llamadas.
        """
        # copy=True porque en pandas >= 3 to_numpy() puede devolver un array
        # de solo lectura y la línea de abajo fallaría al modificarlo.
        self.medias_ = X_train.mean().to_numpy(dtype=float, copy=True)
        self.desviaciones_ = X_train.std(ddof=0).to_numpy(dtype=float, copy=True)

        # Si alguna columna fuese constante su std sería 0 y al dividir
        # saldría inf/nan. Pongo 1 para que esa columna simplemente quede a 0.
        self.desviaciones_[self.desviaciones_ == 0] = 1.0

        self.nombres_columnas_ = list(X_train.columns)
        return self

    def transformar(self, X: pd.DataFrame) -> np.ndarray:
        """
        Estandariza (x - media) / std y añade la columna de sesgo.

        Se estandarizan TODAS las columnas (también las binarias) para que
        todos los w_j estén en la misma escala: así un único ancho de
        propuesta sirve en Metropolis-Hastings y los pesos son comparables.

        Parámetros
        ----------
        X : pd.DataFrame, forma (N, D)
            Características sin procesar.

        Devuelve
        --------
        X_proc : np.ndarray, forma (N, D + 1)
            Matriz de diseño; la columna 0 son unos (sesgo w0).
        """
        if self.medias_ is None:
            raise RuntimeError("Hay que llamar a ajustar() antes de transformar()")

        # CPK y plaquetas tienen valores de cientos de miles; sin escalar,
        # w^T x se dispara y la cadena de MH no converge.
        X_std = (X.to_numpy(dtype=float) - self.medias_) / self.desviaciones_

        # Columna de unos delante para que w0 haga de término independiente.
        return np.column_stack([np.ones(len(X_std)), X_std])

    def guardar(self, ruta) -> None:
        """
        Guarda medias, desviaciones y nombres de columnas en un .npz
        para que inferir.py aplique exactamente la misma transformación.

        Parámetros
        ----------
        ruta : str | Path
            Fichero .npz de destino.
        """
        np.savez(ruta,
                 medias=self.medias_,
                 desviaciones=self.desviaciones_,
                 nombres=np.array(self.nombres_columnas_))

    @classmethod
    def desde_fichero(cls, ruta, indice_etiqueta: int, indice_tiempo: int,
                      excluir_tiempo: bool) -> "Preprocesador":
        """
        Reconstruye un Preprocesador ya ajustado a partir de un .npz.

        Parámetros
        ----------
        ruta : str | Path
            Fichero .npz creado con `guardar`.
        indice_etiqueta, indice_tiempo, excluir_tiempo
            Igual que en el constructor.

        Devuelve
        --------
        Preprocesador
            Objeto listo para `transformar`.
        """
        obj = cls(indice_etiqueta, indice_tiempo, excluir_tiempo)
        datos = np.load(ruta)

        # Recupero lo que se calculó con train en entrenar.py; en inferencia
        # NUNCA se vuelve a ajustar con los datos nuevos.
        obj.medias_ = datos["medias"]
        obj.desviaciones_ = datos["desviaciones"]
        obj.nombres_columnas_ = datos["nombres"].tolist()
        return obj