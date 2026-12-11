"""
Carga, separa y estandariza fallo_cardiaco.csv (S1).
"""

import numpy as np
import pandas as pd


class Preprocesador:
    """
    Prepara los datos: estandariza con media/std de train y añade el sesgo.
    Uso: cargar -> dividir -> ajustar (solo train) -> transformar.

    :param indice_etiqueta: columna de la etiqueta.
    :param indice_tiempo: columna "Tiempo".
    :param excluir_tiempo: si True, quita "Tiempo".
    :ivar medias_: medias de train (D,).
    :ivar desviaciones_: desviaciones típicas de train (D,).
    :ivar nombres_columnas_: nombres de las características.
    """

    def __init__(self, indice_etiqueta: int, indice_tiempo: int,
                 excluir_tiempo: bool = False):
        self.indice_etiqueta = indice_etiqueta
        self.indice_tiempo = indice_tiempo
        self.excluir_tiempo = excluir_tiempo

        # Se rellenan en ajustar(); None = aún sin ajustar
        self.medias_ = None
        self.desviaciones_ = None
        self.nombres_columnas_ = None

    def cargar(self, ruta) -> tuple[pd.DataFrame, np.ndarray]:
        """
        Lee el CSV y separa características y etiqueta.

        :param ruta: ruta al CSV.
        :return: X (DataFrame N×D) e y (array N, 0/1).
        """
        df = pd.read_csv(ruta)

        # Etiqueta (col. 13) como int 0/1
        y = df.iloc[:, self.indice_etiqueta].to_numpy().astype(int)

        # Todas menos la etiqueta (y "Tiempo" si se excluye)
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
        Split train/validación estratificado (mantiene la proporción de clases).

        :param X: características.
        :param y: etiquetas.
        :param proporcion_val: fracción para validación.
        :param semilla: semilla aleatoria.
        :return: índices de train y de validación.
        """
        rng = np.random.default_rng(semilla)
        idx_train, idx_val = [], []

        # Clase a clase para mantener la proporción de fallecidos
        for clase in np.unique(y):
            idx = np.flatnonzero(y == clase)   # posiciones de esta clase
            rng.shuffle(idx)
            n_val = int(round(len(idx) * proporcion_val))
            idx_val.extend(idx[:n_val])
            idx_train.extend(idx[n_val:])

        # Ordenados para revisarlos más fácil
        return np.sort(idx_train), np.sort(idx_val)

    def ajustar(self, X_train: pd.DataFrame) -> "Preprocesador":
        """
        Calcula media y std de cada característica (solo con train).

        :param X_train: características de entrenamiento.
        :return: self, para encadenar con transformar.
        """
        # copy=True: en pandas >= 3 el array puede ser de solo lectura
        self.medias_ = X_train.mean().to_numpy(dtype=float, copy=True)
        self.desviaciones_ = X_train.std(ddof=0).to_numpy(dtype=float, copy=True)

        # Columna constante -> std 0 -> evitar dividir entre 0
        self.desviaciones_[self.desviaciones_ == 0] = 1.0

        self.nombres_columnas_ = list(X_train.columns)
        return self

    def transformar(self, X: pd.DataFrame) -> np.ndarray:
        """
        Estandariza (x - media) / std y añade la columna de unos del sesgo.

        :param X: características sin procesar (N×D).
        :return: matriz de diseño (N×(D+1)).
        """
        if self.medias_ is None:
            raise RuntimeError("Hay que llamar a ajustar() antes de transformar()")

        # Sin escalar, CPK y plaquetas disparan w^T x y MH no converge
        X_std = (X.to_numpy(dtype=float) - self.medias_) / self.desviaciones_

        # Columna de unos para el sesgo w0
        return np.column_stack([np.ones(len(X_std)), X_std])

    def guardar(self, ruta) -> None:
        """
        Guarda medias, std y nombres en un .npz para inferir.py.

        :param ruta: fichero .npz de destino.
        """
        np.savez(ruta,
                 medias=self.medias_,
                 desviaciones=self.desviaciones_,
                 nombres=np.array(self.nombres_columnas_))

    @classmethod
    def desde_fichero(cls, ruta, indice_etiqueta: int, indice_tiempo: int,
                      excluir_tiempo: bool) -> "Preprocesador":
        """
        Reconstruye un Preprocesador ya ajustado desde un .npz.

        :param ruta: fichero creado con guardar.
        :param indice_etiqueta: columna de la etiqueta.
        :param indice_tiempo: columna "Tiempo".
        :param excluir_tiempo: si True, quita "Tiempo".
        :return: Preprocesador listo para transformar.
        """
        obj = cls(indice_etiqueta, indice_tiempo, excluir_tiempo)
        datos = np.load(ruta)

        # Lo calculado con train; en inferencia nunca se reajusta
        obj.medias_ = datos["medias"]
        obj.desviaciones_ = datos["desviaciones"]
        obj.nombres_columnas_ = datos["nombres"].tolist()
        return obj