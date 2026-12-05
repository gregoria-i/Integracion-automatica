"""
prueba.py

@date: Diciembre 2026
@author: Andrea Gregorio

Este script solo es para confirmar que la red lea el formato npz con la estructura que se construye aquí
"""

import numpy as np

train = [
    [[1.0,1.0,1.0],[2.0,2.0,2.0],[3.0,3.0,3.0],[4.0,4.0,4.0]],
    [[1.3,1.3,1.3],[2.3,2.3,2.3],[3.3,3.3,3.3],[4.3,4.3,4.3]],
    [[1.6,1.6,1.6],[2.6,2.6,2.6],[3.6,3.6,3.6],[4.6,4.6,4.6]]
    ]

test = [
    [[1.2,1.2,1.2],[2.2,2.2,2.2],[3.2,3.2,3.2],[4.2,4.2,4.2]],
    [[1.5,1.5,1.5],[2.5,2.5,2.5],[3.5,3.5,3.5],[4.5,4.5,4.5]],
    [[1.8,1.8,1.8],[2.8,2.8,2.8],[3.8,3.8,3.8],[4.8,4.8,4.8]]
    ]

val = [
    [[1.4,1.4,1.4],[2.4,2.4,2.4],[3.4,3.4,3.4],[4.4,4.4,4.4]],
    [[1.7,1.7,1.7],[2.7,2.7,2.7],[3.7,3.7,3.7],[4.7,4.7,4.7]],
    [[2.0,2.0,2.0],[3.0,3.0,3.0],[4.0,4.0,4.0],[5.0,5.0,5.0]]
    ]


def convertir_formato(secuencias):
    resultado = np.empty(len(secuencias), dtype=object)

    for i, secuencia in enumerate(secuencias):
        resultado[i] = np.array(secuencia, dtype=float)

    return resultado

train = convertir_formato(train)
test = convertir_formato(test)
val = convertir_formato(val)

np.savez('prueba_formato.npz', train=train, test=test, val=val)
