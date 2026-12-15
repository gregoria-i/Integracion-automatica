"""
prueba.py

@date: Diciembre 2026
@author: Andrea Gregorio

Este script es para 
- identificar la estructura de los archivos NPZ
- generar archivo NPZ con la estructura
- confirmar sus dimensiones
- visualizar datos de archivo NPY
"""

import numpy as np
import random
import matplotlib.pyplot as plt


def generar_datos_aleatorios(n):
    # juntar n de los ndarray de segundo nivel
    temp0 = []

    for j in range(n):  # n arreglos cada uno de tamaño m
        # juntar m (aleatorio) de los ndarray de primer nivel
        m = random.randint(1,50)
        temp = []
    
        for k in range(m):
            # generar tres números aleatorios entre 0 y 1
            tiempo = random.random()
            longitud = random.uniform(125,145)
            latitud = random.uniform(25, 45)
            numeros = np.array([tiempo, longitud, latitud])
            temp.append(numeros)

        temp0.append(np.array(temp))
    temp0_ordenada = []

    for matriz in temp0:
        matriz_ordenada = matriz[np.argsort(matriz[:, 0])]
        temp0_ordenada.append(matriz_ordenada)    
    
    # Formar el nivel 3 como array de matrices, pero con tipo object
    numeros_3 = np.empty(n, dtype=object)
    for i in range(n):
        numeros_3[i] = temp0_ordenada[i]
    return numeros_3

def analizar_estructura(archivo):
    """
    Para analizar el archivo del repositorio Bañales-2025 se utilizan las líneas de este comentaroo
    # print("banales.npy ----------------------------------------------------------------------------")
    # # Estos son los archivos que tengo para probar
    # file = "banales.npy"
    # arr = np.load(file)
    # 
    # print(arr[0:10])
    # print("Tipo de arreglo:", type(arr))
    # print("Forma:", arr.shape)  
    # print("Dimensiones:", arr.ndim)  
    # print("Tamaño:", arr.size) 
    # print("Tipo de datos:", arr.dtype)  
    # print("Tamaño de cada item:", arr.itemsize)
    """

    print(f"\n {archivo} ----------------------------------------------------------------------")
    arr2 = np.load(archivo, allow_pickle=True)

    print("Tipo de arreglo:", type(arr2))
    # print("Forma: ", arr2.shape)  # arr2 does not have this attribute shape
    # print("Dimensiones:", arr2.ndim)  # arr2 does not have this attribute ndim  
    # print("Tamaño:", arr2.size)  # arr2 does not have this attribute size
    # print("Tipo de datos:", arr2.dtype)  # arr2 does not have this attribute dtype
    # print("Tamaño de cada item:", arr2.itemsize)  # arr2 does not have this attribute itemsize
    print("Tamaño de la partición: ", len(arr2.files))
    print("Partición: ", arr2.files)

    for i in range(len(arr2.files)):
        part = arr2.files[i]
        print("     Nombre de la parte: ", part, "----------------")
        #print(arr2[part][0:10])
        print("     Tipo de arreglo (parte): ", type(arr2[part]))
        print("     Forma:", arr2[part].shape)  
        print("     Dimensiones:", arr2[part].ndim)  
        print("     Tamaño:", arr2[part].size) 
        print("     Tipo de datos:", arr2[part].dtype)  
        print("     Tamaño de cada item:", arr2[part].itemsize)

        # Elementos de arr2[part][0]
        r = 0
        print("         ",arr2[part][r][:])
        print("         Tipo de arreglo (parte): ", type(arr2[part][r][:]))
        print("         Forma:", arr2[part][r][:].shape)  
        print("         Dimensiones:", arr2[part][r][:].ndim)  
        print("         Tamaño:", arr2[part][r][:].size)  # (f(r),3)
        print("         Tipo de datos:", arr2[part][r][:].dtype)  
        print("         Tamaño de cada item:", arr2[part][r][:].itemsize)

def conversion_ordenada(archivo):
    datos = np.load(archivo)
    datos = datos[:, [2, 0, 1]]  # para colocar primero el tiempo
    datos = datos[np.argsort(datos[:, 0], kind="stable")]  # ordenamos

    # para hacer la partición en train, test, val
    n = len(datos)
    n_test = int(n * 0.05)
    n_val = int(n * 0.05)
    n_train = n - n_test - n_val

    # Particionamos ordenados
    datos_train = datos[:n_train]
    datos_val = datos[n_train:n_train + n_val]
    datos_test = datos[n_train + n_val:]

    # Crear los arreglos de tipo object cada uno con su matriz
    train = np.empty(1, dtype=object)
    train[0] = datos_train

    test = np.empty(1, dtype=object)
    test[0] = datos_test

    val = np.empty(1, dtype=object)
    val[0] = datos_val

    np.savez(f"{archivo.split('.')[0]}_convertida.npz", train=train, test=test, val=val)

def visualizar_muestra(archivo):
    datos = np.load(archivo)

    x = datos[:, 0]
    y = datos[:, 1]
    t = datos[:, 2]

    plt.figure()
    plt.scatter(x, y, c=t, cmap='RdPu')
    plt.colorbar(label="Tiempo")
    plt.show()

if __name__ == '__main__':
    """
    # Para generar una muestra de puntos aleatorios sin relación -----
    # No funciona, no pasa a través de la red
    train = generar_datos_aleatorios(950)
    test = generar_datos_aleatorios(50)
    val = generar_datos_aleatorios(50)

    np.savez('prueba_formato.npz', train=train, test=test, val=val)
    
    # Para analizar la estructura de los archivos en esta carpeta ----
    analizar_estructura('earthquakes_jp.npz')
    analizar_estructura('Muestra.npz')
    
    # Para particionar en train-test-val ordenados -------------------
    conversion_ordenada(muestra)
    """
    muestra = "Muestra.npy"

    visualizar_muestra(muestra)
