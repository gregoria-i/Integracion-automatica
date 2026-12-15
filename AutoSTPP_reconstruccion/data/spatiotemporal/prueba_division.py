import numpy as np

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


if __name__=='__main__':
    muestra = "Muestra.npy"
    conversion_ordenada(muestra)