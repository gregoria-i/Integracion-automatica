"""
visualizar.py

@date: Noviembre 2026
@author: Andrea Gregorio

Reuno las funciones indispensables para visualizar la función de intensidad evaluada sobre todo el cuboide de estudio
"""
import numpy as np
import matplotlib.pyplot as plt

# Datos de Isaías
datos_banales_path = "../Bañales-2025/NHPP/Muestra.npy"
datos_banales = np.load(datos_banales_path)

def graficar_npy(datos_npy):
    if datos_npy.shape[1] == 3:
        x = datos_npy[:, 0]
        y = datos_npy[:, 1]
        z = datos_npy[:, 2]   

        fig = plt.figure(figsize=(8,6))
        ax = fig.add_subplot(111, projection='3d')    
        ax.scatter(x, y, z, s=10, c='blue', edgecolors='k')
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_title('Puntos 3D desde archivo .npy')
        plt.show()

# graficar_npy(datos_banales)

# Datos de Zhou y Yu sobre sismos
datos_npz_path = "data/spatiotemporal/earthquakes_jp.npz"


