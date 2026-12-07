import numpy as np
# 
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
# 
# # for i in range(arr.shape[1]):
# #     print(min(arr[i]))  # <0
# 

print("\n earthquakes.npz ----------------------------------------------------------------------")
# Estos archivos son los que recibe la red
file2 = "earthquakes_jp.npz"
arr2 = np.load(file2, allow_pickle=True)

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


print("\n prueba_formato.npz ----------------------------------------------------------------------")
# Estos archivos son los que recibe la red
file3 = "prueba_formato.npz"
arr3 = np.load(file3, allow_pickle=True)

print("Tipo de arreglo:", type(arr3))
# print("Forma: ", arr2.shape)  # arr2 does not have this attribute shape
# print("Dimensiones:", arr2.ndim)  # arr2 does not have this attribute ndim  
# print("Tamaño:", arr2.size)  # arr2 does not have this attribute size
# print("Tipo de datos:", arr2.dtype)  # arr2 does not have this attribute dtype
# print("Tamaño de cada item:", arr2.itemsize)  # arr2 does not have this attribute itemsize
print("Tamaño de la partición: ", len(arr3.files))
print("Partición: ", arr3.files)

for i in range(len(arr3.files)):
    part = arr3.files[i]
    print("     Nombre de la parte: ", part, "----------------")
    #print(arr2[part][0:10])
    print("     Tipo de arreglo (parte): ", type(arr3[part]))
    print("     Forma:", arr3[part].shape)  
    print("     Dimensiones:", arr3[part].ndim)  
    print("     Tamaño:", arr3[part].size) 
    print("     Tipo de datos:", arr3[part].dtype)  
    print("     Tamaño de cada item:", arr3[part].itemsize)

    # Elementos de arr2[part][0]
    r = 0
    print("         ",arr3[part][r][:])
    print("         Tipo de arreglo (parte): ", type(arr3[part][r][:]))
    print("         Forma:", arr3[part][r][:].shape)  
    print("         Dimensiones:", arr3[part][r][:].ndim)  
    print("         Tamaño:", arr3[part][r][:].size)  # (f(r),3)
    print("         Tipo de datos:", arr3[part][r][:].dtype)  
    print("         Tamaño de cada item:", arr3[part][r][:].itemsize)
